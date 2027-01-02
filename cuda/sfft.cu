#include "internal.h"
#include "sfft.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Complex = cufftDoubleComplex;

// These four are explained where src/align.rs and src/decorrelate.rs set them.
constexpr double STEP = 16;
constexpr double NEGLIGIBLE = 1e-6;
constexpr int FILL_DEPTH = 8;
constexpr double FLOOR = 1e-5;

// Pixels whose rows of the system are held at once, and how they are shared
// among the blocks that multiply them.
constexpr int CHUNK = 1 << 16;
constexpr int SLICE_LARGE = 8192;
constexpr int SLICE_SMALL = 2048;
// Chunk size for double-buffered pinned H2D/D2H transfers (L3-resident).
constexpr size_t TRANSFER_CHUNK = 4 << 20;

static void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void check_fft(cufftResult status) {
  if (status == CUFFT_ALLOC_FAILED) throw std::runtime_error("out of memory for a transform");
  if (status != CUFFT_SUCCESS)
    throw std::runtime_error("cuFFT error " + std::to_string(int(status)));
}

// Memory on the GPU, kept from one pair to the next.
template <class T>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data_); }

  T* of(size_t n) {
    if (n > size_) {
      cudaFree(data_);
      data_ = nullptr;
      size_ = 0;
      check(cudaMalloc(&data_, n * sizeof(T)));
      size_ = n;
    }
    return data_;
  }
  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

// Page-locked host memory for fast DMA transfers, kept from one pair to the next.
template <class T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  ~PinnedBuffer() {
    if (data_) cudaFreeHost(data_);
  }

  T* of(size_t n) {
    if (n > size_) {
      if (data_) cudaFreeHost(data_);
      data_ = nullptr;
      size_ = 0;
      if (n > 0) {
        check(cudaHostAlloc(&data_, n * sizeof(T), cudaHostAllocDefault));
        size_ = n;
      }
    }
    return data_;
  }
  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

// Free-list device allocator for Thrust temporary storage so Thrust calls do
// not trigger per-call cudaMalloc/cudaFree device-wide stalls.
class AllocatorState {
 public:
  AllocatorState() = default;
  AllocatorState(const AllocatorState&) = delete;
  AllocatorState& operator=(const AllocatorState&) = delete;
  ~AllocatorState() { release(); }

  void release() {
    for (auto& kv : free_blocks_) cudaFree(kv.second);
    free_blocks_.clear();
    for (auto& kv : live_blocks_) cudaFree(kv.first);
    live_blocks_.clear();
  }

  char* allocate(std::ptrdiff_t num_bytes) {
    size_t bytes = num_bytes > 0 ? size_t(num_bytes) : 1;
    auto it = free_blocks_.lower_bound(bytes);
    char* ptr = nullptr;
    size_t cap = bytes;
    if (it != free_blocks_.end()) {
      cap = it->first;
      ptr = it->second;
      free_blocks_.erase(it);
    } else {
      check(cudaMalloc(&ptr, bytes));
    }
    live_blocks_[ptr] = cap;
    return ptr;
  }

  void deallocate(char* ptr, size_t) {
    auto it = live_blocks_.find(ptr);
    if (it == live_blocks_.end()) return;
    free_blocks_.emplace(it->second, ptr);
    live_blocks_.erase(it);
  }

 private:
  std::multimap<size_t, char*> free_blocks_;
  std::map<char*, size_t> live_blocks_;
};

// Lightweight copyable handle passed to `thrust::cuda::par(alloc)`.
struct CachedAllocator {
  using value_type = char;
  AllocatorState* state;
  char* allocate(std::ptrdiff_t n) { return state->allocate(n); }
  void deallocate(char* p, size_t n) { state->deallocate(p, n); }
};

template <class F>
__global__ void each(size_t n, F f) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) f(i);
}

struct Shape {
  int ny, nx;
  size_t size() const { return size_t(ny) * nx; }
};

// The four lattice nodes around a pixel, and their weights in the cubic
// through them.
struct Cubic {
  int first;
  double weights[4];
};

static __device__ Cubic cubic(double position, int nodes) {
  double cells = position / STEP;
  int first = min(max(int(floor(cells)), 0), nodes - 4);
  double t = cells - first;
  return {first,
          {-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2,
           -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6}};
}

// The value between four pixels; NaN if one that matters is missing or outside.
template <class T>
static __device__ double bilinear(const T* image, Shape shape, double y, double x) {
  double top = floor(y), left = floor(x), ty = y - top, tx = x - left;
  double weights[4] = {(1 - ty) * (1 - tx), (1 - ty) * tx, ty * (1 - tx), ty * tx};
  double sum = 0, total = 0;
  for (int k = 0; k < 4; k++) {
    double row = top + k / 2, column = left + k % 2;
    if (row >= 0 && column >= 0 && row < shape.ny && column < shape.nx) {
      double v = image[size_t(row) * shape.nx + size_t(column)];
      if (isfinite(v)) {
        sum += weights[k] * v;
        total += weights[k];
        continue;
      }
    }
    // Written so that a position that is not a number has no value either.
    if (!(weights[k] <= NEGLIGIBLE)) return NAN;
  }
  return sum / total;
}

static __device__ void lanczos_weights(double t, double (&weights)[6]) {
  double nearest = t < 0.5 ? 0.0 : 1.0;
  double near = t - nearest;
  if (fabs(near) < 1e-16) near = 1e-16;
  double s, c;
  sincos(near * (M_PI / 3.0), &s, &c);
  constexpr double HALF_SQRT_3 = 0.86602540378443864676;
  double half_s = -0.5 * s, side_c = HALF_SQRT_3 * c;
  double sines[3];
  if (nearest == 0.0) {
    sines[0] = half_s + side_c;
    sines[1] = half_s - side_c;
    sines[2] = s;
  } else {
    sines[0] = s;
    sines[1] = half_s + side_c;
    sines[2] = half_s - side_c;
  }
  double sum = 0.0;
#pragma unroll
  for (int i = 0; i < 6; i++) {
    double d = near + (nearest + 2.0 - i);
    weights[i] = sines[i % 3] / (d * d);
    sum += weights[i];
  }
  double inv_sum = 1.0 / sum;
#pragma unroll
  for (int i = 0; i < 6; i++) weights[i] *= inv_sum;
}

// For an image without missing pixels, whose edges go on beyond it.
static __device__ double lanczos(const float* image, Shape shape, double y, double x) {
  double fy = floor(y), fx = floor(x);
  double wy[6], wx[6];
  lanczos_weights(y - fy, wy);
  lanczos_weights(x - fx, wx);
  int y0 = int(fy) - 2, x0 = int(fx) - 2;
  double sum = 0.0;
  if (y0 >= 0 && y0 + 5 < shape.ny && x0 >= 0 && x0 + 5 < shape.nx) {
#pragma unroll
    for (int i = 0; i < 6; i++) {
      const float* row = image + size_t(y0 + i) * shape.nx + x0;
      double r = 0.0;
#pragma unroll
      for (int j = 0; j < 6; j++) r += wx[j] * double(row[j]);
      sum += wy[i] * r;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 6; i++) {
      int row = min(max(y0 + i, 0), shape.ny - 1);
      double r = 0.0;
#pragma unroll
      for (int j = 0; j < 6; j++) {
        int col = min(max(x0 + j, 0), shape.nx - 1);
        r += wx[j] * double(image[size_t(row) * shape.nx + col]);
      }
      sum += wy[i] * r;
    }
  }
  return sum;
}

// 2D-tiled reference alignment kernel for L1/L2 cache locality.
static __global__ void align_2d(Shape from, Shape to, const float* image, const float* filled,
                                const float* variance, const uint8_t* sources, const double* nodes,
                                int nodes_y, int nodes_x, double share, float* to_image,
                                float* to_variance, uint8_t* to_sources) {
  int y_out = int(blockIdx.y) * 16 + int(threadIdx.y);
  int x_out = int(blockIdx.x) * 16 + int(threadIdx.x);
  if (y_out >= to.ny || x_out >= to.nx) return;
  Cubic rows = cubic(y_out, nodes_y), columns = cubic(x_out, nodes_x);
  double y = 0.0, x = 0.0;
#pragma unroll
  for (int a = 0; a < 4; a++) {
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const double* node = nodes + 2 * ((rows.first + a) * nodes_x + columns.first + b);
      double weight = rows.weights[a] * columns.weights[b];
      y += weight * node[0];
      x += weight * node[1];
    }
  }
  size_t i = size_t(y_out) * to.nx + x_out;
  double value = bilinear(image, from, y, x);
  to_image[i] = filled && isfinite(value) ? lanczos(filled, from, y, x) : value;
  to_variance[i] = bilinear(variance, from, y, x);
  to_sources[i] = bilinear(sources, from, y, x) >= share;
}

// Stage 1 of separable 2D DFT for a small centered kernel (`ky <= 64, kx <= 64`):
// computes horizontal DFT `row_dft[v * ky + a]` for each column frequency `v in 0..nc`.
static __global__ void kernel_dft_x(const double* k, int ky, int kx, int n1, int nc,
                                    Complex* row_dft) {
  int v = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
  int a = int(blockIdx.y);
  if (v >= nc || a >= ky) return;
  int hx = kx / 2;
  double s, c;
  sincos(-2.0 * M_PI * double(v) / double(n1), &s, &c);
  const double* row = k + size_t(a) * kx;
  double re = row[hx], im = 0.0;
  double pr = 1.0, pi = 0.0;
  for (int d = 1; d <= hx; d++) {
    double nr = pr * c - pi * s;
    double ni = pr * s + pi * c;
    pr = nr;
    pi = ni;
    double v_pos = (hx + d < kx) ? row[hx + d] : 0.0;
    double v_neg = (d <= hx) ? row[hx - d] : 0.0;
    re += pr * (v_pos + v_neg);
    im += pi * (v_pos - v_neg);
  }
  row_dft[size_t(v) * ky + a] = make_cuDoubleComplex(re, im);
}

// Stage 2 of separable 2D DFT (`ky <= 64`): evaluates vertical DFT into `out[u * nc + v]`
// using shared-memory cached row spectra and vertical phases.
static __global__ void kernel_dft_y(const Complex* row_dft, int ky, int n0, int nc, Complex* out) {
  constexpr int MAX_K = 64;
  __shared__ double s_re[16][MAX_K];
  __shared__ double s_im[16][MAX_K];
  __shared__ double ph_re[16][MAX_K];
  __shared__ double ph_im[16][MAX_K];
  int tx = int(threadIdx.x), ty = int(threadIdx.y);
  int v = int(blockIdx.x) * 16 + tx;
  int u = int(blockIdx.y) * 16 + ty;
  int hy = ky / 2;
  // Cooperatively load `row_dft[v, 0..ky]` for the 16 columns in this block.
  if (v < nc) {
    for (int a = ty; a < ky; a += 16) {
      Complex z = row_dft[size_t(v) * ky + a];
      s_re[tx][a] = z.x;
      s_im[tx][a] = z.y;
    }
  }
  // One thread per row computes the `ky` vertical phases for row `u`.
  if (tx == 0 && u < n0) {
    double s, c;
    sincos(-2.0 * M_PI * double(u) / double(n0), &s, &c);
    ph_re[ty][hy] = 1.0;
    ph_im[ty][hy] = 0.0;
    double pr = 1.0, pi = 0.0;
    for (int d = 1; d <= hy; d++) {
      double nr = pr * c - pi * s;
      double ni = pr * s + pi * c;
      pr = nr;
      pi = ni;
      if (hy + d < ky) {
        ph_re[ty][hy + d] = pr;
        ph_im[ty][hy + d] = pi;
      }
      if (d <= hy) {
        ph_re[ty][hy - d] = pr;
        ph_im[ty][hy - d] = -pi;
      }
    }
  }
  __syncthreads();
  if (u >= n0 || v >= nc) return;
  double re = 0.0, im = 0.0;
  for (int a = 0; a < ky; a++) {
    double zr = s_re[tx][a], zi = s_im[tx][a];
    double wr = ph_re[ty][a], wi = ph_im[ty][a];
    re += zr * wr - zi * wi;
    im += zr * wi + zi * wr;
  }
  out[size_t(u) * nc + v] = make_cuDoubleComplex(re, im);
}

// Extracts squared kernel reach on a small periodic probe grid (`side x side`).
static __global__ void probe_kernel_reach(const double* sq, int side, unsigned int* max_reach) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t n = size_t(side) * side;
  if (i >= n) return;
  double least = 1e-10 * fabs(sq[0]);
  if (sq[i] > least) {
    int y = int(i / side), x = int(i % side);
    unsigned int r = unsigned(max(min(y, side - y), min(x, side - x)));
    atomicMax(max_reach, r);
  }
}

// Computes `BTILE x BTILE` lower-triangle normal-equation products for slice
// `blockIdx.y` of `rows`. When `partial != nullptr`, each slice writes its own
// deterministic slot without atomics; otherwise accumulates into `sums`.
template <int BTILE, int RTILE, int KDEPTH>
static __global__ void add_products_tiled(const double* rows, int n, int columns, double sign,
                                          int slice, double* sums, double* partial) {
  static_assert(BTILE == 16 * RTILE, "16x16 threads per block");
  __shared__ double left[KDEPTH][BTILE + 1], right[KDEPTH][BTILE + 1];
  int thread = threadIdx.x;
  int ti = thread / 16, tj = thread % 16;
  int p = int((sqrt(8.0 * blockIdx.x + 1) - 1) / 2);
  int q = blockIdx.x - p * (p + 1) / 2;
  int p_col0 = p * BTILE, q_col0 = q * BTILE;
  auto load = [=](int col0, int r, int c, int first) {
    int column = col0 + c, row = first + r;
    return column < columns && row < n ? rows[size_t(column) * CHUNK + row] : 0.0;
  };
  int end = min((int(blockIdx.y) + 1) * slice, n);
  double acc[RTILE][RTILE];
#pragma unroll
  for (int u = 0; u < RTILE; u++)
#pragma unroll
    for (int v = 0; v < RTILE; v++) acc[u][v] = 0.0;

  for (int first = blockIdx.y * slice; first < end; first += KDEPTH) {
    for (int k = thread; k < KDEPTH * BTILE; k += 256) {
      int r = k % KDEPTH, c = k / KDEPTH;
      double lv = load(p_col0, r, c, first);
      left[r][c] = lv;
      right[r][c] = (p == q) ? lv : load(q_col0, r, c, first);
    }
    __syncthreads();
    for (int row = 0; row < KDEPTH; row++) {
      double a[RTILE], b[RTILE];
#pragma unroll
      for (int u = 0; u < RTILE; u++) a[u] = left[row][ti * RTILE + u];
#pragma unroll
      for (int v = 0; v < RTILE; v++) b[v] = right[row][tj * RTILE + v];
#pragma unroll
      for (int u = 0; u < RTILE; u++)
#pragma unroll
        for (int v = 0; v < RTILE; v++) acc[u][v] += a[u] * b[v];
    }
    __syncthreads();
  }
  size_t cols2 = size_t(columns) * columns;
  double* slice_out = partial ? partial + size_t(blockIdx.y) * cols2 : nullptr;
#pragma unroll
  for (int u = 0; u < RTILE; u++) {
    int row = p_col0 + ti * RTILE + u;
    if (row >= columns) continue;
#pragma unroll
    for (int v = 0; v < RTILE; v++) {
      int column = q_col0 + tj * RTILE + v;
      if (column <= row) {
        size_t idx = size_t(column) * columns + row;
        if (slice_out) {
          slice_out[idx] = acc[u][v];
        } else {
          atomicAdd(&sums[idx], sign * acc[u][v]);
        }
      }
    }
  }
}

// Deterministically folds per-slice lower-triangle partials into `sums`.
static __global__ void reduce_product_slices(const double* partial, int columns, int n_slices,
                                             double sign, double* sums) {
  size_t cols2 = size_t(columns) * columns;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= cols2) return;
  int col = int(idx / columns), row = int(idx % columns);
  if (col > row) return;
  double total = 0.0;
  for (int s = 0; s < n_slices; s++) total += partial[size_t(s) * cols2 + idx];
  sums[idx] += sign * total;
}

// Marks non-finite pixels in `missing` and appends their unique indices to `out`.
// Used only by `fill_async`, where every pixel writes its own fixed-order 3x3 average.
template <class T>
static __global__ void mark_and_collect_holes(const T* image, size_t n, uint8_t* missing,
                                              int* out, unsigned int* d_count) {
  __shared__ unsigned int block_count, block_offset;
  if (threadIdx.x == 0) {
    block_count = 0;
    block_offset = 0;
  }
  __syncthreads();
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  bool hole = false;
  unsigned int local = 0;
  if (i < n) {
    hole = !isfinite(image[i]);
    missing[i] = uint8_t(hole);
    if (hole) local = atomicAdd(&block_count, 1u);
  }
  __syncthreads();
  if (threadIdx.x == 0 && block_count > 0) block_offset = atomicAdd(d_count, block_count);
  __syncthreads();
  if (hole) out[block_offset + local] = int(i);
}

// Device-driven neighbor mean pass for `fill_async` (zero host synchronization).
template <class T>
static __global__ void fill_compute_means(const T* image, Shape shape, const int* at,
                                          const unsigned int* d_count, double* mean) {
  unsigned int n = *d_count;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    mean[i] = NAN;
    int idx = at[i];
    if (isfinite(image[idx])) continue;
    int y = idx / shape.nx, x = idx % shape.nx, count = 0;
    double sum = 0;
    for (int row = max(y - 1, 0); row < min(y + 2, shape.ny); row++)
      for (int column = max(x - 1, 0); column < min(x + 2, shape.nx); column++) {
        double v = image[size_t(row) * shape.nx + column];
        if (isfinite(v)) {
          sum += v;
          count++;
        }
      }
    if (count > 0) mean[i] = sum / count;
  }
}

template <class T>
static __global__ void fill_apply_means(T* image, const int* at, const unsigned int* d_count,
                                        const double* mean) {
  unsigned int n = *d_count;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    if (isfinite(mean[i])) image[at[i]] = mean[i];
  }
}

template <class T>
static __global__ void fill_zero_remaining(T* image, const int* at, const unsigned int* d_count) {
  unsigned int n = *d_count;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    if (!isfinite(image[at[i]])) image[at[i]] = 0;
  }
}

// Deterministic two-pass sum of science and reference light over shared source pixels.
static __global__ void sum_brightness_blocks(size_t n, const float* sci, const float* ref,
                                             const uint8_t* a, const uint8_t* b, const uint8_t* c,
                                             const uint8_t* d, double* out_sci, double* out_ref) {
  __shared__ double s_sci[256], s_ref[256];
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  double vs = 0.0, vr = 0.0;
  if (i < n && a[i] && b[i] && !c[i] && !d[i]) {
    vs = double(sci[i]);
    vr = double(ref[i]);
  }
  s_sci[threadIdx.x] = vs;
  s_ref[threadIdx.x] = vr;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sci[threadIdx.x] += s_sci[threadIdx.x + stride];
      s_ref[threadIdx.x] += s_ref[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_sci[blockIdx.x] = s_sci[0];
    out_ref[blockIdx.x] = s_ref[0];
  }
}

static __global__ void sum_brightness_finalize(size_t n_blocks, const double* in_sci,
                                               const double* in_ref, double* totals) {
  __shared__ double s_sci[256], s_ref[256];
  double vs = 0.0, vr = 0.0;
  for (size_t i = threadIdx.x; i < n_blocks; i += 256) {
    vs += in_sci[i];
    vr += in_ref[i];
  }
  s_sci[threadIdx.x] = vs;
  s_ref[threadIdx.x] = vr;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sci[threadIdx.x] += s_sci[threadIdx.x + stride];
      s_ref[threadIdx.x] += s_ref[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    totals[0] = s_sci[0];
    totals[1] = s_ref[0];
  }
}

// Single-pass refit mask comparison returning `[differ, left, removed, added]`.
static __global__ void count_mask_changes(size_t n, const uint8_t* kept, const uint8_t* fitted,
                                          unsigned long long* counts) {
  __shared__ unsigned int s_diff[256], s_left[256], s_rem[256], s_add[256];
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned int d = 0, l = 0, rem = 0, add = 0;
  if (i < n) {
    uint8_t k = kept[i], f = fitted[i];
    d = k != f;
    l = k;
    rem = f && !k;
    add = !f && k;
  }
  s_diff[threadIdx.x] = d;
  s_left[threadIdx.x] = l;
  s_rem[threadIdx.x] = rem;
  s_add[threadIdx.x] = add;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_diff[threadIdx.x] += s_diff[threadIdx.x + stride];
      s_left[threadIdx.x] += s_left[threadIdx.x + stride];
      s_rem[threadIdx.x] += s_rem[threadIdx.x + stride];
      s_add[threadIdx.x] += s_add[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (s_diff[0]) atomicAdd(&counts[0], (unsigned long long)s_diff[0]);
    if (s_left[0]) atomicAdd(&counts[1], (unsigned long long)s_left[0]);
    if (s_rem[0]) atomicAdd(&counts[2], (unsigned long long)s_rem[0]);
    if (s_add[0]) atomicAdd(&counts[3], (unsigned long long)s_add[0]);
  }
}

// Shared-memory tiled `subtract_reference` for `hw <= 10`, caching `reference`
// and per-plane `plane_y`/`plane_x` slices per 16x16 output block.
static __global__ void subtract_reference_tiled(Shape s, int hw, int n_planes, int n_background,
                                                const double* kernel, const double* factor,
                                                const double* plane_y, const double* plane_x,
                                                const double* background_y,
                                                const double* background_x, const double* science,
                                                const double* reference, double* to) {
  constexpr int MAX_TILE = 16 + 2 * 10;
  __shared__ double ref_tile[MAX_TILE][MAX_TILE];
  __shared__ double sy[MAX_TILE], sx[MAX_TILE];
  int side = 2 * hw + 1;
  int tile_w = 16 + 2 * hw;
  int y0 = int(blockIdx.y) * 16 - hw;
  int x0 = int(blockIdx.x) * 16 - hw;
  int tid = int(threadIdx.y) * 16 + int(threadIdx.x);
  int total_tile = tile_w * tile_w;
  for (int k = tid; k < total_tile; k += 256) {
    int ly = k / tile_w, lx = k % tile_w;
    int gy = y0 + ly, gx = x0 + lx;
    ref_tile[ly][lx] = (gy >= 0 && gx >= 0 && gy < s.ny && gx < s.nx)
                           ? reference[size_t(gy) * s.nx + gx]
                           : 0.0;
  }
  __syncthreads();

  int y = int(blockIdx.y) * 16 + int(threadIdx.y);
  int x = int(blockIdx.x) * 16 + int(threadIdx.x);
  bool in_image = y < s.ny && x < s.nx;
  bool interior = in_image && y >= hw && x >= hw && y + hw < s.ny && x + hw < s.nx;
  double sum = 0.0;
  for (int p = 0; p < n_planes; p++) {
    if (tid < tile_w) {
      int gy = y0 + tid, gx = x0 + tid;
      sy[tid] = (gy >= 0 && gy < s.ny) ? plane_y[size_t(p) * s.ny + gy] : 0.0;
      sx[tid] = (gx >= 0 && gx < s.nx) ? plane_x[size_t(p) * s.nx + gx] : 0.0;
    }
    __syncthreads();
    if (interior) {
      const double* kp = kernel + size_t(p) * side * side;
      for (int ay = 0; ay < side; ay++) {
        int ly = int(threadIdx.y) + 2 * hw - ay;
        double py = sy[ly];
        double row_sum = 0.0;
        for (int ax = 0; ax < side; ax++) {
          int lx = int(threadIdx.x) + 2 * hw - ax;
          row_sum += kp[ay * side + ax] * ref_tile[ly][lx] * sx[lx];
        }
        sum += py * row_sum;
      }
    }
    __syncthreads();
  }
  if (!in_image) return;
  size_t idx = size_t(y) * s.nx + x;
  if (!interior) {
    to[idx] = NAN;
    return;
  }
  for (int k = 0; k < n_background; k++)
    sum += factor[k] * background_y[size_t(k) * s.ny + y] * background_x[size_t(k) * s.nx + x];
  to[idx] = science[idx] - sum;
}

// Shared-memory tiled vertical smooth (`half <= 16`).
static __global__ void smooth_y_tiled(Shape s, const double* image, const uint8_t* usable,
                                      const double* taper, int half, double* lines) {
  constexpr int MAX_H = 16;
  __shared__ double tile[16 + 2 * MAX_H][16];
  int x = int(blockIdx.x) * 16 + int(threadIdx.x);
  int y_base = int(blockIdx.y) * 16 - half;
  int tile_h = 16 + 2 * half;
  for (int ly = int(threadIdx.y); ly < tile_h; ly += 16) {
    int gy = y_base + ly;
    double v = 0.0;
    if (x < s.nx && gy >= 0 && gy < s.ny) {
      size_t idx = size_t(gy) * s.nx + x;
      if (usable[idx]) v = image[idx];
    }
    tile[ly][threadIdx.x] = v;
  }
  __syncthreads();
  int y = int(blockIdx.y) * 16 + int(threadIdx.y);
  if (y >= s.ny || x >= s.nx) return;
  double sum = 0.0;
  for (int k = 0; k <= 2 * half; k++) sum += taper[k] * tile[int(threadIdx.y) + k][threadIdx.x];
  lines[size_t(y) * s.nx + x] = sum;
}

// Shared-memory tiled horizontal smooth (`half <= 16`).
static __global__ void smooth_x_tiled(Shape s, const double* lines, const double* taper, int half,
                                      float* out) {
  constexpr int MAX_H = 16;
  __shared__ double tile[256 + 2 * MAX_H];
  int y = int(blockIdx.y);
  int x_base = int(blockIdx.x) * 256 - half;
  int tile_w = 256 + 2 * half;
  size_t row_off = size_t(y) * s.nx;
  for (int lx = int(threadIdx.x); lx < tile_w; lx += 256) {
    int gx = x_base + lx;
    tile[lx] = (gx >= 0 && gx < s.nx) ? lines[row_off + gx] : 0.0;
  }
  __syncthreads();
  int x = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (x >= s.nx) return;
  double sum = 0.0;
  for (int k = 0; k <= 2 * half; k++) sum += taper[k] * tile[int(threadIdx.x) + k];
  out[row_off + x] = float(sum);
}

struct Grid {
  int n0, n1;
  cufftHandle forward, inverse;
  size_t work;
  size_t pixels() const { return size_t(n0) * n1; }
  size_t frequencies() const { return size_t(n0) * (n1 / 2 + 1); }
};

struct SfftGpu {
  int device;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t ev_image = nullptr, ev_science = nullptr, ev_variance = nullptr;
  cudaEvent_t ev_var_h2d = nullptr;
  cudaEvent_t ev_h2d[2] = {nullptr, nullptr};
  cudaEvent_t ev_d2h[2] = {nullptr, nullptr};
  bool var_h2d_pending = false;
  std::map<std::pair<int, int>, Grid> grids;
  Buffer<char> work;

  // The images of a pair, on the pixels of the science image. Those of
  // `matched` are convolved with each other's PSF.
  Shape shape{0, 0};
  int half_width = 0, edge = 0, planes = 0, backgrounds = 0;
  bool smooth_light_ready = false;
  bool difference_ready = false;
  bool terms_uploaded = false;
  std::vector<double> last_kernels, last_background, init_diag;

  Buffer<float> science, science_variance, reference, reference_variance;
  Buffer<uint8_t> science_sources, reference_sources, science_missing, reference_missing;
  // The pixels of the last fit, and those that could enter one.
  Buffer<uint8_t> fit, usable, delta_mask;
  Buffer<double> matched_science, matched_reference, difference;
  Buffer<double> plane_y, plane_x, background_y, background_x;
  // The reference on its own pixels.
  Buffer<float> given, given_variance;
  Buffer<uint8_t> given_sources, given_missing;

  Buffer<double> grid, lattice, kernel, kernels, factors, means, rows, sums, partial_sums, filter;
  Buffer<int> holes, pixels, scaling;
  Buffer<unsigned int> count_buf;
  Buffer<unsigned long long> refit_counts;
  Buffer<double> pair_totals;
  Buffer<Complex> spectrum, total, kernel_spectra[2], probe_spec[2], row_dft;
  Buffer<double> probe_filter;
  Buffer<float> out, out_science, out_variance, smooth_light, smooth_difference;
  AllocatorState thrust_alloc;

  // Double-buffered L3-resident pinned staging slots (16 MB total) so H2D/D2H
  // CPU memcpy overlaps PCIe DMA without thrashing L3 or pinning whole images.
  PinnedBuffer<char> h2d_pin[2], d2h_pin[2];
  PinnedBuffer<unsigned long long> scalar_pin;
  int h2d_slot = 0;
  ZogyState* zogy_state = nullptr;
  SceneState* scene_state = nullptr;

  explicit SfftGpu(int device) : device(device) {
    check(cudaSetDevice(device));
    check(cudaStreamCreate(&stream));
    check(cudaStreamCreate(&copy_stream));
    check(cudaEventCreateWithFlags(&ev_image, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&ev_science, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&ev_variance, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&ev_var_h2d, cudaEventDisableTiming));
    for (int k = 0; k < 2; k++) {
      check(cudaEventCreateWithFlags(&ev_h2d[k], cudaEventDisableTiming));
      check(cudaEventCreateWithFlags(&ev_d2h[k], cudaEventDisableTiming));
      h2d_pin[k].of(TRANSFER_CHUNK);
      d2h_pin[k].of(TRANSFER_CHUNK);
    }
    scalar_pin.of(8);
  }

  ~SfftGpu() {
    cudaSetDevice(device);
    if (stream) cudaStreamSynchronize(stream);
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    if (zogy_state) {
      zogy_state_destroy(zogy_state);
      zogy_state = nullptr;
    }
    if (scene_state) {
      scene_state_destroy(scene_state);
      scene_state = nullptr;
    }
    thrust_alloc.release();
    clear_grids();
    if (ev_image) cudaEventDestroy(ev_image);
    if (ev_science) cudaEventDestroy(ev_science);
    if (ev_variance) cudaEventDestroy(ev_variance);
    if (ev_var_h2d) cudaEventDestroy(ev_var_h2d);
    for (int k = 0; k < 2; k++) {
      if (ev_h2d[k]) cudaEventDestroy(ev_h2d[k]);
      if (ev_d2h[k]) cudaEventDestroy(ev_d2h[k]);
    }
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (stream) cudaStreamDestroy(stream);
  }

  void clear_grids() {
    for (auto& entry : grids) {
      cufftDestroy(entry.second.forward);
      cufftDestroy(entry.second.inverse);
    }
    grids.clear();
  }

  template <class F>
  void run(size_t n, F f) {
    if (n == 0) return;
    constexpr int threads = 256;
    each<<<unsigned((n + threads - 1) / threads), threads, 0, stream>>>(n, f);
    check(cudaGetLastError());
  }

  // `from` must stay as it is until the stream is synchronized.
  template <class T>
  T* upload(Buffer<T>& to, const T* from, size_t n) {
    T* data = to.of(n);
    check(cudaMemcpyAsync(data, from, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    return data;
  }

  template <class T>
  T* upload_chunked_on(Buffer<T>& to, const T* from, size_t n, cudaStream_t s) {
    T* data = to.of(n);
    size_t total = n * sizeof(T);
    const char* src = reinterpret_cast<const char*>(from);
    char* dst = reinterpret_cast<char*>(data);
    for (size_t off = 0; off < total; off += TRANSFER_CHUNK) {
      size_t bytes = std::min(TRANSFER_CHUNK, total - off);
      int slot = h2d_slot;
      check(cudaEventSynchronize(ev_h2d[slot]));
      std::memcpy(h2d_pin[slot].data(), src + off, bytes);
      check(cudaMemcpyAsync(dst + off, h2d_pin[slot].data(), bytes, cudaMemcpyHostToDevice, s));
      check(cudaEventRecord(ev_h2d[slot], s));
      h2d_slot ^= 1;
    }
    return data;
  }

  template <class T>
  T* upload_chunked(Buffer<T>& to, const T* from, size_t n) {
    return upload_chunked_on(to, from, n, stream);
  }

  void wait_var_h2d() {
    if (var_h2d_pending) {
      check(cudaStreamWaitEvent(stream, ev_var_h2d, 0));
      var_h2d_pending = false;
    }
  }

  template <class T>
  void download_chunked(T* to, const T* from, size_t n, cudaEvent_t ready) {
    size_t total = n * sizeof(T);
    if (total == 0) return;
    check(cudaStreamWaitEvent(copy_stream, ready, 0));
    char* dst = reinterpret_cast<char*>(to);
    const char* src = reinterpret_cast<const char*>(from);
    size_t first_bytes = std::min(TRANSFER_CHUNK, total);
    check(cudaMemcpyAsync(d2h_pin[0].data(), src, first_bytes, cudaMemcpyDeviceToHost,
                          copy_stream));
    check(cudaEventRecord(ev_d2h[0], copy_stream));
    int slot = 0;
    for (size_t off = 0; off < total; off += TRANSFER_CHUNK) {
      size_t bytes = std::min(TRANSFER_CHUNK, total - off);
      size_t next_off = off + TRANSFER_CHUNK;
      int next_slot = slot ^ 1;
      if (next_off < total) {
        size_t next_bytes = std::min(TRANSFER_CHUNK, total - next_off);
        check(cudaMemcpyAsync(d2h_pin[next_slot].data(), src + next_off, next_bytes,
                              cudaMemcpyDeviceToHost, copy_stream));
        check(cudaEventRecord(ev_d2h[next_slot], copy_stream));
      }
      check(cudaEventSynchronize(ev_d2h[slot]));
      std::memcpy(dst + off, d2h_pin[slot].data(), bytes);
      slot = next_slot;
    }
  }

  template <class T>
  void download(T* to, const T* from, size_t n) {
    check(cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
  }

  Grid grid_of(const int64_t (&size)[2]) {
    std::pair<int, int> key(size[0], size[1]);
    auto found = grids.find(key);
    if (found != grids.end()) return found->second;
    if (grids.size() >= 6) clear_grids();
    Grid g{key.first, key.second, 0, 0, 0};
    for (auto [plan, type] : {std::pair(&g.forward, CUFFT_D2Z), std::pair(&g.inverse, CUFFT_Z2D)}) {
      size_t bytes = 0;
      check_fft(cufftCreate(plan));
      check_fft(cufftSetAutoAllocation(*plan, 0));
      check_fft(cufftMakePlan2d(*plan, g.n0, g.n1, type, &bytes));
      check_fft(cufftSetStream(*plan, stream));
      g.work = std::max(g.work, bytes);
    }
    return grids[key] = g;
  }

  // The transform of an image that is zero beyond its edges; `value` gives
  // its pixels.
  template <class F>
  void forward(const Grid& g, Shape image, F value, Complex* to) {
    double* pixels = grid.of(g.pixels());
    int n1 = g.n1;
    run(g.pixels(), [=] __device__(size_t i) {
      int y = i / n1, x = i % n1;
      pixels[i] = y < image.ny && x < image.nx ? value(size_t(y) * image.nx + x) : 0.0;
    });
    transform(g, pixels, to);
  }

  void transform(const Grid& g, double* from, Complex* to) {
    check_fft(cufftSetWorkArea(g.forward, work.of(g.work)));
    check_fft(cufftExecD2Z(g.forward, from, to));
  }

  // The image of a spectrum, which is lost; `store` takes its pixels.
  template <class F>
  void inverse(const Grid& g, Complex* from, Shape image, F store) {
    double* pixels = grid.of(g.pixels());
    check_fft(cufftSetWorkArea(g.inverse, work.of(g.work)));
    check_fft(cufftExecZ2D(g.inverse, from, pixels));
    double scale = 1.0 / g.pixels();
    int n1 = g.n1;
    run(image.size(), [=] __device__(size_t i) {
      store(i, pixels[i / image.nx * n1 + i % image.nx] * scale);
    });
  }

  // The transform of a kernel whose centre is at the origin of the grid.
  Complex* transform_kernel_dev(const Grid& g, const double* values, int ny, int nx,
                                Buffer<Complex>& to) {
    Complex* out = to.of(g.frequencies());
    int nc = g.n1 / 2 + 1;
    // Separable 2-stage GPU DFT beats cuFFT for tiny kernels (`<= 15x15`) even on
    // low-FP64-rate GPUs (e.g. A40); larger kernels have lower FP64 flop count via cuFFT.
    if (ny <= 15 && nx <= 15 && ny > 0 && nx > 0) {
      Complex* rd = row_dft.of(size_t(nc) * ny);
      dim3 gx(unsigned((nc + 255) / 256), unsigned(ny));
      kernel_dft_x<<<gx, 256, 0, stream>>>(values, ny, nx, g.n1, nc, rd);
      dim3 gy(unsigned((nc + 15) / 16), unsigned((g.n0 + 15) / 16));
      kernel_dft_y<<<gy, dim3(16, 16), 0, stream>>>(rd, ny, g.n0, nc, out);
      check(cudaGetLastError());
      return out;
    }
    double* pixels = grid.of(g.pixels());
    check(cudaMemsetAsync(pixels, 0, g.pixels() * sizeof(double), stream));
    size_t n = size_t(ny) * nx;
    int n0 = g.n0, n1 = g.n1;
    run(n, [=] __device__(size_t i) {
      int y = (int(i) / nx - ny / 2 + n0) % n0, x = (int(i) % nx - nx / 2 + n1) % n1;
      pixels[size_t(y) * n1 + x] = values[i];
    });
    transform(g, pixels, out);
    return out;
  }

  Complex* transform_kernel(const Grid& g, const SfftKernel& k, Buffer<Complex>& to) {
    size_t n = size_t(k.ny) * k.nx;
    const double* values = upload(kernel, k.values, n);
    return transform_kernel_dev(g, values, int(k.ny), int(k.nx), to);
  }

  // Shared neighbor-averaging passes for `fill` and `fill_async`.
  template <class T>
  void fill_passes(T* image, Shape shape, int depth, const int* at, const unsigned int* d_count,
                   double* mean, unsigned int fill_blocks) {
    constexpr int threads = 256;
    for (int pass = 0; pass < depth; pass++) {
      fill_compute_means<<<fill_blocks, threads, 0, stream>>>(image, shape, at, d_count, mean);
      fill_apply_means<<<fill_blocks, threads, 0, stream>>>(image, at, d_count, mean);
    }
    fill_zero_remaining<<<fill_blocks, threads, 0, stream>>>(image, at, d_count);
    check(cudaGetLastError());
  }

  // Marks missing pixels and fills them asynchronously with neighbor means up to
  // `depth` passes without host synchronization (uses `grid` as scratch).
  template <class T>
  void fill_async(T* image, Shape shape, int depth, uint8_t* missing) {
    size_t total_n = shape.size();
    if (total_n == 0) return;
    int* at = holes.of(total_n);
    unsigned int* d_count = count_buf.of(1);
    check(cudaMemsetAsync(d_count, 0, sizeof(unsigned int), stream));
    constexpr int threads = 256;
    unsigned int blocks = unsigned((total_n + threads - 1) / threads);
    mark_and_collect_holes<<<blocks, threads, 0, stream>>>(image, total_n, missing, at, d_count);
    check(cudaGetLastError());
    fill_passes(image, shape, depth, at, d_count, grid.of(total_n), std::min(blocks, 1024u));
  }

  // Same as `fill_async`, returning the count of missing pixels (used in `match`
  // to skip the missing-pixel FFT when zero).
  template <class T>
  size_t fill(T* image, Shape shape, int depth, uint8_t* missing) {
    size_t total_n = shape.size();
    if (total_n == 0) return 0;
    run(total_n, [=] __device__(size_t i) { missing[i] = !isfinite(image[i]); });
    int* at = holes.of(total_n);
    thrust::counting_iterator<int> all(0);
    CachedAllocator alloc{&thrust_alloc};
    auto end = thrust::copy_if(thrust::cuda::par(alloc).on(stream), all, all + total_n, missing, at,
                               thrust::identity<uint8_t>());
    size_t n = end - at;
    if (n == 0) return 0;
    unsigned int count_u32 = unsigned(n);
    unsigned int* d_count = count_buf.of(1);
    unsigned int* host_count = reinterpret_cast<unsigned int*>(scalar_pin.data() + 4);
    *host_count = count_u32;
    check(cudaMemcpyAsync(d_count, host_count, sizeof(unsigned int), cudaMemcpyHostToDevice,
                          stream));
    constexpr int threads = 256;
    unsigned int fill_blocks = std::min(unsigned((n + threads - 1) / threads), 1024u);
    fill_passes(image, shape, depth, at, d_count, means.of(n), fill_blocks);
    return n;
  }

  void align(const SfftMatch& m) {
    Shape from{int(m.reference.ny), int(m.reference.nx)}, to = shape;
    const float* image = upload_chunked(given, m.reference.image, from.size());
    const float* variance = upload_chunked(given_variance, m.reference.variance, from.size());
    const uint8_t* sources = upload_chunked(given_sources, m.reference.sources, from.size());
    const double* nodes = upload(lattice, m.lattice, 2 * m.lattice_ny * m.lattice_nx);
    float* filled = nullptr;
    if (m.lanczos) {
      filled = out.of(from.size());
      check(cudaMemcpyAsync(filled, image, from.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream));
      fill_async(filled, from, 3, given_missing.of(from.size()));
    }
    float* to_image = reference.of(to.size());
    float* to_variance = reference_variance.of(to.size());
    uint8_t* to_sources = reference_sources.of(to.size());
    int nodes_y = m.lattice_ny, nodes_x = m.lattice_nx;
    double share = m.source_share;
    if (to.ny > 0 && to.nx > 0) {
      dim3 grid_dim(unsigned((to.nx + 15) / 16), unsigned((to.ny + 15) / 16));
      align_2d<<<grid_dim, dim3(16, 16), 0, stream>>>(from, to, image, filled, variance, sources,
                                                      nodes, nodes_y, nodes_x, share, to_image,
                                                      to_variance, to_sources);
      check(cudaGetLastError());
    }
  }

  // Sets the pixels closer than `border` to an edge.
  template <class T>
  void clear(T* image, int border, T value) {
    Shape s = shape;
    run(s.size(), [=] __device__(size_t i) {
      int y = i / s.nx, x = i % s.nx;
      if (min(y, x) < border || y + border >= s.ny || x + border >= s.nx) image[i] = value;
    });
  }

  // About how much brighter the sources of the science image are, from the
  // pixels that both images have.
  double brightness_ratio() {
    size_t n = shape.size();
    if (n == 0) return 1.0;
    constexpr int threads = 256;
    unsigned int blocks = unsigned((n + threads - 1) / threads);
    double* block_sums = grid.of(2 * size_t(blocks));
    double* out_sci = block_sums;
    double* out_ref = block_sums + blocks;
    sum_brightness_blocks<<<blocks, threads, 0, stream>>>(
        n, science.data(), reference.data(), science_sources.data(), reference_sources.data(),
        science_missing.data(), reference_missing.data(), out_sci, out_ref);
    double* totals = pair_totals.of(2);
    sum_brightness_finalize<<<1, threads, 0, stream>>>(blocks, out_sci, out_ref, totals);
    check(cudaGetLastError());
    double* host = reinterpret_cast<double*>(scalar_pin.data());
    check(cudaMemcpyAsync(host, totals, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return host[0] > 0 && host[1] > 0 ? host[0] / host[1] : 1.0;
  }

  // Convolves a filled image with a kernel given by its transform. Also finds
  // where the light assumed for its missing pixels is more than `least`, and
  // takes those pixels out of the fit.
  void convolve(const Grid& g, const float* image, const uint8_t* missing, size_t n_missing,
                const float* other, double factor, const Complex* kernel, double least,
                double* to) {
    Complex* s = spectrum.of(g.frequencies());
    auto multiply = [&] {
      run(g.frequencies(), [=] __device__(size_t i) { s[i] = cuCmul(s[i], kernel[i]); });
    };
    forward(g, shape, [=] __device__(size_t i) { return double(image[i]); }, s);
    multiply();
    inverse(g, s, shape, [=] __device__(size_t i, double v) { to[i] = v; });
    if (n_missing == 0) return;
    forward(g, shape,
            [=] __device__(size_t i) {
              return missing[i] ? fmax(fabs(double(image[i])), fabs(factor * other[i])) : 0.0;
            },
            s);
    multiply();
    uint8_t* fitted = fit.data();
    inverse(g, s, shape, [=] __device__(size_t i, double v) {
      if (!(v < least)) fitted[i] = 0;
    });
  }

  void match(const SfftMatch& m, double* to_sums, int64_t* n_fitted) {
    shape = Shape{int(m.science.ny), int(m.science.nx)};
    Shape s = shape;
    size_t n = s.size();
    half_width = m.half_width;
    planes = m.planes.n;
    backgrounds = m.background.n;
    smooth_light_ready = false;
    difference_ready = false;
    terms_uploaded = false;
    init_diag.clear();

    float* science = upload_chunked(this->science, m.science.image, n);
    uint8_t* sources = upload_chunked(science_sources, m.science.sources, n);
    auto half = [](const SfftKernel& k) { return int(std::max(k.ny, k.nx) / 2); };
    uint8_t* missing = science_missing.of(n);
    size_t n_missing = fill(science, s, half(m.reference_psf), missing);
    if (m.lattice) {
      align(m);
    } else {
      upload_chunked(reference, m.reference.image, n);
      upload_chunked(reference_sources, m.reference.sources, n);
    }
    float* reference = this->reference.data();
    const uint8_t* also_sources = reference_sources.data();

    uint8_t* also_missing = reference_missing.of(n);
    size_t n_also = fill(reference, s, half(m.science_psf), also_missing);
    int border = half(m.science_psf) + half_width;
    edge = border + half(m.science_psf);
    clear(science, border, 0.0f);
    clear(reference, border, 0.0f);

    uint8_t* fitted = fit.of(n);
    run(n, [=] __device__(size_t i) { fitted[i] = sources[i] && also_sources[i]; });
    clear(fitted, edge, uint8_t(0));
    Grid g = grid_of(m.grid);
    double* to_science = matched_science.of(n);
    double* to_reference = matched_reference.of(n);
    double ratio = n_missing + n_also > 0 ? brightness_ratio() : 1.0;
    convolve(g, science, missing, n_missing, reference, ratio,
             transform_kernel(g, m.reference_psf, kernel_spectra[0]), m.science.sky_sigma,
             to_science);
    convolve(g, reference, also_missing, n_also, science, 1.0 / ratio,
             transform_kernel(g, m.science_psf, kernel_spectra[0]), m.reference.sky_sigma,
             to_reference);
    check(cudaMemcpyAsync(usable.of(n), fitted, n, cudaMemcpyDeviceToDevice, stream));
    // Overlap variance H2D uploads on `copy_stream` while `stream` runs convolutions.
    upload_chunked_on(science_variance, m.science.variance, n, copy_stream);
    if (!m.lattice) {
      upload_chunked_on(reference_variance, m.reference.variance, n, copy_stream);
    }
    check(cudaEventRecord(ev_var_h2d, copy_stream));
    var_h2d_pending = true;
    *n_fitted = add_up(m, to_sums);
    int side = 2 * half_width + 1;
    int n_unknowns = int(m.n_kernel) * (side * side - 1) + int(m.n_scaling) + backgrounds;
    int columns = n_unknowns + 1;
    init_diag.resize(n_unknowns);
    for (int i = 0; i < n_unknowns; i++) init_diag[i] = to_sums[size_t(i) * columns + i];
  }

  // An image convolved with a taper along both axes, without the pixels that
  // cannot enter a fit.
  const float* smooth(const double* image, const double* taper, int half, Buffer<float>& to) {
    Shape s = shape;
    size_t n = s.size();
    const uint8_t* usable = this->usable.data();
    double* lines = grid.of(n);
    float* out = to.of(n);
    if (half <= 16 && s.ny > 0 && s.nx > 0) {
      dim3 gy(unsigned((s.nx + 15) / 16), unsigned((s.ny + 15) / 16));
      smooth_y_tiled<<<gy, dim3(16, 16), 0, stream>>>(s, image, usable, taper, half, lines);
      dim3 gx(unsigned((s.nx + 255) / 256), unsigned(s.ny));
      smooth_x_tiled<<<gx, 256, 0, stream>>>(s, lines, taper, half, out);
      check(cudaGetLastError());
      return out;
    }
    run(n, [=] __device__(size_t i) {
      int y = i / s.nx, x = i % s.nx;
      double sum = 0;
      for (int k = max(half - y, 0); k <= min(2 * half, s.ny - 1 - y + half); k++) {
        size_t from = size_t(y + k - half) * s.nx + x;
        if (usable[from]) sum += taper[k] * image[from];
      }
      lines[i] = sum;
    });
    run(n, [=] __device__(size_t i) {
      int x = i % s.nx;
      double sum = 0;
      for (int k = max(half - x, 0); k <= min(2 * half, s.nx - 1 - x + half); k++)
        sum += taper[k] * lines[i + k - half];
      out[i] = sum;
    });
    return out;
  }

  // Marks usable pixels farther than `reach` from any pixel in `changed`.
  template <class T>
  void dilate_changed(const uint8_t* changed, int reach, T* across, uint8_t* kept) {
    Shape s = shape;
    size_t n = s.size();
    const uint8_t* usable = this->usable.data();
    run(n, [=] __device__(size_t i) {
      int x = i % s.nx, distance = 0;
      size_t row_off = i / s.nx * s.nx;
      auto at = [&](int cx) { return cx >= 0 && cx < s.nx && changed[row_off + cx]; };
      while (distance <= reach && !at(x - distance) && !at(x + distance)) distance++;
      across[i] = T(distance);
    });
    run(n, [=] __device__(size_t i) {
      int y = i / s.nx, x = i % s.nx;
      bool keep = usable[i];
      for (int row = max(y - reach, 0); keep && row <= min(y + reach, s.ny - 1); row++) {
        int distance = across[size_t(row) * s.nx + x];
        keep = distance * distance + (row - y) * (row - y) > reach * reach;
      }
      kept[i] = keep;
    });
  }

  void refit(const SfftMatch& m, const SfftChanges& c, double* to_sums, int64_t* n_fitted) {
    wait_var_h2d();
    subtract_reference(c.kernels, c.background);
    Shape s = shape;
    size_t n = s.size();
    const double* taper = upload(kernel, c.taper, c.n_taper);
    const float* light = smooth_light_ready
                             ? smooth_light.data()
                             : smooth(matched_science.data(), taper, c.n_taper / 2, smooth_light);
    smooth_light_ready = true;
    const float* d = smooth(difference.data(), taper, c.n_taper / 2, smooth_difference);
    const float *science = science_variance.data(), *reference = reference_variance.data();
    const uint8_t* usable = this->usable.data();
    double a = c.variances[0], b = c.variances[1], share = c.share;

    double* shares = grid.of(n);
    run(n, [=] __device__(size_t i) {
      double of = light[i];
      bool bright = usable[i] && share * of * of > a * science[i] + b * reference[i];
      shares[i] = bright ? double(d[i]) / of : NAN;
    });
    CachedAllocator alloc{&thrust_alloc};
    auto policy = thrust::cuda::par(alloc).on(stream);
    size_t bright = thrust::remove_if(policy, shares, shares + n,
                                      [=] __device__(double v) { return isnan(v); }) -
                    shares;
    double usual = 0;
    if (bright > size_t(c.usable) / 100) {
      auto median = [&] {
        thrust::sort(policy, shares, shares + bright);
        double* value = reinterpret_cast<double*>(scalar_pin.data());
        check(cudaMemcpyAsync(value, shares + bright / 2, sizeof(double), cudaMemcpyDeviceToHost,
                              stream));
        check(cudaStreamSynchronize(stream));
        return *value;
      };
      double middle = usual = median();
      run(bright, [=] __device__(size_t i) { shares[i] = fabs(shares[i] - middle); });
      share = std::max(share, std::pow(c.unusual * median(), 2));
    }

    uint8_t* changed = given_missing.of(n);
    run(n, [=] __device__(size_t i) {
      double of = light[i], by = d[i] - usual * of;
      changed[i] = by * by > a * science[i] + b * reference[i] + share * of * of;
    });
    // How far each pixel is from a change along its row, up to one more than
    // the reach (stored as uint8_t when reach < 254 for 4x lower bandwidth).
    int reach = c.reach;
    uint8_t* fitted = fit.data();
    uint8_t* kept = given_sources.of(n);
    if (reach < 254) {
      dilate_changed(changed, reach, delta_mask.of(n), kept);
    } else {
      dilate_changed(changed, reach, holes.of(n), kept);
    }

    unsigned long long* d_counts = refit_counts.of(4);
    check(cudaMemsetAsync(d_counts, 0, 4 * sizeof(unsigned long long), stream));
    constexpr int threads = 256;
    if (n > 0) {
      count_mask_changes<<<unsigned((n + threads - 1) / threads), threads, 0, stream>>>(
          n, kept, fitted, d_counts);
      check(cudaGetLastError());
    }
    unsigned long long* h_counts = scalar_pin.data();
    check(cudaMemcpyAsync(h_counts, d_counts, 4 * sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    size_t differ = size_t(h_counts[0]);
    size_t left = size_t(h_counts[1]);
    size_t n_removed = size_t(h_counts[2]);
    size_t n_added = size_t(h_counts[3]);
    if (differ <= size_t(c.settled) || 2 * left < size_t(c.usable)) {
      *n_fitted = -1;
      return;
    }

    // Downdate/update the normal sums incrementally when few pixels changed.
    bool downdated = false;
    if (!init_diag.empty() && differ * 4 < left) {
      uint8_t* delta = delta_mask.of(n);
      if (n_removed > 0) {
        run(n, [=] __device__(size_t i) { delta[i] = fitted[i] && !kept[i]; });
        accumulate_mask(m, delta, -1.0);
      }
      if (n_added > 0) {
        run(n, [=] __device__(size_t i) { delta[i] = !fitted[i] && kept[i]; });
        accumulate_mask(m, delta, 1.0);
      }
      int side = 2 * half_width + 1;
      int n_unknowns = int(m.n_kernel) * (side * side - 1) + int(m.n_scaling) + backgrounds;
      int columns = n_unknowns + 1;
      download(to_sums, sums.data(), size_t(columns) * columns);
      check(cudaStreamSynchronize(stream));
      bool safe = true;
      for (int i = 0; i < n_unknowns; i++) {
        double diag = to_sums[size_t(i) * columns + i];
        if (!(diag > 0.1 * init_diag[i] && diag > 0.0)) {
          safe = false;
          break;
        }
      }
      if (safe) {
        check(cudaMemcpyAsync(fitted, kept, n, cudaMemcpyDeviceToDevice, stream));
        *n_fitted = int64_t(left);
        downdated = true;
      } else {
        init_diag.clear();
      }
    } else {
      init_diag.clear();
    }
    if (!downdated) {
      check(cudaMemcpyAsync(fitted, kept, n, cudaMemcpyDeviceToDevice, stream));
      *n_fitted = add_up(m, to_sums);
    }
  }

  void ensure_terms_uploaded(const SfftMatch& m) {
    if (terms_uploaded) return;
    Shape s = shape;
    upload(this->plane_y, m.planes.y, m.planes.n * s.ny);
    upload(this->plane_x, m.planes.x, m.planes.n * s.nx);
    if (backgrounds > 0) {
      upload(this->background_y, m.background.y, backgrounds * s.ny);
      upload(this->background_x, m.background.x, backgrounds * s.nx);
    }
    std::vector<int> scale_planes(m.scaling, m.scaling + m.n_scaling);
    upload(scaling, scale_planes.data(), m.n_scaling);
    terms_uploaded = true;
  }

  size_t accumulate_mask(const SfftMatch& m, const uint8_t* mask, double sign) {
    ensure_terms_uploaded(m);
    Shape s = shape;
    int side = 2 * half_width + 1, n_kernel = m.n_kernel, n_scaling = m.n_scaling;
    int n_background = backgrounds, hw = half_width;
    int columns = n_kernel * (side * side - 1) + n_scaling + n_background + 1;
    const double* plane_y = this->plane_y.data();
    const double* plane_x = this->plane_x.data();
    const double* background_y = this->background_y.data();
    const double* background_x = this->background_x.data();
    const int* scale_plane = scaling.data();

    int* at = pixels.of(s.size());
    thrust::counting_iterator<int> all(0);
    CachedAllocator alloc{&thrust_alloc};
    auto end = thrust::copy_if(thrust::cuda::par(alloc).on(stream), all, all + s.size(), mask, at,
                               thrust::identity<uint8_t>());
    size_t n_pixels = end - at;
    if (n_pixels == 0) return 0;

    const double* science = matched_science.data();
    const double* reference = matched_reference.data();
    double* row = rows.of(size_t(CHUNK) * columns);
    double* sum = sums.data();
    size_t cols2 = size_t(columns) * columns;
    int free_px = side * side - 1;
    int center_a = hw * side + hw;
    for (size_t first = 0; first < n_pixels; first += CHUNK) {
      int n = std::min(n_pixels - first, size_t(CHUNK));
      run(n, [=] __device__(size_t i) {
        int p = at[first + i], y = p / s.nx, x = p % s.nx;
        double here = reference[p];
        double* base_out = row + i;
        // Invert loops (shift outer, plane inner) so each shifted reference pixel is loaded once.
        constexpr int MAX_CACHE_K = 16;
        double centers[MAX_CACHE_K];
        int cached_k = min(n_kernel, MAX_CACHE_K);
        for (int k = 0; k < cached_k; k++) {
          centers[k] = here * plane_y[size_t(k) * s.ny + y] * plane_x[size_t(k) * s.nx + x];
        }
        for (int ay = 0; ay < side; ay++) {
          int from_y = y + hw - ay;
          bool y_ok = from_y >= 0 && from_y < s.ny;
          size_t row_off = y_ok ? size_t(from_y) * s.nx : 0;
          for (int ax = 0; ax < side; ax++) {
            int a = ay * side + ax;
            if (a == center_a) continue;
            int px_idx = a < center_a ? a : a - 1;
            int from_x = x + hw - ax;
            bool inside = y_ok && from_x >= 0 && from_x < s.nx;
            double ref_v = inside ? reference[row_off + from_x] : 0.0;
            for (int k = 0; k < n_kernel; k++) {
              double center = k < cached_k
                                  ? centers[k]
                                  : here * plane_y[size_t(k) * s.ny + y] *
                                        plane_x[size_t(k) * s.nx + x];
              double there = inside ? ref_v * plane_y[size_t(k) * s.ny + from_y] *
                                          plane_x[size_t(k) * s.nx + from_x]
                                    : 0.0;
              base_out[size_t(k * free_px + px_idx) * CHUNK] = there - center;
            }
          }
        }
        size_t col = size_t(n_kernel) * free_px;
        for (int k = 0; k < n_scaling; k++) {
          int sp = scale_plane[k];
          base_out[col * CHUNK] =
              here * plane_y[size_t(sp) * s.ny + y] * plane_x[size_t(sp) * s.nx + x];
          col++;
        }
        for (int k = 0; k < n_background; k++) {
          base_out[col * CHUNK] =
              background_y[size_t(k) * s.ny + y] * background_x[size_t(k) * s.nx + x];
          col++;
        }
        base_out[col * CHUNK] = science[p];
      });
      int slice = columns > 256 ? SLICE_LARGE : SLICE_SMALL;
      int n_slices = (n + slice - 1) / slice;
      // Use deterministic per-slice buffers (no FP atomicAdd) when workspace <= 32 MB.
      double* partial =
          size_t(n_slices) * cols2 <= (4u << 20) ? partial_sums.of(size_t(n_slices) * cols2)
                                                 : nullptr;
      if (columns > 128) {
        constexpr int BTILE = 64;
        int tiles = (columns + BTILE - 1) / BTILE;
        dim3 blocks(tiles * (tiles + 1) / 2, n_slices);
        add_products_tiled<64, 4, 16>
            <<<blocks, 256, 0, stream>>>(row, n, columns, sign, slice, sum, partial);
      } else {
        constexpr int BTILE = 32;
        int tiles = (columns + BTILE - 1) / BTILE;
        dim3 blocks(tiles * (tiles + 1) / 2, n_slices);
        add_products_tiled<32, 2, 32>
            <<<blocks, 256, 0, stream>>>(row, n, columns, sign, slice, sum, partial);
      }
      if (partial) {
        constexpr int threads = 256;
        reduce_product_slices<<<unsigned((cols2 + threads - 1) / threads), threads, 0, stream>>>(
            partial, columns, n_slices, sign, sum);
      }
      check(cudaGetLastError());
    }
    return n_pixels;
  }

  size_t add_up(const SfftMatch& m, double* to_sums) {
    int side = 2 * half_width + 1;
    int columns = int(m.n_kernel) * (side * side - 1) + int(m.n_scaling) + backgrounds + 1;
    double* sum = sums.of(size_t(columns) * columns);
    check(cudaMemsetAsync(sum, 0, size_t(columns) * columns * sizeof(double), stream));
    size_t n_fitted = accumulate_mask(m, fit.data(), 1.0);
    download(to_sums, sum, size_t(columns) * columns);
    check(cudaStreamSynchronize(stream));
    return n_fitted;
  }

  void subtract(const SfftSubtract& d, float* to_image, float* to_variance, float* to_science) {
    int side = 2 * half_width + 1;
    size_t n_k = size_t(planes) * side * side;
    size_t n_bg = size_t(backgrounds);
    bool same_diff = difference_ready && last_kernels.size() == n_k &&
                     last_background.size() == n_bg &&
                     (n_k == 0 || std::memcmp(last_kernels.data(), d.kernels, n_k * sizeof(double)) == 0) &&
                     (n_bg == 0 || std::memcmp(last_background.data(), d.background, n_bg * sizeof(double)) == 0);
    if (!same_diff) {
      subtract_reference(d.kernels, d.background);
    }
    Grid g = grid_of(d.grid);
    const double* filter = make_filter(g, d);
    size_t n = shape.size();

    double* difference = this->difference.data();
    const uint8_t* missing = science_missing.data();
    const uint8_t* also_missing = reference_missing.data();
    Shape s = shape;
    int edge = this->edge;

    float* dev_image = out.of(n);
    float* dev_science = out_science.of(n);
    float* dev_variance = out_variance.of(n);

    // Pre-square compact variance kernels before the async decorrelation trio so
    // `download_chunked` overlaps GPU compute with zero mid-pipeline host syncs.
    bool sq_ready[2] = {false, false};
    prepare_compact_variance_kernels(g, d, sq_ready);
    g = grid_of(d.grid);  // the kernels' own grid may have cleared it

    // Queue all three output kernels asynchronously on `stream` first, recording
    // an event after each so `copy_stream` + CPU chunked D2H overlap GPU compute.
    // `fill_async` mutates `difference` in place, so clear `difference_ready`.
    difference_ready = false;
    fill_async(difference, s, FILL_DEPTH, given_missing.of(n));
    decorrelate(g, difference, filter, [=] __device__(size_t i, double v) {
      int y = i / s.nx, x = i % s.nx;
      bool outside = min(y, x) < edge || y + edge >= s.ny || x + edge >= s.nx;
      dev_image[i] = outside || missing[i] || also_missing[i] ? NAN : v;
    });
    check(cudaEventRecord(ev_image, stream));

    decorrelate(g, matched_science.data(), filter, [=] __device__(size_t i, double v) {
      dev_science[i] = missing[i] ? NAN : v;
    });
    check(cudaEventRecord(ev_science, stream));

    propagate_variance(g, filter, sq_ready, dev_variance);
    check(cudaEventRecord(ev_variance, stream));

    // Pipeline L3-resident 4 MB D2H DMA + host copy while GPU computes the rest.
    download_chunked(to_image, dev_image, n, ev_image);
    download_chunked(to_science, dev_science, n, ev_science);
    download_chunked(to_variance, dev_variance, n, ev_variance);
  }

  void subtract_reference(const double* to_kernels, const double* to_factors) {
    Shape s = shape;
    int hw = half_width, side = 2 * hw + 1, n_planes = planes, n_background = backgrounds;
    size_t n_k = size_t(n_planes) * side * side;
    const double* kernel = upload(kernels, to_kernels, n_k);
    const double* factor = n_background > 0 ? upload(factors, to_factors, n_background) : nullptr;
    const double *plane_y = this->plane_y.data(), *plane_x = this->plane_x.data();
    const double *background_y = this->background_y.data(), *background_x = this->background_x.data();
    const double *science = matched_science.data(), *reference = matched_reference.data();
    double* to = difference.of(s.size());
    if (hw <= 10 && s.ny > 0 && s.nx > 0) {
      dim3 grid_dim(unsigned((s.nx + 15) / 16), unsigned((s.ny + 15) / 16));
      subtract_reference_tiled<<<grid_dim, dim3(16, 16), 0, stream>>>(
          s, hw, n_planes, n_background, kernel, factor, plane_y, plane_x, background_y,
          background_x, science, reference, to);
      check(cudaGetLastError());
    } else {
      run(s.size(), [=] __device__(size_t i) {
        int y = i / s.nx, x = i % s.nx;
        if (min(y, x) < hw || y + hw >= s.ny || x + hw >= s.nx) {
          to[i] = NAN;
          return;
        }
        double sum = 0;
        for (int a = 0; a < side * side; a++) {
          size_t from_y = y + hw - a / side, from_x = x + hw - a % side;
          double value = 0;
          for (int p = 0; p < n_planes; p++)
            value += kernel[p * side * side + a] * plane_y[size_t(p) * s.ny + from_y] *
                     plane_x[size_t(p) * s.nx + from_x];
          sum += value * reference[from_y * s.nx + from_x];
        }
        for (int k = 0; k < n_background; k++)
          sum += factor[k] * background_y[size_t(k) * s.ny + y] * background_x[size_t(k) * s.nx + x];
        to[i] = science[i] - sum;
      });
    }
    if (n_k > 0) {
      last_kernels.assign(to_kernels, to_kernels + n_k);
    } else {
      last_kernels.clear();
    }
    if (n_background > 0) {
      last_background.assign(to_factors, to_factors + n_background);
    } else {
      last_background.clear();
    }
    difference_ready = true;
  }

  // The filter that makes the noise independent from pixel to pixel again. The
  // transforms of what spread it stay in `kernel_spectra`.
  const double* make_filter(const Grid& g, const SfftSubtract& d) {
    const Complex* a = transform_kernel(g, d.noise[0], kernel_spectra[0]);
    const Complex* b = transform_kernel(g, d.noise[1], kernel_spectra[1]);
    double power[2] = {d.sigma[0] * d.sigma[0], d.sigma[1] * d.sigma[1]};
    double floor = FLOOR * (d.sigma[0] + d.sigma[1]);
    floor *= floor;
    double zero = floor;
    for (int k = 0; k < 2; k++) {
      double sum = 0;
      for (int64_t i = 0; i < d.noise[k].ny * d.noise[k].nx; i++) sum += d.noise[k].values[i];
      zero += power[k] * sum * sum;
    }
    zero = std::sqrt(zero);
    double wa = power[0], wb = power[1];
    double* to = filter.of(g.frequencies());
    run(g.frequencies(), [=] __device__(size_t i) {
      double p = wa * (a[i].x * a[i].x + a[i].y * a[i].y) + wb * (b[i].x * b[i].x + b[i].y * b[i].y);
      to[i] = zero / sqrt(p + floor);
    });
    return to;
  }

  template <class F>
  void decorrelate(const Grid& g, const double* image, const double* filter, F store) {
    Complex* s = spectrum.of(g.frequencies());
    forward(g, shape, [=] __device__(size_t i) { return image[i]; }, s);
    run(g.frequencies(), [=] __device__(size_t i) {
      s[i].x *= filter[i];
      s[i].y *= filter[i];
    });
    inverse(g, s, shape, store);
  }

  // Computes squared decorrelated noise kernel spectra on a 256x256 probe grid
  // when compact (`4 * reach <= 256`), eliminating two full-grid Z2D cuFFTs.
  void prepare_compact_variance_kernels(const Grid& g, const SfftSubtract& d, bool (&ready)[2]) {
    ready[0] = ready[1] = false;
    constexpr int PROBE = 256;
    int max_k = int(std::max({d.noise[0].ny, d.noise[0].nx, d.noise[1].ny, d.noise[1].nx}));
    if (2 * max_k > PROBE || g.n0 <= PROBE || g.n1 <= PROBE) return;
    int64_t psize[2] = {PROBE, PROBE};
    Grid pg = grid_of(psize);
    const Complex* pa = transform_kernel(pg, d.noise[0], probe_spec[0]);
    const Complex* pb = transform_kernel(pg, d.noise[1], probe_spec[1]);
    double wa = d.sigma[0] * d.sigma[0], wb = d.sigma[1] * d.sigma[1];
    double fl = FLOOR * (d.sigma[0] + d.sigma[1]);
    fl *= fl;
    double zero = fl;
    for (int k = 0; k < 2; k++) {
      double sum = 0.0;
      for (int64_t i = 0; i < d.noise[k].ny * d.noise[k].nx; i++) sum += d.noise[k].values[i];
      zero += (k == 0 ? wa : wb) * sum * sum;
    }
    zero = std::sqrt(zero);
    double* pf = probe_filter.of(pg.frequencies());
    run(pg.frequencies(), [=] __device__(size_t i) {
      double p =
          wa * (pa[i].x * pa[i].x + pa[i].y * pa[i].y) + wb * (pb[i].x * pb[i].x + pb[i].y * pb[i].y);
      pf[i] = zero / sqrt(p + fl);
    });
    // Compute both squared probe kernels into `means` (2 * 64k doubles = 1 MB) and check
    // both reaches with a single host sync.
    double* sq_both = means.of(2 * pg.pixels());
    unsigned int* d_reach = count_buf.of(2);
    check(cudaMemsetAsync(d_reach, 0, 2 * sizeof(unsigned int), stream));
    constexpr int threads = 256;
    unsigned int reach_blocks = unsigned((pg.pixels() + threads - 1) / threads);
    Shape pshape{PROBE, PROBE};
    for (int part = 0; part < 2; part++) {
      Complex* pk = probe_spec[part].data();
      run(pg.frequencies(), [=] __device__(size_t i) {
        pk[i].x *= pf[i];
        pk[i].y *= pf[i];
      });
      double* sq = sq_both + size_t(part) * pg.pixels();
      inverse(pg, pk, pshape, [=] __device__(size_t i, double v) { sq[i] = v * v; });
      probe_kernel_reach<<<reach_blocks, threads, 0, stream>>>(sq, PROBE, d_reach + part);
    }
    check(cudaGetLastError());
    unsigned int* h_reach = reinterpret_cast<unsigned int*>(scalar_pin.data() + 4);
    check(cudaMemcpyAsync(h_reach, d_reach, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost,
                          stream));
    check(cudaStreamSynchronize(stream));
    for (int part = 0; part < 2; part++) {
      int reach = int(h_reach[part]);
      if (4 * reach > PROBE) continue;
      int side = 2 * reach + 1;
      const double* sq = sq_both + size_t(part) * pg.pixels();
      double* stamp = kernel.of(size_t(side) * side);
      run(size_t(side) * side, [=] __device__(size_t i) {
        int y = (int(i) / side + PROBE - reach) % PROBE;
        int x = (int(i) % side + PROBE - reach) % PROBE;
        stamp[i] = sq[size_t(y) * PROBE + x];
      });
      transform_kernel_dev(g, stamp, side, side, kernel_spectra[part]);
      ready[part] = true;
    }
  }

  void propagate_variance(const Grid& g, const double* filter, const bool (&sq_ready)[2],
                          float* to) {
    wait_var_h2d();
    size_t n = shape.size();
    uint8_t* missing = given_missing.of(n);
    uint8_t* any = fit.data();
    run(n, [=] __device__(size_t i) { any[i] = 0; });
    Complex* s = spectrum.of(g.frequencies());
    Complex* sum = total.of(g.frequencies());
    float* variances[2] = {science_variance.data(), reference_variance.data()};
    for (int part = 0; part < 2; part++) {
      float* variance = variances[part];
      fill_async(variance, shape, FILL_DEPTH, missing);
      run(n, [=] __device__(size_t i) { any[i] |= missing[i]; });
      Complex* k = kernel_spectra[part].data();
      if (!sq_ready[part]) {
        run(g.frequencies(), [=] __device__(size_t i) {
          k[i].x *= filter[i];
          k[i].y *= filter[i];
        });
        double* pixels = grid.of(g.pixels());
        Shape whole{g.n0, g.n1};
        inverse(g, k, whole, [=] __device__(size_t i, double v) { pixels[i] = v * v; });
        transform(g, pixels, k);
      }
      forward(g, shape, [=] __device__(size_t i) { return double(variance[i]); }, s);
      run(g.frequencies(), [=] __device__(size_t i) {
        Complex v = cuCmul(s[i], k[i]);
        sum[i] = part == 0 ? v : cuCadd(sum[i], v);
      });
    }
    inverse(g, sum, shape, [=] __device__(size_t i, double v) { to[i] = any[i] ? NAN : v; });
  }
};

static thread_local std::string last_error;

template <class F>
static int32_t attempt(const SfftGpu* gpu, F f) {
  try {
    if (gpu) check(cudaSetDevice(gpu->device));
    f();
    return 0;
  } catch (const std::exception& e) {
    last_error = e.what();
    // The caller's images may go away once this returns.
    if (gpu) {
      cudaStreamSynchronize(gpu->stream);
      cudaStreamSynchronize(gpu->copy_stream);
    }
    return 1;
  }
}

int32_t sfft_device_count() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

SfftGpu* sfft_open(int32_t device) {
  SfftGpu* gpu = nullptr;
  attempt(nullptr, [&] { gpu = new SfftGpu(device); });
  return gpu;
}

void sfft_close(SfftGpu* gpu) { delete gpu; }

const char* sfft_error() { return last_error.c_str(); }

int32_t sfft_match(SfftGpu* gpu, const SfftMatch* match, double* sums, int64_t* fitted) {
  return attempt(gpu, [&] { gpu->match(*match, sums, fitted); });
}

int32_t sfft_refit(SfftGpu* gpu, const SfftMatch* match, const SfftChanges* changes, double* sums,
                   int64_t* fitted) {
  return attempt(gpu, [&] { gpu->refit(*match, *changes, sums, fitted); });
}

int32_t sfft_matched(SfftGpu* gpu, double* reference, double* science, uint8_t* fitted) {
  return attempt(gpu, [&] {
    size_t n = gpu->shape.size();
    gpu->download(reference, gpu->matched_reference.data(), n);
    gpu->download(science, gpu->matched_science.data(), n);
    gpu->download(fitted, gpu->fit.data(), n);
    check(cudaStreamSynchronize(gpu->stream));
  });
}

int sfft_gpu_device(const SfftGpu* gpu) { return gpu->device; }
cudaStream_t sfft_gpu_stream(const SfftGpu* gpu) { return gpu->stream; }
void sfft_set_error(const char* message) { last_error = message ? message : "unknown GPU error"; }
ZogyState*& sfft_zogy_state(SfftGpu* gpu) { return gpu->zogy_state; }
SceneState*& sfft_scene_state(SfftGpu* gpu) { return gpu->scene_state; }

int32_t sfft_subtract(SfftGpu* gpu, const SfftSubtract* subtract, float* image, float* variance,
                      float* science) {
  return attempt(gpu, [&] { gpu->subtract(*subtract, image, variance, science); });
}
