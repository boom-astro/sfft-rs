#include "sfft.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/inner_product.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <cmath>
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
constexpr int SLICE = 2048;
constexpr int DEPTH = 32;
constexpr int TILE = 16;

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
  double sum = 0;
  for (int i = 0; i < 6; i++) {
    double d = t + 2 - i;
    auto sinc = [](double v) { return v == 0 ? 1.0 : sinpi(v) / (M_PI * v); };
    weights[i] = fabs(d) < 3 ? sinc(d) * sinc(d / 3) : 0.0;
    sum += weights[i];
  }
  for (double& weight : weights) weight /= sum;
}

// For an image without missing pixels, whose edges go on beyond it.
static __device__ double lanczos(const float* image, Shape shape, double y, double x) {
  double wy[6], wx[6];
  lanczos_weights(y - floor(y), wy);
  lanczos_weights(x - floor(x), wx);
  double sum = 0;
  for (int i = 0; i < 6; i++) {
    int row = min(max(int(floor(y)) + i - 2, 0), shape.ny - 1);
    for (int j = 0; j < 6; j++) {
      int column = min(max(int(floor(x)) + j - 2, 0), shape.nx - 1);
      sum += wy[i] * wx[j] * image[size_t(row) * shape.nx + column];
    }
  }
  return sum;
}

// Adds the products of every pair of columns, summed over the rows, to the
// lower triangle of `sums`. A block takes TILE by TILE pairs and SLICE rows.
static __global__ void add_products(const double* rows, int n, int columns, double* sums) {
  __shared__ double left[DEPTH][TILE], right[DEPTH][TILE];
  int thread = threadIdx.x, i = thread / TILE, j = thread % TILE;
  int p = int((sqrt(8.0 * blockIdx.x + 1) - 1) / 2);
  int q = blockIdx.x - p * (p + 1) / 2;
  auto value = [=](int tile, int k, int first) {
    int column = tile * TILE + k % TILE, row = first + k / TILE;
    return column < columns && row < n ? rows[size_t(column) * CHUNK + row] : 0.0;
  };
  int end = min((int(blockIdx.y) + 1) * SLICE, n);
  double sum = 0;
  for (int first = blockIdx.y * SLICE; first < end; first += DEPTH) {
    for (int k = thread; k < DEPTH * TILE; k += TILE * TILE) {
      left[k / TILE][k % TILE] = value(p, k, first);
      right[k / TILE][k % TILE] = value(q, k, first);
    }
    __syncthreads();
    for (int row = 0; row < DEPTH; row++) sum += left[row][i] * right[row][j];
    __syncthreads();
  }
  int row = p * TILE + i, column = q * TILE + j;
  if (row < columns && column <= row) atomicAdd(&sums[size_t(column) * columns + row], sum);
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
  std::map<std::pair<int, int>, Grid> grids;
  Buffer<char> work;

  // The images of a pair, on the pixels of the science image. Those of
  // `matched` are convolved with each other's PSF.
  Shape shape{0, 0};
  int half_width = 0, edge = 0, planes = 0, backgrounds = 0;
  Buffer<float> science, science_variance, reference, reference_variance;
  Buffer<uint8_t> science_sources, reference_sources, science_missing, reference_missing;
  // The pixels of the last fit, and those that could enter one.
  Buffer<uint8_t> fit, usable;
  Buffer<double> matched_science, matched_reference, difference;
  Buffer<double> plane_y, plane_x, background_y, background_x;
  // The reference on its own pixels.
  Buffer<float> given, given_variance;
  Buffer<uint8_t> given_sources, given_missing;

  Buffer<double> grid, lattice, kernel, kernels, factors, means, rows, sums, filter;
  Buffer<int> holes, pixels, scaling;
  Buffer<Complex> spectrum, total, kernel_spectra[2];
  Buffer<float> out, smooth_light, smooth_difference;

  explicit SfftGpu(int device) : device(device) {
    check(cudaSetDevice(device));
    check(cudaStreamCreate(&stream));
  }

  ~SfftGpu() {
    cudaSetDevice(device);
    cudaStreamSynchronize(stream);
    clear_grids();
    cudaStreamDestroy(stream);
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
  Complex* transform_kernel(const Grid& g, const SfftKernel& k, Buffer<Complex>& to) {
    double* pixels = grid.of(g.pixels());
    check(cudaMemsetAsync(pixels, 0, g.pixels() * sizeof(double), stream));
    size_t n = k.ny * k.nx;
    const double* values = upload(kernel, k.values, n);
    int ny = k.ny, nx = k.nx, n0 = g.n0, n1 = g.n1;
    run(n, [=] __device__(size_t i) {
      int y = (int(i) / nx - ny / 2 + n0) % n0, x = (int(i) % nx - nx / 2 + n1) % n1;
      pixels[size_t(y) * n1 + x] = values[i];
    });
    transform(g, pixels, to.of(g.frequencies()));
    return to.data();
  }

  // Marks the missing pixels and gives them the mean of their neighbours, up to
  // `depth` pixels from a good one, and zero beyond. Returns their number.
  template <class T>
  size_t fill(T* image, Shape shape, int depth, uint8_t* missing) {
    run(shape.size(), [=] __device__(size_t i) { missing[i] = !isfinite(image[i]); });
    int* at = holes.of(shape.size());
    thrust::counting_iterator<int> all(0);
    auto end = thrust::copy_if(thrust::cuda::par.on(stream), all, all + shape.size(), missing, at,
                               thrust::identity<uint8_t>());
    size_t n = end - at;
    double* mean = means.of(n);
    for (int pass = 0; n > 0 && pass < depth; pass++) {
      run(n, [=] __device__(size_t i) {
        mean[i] = NAN;
        if (isfinite(image[at[i]])) return;
        int y = at[i] / shape.nx, x = at[i] % shape.nx, count = 0;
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
      });
      run(n, [=] __device__(size_t i) {
        if (isfinite(mean[i])) image[at[i]] = mean[i];
      });
    }
    run(n, [=] __device__(size_t i) {
      if (!isfinite(image[at[i]])) image[at[i]] = 0;
    });
    return n;
  }

  void align(const SfftMatch& m) {
    Shape from{int(m.reference.ny), int(m.reference.nx)}, to = shape;
    const float* image = upload(given, m.reference.image, from.size());
    const float* variance = upload(given_variance, m.reference.variance, from.size());
    const uint8_t* sources = upload(given_sources, m.reference.sources, from.size());
    const double* nodes = upload(lattice, m.lattice, 2 * m.lattice_ny * m.lattice_nx);
    float* filled = nullptr;
    if (m.lanczos) {
      filled = out.of(from.size());
      check(cudaMemcpyAsync(filled, image, from.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream));
      fill(filled, from, 3, given_missing.of(from.size()));
    }
    float* to_image = reference.of(to.size());
    float* to_variance = reference_variance.of(to.size());
    uint8_t* to_sources = reference_sources.of(to.size());
    int nodes_y = m.lattice_ny, nodes_x = m.lattice_nx;
    double share = m.source_share;
    run(to.size(), [=] __device__(size_t i) {
      Cubic rows = cubic(i / to.nx, nodes_y), columns = cubic(i % to.nx, nodes_x);
      double y = 0, x = 0;
      for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) {
          const double* node = nodes + 2 * ((rows.first + a) * nodes_x + columns.first + b);
          double weight = rows.weights[a] * columns.weights[b];
          y += weight * node[0];
          x += weight * node[1];
        }
      double value = bilinear(image, from, y, x);
      to_image[i] = filled && isfinite(value) ? lanczos(filled, from, y, x) : value;
      to_variance[i] = bilinear(variance, from, y, x);
      to_sources[i] = bilinear(sources, from, y, x) >= share;
    });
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
    const float* images[2] = {science.data(), reference.data()};
    const uint8_t *a = science_sources.data(), *b = reference_sources.data();
    const uint8_t *c = science_missing.data(), *d = reference_missing.data();
    double* values = grid.of(n);
    double light[2];
    for (int i : {0, 1}) {
      const float* image = images[i];
      run(n, [=] __device__(size_t i) {
        values[i] = a[i] && b[i] && !c[i] && !d[i] ? double(image[i]) : 0.0;
      });
      light[i] = thrust::reduce(thrust::cuda::par.on(stream), values, values + n);
    }
    return light[0] > 0 && light[1] > 0 ? light[0] / light[1] : 1.0;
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
    float* science = upload(this->science, m.science.image, n);
    upload(science_variance, m.science.variance, n);
    uint8_t* sources = upload(science_sources, m.science.sources, n);
    if (m.lattice) {
      align(m);
    } else {
      upload(reference, m.reference.image, n);
      upload(reference_variance, m.reference.variance, n);
      upload(reference_sources, m.reference.sources, n);
    }
    float* reference = this->reference.data();
    const uint8_t* also_sources = reference_sources.data();

    auto half = [](const SfftKernel& k) { return int(std::max(k.ny, k.nx) / 2); };
    uint8_t* missing = science_missing.of(n);
    uint8_t* also_missing = reference_missing.of(n);
    size_t n_missing = fill(science, s, half(m.reference_psf), missing);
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
    *n_fitted = add_up(m, to_sums);
  }

  // An image convolved with a taper along both axes, without the pixels that
  // cannot enter a fit.
  const float* smooth(const double* image, const double* taper, int half, Buffer<float>& to) {
    Shape s = shape;
    size_t n = s.size();
    const uint8_t* usable = this->usable.data();
    double* lines = grid.of(n);
    run(n, [=] __device__(size_t i) {
      int y = i / s.nx, x = i % s.nx;
      double sum = 0;
      for (int k = max(half - y, 0); k <= min(2 * half, s.ny - 1 - y + half); k++) {
        size_t from = size_t(y + k - half) * s.nx + x;
        if (usable[from]) sum += taper[k] * image[from];
      }
      lines[i] = sum;
    });
    float* out = to.of(n);
    run(n, [=] __device__(size_t i) {
      int x = i % s.nx;
      double sum = 0;
      for (int k = max(half - x, 0); k <= min(2 * half, s.nx - 1 - x + half); k++)
        sum += taper[k] * lines[i + k - half];
      out[i] = sum;
    });
    return out;
  }

  void refit(const SfftMatch& m, const SfftChanges& c, double* to_sums, int64_t* n_fitted) {
    subtract_reference(c.kernels, c.background);
    Shape s = shape;
    size_t n = s.size();
    const double* taper = upload(kernel, c.taper, c.n_taper);
    const float* light = smooth(matched_science.data(), taper, c.n_taper / 2, smooth_light);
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
    auto policy = thrust::cuda::par.on(stream);
    size_t bright = thrust::remove_if(policy, shares, shares + n,
                                      [=] __device__(double v) { return isnan(v); }) -
                    shares;
    double usual = 0;
    if (bright > size_t(c.usable) / 100) {
      auto median = [&] {
        thrust::sort(policy, shares, shares + bright);
        double value;
        download(&value, shares + bright / 2, 1);
        check(cudaStreamSynchronize(stream));
        return value;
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
    // the reach.
    int* across = holes.of(n);
    int reach = c.reach;
    run(n, [=] __device__(size_t i) {
      int x = i % s.nx, distance = 0;
      auto at = [&](int x) { return x >= 0 && x < s.nx && changed[i / s.nx * s.nx + x]; };
      while (distance <= reach && !at(x - distance) && !at(x + distance)) distance++;
      across[i] = distance;
    });
    uint8_t* fitted = fit.data();
    uint8_t* kept = given_sources.of(n);
    run(n, [=] __device__(size_t i) {
      int y = i / s.nx, x = i % s.nx;
      bool keep = usable[i];
      for (int row = max(y - reach, 0); keep && row <= min(y + reach, s.ny - 1); row++) {
        int distance = across[size_t(row) * s.nx + x];
        keep = distance * distance + (row - y) * (row - y) > reach * reach;
      }
      kept[i] = keep;
    });
    size_t differ = thrust::inner_product(policy, kept, kept + n, fitted, size_t(0),
                                          thrust::plus<size_t>(), thrust::not_equal_to<uint8_t>());
    size_t left = thrust::reduce(policy, kept, kept + n, size_t(0));
    if (differ <= size_t(c.settled) || 2 * left < size_t(c.usable)) {
      *n_fitted = -1;
      return;
    }
    check(cudaMemcpyAsync(fitted, kept, n, cudaMemcpyDeviceToDevice, stream));
    *n_fitted = add_up(m, to_sums);
  }

  size_t add_up(const SfftMatch& m, double* to_sums) {
    Shape s = shape;
    int side = 2 * half_width + 1, n_kernel = m.n_kernel, n_scaling = m.n_scaling;
    int n_background = backgrounds, hw = half_width;
    int columns = n_kernel * (side * side - 1) + n_scaling + n_background + 1;
    const double* plane_y = upload(this->plane_y, m.planes.y, m.planes.n * s.ny);
    const double* plane_x = upload(this->plane_x, m.planes.x, m.planes.n * s.nx);
    const double* background_y = upload(this->background_y, m.background.y, n_background * s.ny);
    const double* background_x = upload(this->background_x, m.background.x, n_background * s.nx);
    std::vector<int> scale_planes(m.scaling, m.scaling + n_scaling);
    const int* scale_plane = upload(scaling, scale_planes.data(), n_scaling);

    int* at = pixels.of(s.size());
    thrust::counting_iterator<int> all(0);
    auto end = thrust::copy_if(thrust::cuda::par.on(stream), all, all + s.size(), fit.data(), at,
                               thrust::identity<uint8_t>());
    size_t n_fitted = end - at;

    const double* science = matched_science.data();
    const double* reference = matched_reference.data();
    double* row = rows.of(size_t(CHUNK) * columns);
    double* sum = sums.of(size_t(columns) * columns);
    check(cudaMemsetAsync(sum, 0, size_t(columns) * columns * sizeof(double), stream));
    for (size_t first = 0; first < n_fitted; first += CHUNK) {
      int n = std::min(n_fitted - first, size_t(CHUNK));
      run(n, [=] __device__(size_t i) {
        int p = at[first + i], y = p / s.nx, x = p % s.nx;
        double here = reference[p];
        double* out = row + i;
        auto put = [&](double v) {
          *out = v;
          out += CHUNK;
        };
        for (int k = 0; k < n_kernel; k++) {
          const double *ty = plane_y + size_t(k) * s.ny, *tx = plane_x + size_t(k) * s.nx;
          for (int a = 0; a < side * side; a++) {
            if (a == side * side / 2) continue;
            int from_y = y + hw - a / side, from_x = x + hw - a % side;
            bool inside = from_y >= 0 && from_x >= 0 && from_y < s.ny && from_x < s.nx;
            double there =
                inside ? reference[size_t(from_y) * s.nx + from_x] * ty[from_y] * tx[from_x] : 0.0;
            put(there - here * ty[y] * tx[x]);
          }
        }
        for (int k = 0; k < n_scaling; k++)
          put(here * plane_y[size_t(scale_plane[k]) * s.ny + y] *
              plane_x[size_t(scale_plane[k]) * s.nx + x]);
        for (int k = 0; k < n_background; k++)
          put(background_y[size_t(k) * s.ny + y] * background_x[size_t(k) * s.nx + x]);
        put(science[p]);
      });
      int tiles = (columns + TILE - 1) / TILE;
      dim3 blocks(tiles * (tiles + 1) / 2, (n + SLICE - 1) / SLICE);
      add_products<<<blocks, TILE * TILE, 0, stream>>>(row, n, columns, sum);
      check(cudaGetLastError());
    }
    download(to_sums, sum, size_t(columns) * columns);
    check(cudaStreamSynchronize(stream));
    return n_fitted;
  }

  void subtract(const SfftSubtract& d, float* to_image, float* to_variance, float* to_science) {
    subtract_reference(d.kernels, d.background);
    Grid g = grid_of(d.grid);
    const double* filter = make_filter(g, d);
    size_t n = shape.size();

    double* difference = this->difference.data();
    const uint8_t* missing = science_missing.data();
    const uint8_t* also_missing = reference_missing.data();
    Shape s = shape;
    int edge = this->edge;
    float* image = out.of(n);
    fill(difference, s, FILL_DEPTH, given_missing.of(n));
    decorrelate(g, difference, filter, [=] __device__(size_t i, double v) {
      int y = i / s.nx, x = i % s.nx;
      bool outside = min(y, x) < edge || y + edge >= s.ny || x + edge >= s.nx;
      image[i] = outside || missing[i] || also_missing[i] ? NAN : v;
    });
    download(to_image, image, n);
    decorrelate(g, matched_science.data(), filter, [=] __device__(size_t i, double v) {
      image[i] = missing[i] ? NAN : v;
    });
    download(to_science, image, n);
    propagate_variance(g, filter, image);
    download(to_variance, image, n);
    check(cudaStreamSynchronize(stream));
  }

  void subtract_reference(const double* to_kernels, const double* to_factors) {
    Shape s = shape;
    int hw = half_width, side = 2 * hw + 1, n_planes = planes, n_background = backgrounds;
    const double* kernel = upload(kernels, to_kernels, size_t(n_planes) * side * side);
    const double* factor = upload(factors, to_factors, n_background);
    const double *plane_y = this->plane_y.data(), *plane_x = this->plane_x.data();
    const double *background_y = this->background_y.data(), *background_x = this->background_x.data();
    const double *science = matched_science.data(), *reference = matched_reference.data();
    double* to = difference.of(s.size());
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

  void propagate_variance(const Grid& g, const double* filter, float* to) {
    size_t n = shape.size();
    uint8_t* missing = given_missing.of(n);
    uint8_t* any = fit.data();
    run(n, [=] __device__(size_t i) { any[i] = 0; });
    Complex* s = spectrum.of(g.frequencies());
    Complex* sum = total.of(g.frequencies());
    float* variances[2] = {science_variance.data(), reference_variance.data()};
    for (int part = 0; part < 2; part++) {
      float* variance = variances[part];
      fill(variance, shape, FILL_DEPTH, missing);
      run(n, [=] __device__(size_t i) { any[i] |= missing[i]; });
      Complex* k = kernel_spectra[part].data();
      run(g.frequencies(), [=] __device__(size_t i) {
        k[i].x *= filter[i];
        k[i].y *= filter[i];
      });
      double* pixels = grid.of(g.pixels());
      Shape whole{g.n0, g.n1};
      inverse(g, k, whole, [=] __device__(size_t i, double v) { pixels[i] = v * v; });
      transform(g, pixels, k);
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
    if (gpu) cudaStreamSynchronize(gpu->stream);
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

int32_t sfft_subtract(SfftGpu* gpu, const SfftSubtract* subtract, float* image, float* variance,
                      float* science) {
  return attempt(gpu, [&] { gpu->subtract(*subtract, image, variance, science); });
}
