#include "internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

constexpr int FINE = 2;
constexpr int TILE = 64;
constexpr int MARGIN = 6;
constexpr int SIDE = FINE * (TILE + 2 * MARGIN) + 3;  // 155
constexpr int PAD = 8;
constexpr int STRIDE = SIDE + 2 * PAD;                // 171
constexpr int NODES = STRIDE * (SIDE + 2 * PAD);      // 29241
constexpr int NEAR_LEN = 25;
constexpr int ROW_STEP = 7;
constexpr int PAIR_PAD = 4;
constexpr int PAIR_STRIDE = 168;                      // (155 + 8).next_multiple_of(8)
constexpr int PAIR_TILE = SIDE * NEAR_LEN * PAIR_STRIDE;  // 651000
constexpr int REACH = 7;
constexpr int FIRST = FINE * MARGIN + 1;              // 13
constexpr int ROW_BUCKETS = SIDE - 3;                 // 152
constexpr int BLOCKS_PER_TILE = 4;
constexpr int ROWS_PER_BLOCK = (SIDE + BLOCKS_PER_TILE - 1) / BLOCKS_PER_TILE;  // 39
constexpr int LIGHT_TILE = (FINE * TILE) * (FINE * TILE);  // 16384
constexpr int PIX_TILE = TILE * TILE;                      // 4096

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
class SceneBuf {
 public:
  SceneBuf() = default;
  SceneBuf(const SceneBuf&) = delete;
  SceneBuf& operator=(const SceneBuf&) = delete;
  ~SceneBuf() { cudaFree(data_); }

  T* of(size_t n) {
    if (n > cap_) {
      cudaFree(data_);
      data_ = nullptr;
      cap_ = 0;
      if (n > 0) {
        check_cuda(cudaMalloc(&data_, n * sizeof(T)));
        cap_ = n;
      }
    }
    return data_;
  }
  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
  size_t cap_ = 0;
};

__device__ __forceinline__ void spline4(float t, float w[4]) {
  float u = 1.0f - t;
  w[0] = u * u * u * (1.0f / 6.0f);
  w[1] = (4.0f + t * t * (3.0f * t - 6.0f)) * (1.0f / 6.0f);
  w[2] = (4.0f + u * u * (3.0f * u - 6.0f)) * (1.0f / 6.0f);
  w[3] = t * t * t * (1.0f / 6.0f);
}

__device__ __forceinline__ float eval_light_dev(const float* c, int y0, int x0,
                                                const float wy[4], const float wx[4]) {
  int base = (y0 + PAD) * STRIDE + PAD + x0;
  float total = 0.0f;
  for (int j = 0; j < 4; j++) {
    const float* row = c + base + j * STRIDE;
    total += wy[j] * (row[0] * wx[0] + row[1] * wx[1] + row[2] * wx[2] + row[3] * wx[3]);
  }
  return total;
}

struct PrecompSample {
  float wy[4];
  float wx[4];
  float tw;
  float s_scale;
  float t_scale;
  int32_t x0;
};

// Deterministic row-owned accumulation into `pairs`, `count`, `shares`, and `target` in shared
// memory. One 128-thread block owns one `(tile, y)` row; 112 threads map 1-to-1 to `(plane, k)`
// so every thread executes 1 FMA per sample with zero `atomicAdd`, zero bank conflicts, and
// coalesced global I/O.
__global__ void scene_add_rows(int n_tiles, const SfftSceneTile* tiles,
                               const SfftSceneSample* samples, const int32_t* row_offsets,
                               const uint8_t* outlier_flags, const uint8_t* tile_mask,
                               float times, bool only_outliers, float* pairs, float* target,
                               float* count, float* shares) {
  int t = int(blockIdx.x) / SIDE;
  int y = int(blockIdx.x) % SIDE;
  if (t >= n_tiles) return;
  if (tile_mask && !tile_mask[t]) return;

  SfftSceneTile tile = tiles[t];
  if (tile.sample_count == 0) return;

  // Odd shared-memory stride avoids 4-way bank conflicts across the 25 stencil planes.
  constexpr int SMEM_STRIDE = 169;
  constexpr int CHUNK = 64;
  __shared__ float s_pairs[NEAR_LEN * SMEM_STRIDE];
  __shared__ float s_count[160];
  __shared__ float s_shares[160];
  __shared__ float s_target[160];
  __shared__ PrecompSample s_pre[CHUNK];
  __shared__ int s_chunk_n;

  int tid = int(threadIdx.x);
  for (int i = tid; i < NEAR_LEN * SMEM_STRIDE; i += 128) s_pairs[i] = 0.0f;
  for (int i = tid; i < 160; i += 128) {
    s_count[i] = 0.0f;
    s_shares[i] = 0.0f;
    s_target[i] = 0.0f;
  }
  __syncthreads();

  const int32_t* offs = row_offsets + size_t(t) * (ROW_BUCKETS + 1);
  const SfftSceneSample* t_samples = samples + tile.sample_offset;
  const uint8_t* t_out = outlier_flags ? (outlier_flags + tile.sample_offset) : nullptr;

  int plane = tid >> 2;  // 0..24: pairs, 25: count, 26: target, 27: shares, 28..31: idle
  int k = tid & 3;
  int p_dy = (plane + 3) / ROW_STEP;
  int p_dx = ((plane + 3) % ROW_STEP) - 3;
  int k2 = k + p_dx;
  bool pair_active = (plane < NEAR_LEN) && (k2 >= 0) && (k2 < 4);
  float* s_plane = pair_active ? (s_pairs + plane * SMEM_STRIDE + PAIR_PAD + k) : nullptr;

  bool touched = !only_outliers;
  for (int j = 0; j < 4; j++) {
    int r = y - j;
    if (r < 0 || r >= ROW_BUCKETS) continue;
    int start = offs[r];
    int end = offs[r + 1];
    bool plane_for_j = pair_active && (j + p_dy < 4);

    for (int base = start; base < end; base += CHUNK) {
      int n = min(CHUNK, end - base);
      if (only_outliers) {
        uint8_t flg = (tid < n) ? t_out[base + tid] : 0;
        if (!__syncthreads_or(flg != 0)) continue;
        touched = true;
        // Compact only the flagged outliers in this chunk into `s_pre[0..s_chunk_n]` in order.
        if (tid == 0) {
          int out_n = 0;
          for (int m = 0; m < n; m++) {
            if (t_out[base + m]) {
              SfftSceneSample s = t_samples[base + m];
              PrecompSample& p = s_pre[out_n++];
              spline4(s.part_y, p.wy);
              spline4(s.part_x, p.wx);
              p.tw = times * s.weight;
              p.s_scale = times * s.share;
              p.t_scale = p.tw * s.value;
              p.x0 = int(s.x);
            }
          }
          s_chunk_n = out_n;
        }
        __syncthreads();
        n = s_chunk_n;
      } else {
        if (tid < n) {
          SfftSceneSample s = t_samples[base + tid];
          PrecompSample& p = s_pre[tid];
          spline4(s.part_y, p.wy);
          spline4(s.part_x, p.wx);
          p.tw = times * s.weight;
          p.s_scale = times * s.share;
          p.t_scale = p.tw * s.value;
          p.x0 = int(s.x);
        }
        __syncthreads();
      }

      if (plane_for_j) {
        int jy = j + p_dy;
        for (int m = 0; m < n; m++) {
          const PrecompSample& p = s_pre[m];
          float w = p.tw * p.wy[j] * p.wy[jy];
          s_plane[p.x0] += w * (p.wx[k] * p.wx[k2]);
        }
      } else if (plane == NEAR_LEN) {
        for (int m = 0; m < n; m++) {
          const PrecompSample& p = s_pre[m];
          s_count[p.x0 + k] += (times * p.wy[j]) * p.wx[k];
        }
      } else if (plane == NEAR_LEN + 1) {
        for (int m = 0; m < n; m++) {
          const PrecompSample& p = s_pre[m];
          s_target[p.x0 + k] += (p.t_scale * p.wy[j]) * p.wx[k];
        }
      } else if (plane == NEAR_LEN + 2) {
        for (int m = 0; m < n; m++) {
          const PrecompSample& p = s_pre[m];
          s_shares[p.x0 + k] += (p.s_scale * p.wy[j]) * p.wx[k];
        }
      }
      __syncthreads();
    }
  }

  if (!touched) return;

  float* rp = pairs + size_t(t) * PAIR_TILE + size_t(y) * NEAR_LEN * PAIR_STRIDE;
  float* t_row = target + size_t(t) * NODES + (y + PAD) * STRIDE + PAD;
  float* c_row = count + size_t(t) * NODES + (y + PAD) * STRIDE + PAD;
  float* s_row = shares + size_t(t) * NODES + (y + PAD) * STRIDE + PAD;

  for (int idx = tid; idx < NEAR_LEN * PAIR_STRIDE; idx += 128) {
    int p = idx / PAIR_STRIDE;
    int c = idx % PAIR_STRIDE;
    float v = s_pairs[p * SMEM_STRIDE + c];
    if (only_outliers) {
      rp[idx] += v;
    } else {
      rp[idx] = v;
    }
  }
  for (int i = tid; i < SIDE; i += 128) {
    if (only_outliers) {
      c_row[i] += s_count[i];
      s_row[i] += s_shares[i];
      t_row[i] += s_target[i];
    } else {
      c_row[i] = s_count[i];
      s_row[i] = s_shares[i];
      t_row[i] = s_target[i];
    }
  }
}

// Deterministic block reduction of 160 doubles in shared memory.
__device__ __forceinline__ double reduce160(double val, double s_dot[160]) {
  int tid = int(threadIdx.x);
  s_dot[tid] = val;
  __syncthreads();
  if (tid < 32) s_dot[tid] += s_dot[tid + 128];
  __syncthreads();
  if (tid < 64) s_dot[tid] += s_dot[tid + 64];
  __syncthreads();
  if (tid < 32) s_dot[tid] += s_dot[tid + 32];
  __syncthreads();
  if (tid < 16) s_dot[tid] += s_dot[tid + 16];
  __syncthreads();
  if (tid < 8) s_dot[tid] += s_dot[tid + 8];
  __syncthreads();
  if (tid < 4) s_dot[tid] += s_dot[tid + 4];
  __syncthreads();
  if (tid < 2) s_dot[tid] += s_dot[tid + 2];
  __syncthreads();
  if (tid == 0) s_dot[0] += s_dot[1];
  __syncthreads();
  return s_dot[0];
}

// Computes `out = A * x + hold * q` using a 4-row register ring buffer and a 4-row shared-memory
// sliding window for `x`, reading each row of `pairs` only once (halving HBM traffic vs direct
// transpose) and accumulating deterministic partial `dot(x, out)` for each `(tile, block_slice)`.
__global__ void scene_spmv_dot(int n_tiles, const SfftSceneTile* tiles, const uint8_t* active,
                               const float* pairs, const float* x_all, const float* q_all,
                               float* out_all, double* partial_dot) {
  int t = int(blockIdx.x) / BLOCKS_PER_TILE;
  int blk = int(blockIdx.x) % BLOCKS_PER_TILE;
  if (t >= n_tiles) return;
  if (active && !active[t]) {
    if (threadIdx.x == 0 && partial_dot) partial_dot[size_t(t) * BLOCKS_PER_TILE + blk] = 0.0;
    return;
  }

  __shared__ float s_x[4][STRIDE];
  int i = int(threadIdx.x);
  int y_start = blk * ROWS_PER_BLOCK;
  int y_end = min(SIDE, y_start + ROWS_PER_BLOCK);
  int y_warm = max(0, y_start - 3);

  const float* p_tile = pairs + size_t(t) * PAIR_TILE;
  const float* x = x_all + size_t(t) * NODES;
  const float* q = q_all + size_t(t) * NODES;
  float* out = out_all + size_t(t) * NODES;
  float hold = tiles[t].hold;

  for (int off = 0; off < 3; off++) {
    int row_y = y_warm + off;
    int slot = row_y & 3;
    const float* src = x + (row_y + PAD) * STRIDE;
    for (int c = i; c < STRIDE; c += 160) {
      s_x[slot][c] = src[c];
    }
  }
  __syncthreads();

  float ring[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  double acc = 0.0;
  int col = PAIR_PAD + i;

  for (int y = y_warm; y < y_end; y++) {
    int slot3 = (y + 3) & 3;
    const float* src3 = x + (y + 3 + PAD) * STRIDE;
    for (int c = i; c < STRIDE; c += 160) {
      s_x[slot3][c] = src3[c];
    }
    __syncthreads();

    if (i < SIDE) {
      float sum = ring[y & 3];
      ring[y & 3] = 0.0f;
      const float* rp = p_tile + size_t(y) * NEAR_LEN * PAIR_STRIDE;
      const float* xh = s_x[y & 3] + PAD + i;
      float hm3 = xh[-3], hm2 = xh[-2], hm1 = xh[-1], h0 = xh[0];
      float hp1 = xh[1], hp2 = xh[2], hp3 = xh[3];

      if (y >= y_start) {
        sum += __ldg(&rp[col]) * h0
               + __ldg(&rp[PAIR_STRIDE + col]) * hp1
               + __ldg(&rp[2 * PAIR_STRIDE + col]) * hp2
               + __ldg(&rp[3 * PAIR_STRIDE + col]) * hp3
               + __ldg(&rp[PAIR_STRIDE + col - 1]) * hm1
               + __ldg(&rp[2 * PAIR_STRIDE + col - 2]) * hm2
               + __ldg(&rp[3 * PAIR_STRIDE + col - 3]) * hm3;
      }

#pragma unroll
      for (int dy = 1; dy <= 3; dy++) {
        int b0 = (dy * ROW_STEP - 3) * PAIR_STRIDE + col;
        if (y >= y_start) {
          const float* xf = s_x[(y + dy) & 3] + PAD + i;
          sum += __ldg(&rp[b0]) * xf[-3]
                 + __ldg(&rp[b0 + PAIR_STRIDE]) * xf[-2]
                 + __ldg(&rp[b0 + 2 * PAIR_STRIDE]) * xf[-1]
                 + __ldg(&rp[b0 + 3 * PAIR_STRIDE]) * xf[0]
                 + __ldg(&rp[b0 + 4 * PAIR_STRIDE]) * xf[1]
                 + __ldg(&rp[b0 + 5 * PAIR_STRIDE]) * xf[2]
                 + __ldg(&rp[b0 + 6 * PAIR_STRIDE]) * xf[3];
        }
        if (y + dy >= y_start && y + dy < y_end) {
          ring[(y + dy) & 3] += __ldg(&rp[b0 + 3]) * hp3
                                + __ldg(&rp[b0 + PAIR_STRIDE + 2]) * hp2
                                + __ldg(&rp[b0 + 2 * PAIR_STRIDE + 1]) * hp1
                                + __ldg(&rp[b0 + 3 * PAIR_STRIDE]) * h0
                                + __ldg(&rp[b0 + 4 * PAIR_STRIDE - 1]) * hm1
                                + __ldg(&rp[b0 + 5 * PAIR_STRIDE - 2]) * hm2
                                + __ldg(&rp[b0 + 6 * PAIR_STRIDE - 3]) * hm3;
        }
      }

      if (y >= y_start) {
        int here = (y + PAD) * STRIDE + PAD + i;
        float api = sum + hold * q[here];
        out[here] = api;
        acc += double(h0) * double(api);
      }
    }
    __syncthreads();
  }

  if (partial_dot) {
    __shared__ double s_dot[160];
    double block_sum = reduce160(acc, s_dot);
    if (threadIdx.x == 0) partial_dot[size_t(t) * BLOCKS_PER_TILE + blk] = block_sum;
  }
}

// Separable 15-tap symmetric Likeness preconditioner + deterministic partial `dot(x, out)`.
__global__ void scene_likeness_dot(int n_tiles, const uint8_t* active, const float* taps,
                                   const float* x_all, float* out_all, double* partial_dot) {
  int t = int(blockIdx.x) / BLOCKS_PER_TILE;
  int blk = int(blockIdx.x) % BLOCKS_PER_TILE;
  if (t >= n_tiles) return;
  if (active && !active[t]) {
    if (threadIdx.x == 0) partial_dot[size_t(t) * BLOCKS_PER_TILE + blk] = 0.0;
    return;
  }

  __shared__ float s_buf[SIDE + 2 * REACH];
  int i = int(threadIdx.x);
  if (i < REACH) {
    s_buf[i] = 0.0f;
    s_buf[REACH + SIDE + i] = 0.0f;
  }

  float t0 = taps[REACH];
  float t1 = taps[REACH + 1];
  float t2 = taps[REACH + 2];
  float t3 = taps[REACH + 3];
  float t4 = taps[REACH + 4];
  float t5 = taps[REACH + 5];
  float t6 = taps[REACH + 6];
  float t7 = taps[REACH + 7];

  const float* x = x_all + size_t(t) * NODES;
  float* out = out_all + size_t(t) * NODES;

  int y_start = blk * ROWS_PER_BLOCK;
  int y_end = min(SIDE, y_start + ROWS_PER_BLOCK);
  double acc = 0.0;

  for (int y = y_start; y < y_end; y++) {
    int cy = y + PAD;
    int col_off = PAD + i;
    float r0 = 0.0f;
    if (i < SIDE) {
      r0 = x[cy * STRIDE + col_off];
      s_buf[REACH + i] =
          t0 * r0
          + t1 * (x[(cy - 1) * STRIDE + col_off] + x[(cy + 1) * STRIDE + col_off])
          + t2 * (x[(cy - 2) * STRIDE + col_off] + x[(cy + 2) * STRIDE + col_off])
          + t3 * (x[(cy - 3) * STRIDE + col_off] + x[(cy + 3) * STRIDE + col_off])
          + t4 * (x[(cy - 4) * STRIDE + col_off] + x[(cy + 4) * STRIDE + col_off])
          + t5 * (x[(cy - 5) * STRIDE + col_off] + x[(cy + 5) * STRIDE + col_off])
          + t6 * (x[(cy - 6) * STRIDE + col_off] + x[(cy + 6) * STRIDE + col_off])
          + t7 * (x[(cy - 7) * STRIDE + col_off] + x[(cy + 7) * STRIDE + col_off]);
    }
    __syncthreads();
    if (i < SIDE) {
      int c = REACH + i;
      float v = t0 * s_buf[c]
                + t1 * (s_buf[c - 1] + s_buf[c + 1])
                + t2 * (s_buf[c - 2] + s_buf[c + 2])
                + t3 * (s_buf[c - 3] + s_buf[c + 3])
                + t4 * (s_buf[c - 4] + s_buf[c + 4])
                + t5 * (s_buf[c - 5] + s_buf[c + 5])
                + t6 * (s_buf[c - 6] + s_buf[c + 6])
                + t7 * (s_buf[c - 7] + s_buf[c + 7]);
      out[cy * STRIDE + col_off] = v;
      acc += double(r0) * double(v);
    }
    __syncthreads();
  }

  __shared__ double s_dot[160];
  double block_sum = reduce160(acc, s_dot);
  if (threadIdx.x == 0) partial_dot[size_t(t) * BLOCKS_PER_TILE + blk] = block_sum;
}

// Initializes `r` (`target` when `start_zero`, else `target - ap`) on active rows.
__global__ void scene_init_r(int n_tiles, const uint8_t* active, bool start_zero,
                             const float* target_all, const float* ap_all, float* r_all) {
  int t = int(blockIdx.x) / BLOCKS_PER_TILE;
  int blk = int(blockIdx.x) % BLOCKS_PER_TILE;
  if (t >= n_tiles || !active[t]) return;
  int i = int(threadIdx.x);
  if (i >= SIDE) return;
  int y_start = blk * ROWS_PER_BLOCK;
  int y_end = min(SIDE, y_start + ROWS_PER_BLOCK);
  const float* tgt = target_all + size_t(t) * NODES;
  const float* ap = ap_all + size_t(t) * NODES;
  float* r = r_all + size_t(t) * NODES;
  for (int y = y_start; y < y_end; y++) {
    int idx = (y + PAD) * STRIDE + PAD + i;
    r[idx] = start_zero ? tgt[idx] : (tgt[idx] - ap[idx]);
  }
}

// Reduces initial `partial_dot` into `d_size` and `d_small` (1 thread per tile, race-free).
__global__ void scene_init_scalars(int n_tiles, uint8_t* active, const double* partial_dot,
                                   double* d_size, double* d_small) {
  int t = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= n_tiles || !active[t]) return;
  double sz = 0.0;
  const double* pd = partial_dot + size_t(t) * BLOCKS_PER_TILE;
  for (int k = 0; k < BLOCKS_PER_TILE; k++) sz += pd[k];
  d_size[t] = sz;
  d_small[t] = 1e-8 * sz;
  if (!(sz > 0.0)) active[t] = 0;
}

// Copies `p = z`, `q = r` on active tiles.
__global__ void scene_init_pq(int n_tiles, const uint8_t* active, const float* z_all,
                              const float* r_all, float* p_all, float* q_all) {
  int t = int(blockIdx.x) / BLOCKS_PER_TILE;
  int blk = int(blockIdx.x) % BLOCKS_PER_TILE;
  if (t >= n_tiles || !active[t]) return;

  int i = int(threadIdx.x);
  if (i >= SIDE) return;
  int y_start = blk * ROWS_PER_BLOCK;
  int y_end = min(SIDE, y_start + ROWS_PER_BLOCK);
  const float* z = z_all + size_t(t) * NODES;
  const float* r = r_all + size_t(t) * NODES;
  float* p = p_all + size_t(t) * NODES;
  float* q = q_all + size_t(t) * NODES;
  for (int y = y_start; y < y_end; y++) {
    int idx = (y + PAD) * STRIDE + PAD + i;
    p[idx] = z[idx];
    q[idx] = r[idx];
  }
}

// Computes CG step size `step = size / pap` per active tile (1 thread per tile, race-free).
__global__ void scene_compute_step(int n_tiles, uint8_t* active, const double* d_size,
                                   const double* pap_partial, float* d_step) {
  int t = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= n_tiles || !active[t]) return;
  double pap = 0.0;
  const double* pd = pap_partial + size_t(t) * BLOCKS_PER_TILE;
  for (int k = 0; k < BLOCKS_PER_TILE; k++) pap += pd[k];
  if (!(pap > 0.0)) {
    active[t] = 0;
    d_step[t] = 0.0f;
  } else {
    d_step[t] = float(d_size[t] / pap);
  }
}

// Updates `c += step * p`, `u += step * q`, `r -= step * ap` on active tiles.
__global__ void scene_axpy_cur(int n_tiles, const uint8_t* active, const float* d_step,
                               const float* p_all, const float* q_all, const float* ap_all,
                               float* c_all, float* u_all, float* r_all) {
  int t = int(blockIdx.x) / BLOCKS_PER_TILE;
  int blk = int(blockIdx.x) % BLOCKS_PER_TILE;
  if (t >= n_tiles || !active[t]) return;

  float step = d_step[t];
  float neg_step = -step;

  int i = int(threadIdx.x);
  if (i >= SIDE) return;
  int y_start = blk * ROWS_PER_BLOCK;
  int y_end = min(SIDE, y_start + ROWS_PER_BLOCK);
  const float* p = p_all + size_t(t) * NODES;
  const float* q = q_all + size_t(t) * NODES;
  const float* ap = ap_all + size_t(t) * NODES;
  float* c = c_all + size_t(t) * NODES;
  float* u = u_all + size_t(t) * NODES;
  float* r = r_all + size_t(t) * NODES;
  for (int y = y_start; y < y_end; y++) {
    int idx = (y + PAD) * STRIDE + PAD + i;
    c[idx] += step * p[idx];
    u[idx] += step * q[idx];
    r[idx] += neg_step * ap[idx];
  }
}

// Computes CG direction scale `part = next / size` and retires converged tiles (race-free).
__global__ void scene_compute_part(int n_tiles, uint8_t* active, double* d_size,
                                   const double* d_small, const double* next_partial,
                                   float* d_part) {
  int t = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= n_tiles || !active[t]) return;
  double next = 0.0;
  const double* pd = next_partial + size_t(t) * BLOCKS_PER_TILE;
  for (int k = 0; k < BLOCKS_PER_TILE; k++) next += pd[k];
  double sz = d_size[t];
  d_size[t] = next;
  if (next <= d_small[t] || !(sz > 0.0)) {
    active[t] = 0;
    d_part[t] = 0.0f;
  } else {
    d_part[t] = float(next / sz);
  }
}

// Updates `p = z + part * p`, `q = r + part * q` on active tiles.
__global__ void scene_update_pq(int n_tiles, const uint8_t* active, const float* d_part,
                                const float* z_all, const float* r_all, float* p_all,
                                float* q_all) {
  int t = int(blockIdx.x) / BLOCKS_PER_TILE;
  int blk = int(blockIdx.x) % BLOCKS_PER_TILE;
  if (t >= n_tiles || !active[t]) return;

  float part = d_part[t];
  int i = int(threadIdx.x);
  if (i >= SIDE) return;
  int y_start = blk * ROWS_PER_BLOCK;
  int y_end = min(SIDE, y_start + ROWS_PER_BLOCK);
  const float* z = z_all + size_t(t) * NODES;
  const float* r = r_all + size_t(t) * NODES;
  float* p = p_all + size_t(t) * NODES;
  float* q = q_all + size_t(t) * NODES;
  for (int y = y_start; y < y_end; y++) {
    int idx = (y + PAD) * STRIDE + PAD + i;
    p[idx] = z[idx] + part * p[idx];
    q[idx] = r[idx] + part * q[idx];
  }
}

// Classifies every sample of every tile as outlier (1) or kept (0) and sets `has_outliers[t]`.
__global__ void scene_filter_outliers(int n_tiles, const SfftSceneTile* tiles,
                                      const SfftSceneSample* samples, const float* c_all,
                                      float dark, float clip2, float inexact,
                                      uint8_t* outlier_flags, uint8_t* has_outliers) {
  int t = int(blockIdx.x);
  if (t >= n_tiles) return;
  SfftSceneTile tile = tiles[t];
  const float* c = c_all + size_t(t) * NODES;
  const SfftSceneSample* ts = samples + tile.sample_offset;
  uint8_t* flags = outlier_flags + tile.sample_offset;

  uint8_t local_any = 0;
  for (int k = int(threadIdx.x); k < tile.sample_count; k += int(blockDim.x)) {
    SfftSceneSample s = ts[k];
    float wy[4], wx[4];
    spline4(s.part_y, wy);
    spline4(s.part_x, wx);
    float light = eval_light_dev(c, int(s.y), int(s.x), wy, wx);
    float diff = s.value - light;
    float diff2 = diff * diff;
    float inx = inexact * (light - dark);
    float err = s.variance + inx * inx;
    uint8_t is_out = (diff2 > clip2 * err) ? 1 : 0;
    flags[k] = is_out;
    local_any |= is_out;
  }

  __shared__ uint8_t s_any[256];
  s_any[threadIdx.x] = local_any;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_any[threadIdx.x] |= s_any[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) has_outliers[t] = s_any[0];
}

// Deterministic row-owned misfit accumulation over kept samples (`!outlier_flags[k]`).
// One 128-thread block owns one `(tile, y)` row, caching the 7 needed rows of `c` in shared memory
// and evaluating residuals 128-wide before ordered 4-thread accumulation into `s_misfit`.
__global__ void scene_accumulate_misfit(int n_tiles, const SfftSceneTile* tiles,
                                        const SfftSceneSample* samples, const int32_t* row_offsets,
                                        const uint8_t* outlier_flags, const float* c_all,
                                        float* misfit_all) {
  int t = int(blockIdx.x) / SIDE;
  int y = int(blockIdx.x) % SIDE;
  if (t >= n_tiles) return;
  SfftSceneTile tile = tiles[t];
  if (tile.sample_count == 0) return;

  constexpr int CHUNK = 128;
  __shared__ float s_c[7 * STRIDE];
  __shared__ float s_misfit[160];
  __shared__ float s_norm_wy[CHUNK];
  __shared__ float s_wx[CHUNK * 4];
  __shared__ uint8_t s_x0[CHUNK];

  int tid = int(threadIdx.x);
  const float* c = c_all + size_t(t) * NODES;
  int base_c_row = y + PAD - 3;  // >= 5, rows y-3..y+3 stay strictly inside PAD=8 halos.
  for (int i = tid; i < 7 * STRIDE; i += CHUNK) {
    s_c[i] = c[base_c_row * STRIDE + i];
  }
  for (int i = tid; i < 160; i += CHUNK) {
    s_misfit[i] = 0.0f;
  }
  __syncthreads();

  const int32_t* offs = row_offsets + size_t(t) * (ROW_BUCKETS + 1);
  const SfftSceneSample* ts = samples + tile.sample_offset;
  const uint8_t* t_out = outlier_flags + tile.sample_offset;

  for (int j = 0; j < 4; j++) {
    int r = y - j;
    if (r < 0 || r >= ROW_BUCKETS) continue;
    int start = offs[r];
    int end = offs[r + 1];
    int c_row0 = 3 - j;  // maps row `r = y - j` into `s_c[0..6]`.

    for (int base = start; base < end; base += CHUNK) {
      int n = min(CHUNK, end - base);
      if (tid < n) {
        int idx = base + tid;
        if (t_out[idx]) {
          s_norm_wy[tid] = 0.0f;
          s_x0[tid] = 0;
          s_wx[tid * 4 + 0] = 0.0f;
          s_wx[tid * 4 + 1] = 0.0f;
          s_wx[tid * 4 + 2] = 0.0f;
          s_wx[tid * 4 + 3] = 0.0f;
        } else {
          SfftSceneSample s = ts[idx];
          float wy[4], wx[4];
          spline4(s.part_y, wy);
          spline4(s.part_x, wx);
          int x0 = int(s.x);
          int off = c_row0 * STRIDE + PAD + x0;
          float light = 0.0f;
          for (int dy = 0; dy < 4; dy++) {
            const float* row = s_c + off + dy * STRIDE;
            light += wy[dy] * (row[0] * wx[0] + row[1] * wx[1] + row[2] * wx[2] + row[3] * wx[3]);
          }
          float diff = s.value - light;
          s_norm_wy[tid] = ((diff * diff) / s.variance) * wy[j];
          s_x0[tid] = s.x;
          s_wx[tid * 4 + 0] = wx[0];
          s_wx[tid * 4 + 1] = wx[1];
          s_wx[tid * 4 + 2] = wx[2];
          s_wx[tid * 4 + 3] = wx[3];
        }
      }
      __syncthreads();
      if (tid < 4) {
        for (int m = 0; m < n; m++) {
          float nw = s_norm_wy[m];
          if (nw != 0.0f) {
            s_misfit[int(s_x0[m]) + tid] += nw * s_wx[m * 4 + tid];
          }
        }
      }
      __syncthreads();
    }
  }

  float* m_row = misfit_all + size_t(t) * NODES + (y + PAD) * STRIDE + PAD;
  for (int i = tid; i < SIDE; i += CHUNK) {
    m_row[i] = s_misfit[i];
  }
}

__device__ __forceinline__ float around_dev(const float* of, int y, int x) {
  int g = (FIRST + FINE * y + PAD) * STRIDE + PAD + (FIRST + FINE * x);
  float sum = (of[g] + of[g]) + (of[g + 1] + of[g - 1])
              + (of[g + STRIDE] + of[g - STRIDE])
              + (of[g + STRIDE + 1] + of[g - STRIDE - 1]);
  return sum * (0.125f * float(FINE * FINE));
}

// Evaluates final `out_light`, `out_depth`, `out_weight`, and `out_misfit` per tile.
__global__ void scene_finish_tiles(int n_tiles, const SfftSceneTile* tiles, const float* c_all,
                                   const float* count_all, const float* shares_all,
                                   const float* misfit_all, float* out_light, float* out_depth,
                                   float* out_weight, float* out_misfit) {
  int t = int(blockIdx.x);
  if (t >= n_tiles) return;
  SfftSceneTile tile = tiles[t];
  if (tile.sample_count == 0) return;

  const float* c = c_all + size_t(t) * NODES;
  const float* cnt = count_all + size_t(t) * NODES;
  const float* shr = shares_all + size_t(t) * NODES;
  const float* mis = misfit_all + size_t(t) * NODES;

  constexpr float W0 = 1.0f / 6.0f;
  constexpr float W1 = 4.0f / 6.0f;
  int out_h = FINE * tile.h;
  int out_w = FINE * tile.w;
  float* l_dst = out_light + size_t(t) * LIGHT_TILE;

  for (int idx = int(threadIdx.x); idx < out_h * out_w; idx += int(blockDim.x)) {
    int y = idx / out_w;
    int x = idx % out_w;
    int gy = FIRST + y + PAD;
    int gx = FIRST + x + PAD;
    const float* r0 = c + (gy - 1) * STRIDE + (gx - 1);
    const float* r1 = c + gy * STRIDE + (gx - 1);
    const float* r2 = c + (gy + 1) * STRIDE + (gx - 1);
    float h0 = W0 * r0[0] + W1 * r0[1] + W0 * r0[2];
    float h1 = W0 * r1[0] + W1 * r1[1] + W0 * r1[2];
    float h2 = W0 * r2[0] + W1 * r2[1] + W0 * r2[2];
    l_dst[y * (FINE * TILE) + x] = W0 * h0 + W1 * h1 + W0 * h2;
  }

  float* d_dst = out_depth + size_t(t) * PIX_TILE;
  float* w_dst = out_weight + size_t(t) * PIX_TILE;
  float* m_dst = out_misfit + size_t(t) * PIX_TILE;
  for (int idx = int(threadIdx.x); idx < tile.h * tile.w; idx += int(blockDim.x)) {
    int y = idx / tile.w;
    int x = idx % tile.w;
    float d = around_dev(cnt, y, x);
    int dst = y * TILE + x;
    d_dst[dst] = d;
    w_dst[dst] = around_dev(shr, y, x) * tile.typical;
    m_dst[dst] = around_dev(mis, y, x) / fmaxf(d, 0.1f);
  }
}

void run_cg(int n_tiles, int iterations, bool start_zero, const SfftSceneTile* d_tiles,
            const float* d_taps, const float* d_pairs, const float* d_target, uint8_t* d_active,
            double* d_size, double* d_small, double* d_partial, float* d_step, float* d_part,
            float* d_c, float* d_u, float* d_ap, float* d_r, float* d_z, float* d_p, float* d_q,
            cudaStream_t stream) {
  unsigned grid_16 = unsigned(n_tiles * BLOCKS_PER_TILE);
  unsigned grid_1 = unsigned((n_tiles + 63) / 64);
  if (!start_zero) {
    scene_spmv_dot<<<grid_16, 160, 0, stream>>>(n_tiles, d_tiles, d_active, d_pairs, d_c, d_u, d_ap,
                                                nullptr);
    check_cuda(cudaGetLastError());
  }
  scene_init_r<<<grid_16, 160, 0, stream>>>(n_tiles, d_active, start_zero, d_target, d_ap, d_r);
  check_cuda(cudaGetLastError());

  scene_likeness_dot<<<grid_16, 160, 0, stream>>>(n_tiles, d_active, d_taps, d_r, d_z, d_partial);
  check_cuda(cudaGetLastError());

  scene_init_scalars<<<grid_1, 64, 0, stream>>>(n_tiles, d_active, d_partial, d_size, d_small);
  scene_init_pq<<<grid_16, 160, 0, stream>>>(n_tiles, d_active, d_z, d_r, d_p, d_q);
  check_cuda(cudaGetLastError());

  for (int iter = 0; iter < iterations; iter++) {
    scene_spmv_dot<<<grid_16, 160, 0, stream>>>(n_tiles, d_tiles, d_active, d_pairs, d_p, d_q, d_ap,
                                                d_partial);
    scene_compute_step<<<grid_1, 64, 0, stream>>>(n_tiles, d_active, d_size, d_partial, d_step);
    scene_axpy_cur<<<grid_16, 160, 0, stream>>>(n_tiles, d_active, d_step, d_p, d_q, d_ap, d_c, d_u,
                                                d_r);
    scene_likeness_dot<<<grid_16, 160, 0, stream>>>(n_tiles, d_active, d_taps, d_r, d_z, d_partial);
    scene_compute_part<<<grid_1, 64, 0, stream>>>(n_tiles, d_active, d_size, d_small, d_partial,
                                                  d_part);
    scene_update_pq<<<grid_16, 160, 0, stream>>>(n_tiles, d_active, d_part, d_z, d_r, d_p, d_q);
  }
  check_cuda(cudaGetLastError());
}

}  // namespace

struct SceneState {
  SceneBuf<SfftSceneSample> samples;
  SceneBuf<int32_t> row_offsets;
  SceneBuf<SfftSceneTile> tiles;
  SceneBuf<float> taps;
  SceneBuf<float> pairs, target, count, shares, misfit;
  SceneBuf<float> c, u, ap, r, z, p, q;
  SceneBuf<uint8_t> active, has_outliers, outlier_flags;
  SceneBuf<double> d_size, d_small, d_partial;
  SceneBuf<float> d_step, d_part;
  SceneBuf<float> out_light, out_depth, out_weight, out_misfit;
};

void scene_state_destroy(SceneState* state) { delete state; }

int32_t sfft_scene_batch(SfftGpu* gpu, const SfftSceneBatch* b, float* out_light, float* out_depth,
                         float* out_weight, float* out_misfit, uint8_t* outlier_flags) {
  if (!gpu || !b) {
    sfft_set_error("null GPU or SceneBatch input");
    return 1;
  }
  if (b->n_tiles <= 0) return 0;
  cudaStream_t stream = sfft_gpu_stream(gpu);
  try {
    check_cuda(cudaSetDevice(sfft_gpu_device(gpu)));
    SceneState*& st_ptr = sfft_scene_state(gpu);
    if (!st_ptr) st_ptr = new SceneState();
    SceneState& st = *st_ptr;

    int nt = b->n_tiles;
    size_t ns = size_t(b->total_samples);
    size_t nodes_all = size_t(nt) * NODES;
    size_t pairs_all = size_t(nt) * PAIR_TILE;

    SfftSceneTile* d_tiles = st.tiles.of(size_t(nt));
    SfftSceneSample* d_samples = st.samples.of(std::max<size_t>(ns, 1));
    int32_t* d_row_offsets = st.row_offsets.of(size_t(nt) * (ROW_BUCKETS + 1));
    float* d_taps = st.taps.of(2 * REACH + 1);

    check_cuda(cudaMemcpyAsync(d_tiles, b->tiles, size_t(nt) * sizeof(SfftSceneTile),
                               cudaMemcpyHostToDevice, stream));
    if (ns > 0) {
      check_cuda(cudaMemcpyAsync(d_samples, b->samples, ns * sizeof(SfftSceneSample),
                                 cudaMemcpyHostToDevice, stream));
    }
    check_cuda(cudaMemcpyAsync(d_row_offsets, b->row_offsets,
                               size_t(nt) * (ROW_BUCKETS + 1) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyAsync(d_taps, b->likeness, (2 * REACH + 1) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    float* d_pairs = st.pairs.of(pairs_all);
    float* d_target = st.target.of(nodes_all);
    float* d_count = st.count.of(nodes_all);
    float* d_shares = st.shares.of(nodes_all);
    float* d_misfit = st.misfit.of(nodes_all);
    float* d_c = st.c.of(nodes_all);
    float* d_u = st.u.of(nodes_all);
    float* d_ap = st.ap.of(nodes_all);
    float* d_r = st.r.of(nodes_all);
    float* d_z = st.z.of(nodes_all);
    float* d_p = st.p.of(nodes_all);
    float* d_q = st.q.of(nodes_all);

    uint8_t* d_active = st.active.of(size_t(nt));
    uint8_t* d_has_out = st.has_outliers.of(size_t(nt));
    uint8_t* d_out_flags = st.outlier_flags.of(std::max<size_t>(ns, 1));
    double* d_size = st.d_size.of(size_t(nt));
    double* d_small = st.d_small.of(size_t(nt));
    double* d_partial = st.d_partial.of(size_t(nt) * BLOCKS_PER_TILE);
    float* d_step = st.d_step.of(size_t(nt));
    float* d_part = st.d_part.of(size_t(nt));

    float* d_out_light = st.out_light.of(size_t(nt) * LIGHT_TILE);
    float* d_out_depth = st.out_depth.of(size_t(nt) * PIX_TILE);
    float* d_out_weight = st.out_weight.of(size_t(nt) * PIX_TILE);
    float* d_out_misfit = st.out_misfit.of(size_t(nt) * PIX_TILE);

    // Zero all tile work arrays (guarantees PAD=8 halos and PAIR_PAD=4 halos are exact zeros).
    check_cuda(cudaMemsetAsync(d_pairs, 0, pairs_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_target, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_count, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_shares, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_misfit, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_c, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_u, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_ap, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_r, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_z, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_p, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_q, 0, nodes_all * sizeof(float), stream));
    check_cuda(cudaMemsetAsync(d_active, 1, size_t(nt), stream));

    unsigned grid_rows = unsigned(nt * SIDE);

    // 1. Assemble normal equations (deterministic shared-memory row-owned pass).
    scene_add_rows<<<grid_rows, 128, 0, stream>>>(nt, d_tiles, d_samples, d_row_offsets, nullptr,
                                                  nullptr, 1.0f, false, d_pairs, d_target, d_count,
                                                  d_shares);
    check_cuda(cudaGetLastError());

    // 2. First CG solve (starting from zero).
    run_cg(nt, b->iterations, true, d_tiles, d_taps, d_pairs, d_target, d_active, d_size, d_small,
           d_partial, d_step, d_part, d_c, d_u, d_ap, d_r, d_z, d_p, d_q, stream);

    // 3. Filter outliers in parallel per tile.
    scene_filter_outliers<<<unsigned(nt), 256, 0, stream>>>(
        nt, d_tiles, d_samples, d_c, b->dark, b->clip * b->clip, b->inexact, d_out_flags,
        d_has_out);
    check_cuda(cudaGetLastError());

    // 4. Subtract outlier samples and run second CG solve ONLY on tiles with outliers.
    scene_add_rows<<<grid_rows, 128, 0, stream>>>(nt, d_tiles, d_samples, d_row_offsets, d_out_flags,
                                                  d_has_out, -1.0f, true, d_pairs, d_target,
                                                  d_count, d_shares);
    check_cuda(cudaGetLastError());

    check_cuda(cudaMemcpyAsync(d_active, d_has_out, size_t(nt), cudaMemcpyDeviceToDevice, stream));
    run_cg(nt, b->iterations, false, d_tiles, d_taps, d_pairs, d_target, d_active, d_size, d_small,
           d_partial, d_step, d_part, d_c, d_u, d_ap, d_r, d_z, d_p, d_q, stream);

    // 5. Accumulate final misfit over kept samples (deterministic shared-memory row-owned pass).
    scene_accumulate_misfit<<<grid_rows, 128, 0, stream>>>(nt, d_tiles, d_samples, d_row_offsets,
                                                           d_out_flags, d_c, d_misfit);
    check_cuda(cudaGetLastError());

    // 6. Render output tile planes (`light`, `depth`, `weight`, `misfit`).
    scene_finish_tiles<<<unsigned(nt), 256, 0, stream>>>(nt, d_tiles, d_c, d_count, d_shares,
                                                         d_misfit, d_out_light, d_out_depth,
                                                         d_out_weight, d_out_misfit);
    check_cuda(cudaGetLastError());

    // Download results + outlier flags.
    check_cuda(cudaMemcpyAsync(out_light, d_out_light, size_t(nt) * LIGHT_TILE * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaMemcpyAsync(out_depth, d_out_depth, size_t(nt) * PIX_TILE * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaMemcpyAsync(out_weight, d_out_weight, size_t(nt) * PIX_TILE * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaMemcpyAsync(out_misfit, d_out_misfit, size_t(nt) * PIX_TILE * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    if (ns > 0) {
      check_cuda(cudaMemcpyAsync(outlier_flags, d_out_flags, ns * sizeof(uint8_t),
                                 cudaMemcpyDeviceToHost, stream));
    }
    check_cuda(cudaStreamSynchronize(stream));
    return 0;
  } catch (const std::exception& e) {
    sfft_set_error(e.what());
    cudaStreamSynchronize(stream);
    return 1;
  }
}
