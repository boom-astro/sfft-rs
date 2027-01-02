#include "internal.h"

#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using Complex = cufftDoubleComplex;

static void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void check_cufft(cufftResult status) {
  if (status == CUFFT_ALLOC_FAILED) throw std::runtime_error("out of memory for a ZOGY transform");
  if (status != CUFFT_SUCCESS)
    throw std::runtime_error("ZOGY cuFFT error " + std::to_string(int(status)));
}

template <class T>
class DevBuf {
 public:
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() { cudaFree(data_); }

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

struct ZogyState {
  std::map<std::tuple<int, int, int>, cufftHandle> d2z_plans;
  std::map<std::tuple<int, int, int>, cufftHandle> z2d_plans;

  DevBuf<float> in_sci, in_ref, in_svar, in_rvar, in_valid;
  DevBuf<float> out_img, out_var, out_seen, out_flux, out_err, out_score, out_cov;
  DevBuf<double> k_packed, k_real, in_real, out_real;
  DevBuf<Complex> k_spec, in_spec, out_spec;
  DevBuf<SfftZogyTile> d_tiles;

  ~ZogyState() {
    for (auto& kv : d2z_plans) cufftDestroy(kv.second);
    for (auto& kv : z2d_plans) cufftDestroy(kv.second);
  }

  cufftHandle get_d2z(int n0, int n1, int batch, cudaStream_t stream) {
    auto key = std::make_tuple(n0, n1, batch);
    auto it = d2z_plans.find(key);
    if (it != d2z_plans.end()) return it->second;
    cufftHandle plan = 0;
    int dims[2] = {n0, n1};
    check_cufft(cufftPlanMany(&plan, 2, dims, nullptr, 1, n0 * n1, nullptr, 1, n0 * (n1 / 2 + 1),
                              CUFFT_D2Z, batch));
    check_cufft(cufftSetStream(plan, stream));
    d2z_plans.emplace(key, plan);
    return plan;
  }

  cufftHandle get_z2d(int n0, int n1, int batch, cudaStream_t stream) {
    auto key = std::make_tuple(n0, n1, batch);
    auto it = z2d_plans.find(key);
    if (it != z2d_plans.end()) return it->second;
    cufftHandle plan = 0;
    int dims[2] = {n0, n1};
    check_cufft(cufftPlanMany(&plan, 2, dims, nullptr, 1, n0 * (n1 / 2 + 1), nullptr, 1, n0 * n1,
                              CUFFT_Z2D, batch));
    check_cufft(cufftSetStream(plan, stream));
    z2d_plans.emplace(key, plan);
    return plan;
  }
};

void zogy_state_destroy(ZogyState* state) { delete state; }

// Places `n_filters` sets of 5 spatial kernels into 9 circularly centered (n0 x n1) grids:
// [diff0, diff1, flux0, flux1, diff0^2, diff1^2, flux0^2, flux1^2, cover].
static __global__ void zogy_scatter_kernels(int n_filters, int k_side, int c_ny, int c_nx,
                                            int n0, int n1, const double* packed, double* grids) {
  size_t k_elems = size_t(k_side) * k_side;
  size_t c_elems = size_t(c_ny) * c_nx;
  size_t stride_in = 4 * k_elems + c_elems;
  size_t n_pix = size_t(n0) * n1;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(n_filters) * stride_in;
  if (idx >= total) return;

  int f = int(idx / stride_in);
  size_t loc = idx % stride_in;
  double val = packed[idx];
  double* base = grids + size_t(f) * 9 * n_pix;

  if (loc < 4 * k_elems) {
    int which = int(loc / k_elems);
    size_t pos = loc % k_elems;
    int ky = int(pos / k_side);
    int kx = int(pos % k_side);
    int h = k_side / 2;
    int dy = (ky + n0 - h) % n0;
    int dx = (kx + n1 - h) % n1;
    size_t dst = size_t(dy) * n1 + dx;
    base[size_t(which) * n_pix + dst] = val;
    base[size_t(which + 4) * n_pix + dst] = val * val;
  } else {
    size_t pos = loc - 4 * k_elems;
    int ky = int(pos / c_nx);
    int kx = int(pos % c_nx);
    int dy = (ky + n0 - c_ny / 2) % n0;
    int dx = (kx + n1 - c_nx / 2) % n1;
    base[8 * n_pix + size_t(dy) * n1 + dx] = val;
  }
}

static __global__ void zogy_scale_spectra(size_t n, double scale, Complex* spec) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    spec[i].x *= scale;
    spec[i].y *= scale;
  }
}

static __global__ void zogy_init_outputs(size_t n, float* img, float* var, float* seen,
                                         float* flux, float* err, float* score, float* cov) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    img[i] = NAN;
    var[i] = NAN;
    seen[i] = NAN;
    flux[i] = NAN;
    err[i] = NAN;
    score[i] = NAN;
    cov[i] = 0.0f;
  }
}

// Extracts 5 padded (n0 x n1) double planes per tile in a batch of `batch_len` active tiles.
static __global__ void zogy_pack_tiles(int batch_len, const SfftZogyTile* tiles, int ny, int nx,
                                       int n0, int n1, int lead, const float* sci,
                                       const float* ref, const float* svar, const float* rvar,
                                       const float* valid, double* in_real) {
  size_t n_pix = size_t(n0) * n1;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(batch_len) * n_pix;
  if (idx >= total) return;

  int b = int(idx / n_pix);
  size_t pos = idx % n_pix;
  int ty = int(pos / n1);
  int tx = int(pos % n1);
  SfftZogyTile t = tiles[b];
  int iy = t.start_y + ty - lead;
  int ix = t.start_x + tx - lead;
  double* base = in_real + size_t(b) * 5 * n_pix;

  if (iy >= 0 && iy < ny && ix >= 0 && ix < nx) {
    size_t g = size_t(iy) * nx + ix;
    base[0 * n_pix + pos] = double(sci[g]);
    base[1 * n_pix + pos] = double(ref[g]);
    base[2 * n_pix + pos] = double(svar[g]);
    base[3 * n_pix + pos] = double(rvar[g]);
    base[4 * n_pix + pos] = t.is_whole ? 0.0 : double(valid[g]);
  } else {
    base[0 * n_pix + pos] = 0.0;
    base[1 * n_pix + pos] = 0.0;
    base[2 * n_pix + pos] = 0.0;
    base[3 * n_pix + pos] = 0.0;
    base[4 * n_pix + pos] = 0.0;
  }
}

// Applies each tile's 9 pre-normalized frequency filters to its 5 input spectra,
// producing 7 output spectra: [seen, image, variance, noise, light0, light1, covered].
static __global__ void zogy_apply_filters(int batch_len, const SfftZogyTile* tiles, size_t n_freq,
                                          const Complex* k_spec, const Complex* in_spec,
                                          Complex* out_spec) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(batch_len) * n_freq;
  if (idx >= total) return;

  int b = int(idx / n_freq);
  size_t f = idx % n_freq;
  SfftZogyTile t = tiles[b];
  const Complex* S = in_spec + size_t(b) * 5 * n_freq;
  const Complex* F = k_spec + size_t(t.filter_idx) * 9 * n_freq;
  Complex* O = out_spec + size_t(b) * 7 * n_freq;

  Complex s0 = S[0 * n_freq + f];
  Complex s1 = S[1 * n_freq + f];
  Complex s2 = S[2 * n_freq + f];
  Complex s3 = S[3 * n_freq + f];

  Complex seen = cuCmul(s0, F[0 * n_freq + f]);
  Complex diff_r = cuCmul(s1, F[1 * n_freq + f]);
  O[0 * n_freq + f] = seen;
  O[1 * n_freq + f] = cuCadd(seen, diff_r);
  O[2 * n_freq + f] = cuCadd(cuCmul(s2, F[4 * n_freq + f]), cuCmul(s3, F[5 * n_freq + f]));
  O[3 * n_freq + f] = cuCadd(cuCmul(s2, F[6 * n_freq + f]), cuCmul(s3, F[7 * n_freq + f]));
  O[4 * n_freq + f] = cuCmul(s0, F[2 * n_freq + f]);
  O[5 * n_freq + f] = cuCmul(s1, F[3 * n_freq + f]);
  O[6 * n_freq + f] =
      t.is_whole ? make_cuDoubleComplex(0.0, 0.0) : cuCmul(S[4 * n_freq + f], F[8 * n_freq + f]);
}

// Writes the 7 final full-frame outputs for every pixel of every tile in the batch.
static __global__ void zogy_finish_tiles(int batch_len, const SfftZogyTile* tiles, int ny, int nx,
                                         int half, int n0, int n1, int lead, int max_sy, int max_sx,
                                         double moved, double covered_min, const float* valid,
                                         const double* out_real, float* out_img, float* out_var,
                                         float* out_seen, float* out_flux, float* out_err,
                                         float* out_score, float* out_cov) {
  size_t tile_span = size_t(max_sy) * max_sx;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(batch_len) * tile_span;
  if (idx >= total) return;

  int b = int(idx / tile_span);
  size_t loc = idx % tile_span;
  int y = int(loc / max_sx);
  int x = int(loc % max_sx);
  SfftZogyTile t = tiles[b];
  if (y >= t.size_y || x >= t.size_x) return;

  int py = t.start_y + y;
  int px = t.start_x + x;
  size_t g = size_t(py) * nx + px;
  size_t n_pix = size_t(n0) * n1;
  const double* base = out_real + size_t(b) * 7 * n_pix;
  size_t tidx = size_t(lead + y) * n1 + (lead + x);

  float share = t.is_whole ? 1.0f : fminf(fmaxf(float(base[6 * n_pix + tidx]), 0.0f), 1.0f);
  out_cov[g] = share;

  bool inside = py >= half && py + half < ny && px >= half && px + half < nx;
  if (!inside) return;

  out_var[g] = float(base[2 * n_pix + tidx]);
  if (valid[g] > 0.0f) {
    out_seen[g] = float(base[0 * n_pix + tidx]);
    out_img[g] = float(base[1 * n_pix + tidx]);
  }
  if (double(share) < covered_min) return;

  const double* l0 = base + 4 * n_pix;
  const double* l1 = base + 5 * n_pix;
  double value = l0[tidx] + l1[tidx];
  double s0y = (l0[tidx + n1] - l0[tidx - n1]) * 0.5;
  double s0x = (l0[tidx + 1] - l0[tidx - 1]) * 0.5;
  double s1y = (l1[tidx + n1] - l1[tidx - n1]) * 0.5;
  double s1x = (l1[tidx + 1] - l1[tidx - 1]) * 0.5;
  double slopes = s0y * s0y + s0x * s0x + s1y * s1y + s1x * s1x;
  double noise = base[3 * n_pix + tidx];
  if (noise > 0.0) {
    out_flux[g] = float(value);
    out_err[g] = float(sqrt(noise));
    out_score[g] = float(value / sqrt(noise + moved * slopes));
  }
}

int32_t sfft_zogy(SfftGpu* gpu, const SfftZogy* z, float* image, float* variance, float* seen,
                  float* flux, float* error, float* score, float* covered) {
  if (!gpu || !z) {
    sfft_set_error("null GPU or ZOGY input");
    return 1;
  }
  cudaStream_t stream = sfft_gpu_stream(gpu);
  try {
    check_cuda(cudaSetDevice(sfft_gpu_device(gpu)));
    ZogyState*& st_ptr = sfft_zogy_state(gpu);
    if (!st_ptr) st_ptr = new ZogyState();
    ZogyState& st = *st_ptr;

    int ny = int(z->ny), nx = int(z->nx);
    size_t img_n = size_t(ny) * nx;
    int n0 = z->fft_n0, n1 = z->fft_n1;
    size_t n_pix = size_t(n0) * n1;
    size_t n_freq = size_t(n0) * (n1 / 2 + 1);

    float* d_out_img = st.out_img.of(img_n);
    float* d_out_var = st.out_var.of(img_n);
    float* d_out_seen = st.out_seen.of(img_n);
    float* d_out_flux = st.out_flux.of(img_n);
    float* d_out_err = st.out_err.of(img_n);
    float* d_out_score = st.out_score.of(img_n);
    float* d_out_cov = st.out_cov.of(img_n);

    constexpr int TB = 256;
    zogy_init_outputs<<<unsigned((img_n + TB - 1) / TB), TB, 0, stream>>>(
        img_n, d_out_img, d_out_var, d_out_seen, d_out_flux, d_out_err, d_out_score, d_out_cov);
    check_cuda(cudaGetLastError());

    std::vector<SfftZogyTile> active;
    active.reserve(size_t(z->n_tiles));
    int max_sy = 0, max_sx = 0;
    for (int i = 0; i < z->n_tiles; i++) {
      if (z->tiles[i].filter_idx >= 0) {
        active.push_back(z->tiles[i]);
        max_sy = std::max(max_sy, z->tiles[i].size_y);
        max_sx = std::max(max_sx, z->tiles[i].size_x);
      }
    }

    if (!active.empty() && z->n_filters > 0) {
      float* d_sci = st.in_sci.of(img_n);
      float* d_ref = st.in_ref.of(img_n);
      float* d_svar = st.in_svar.of(img_n);
      float* d_rvar = st.in_rvar.of(img_n);
      float* d_valid = st.in_valid.of(img_n);

      check_cuda(cudaMemcpyAsync(d_sci, z->science, img_n * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));
      check_cuda(cudaMemcpyAsync(d_ref, z->reference, img_n * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
      check_cuda(cudaMemcpyAsync(d_svar, z->science_var, img_n * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
      check_cuda(cudaMemcpyAsync(d_rvar, z->reference_var, img_n * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
      check_cuda(cudaMemcpyAsync(d_valid, z->valid, img_n * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));

      // Pack and transform all `n_filters` filter sets (9 real -> 9 complex spectra per set).
      int k_side = z->filters[0].k_side;
      int c_ny = z->filters[0].c_ny;
      int c_nx = z->filters[0].c_nx;
      size_t k_elems = size_t(k_side) * k_side;
      size_t c_elems = size_t(c_ny) * c_nx;
      size_t stride_in = 4 * k_elems + c_elems;
      std::vector<double> h_packed(size_t(z->n_filters) * stride_in);
      for (int f = 0; f < z->n_filters; f++) {
        const SfftZogyFilter& flt = z->filters[f];
        if (flt.k_side != k_side || flt.c_ny != c_ny || flt.c_nx != c_nx) {
          throw std::runtime_error("ZOGY filters must share kernel dimensions");
        }
        double* dst = h_packed.data() + size_t(f) * stride_in;
        std::memcpy(dst + 0 * k_elems, flt.diff0, k_elems * sizeof(double));
        std::memcpy(dst + 1 * k_elems, flt.diff1, k_elems * sizeof(double));
        std::memcpy(dst + 2 * k_elems, flt.flux0, k_elems * sizeof(double));
        std::memcpy(dst + 3 * k_elems, flt.flux1, k_elems * sizeof(double));
        std::memcpy(dst + 4 * k_elems, flt.cover, c_elems * sizeof(double));
      }
      double* d_packed = st.k_packed.of(h_packed.size());
      check_cuda(cudaMemcpyAsync(d_packed, h_packed.data(), h_packed.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));

      size_t total_k_grids = size_t(z->n_filters) * 9;
      double* d_k_real = st.k_real.of(total_k_grids * n_pix);
      Complex* d_k_spec = st.k_spec.of(total_k_grids * n_freq);
      check_cuda(cudaMemsetAsync(d_k_real, 0, total_k_grids * n_pix * sizeof(double), stream));
      zogy_scatter_kernels<<<unsigned((h_packed.size() + TB - 1) / TB), TB, 0, stream>>>(
          z->n_filters, k_side, c_ny, c_nx, n0, n1, d_packed, d_k_real);
      check_cuda(cudaGetLastError());

      cufftHandle k_plan = st.get_d2z(n0, n1, int(total_k_grids), stream);
      check_cufft(cufftExecD2Z(k_plan, d_k_real, d_k_spec));
      double inv_norm = 1.0 / double(n_pix);
      size_t total_k_freq = total_k_grids * n_freq;
      zogy_scale_spectra<<<unsigned((total_k_freq + TB - 1) / TB), TB, 0, stream>>>(
          total_k_freq, inv_norm, d_k_spec);
      check_cuda(cudaGetLastError());

      // Process active tiles in bounded batches so VRAM stays modest even on huge frames.
      int max_batch = n_pix <= (640u * 640u) ? 8 : 4;
      int batch_cap = std::min(int(active.size()), max_batch);
      double* d_in_real = st.in_real.of(size_t(batch_cap) * 5 * n_pix);
      Complex* d_in_spec = st.in_spec.of(size_t(batch_cap) * 5 * n_freq);
      Complex* d_out_spec = st.out_spec.of(size_t(batch_cap) * 7 * n_freq);
      double* d_out_real = st.out_real.of(size_t(batch_cap) * 7 * n_pix);
      SfftZogyTile* d_tiles = st.d_tiles.of(active.size());
      check_cuda(cudaMemcpyAsync(d_tiles, active.data(), active.size() * sizeof(SfftZogyTile),
                                 cudaMemcpyHostToDevice, stream));

      double moved = z->position_error * z->position_error;
      for (int off = 0; off < int(active.size()); off += batch_cap) {
        int blen = std::min(batch_cap, int(active.size()) - off);
        const SfftZogyTile* btiles = d_tiles + off;

        size_t pack_n = size_t(blen) * n_pix;
        zogy_pack_tiles<<<unsigned((pack_n + TB - 1) / TB), TB, 0, stream>>>(
            blen, btiles, ny, nx, n0, n1, z->lead, d_sci, d_ref, d_svar, d_rvar, d_valid,
            d_in_real);
        check_cuda(cudaGetLastError());

        cufftHandle d2z = st.get_d2z(n0, n1, blen * 5, stream);
        check_cufft(cufftExecD2Z(d2z, d_in_real, d_in_spec));

        size_t freq_n = size_t(blen) * n_freq;
        zogy_apply_filters<<<unsigned((freq_n + TB - 1) / TB), TB, 0, stream>>>(
            blen, btiles, n_freq, d_k_spec, d_in_spec, d_out_spec);
        check_cuda(cudaGetLastError());

        cufftHandle z2d = st.get_z2d(n0, n1, blen * 7, stream);
        check_cufft(cufftExecZ2D(z2d, d_out_spec, d_out_real));

        size_t fin_n = size_t(blen) * size_t(max_sy) * max_sx;
        zogy_finish_tiles<<<unsigned((fin_n + TB - 1) / TB), TB, 0, stream>>>(
            blen, btiles, ny, nx, z->half, n0, n1, z->lead, max_sy, max_sx, moved, z->covered_min,
            d_valid, d_out_real, d_out_img, d_out_var, d_out_seen, d_out_flux, d_out_err,
            d_out_score, d_out_cov);
        check_cuda(cudaGetLastError());
      }
    }

    check_cuda(cudaMemcpyAsync(image, d_out_img, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaMemcpyAsync(variance, d_out_var, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaMemcpyAsync(seen, d_out_seen, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaMemcpyAsync(flux, d_out_flux, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaMemcpyAsync(error, d_out_err, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaMemcpyAsync(score, d_out_score, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaMemcpyAsync(covered, d_out_cov, img_n * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaStreamSynchronize(stream));
    return 0;
  } catch (const std::exception& e) {
    sfft_set_error(e.what());
    cudaStreamSynchronize(stream);
    return 1;
  }
}
