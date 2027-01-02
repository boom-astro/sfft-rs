// The steps of match_pair and MatchedPair::decorrelate (src/pair.rs) on a GPU,
// called from src/cuda.rs. The types there must match these.
#ifndef SFFT_H_
#define SFFT_H_

#include <stdint.h>

#define SFFT_API extern "C" __attribute__((visibility("default")))

// Images are stored row by row, with NaN in the pixels without a value.
struct SfftExposure {
  const float* image;
  const float* variance;
  const uint8_t* sources;
  double sky_sigma;
  int64_t ny, nx;
};

// Odd numbers of pixels a side, stored row by row.
struct SfftKernel {
  const double* values;
  int64_t ny, nx;
};

// Functions over the image, each a function of y times one of x: the values
// at every y of the first one, then of the second, and the same along x.
struct SfftTerms {
  const double* y;
  const double* x;
  int64_t n;
};

struct SfftMatch {
  SfftExposure science, reference;
  // A mapping's positions, or null when both images have the same pixels.
  const double* lattice;
  int64_t lattice_ny, lattice_nx;
  int32_t lanczos;
  double source_share;
  // Of unit sum, the reference's on the pixels of the science image.
  SfftKernel science_psf, reference_psf;
  int64_t half_width;
  // The kernel's terms come first. `scaling` holds the plane of each term of
  // the flux scale.
  SfftTerms planes;
  int64_t n_kernel;
  const int64_t* scaling;
  int64_t n_scaling;
  SfftTerms background;
  // Pixels of the transforms, with room for what a PSF spreads.
  int64_t grid[2];
};

struct SfftChanges {
  // One kernel for each plane, then the factors of the background's terms.
  const double* kernels;
  const double* background;
  // What to convolve the images with along both axes, of an odd length.
  const double* taper;
  int64_t n_taper;
  // A change is then a difference, less the usual one of bright sources, whose
  // square is more than the sum of these times the images' variances and of
  // `share` times the square of the science image. `share` is at least the
  // square of `unusual` times the usual scatter of bright sources.
  double variances[2];
  double share;
  double unusual;
  // The pixels around a change that go with it.
  int64_t reach;
  // The pixels of the first fit, of which at least half must stay.
  int64_t usable;
  // The change of the pixels for which another fit is not worth it.
  int64_t settled;
};

struct SfftSubtract {
  // One kernel for each plane, then the factors of the background's terms.
  const double* kernels;
  const double* background;
  // The noise of the science image and of the reference before they were
  // convolved, and what each was convolved with.
  double sigma[2];
  SfftKernel noise[2];
  int64_t grid[2];
};

struct SfftGpu;

SFFT_API int32_t sfft_device_count();
// Null on failure, for which sfft_error gives the reason. The functions below
// return 0 when they succeed.
SFFT_API SfftGpu* sfft_open(int32_t device);
SFFT_API void sfft_close(SfftGpu* gpu);
SFFT_API const char* sfft_error();

// Aligns, fills and convolves the images, chooses the pixels to fit and sums
// over them the products of every pair of the system's images, the science
// image last: the lower triangle, column by column.
SFFT_API int32_t sfft_match(SfftGpu* gpu, const SfftMatch* match, double* sums, int64_t* fitted);
// Leaves out of the fit what changes the solution so far shows, and sums over
// the other pixels of the last sfft_match, whose input it takes again. `fitted`
// is -1, without any sums, if those are about the pixels of the last fit or too few.
SFFT_API int32_t sfft_refit(SfftGpu* gpu, const SfftMatch* match, const SfftChanges* changes,
                            double* sums, int64_t* fitted);
// The convolved images and the pixels of the last fit.
SFFT_API int32_t sfft_matched(SfftGpu* gpu, double* reference, double* science, uint8_t* fitted);
// Subtracts the reference of the last sfft_match and decorrelates the noise.
SFFT_API int32_t sfft_subtract(SfftGpu* gpu, const SfftSubtract* subtract, float* image,
                               float* variance, float* science);

struct SfftZogyTile {
  int32_t start_y, start_x;
  int32_t size_y, size_x;
  int32_t filter_idx;
  int32_t is_whole;
};

struct SfftZogyFilter {
  const double* diff0;
  const double* diff1;
  const double* flux0;
  const double* flux1;
  const double* cover;
  int32_t k_side;
  int32_t c_ny, c_nx;
};

struct SfftZogy {
  const float* science;
  const float* reference;
  const float* science_var;
  const float* reference_var;
  const float* valid;
  int64_t ny, nx;
  int32_t half;
  int32_t fft_n0, fft_n1;
  int32_t lead;
  double position_error;
  double covered_min;
  const SfftZogyFilter* filters;
  int32_t n_filters;
  const SfftZogyTile* tiles;
  int32_t n_tiles;
};

// Runs tiled ZOGY filtering and output assembly on the GPU.
SFFT_API int32_t sfft_zogy(SfftGpu* gpu, const SfftZogy* zogy, float* image, float* variance,
                           float* seen, float* flux, float* error, float* score, float* covered);

struct SfftSceneSample {
  uint8_t y;
  uint8_t x;
  uint8_t img_idx;
  uint8_t pad;
  float part_y;
  float part_x;
  float value;
  float variance;
  float weight;
  float share;
};

struct SfftSceneTile {
  int32_t sample_offset;
  int32_t sample_count;
  int32_t h, w;
  float hold;
  float typical;
};

struct SfftSceneBatch {
  // Samples are pre-bucketed by `y` in `0..152` per tile, preserving sample order within each row.
  const SfftSceneSample* samples;
  int64_t total_samples;
  const int32_t* row_offsets;
  const SfftSceneTile* tiles;
  int32_t n_tiles;
  float likeness[15];
  float dark;
  float clip;
  float inexact;
  int32_t iterations;
};

// Solves a batch of undersampled Scene tiles deterministically on the GPU.
SFFT_API int32_t sfft_scene_batch(SfftGpu* gpu, const SfftSceneBatch* batch, float* out_light,
                                  float* out_depth, float* out_weight, float* out_misfit,
                                  uint8_t* outlier_flags);

#endif
