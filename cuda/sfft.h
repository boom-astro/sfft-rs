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
// The convolved images and the fitted pixels of the last sfft_match.
SFFT_API int32_t sfft_matched(SfftGpu* gpu, double* reference, double* science, uint8_t* fitted);
// Subtracts the reference of the last sfft_match and decorrelates the noise.
SFFT_API int32_t sfft_subtract(SfftGpu* gpu, const SfftSubtract* subtract, float* image,
                               float* variance, float* science);

#endif
