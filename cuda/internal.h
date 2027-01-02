#ifndef SFFT_INTERNAL_H_
#define SFFT_INTERNAL_H_

#include <cuda_runtime.h>

#include "sfft.h"

struct ZogyState;

int sfft_gpu_device(const SfftGpu* gpu);
cudaStream_t sfft_gpu_stream(const SfftGpu* gpu);
void sfft_set_error(const char* message);
ZogyState*& sfft_zogy_state(SfftGpu* gpu);
void zogy_state_destroy(ZogyState* state);

#endif
