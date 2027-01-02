# Builds libsfft_cuda.so, which src/cuda.rs loads when the program runs. It holds
# cuFFT, so that a machine needs nothing but the NVIDIA driver to use it.

CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCHITECTURES ?= 60 70 75 80 90
newest = $(lastword $(ARCHITECTURES))
codes = $(foreach a,$(ARCHITECTURES),-gencode arch=compute_$(a),code=sm_$(a)) \
	-gencode arch=compute_$(newest),code=compute_$(newest)

libsfft_cuda.so: sfft.cu zogy.cu scene.cu sfft.h internal.h
	$(NVCC) -std=c++17 -O3 --extended-lambda $(codes) -Xcompiler -fPIC,-fvisibility=hidden,-Wall \
		-shared -o $@ sfft.cu zogy.cu scene.cu -lcufft_static_nocallback -lculibos

.PHONY: clean
clean:
	rm -f libsfft_cuda.so
