# sfft_rs

The Python interface of [sfft-rs](https://github.com/boom-astro/sfft-rs): image subtraction with SFFT, on CPUs or NVIDIA GPUs.

```python
import sfft_rs

sources = sfft_rs.find_sources(image, sky_sigma, psf, saturation=50000)
science = sfft_rs.Exposure(image, variance, psf, sky_sigma, sources, header)
reference = sfft_rs.Exposure(...)
difference = sfft_rs.subtract(science, reference, half_width=1, kernel_degree=2)

difference.image  # NaN where there is no value
difference.variance
difference.psf(psf)  # the PSF of a transient in the difference
```

`find_sources` chooses the pixels for the fit. It leaves out saturated stars, and with `exclude` the sources at given positions, such as all stars for a fit to galaxies alone.

`subtract` repeats the fit without the sources that changed, so that a supernova on a galaxy keeps its light; `difference.changed` counts the pixels left out. `change_sigma` and `change_share` set what counts as a change, and `change_sigma=None` turns this off. For images with stars about two pixels wide, such as ZTF's, use `half_width=2`.

A GPU is used if there is one. `sfft_rs.set_device("cpu")` or `"gpu"` changes that for every call, and `subtract(..., device="gpu:1")` for one. `subtract` lets other Python threads run, so that a few threads can keep a GPU busy while they read images.

## Installing

The container `ghcr.io/boom-astro/sfft-rs-gpu` has everything: `docker run --gpus all`, or `apptainer exec --nv`.

`pip install ./python` in a checkout of sfft-rs needs Rust. For GPUs, first run `make -C cuda` with the CUDA toolkit and copy `cuda/libsfft_cuda.so` to `python/python/sfft_rs/`, or give its path in `SFFT_CUDA_LIBRARY`.
