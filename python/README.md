# skydiff

The Python interface of [skydiff](https://github.com/boom-astro/skydiff): image subtraction with SFFT or ZOGY, on CPUs or NVIDIA GPUs.

```python
import skydiff

sources = skydiff.find_sources(image, sky_sigma, psf, saturation=50000)
science = skydiff.Exposure(image, variance, psf, sky_sigma, sources, header)
reference = skydiff.Exposure(...)
difference = skydiff.subtract(science, reference, half_width=1, kernel_degree=2)

difference.image  # NaN where there is no value
difference.variance
difference.psf(psf)  # the PSF of a transient in the difference
```

`find_sources` chooses the pixels for the fit. It leaves out saturated stars, and with `exclude` the sources at given positions, such as all stars for a fit to galaxies alone.

`subtract` repeats the fit without the sources that changed, so that a supernova on a galaxy keeps its light; `difference.changed` counts the pixels left out. `change_sigma` and `change_share` set what counts as a change, and `change_sigma=None` turns this off. For images with stars about two pixels wide, such as ZTF's, use `half_width=2`.

A GPU is used if there is one. `skydiff.set_device("cpu")` or `"gpu"` changes that for every call, and `subtract(..., device="gpu:1")` for one. `subtract` lets other Python threads run, so that a few threads can keep a GPU busy while they read images.

## ZOGY

`subtract_zogy` is the method of Zackay, Ofek & Gal-Yam (2016). It fits no kernel, and needs accurate PSFs: when they are 5% too wide, bright sources keep about 5% of their light.

```python
d = skydiff.subtract_zogy(science, reference)
d.scale, d.background, d.shift  # fitted, unless given as a skydiff.Calibration
d.corrected_score  # the image in which to look for transients, in units of its noise
d.flux_at(y, x)  # the flux and its error, in science counts
d.covered  # the part of a source's light that would be on pixels with a value

skydiff.find_transients(d, psf)  # also works with this difference
```

`psfs` takes PSFs that vary over the images, as a grid of stamps for each.

## A reference from another telescope

A deeper survey with finer pixels makes a good reference, such as the DECam coadds of the [Legacy Surveys](https://www.legacysurvey.org/dr10/) for a camera with pixels of 1". `mosaic` puts its tiles on the pixels of the science image:

```python
import numpy as np
from astropy.io import fits


def tiles():
    for name in names:  # of the bricks that touch the image
        image, header = fits.getdata(f"legacysurvey-{name}-image-g.fits.fz", header=True)
        weight = fits.getdata(f"legacysurvey-{name}-invvar-g.fits.fz")
        weight = np.where(weight > 0, weight, np.nan)
        yield np.where(weight > 0, image, np.nan), 1 / weight, header


image, variance = skydiff.mosaic(tiles(), science.header, science.image.shape)
sky_sigma = np.sqrt(np.nanmedian(variance))
```

The reference then has the pixels of the science image. Subtract what sky is left and measure its PSF, which `mosaic` made wider. The files hold fluxes for a zero point of 22.5, and so does the mosaic. Stars that moved between the two surveys, and very red ones, for which the filters differ, leave light in the difference.

## Images with few sources

With a few dozen sources or fewer, as in small fields away from the Milky Way, one that changed can pull the fit even though it is repeated. A transient on a galaxy a few times brighter than itself then loses light. When the position is known, leave it out, and compare with a fit that has it:

```python
known = skydiff.find_sources(image, sky_sigma, psf, exclude=[(y, x)])
difference = skydiff.subtract(
    skydiff.Exposure(image, variance, psf, sky_sigma, known, header), reference
)
other = skydiff.subtract(
    skydiff.Exposure(image, variance, psf, sky_sigma, sources, header), reference
)
```

The fit uses the pixels that are sources in both images, so it is enough to leave the target out of one. If the flux at the target differs between the two by more than three times its error, trust neither without a look: without the galaxy in the fit, some of its light can stay.

The variance takes the noise as independent from pixel to pixel. In images that were resampled before, such as stacks, the scatter of blank sky was 1.1 to 1.6 times the error that follows from it, so measure the noise on the difference.

## Transients, stacks and checks

```python
found = skydiff.find_transients(difference, psf, threshold=5)
found[found["like_a_star"]]  # y, x, flux, error and misfit of each

# What the images of the pair show there: cosmic rays, and holes that leave light.
doubts = skydiff.check_transients(found, science, reference)
found[found["like_a_star"] & ~doubts["hole"] & ~doubts["cosmic_ray"]]

layers = [skydiff.Layer(d, psf, header) for d, psf, header in nights]
stack = skydiff.Stack(layers)
stack.flux, stack.error, stack.used
stack.find_transients()

difference.residual(sources)  # below 0.1 if the subtraction worked
difference.residuals(sources, parts=4)  # the same for 4 by 4 parts of the image
```

A subtraction can fail in one part of the image alone, which shows in the highest of `residuals`. A part whose bright sources have fewer than 200 pixels has NaN there. `find_cosmic_rays` gives the pixels of an image that cosmic rays hit; it is of little use where stars are less than about two pixels wide.

All differences of a stack need the same reference. `Layer` also takes a `scale`, for images with different zero points.

The errors of the package are `InputError`, `FitError` and `GpuError`, which are all `SkydiffError`s. `skydiff.batch` uses them to work through many images with a log: a run that was stopped goes on where it was, does not repeat images that cannot work, and tries the others again.

```python
import numpy as np
from skydiff import batch


def work(name):
    ...  # read the images, subtract, save
    if np.nanmax(difference.residuals(sources)) > 0.2:
        raise skydiff.SkydiffError("the images do not match")
    return {"found": len(found)}


batch.run(work, names, "log.jsonl", workers=4)
```

## Installing

The container `ghcr.io/boom-astro/skydiff-gpu` has everything: `docker run --gpus all`, or `apptainer exec --nv`.

`pip install ./python` in a checkout of skydiff needs Rust. On a cluster without it, conda has what a wheel takes, and the wheel then works with any Python from 3.10 on:

```bash
conda create -p ./rust -c conda-forge python=3.11 rust maturin c-compiler
conda activate ./rust
cd skydiff/python && maturin build --release --out ../wheels
```

For GPUs, first run `make -C cuda` with the CUDA toolkit and copy `cuda/libsfft_cuda.so` to `python/python/skydiff/`, or give its path in `SFFT_CUDA_LIBRARY`.

## Further documentation

- [Complete Python API reference](../docs/python-api.md)
- [Algorithms & architecture](../docs/algorithms.md)
- [Benchmarks & testing](../docs/benchmarks.md)
