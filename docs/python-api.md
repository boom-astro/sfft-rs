# Python API Reference (`skydiff`)

The `skydiff` Python package exposes SFFT and ZOGY image subtraction, cross-survey mosaicking, difference stacking, transient extraction, quality diagnostics, and resumable batch processing on both CPUs and NVIDIA GPUs.

All NumPy arrays are converted to `float32` (`image`, `variance`), `float64` (`psf`), or `bool` (`sources`). Missing/masked pixels are represented as `np.nan`. `subtract` releases the Python GIL so multiple Python threads can feed one or more GPUs concurrently.

---

## Device Selection

| Function | Signature & Behavior |
|---|---|
| `device_count()` | Returns the number of visible CUDA GPUs (`0` if CPU-only or CUDA library unavailable). |
| `set_device(device)` | Set global default: `"cpu"`, `"gpu"`, `"gpu:1"`, or `None` (auto-detect GPU). |
| `get_device()` | Returns the active default device string (`"gpu"` if `device_count() > 0`, else `"cpu"`). |

The CUDA shared library (`libsfft_cuda.so`) is loaded automatically if placed beside `skydiff/__init__.py` or pointed to by `SFFT_CUDA_LIBRARY` (pre-configured in `ghcr.io/boom-astro/skydiff-gpu`).

---

## Core Data Classes

### `Exposure(image, variance, psf, sky_sigma, sources, header=None)`
Container for one background-subtracted image:

- `image`: 2D array (`float32`), `NaN` on bad/missing pixels.
- `variance`: 2D array (`float32`) of per-pixel variances.
- `psf`: 2D odd-sided array (`float64`), centered on the PSF peak.
- `sky_sigma`: `float`, 1σ blank-sky pixel noise.
- `sources`: 2D `bool` mask of pixels belonging to clean sources (see `find_sources`).
- `header`: FITS WCS header (`str` or `astropy.io.fits.Header`). Omit (`None`) on both exposures if they are already pixel-aligned; provide on both otherwise.

### `Calibration(scale, background=0.0, shift=(0.0, 0.0))`
Optional known photometric/astrometric calibration for `subtract_zogy`:

- `scale`: science counts per reference count.
- `background`: sky offset of science above scaled reference.
- `shift`: `(dy, dx)` pixel shift of the aligned reference relative to science.

### `Layer(difference, psf, header=None, scale=1.0)`
One difference image (`Difference` or `ZogyDifference`) entering a `Stack`, along with its science `psf`, optional FITS `header`, and multiplicative flux `scale`.

---

## Functions

### `find_sources(image, sky_sigma, psf, *, threshold=5.0, saturation=None, exclude=()) -> ndarray[bool]`
Builds the source pixel mask for `Exposure`. Smooths `image` with `psf`, selects pixels above `threshold * sky_sigma`, and removes sources containing pixels ≥ `saturation`, missing peaks, or centers near `(y, x)` rows in `exclude`.

### `find_cosmic_rays(image, variance, psf) -> ndarray[bool]`
Flags pixels sharper than the PSF allows (pre-convolution). Most effective when stars are ≥2 pixels wide.

### `mosaic(tiles, header, shape, *, smoothing=0.7) -> (image, variance)`
Combines an iterable/generator of finer-pixel `(image, variance, tile_header)` tuples onto the grid defined by `(header, shape)` using Gaussian weighting (`smoothing` in science pixels) so point-source flux is conserved.

### `subtract(science, reference, *, half_width=1, kernel_degree=2, scale_degree=0, background_degree=None, interpolation="lanczos", change_sigma=5.0, change_share=0.05, device=None) -> Difference`
Runs full SFFT alignment, cross-convolution, kernel fitting, optional change-rejected refit (`change_sigma=None` disables refit), and noise decorrelation.

- `interpolation`: `"lanczos"` (Lanczos-3, recommended for ground images) or `"bilinear"`.
- `device`: override global device for this call (`"cpu"`, `"gpu"`, `"gpu:0"`, etc.).

### `subtract_zogy(science, reference, *, calibration=None, position_error=0.03, part=512, psfs=(None, None), interpolation="lanczos", device=None) -> ZogyDifference`
Runs tiled ZOGY subtraction on a GPU if available or on CPU.

- `position_error`: per-axis astrometric uncertainty in pixels (enters `corrected_score`).
- `part`: tile side length in pixels for locally varying noise/PSF filters.
- `psfs`: `(science_psfs, reference_psfs)` where each entry is either `None` (use `Exposure.psf`) or a 4D `(rows, cols, side, side)` array of spatially varying PSF stamps.
- `device`: override global device for this call (`"cpu"`, `"gpu"`, `"gpu:0"`, etc.).

### `find_transients(difference, psf, *, threshold=5.0) -> structured ndarray`
Detects positive and negative point-source peaks in a single `Difference` or `ZogyDifference` above `threshold`σ. Returns a structured NumPy array with dtype `FOUND`:

- `y`, `x` (`float64`): sub-pixel coordinates (0 at center of first pixel).
- `flux`, `error` (`float64`): matched-filter flux and 1σ error in science counts.
- `misfit` (`float64`): fractional non-PSF residual (`~0` for stars, `~1` for cosmic rays/dipoles/trails).
- `like_a_star` (`bool`): `misfit < 0.3`.

### `check_transients(found, science, reference) -> structured ndarray`
Inspects the pre-subtraction images at every detection in `found`. Returns structured dtype `DOUBTS` with `hole` (`bool`, negative dip in the opposite image) and `cosmic_ray` (`bool`).

---

## Result Objects

### `Difference` (returned by `subtract`)
- **Attributes**: `image`, `variance`, `science` (`float32` 2D arrays), `fitted` (`int`), `changed` (`int`).
- **Methods**:
    - `psf(science_psf) -> ndarray[float64]`: effective PSF in the decorrelated difference.
    - `reference_share(science_psf) -> float`: fraction of flux variance coming from the reference.
    - `residual(sources) -> float | None`: global bright-source residual fraction (`< 0.1` good).
    - `residuals(sources, parts=4) -> ndarray[float64]`: `parts × parts` local residual grid.
    - `scale_at(y, x) -> float`, `background_at(y, x) -> float`, `kernel_at(y, x) -> ndarray[float64]`.

### `ZogyDifference` (returned by `subtract_zogy`)
- **Attributes**: `image`, `variance`, `science`, `flux`, `error`, `corrected_score`, `covered` (`float32` 2D arrays), `fitted` (`int`), `changed` (`int`), `scale` (`float`), `background` (`float`), `shift` (`(dy, dx)`).
- **Methods**:
    - `psf(science_psf, position=None) -> ndarray[float64]`
    - `reference_share(science_psf, position=None) -> float`
    - `flux_at(y, x) -> (flux, error) | None`
    - `score() -> ndarray[float32]` (uncorrected score $S$)
    - `residual(sources) -> float | None`, `residuals(sources, parts=4) -> ndarray[float64]`

### `Stack(layers, header=None, shape=None, clip=4.0)`
Combines multiple `Layer` objects sharing the same reference into inverse-variance-weighted `flux`, `error`, and `used` arrays (`clip=None` disables ≥3-layer outlier rejection). Call `stack.find_transients(threshold=5.0)` to extract transients across the stack.

---

## Exceptions (`skydiff.errors`)

- `SkydiffError` — base class for all package errors.
    - `InputError` — invalid shapes, WCS headers, or parameters.
    - `FitError` — singular matrix, insufficient weights, or non-convergence.
    - `GpuError` — CUDA runtime/device failure.

---

## Resumable Batch Runner (`skydiff.batch`)

```python
from skydiff import batch

counts = batch.run(work_fn, task_names, "run.jsonl", workers=4)
prior = batch.read("run.jsonl")
```

- Appends one JSON record per task (`task`, `seconds`, and either `result` or `error` + `message` + `again`).
- Non-GPU `SkydiffError` failures (`InputError`, `FitError`, or caller-raised `SkydiffError`) mark a task settled (`again: false`) so interrupted runs skip permanently unmatchable pairs.
- `GpuError` and all other Python exceptions (e.g. `OSError`) mark `again: true` so the next run retries them automatically.
