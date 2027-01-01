# skydiff

Astronomical image subtraction in Rust (with Python bindings and optional NVIDIA CUDA acceleration), plus end-to-end forced photometry and real-time alert generation.

`skydiff` implements the Saccadic Fast Fourier Transform (SFFT) algorithm of [Hu et al. (2022)](https://doi.org/10.3847/1538-4357/ac7394) and [ZOGY](https://doi.org/10.3847/0004-637X/830/1/27) (Zackay, Ofek & Gal-Yam 2016). For undersampled space telescopes, `skydiff-alerts` adds a 2× fine-grid B-spline reference solver, crowded-field PSF deblending, and a GBDT + CNN real/bogus classifier.

## Components & Survey Support

| Component | Purpose | Surveys | Guide |
|---|---|---|---|
| **Core library (`skydiff`)** | SFFT & ZOGY subtraction, astrometric alignment, mosaicking, noise decorrelation, stacking, transient extraction | Any 2D FITS/WCS image | [Algorithms & Architecture](algorithms.md) |
| **Python package (`skydiff`)** | NumPy/Astropy interface for SFFT, ZOGY, mosaicking, stacking, GPU execution, and resumable batch runs | Any NumPy/FITS image | [Python API](python-api.md) |
| **CUDA library (`cuda/`)** | Runtime-loaded `libsfft_cuda.so` for multi-stream GPU SFFT | Any 2D image | [Benchmarks & Testing](benchmarks.md) |
| **`forced-phot` / `roman-phot`** | Cutout-based forced-photometry light curves over line-delimited JSON | Roman WFI, JWST NIRCam, ZTF, DECam, ATLAS | [Protocol](forced-phot-protocol.md), [Surveys](surveys.md) |
| **`skydiff-alerts`** | MAST watcher, undersampled subtraction, SQLite object linking, stacking, RAPID/BOOM Avro + Kafka alerts | Roman WFI, JWST NIRCam, ZTF | [Operations](alerts-operations.md), [Alert Schema](alert-schema.md) |

## Quickstart

Requires **Rust ≥ 1.88** (plus `g++`, `make`, and `perl` when building `skydiff-alerts`).

```bash
# Build the Rust workspace (skydiff, forced-phot, and skydiff-alerts)
cargo build --release --workspace

# Optional: build the NVIDIA CUDA shared library
make -C cuda
export SFFT_CUDA_LIBRARY="$PWD/cuda/libsfft_cuda.so"

# Optional: install the Python package
pip install ./python
```

Pre-built CPU and GPU containers are published to GHCR (and synced to CVMFS for OSG):

```bash
docker run --rm ghcr.io/boom-astro/skydiff skydiff-alerts --help
docker run --rm --gpus all ghcr.io/boom-astro/skydiff-gpu python -c "import skydiff; print(skydiff.get_device())"
```

## Documentation Map

- **[Algorithms & Architecture](algorithms.md)** — SFFT, ZOGY, and the undersampled fine-grid `Scene` + crowded PSF + ML scoring + stacking pipeline.
- **[Supported Surveys](surveys.md)** — Roman WFI, JWST NIRCam, ZTF, DECam, and ATLAS file formats, masks, zero points, PSF handling, and adding new cameras.
- **[`skydiff-alerts` Operations & CLI](alerts-operations.md)** — Complete CLI reference, multi-node/HTCondor scaling, `store.sqlite` schema, and model training.
- **[Alert Schema & BOOM Format](alert-schema.md)** — RAPID v00.10 Kafka wire framing, schema `10` vs stack schema `1000010`, Roman vs JWST fields, and BOOM `--each` layout.
- **[`forced-phot` Protocol](forced-phot-protocol.md)** — Stdin/stdout JSON commands, `Aim` modes (`known`, `nucleus`), response fields, `left_out` reasons, and Rust library usage.
- **[Python API](python-api.md)** — Functions, result types, GPU device control, exceptions, and `skydiff.batch`.
- **[Benchmarks & Testing](benchmarks.md)** — CPU/GPU timings across all surveys, test suites, CUDA verification, and thread-count determinism.
