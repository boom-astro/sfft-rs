# Benchmarks, Testing & Reproducibility

All measurements below reflect `main` after the Round 1–4 CPU, GPU, PSF, and scene-solver optimizations (through PR `#69`).

---

## 1. Roman WFI Full Alert Pipeline (`skydiff-alerts`)

Measured end-to-end on real Roman `4088 × 4088` SCAs (ASDF open, PSF fitting/deblending, `Scene::new`, subtraction, CNN scoring, and `.pack` write) on an AMD EPYC 7763 node with **8 threads per SCA**:

| Field Density | Wall Time / SCA (8T) | Full 18-SCA Exposure (64-core node, 8×8T) | Full 18-SCA Exposure (128-core node) |
|---|---:|---:|---:|
| **Sparse** (programs 1062 / 1009 / 1089) | **11.3 – 20.4 s** | **~26 – 46 s** | **~11 – 20 s** |
| **Galactic Bulge (crowded)** | **35.5 s** | **~80 s** | **~36 s** |
| **Large Magellanic Cloud (very crowded)** | **49.3 s** | **~111 s** | **~49 s** |

Peak memory is ~`3–4 GB` per SCA. Because Roman WFI cadence is ~`50–150 s` per 18-SCA exposure, a single 64–128 core CPU node keeps up with real time across sparse and crowded fields.

---

## 2. Core SFFT & ZOGY Image Subtraction (`skydiff`)

Compute time per detector for Lanczos-3 astrometric alignment, cross-convolution, SFFT kernel fit, change-rejected refit (`Changes`), and noise decorrelation (FITS disk I/O + decompression typically adds `0.1–0.3 s` per detector):

| Survey (Detector Size × Count) | NVIDIA A100 (4 workers) | NVIDIA A40 (4 workers) | EPYC 7763 CPU (16T / 1T) | Full Exposure (best single node) |
|---|---:|---:|---:|---:|
| **DECam** (`4094 × 2046` × 60 CCDs, `hw=1 deg=2`) | **~0.030 – 0.036 s** | **0.110 s** (`0.139 s` 1-stream) | **0.43 s** (16T) / **1.93 s** (1T) | **~2 s** (1 A100 or 64-core CPU) / **~6.6 s** (1 A40) |
| **ZTF** (`3072 × 3072` × 64 quads, `hw=2 deg=2`) | **~0.09 – 0.10 s** *(est.)* | **0.190 s** | **0.54 s** (16T) / **2.60 s** (1T) | **~3 s** (64-core CPU) / **~12 s** (1 A40) |
| **Roman SFFT only** (`4088²` × 18 SCAs, `hw=2 deg=0`) | **~0.13 – 0.14 s** | **0.218 s** (`0.289 s` 1-stream) | **~2 – 3 s** (16T) / **~8.5 s** (1T) | **~2.5 s** (1 A100) / **~3.9 s** (1 A40) |
| **JWST NIRCam** (`2048²` × 10 dets, `hw=2 deg=0`) | **~0.03 – 0.04 s** *(scaled)* | **~0.05 – 0.06 s** *(scaled)* | **~0.35 s** (16T) / **~1.5 s** (1T) | **~0.4 – 1.5 s** (all 10 detectors) |
| **ATLAS** (`1024²` cutout, `hw=2 deg=0`) | **~0.01 s** *(scaled)* | **~0.015 s** *(scaled)* | **~0.06 – 0.08 s** (10–16T) / **~0.35 s** (1T) | **<0.1 s / cutout** |

- **Apple M1 Max (10T CPU)** reference points: DECam `0.317 s` (SFFT) / `0.221–0.398 s` (ZOGY), ZTF `0.435 s` (SFFT).
- **GPU ZOGY** (`cuda/zogy.cu`, given calibration, aligned): DECam `4094 × 2046` takes **`0.077 s`** on NVIDIA H100 (`2.37×` vs 8T EPYC 9534 `0.184 s`) and **`0.163 s`** on NVIDIA A40 (`2.40×` vs 8T EPYC 7763 `0.391 s`); Roman `4088 × 4088` takes **`0.161 s`** on H100 (`1.75×` vs 8T) and **`0.274 s`** on A40 (`1.36×` vs 8T), with `max_diff ≤ 1.2e-7`.
- **GPU Undersampled `Scene::new`** (`cuda/scene.cu`, 16-ref Roman `4088 × 4088`, 4,096 tiles): **`7.0 – 7.9 s`** on NVIDIA A40 vs `9.8 s` on 8-core EPYC 7763 (including `1.8 s` CPU `clean()`), bit-exact repeatable across runs (`0.0` diff); set `SKYDIFF_DEVICE=cpu` to force CPU execution.
- **CPU ZOGY** on DECam `4094 × 2046` (1 EPYC core): `1.45 s` (given calibration) / `2.35 s` (fitted calibration).
- **Source & transient helpers**: `find_sources` takes `~0.04–0.14 s` (10–16T) and `find_transients` takes `~0.04 s`.

---

## 3. Running Tests & Verification

### Rust Workspace Tests
```bash
# Run all unit and integration tests across skydiff, forced-phot, and skydiff-alerts
cargo test --workspace --release

# Lint and formatting (matches CI)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```
The core `skydiff` suite validates every step against reference SFFT Python outputs and `astropy` WCS fixtures stored in `tests/data/`, plus end-to-end synthetic transient flux/noise recovery.

### CUDA Verification (on a machine with an NVIDIA GPU)
```bash
make -C cuda
SFFT_CUDA_LIBRARY=$PWD/cuda/libsfft_cuda.so cargo test --workspace --features cuda --release
```
Compares GPU SFFT, ZOGY, and undersampled `Scene::new` outputs against CPU and checks multi-stream and run-to-run repeatability.

### Python Tests
```bash
cd python
pip install -e . pytest   # or build wheel with maturin
pytest
```

---

## 4. Determinism & Reproducibility

`skydiff`, `forced-phot`, and `skydiff-alerts` are designed and tested to produce **bit-identical outputs across thread counts**:

- Parallel reductions in `Psf::from_stars` / `Psf::without_neighbours` (`phot/src/psf.rs`), `Scene::new` (`alerts/src/scene.rs`), SFFT normal-equation assembly (`src/solver.rs`), and GPU kernels (`cuda/sfft.cu`, `cuda/zogy.cu`, `cuda/scene.cu`) use fixed chunking and deterministic merge order independent of `RAYON_NUM_THREADS` (with no floating-point atomics).
- Unit tests (`from_stars_is_independent_of_thread_count`, `scene_is_identical_across_thread_counts`) explicitly assert byte-for-byte equality across varying Rayon pool sizes.
- Control thread count explicitly via `RAYON_NUM_THREADS=N` when running multiple workers per host.
