//! [`subtract_pair`](crate::subtract_pair) on an NVIDIA GPU.
//!
//! The work on the images is done by `libsfft_cuda.so`, which `cuda/Makefile`
//! builds. It is looked for when the program runs, at the path in
//! `SFFT_CUDA_LIBRARY` or else where the system keeps its libraries, so that
//! one build serves machines with and without a GPU.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::null;
use std::sync::OnceLock;

use libloading::Library;
use ndarray::{Array2, ArrayView2, CowArray, Ix2};
use rayon::prelude::*;

use crate::align::{Interpolation, Mapping};
use crate::basis::Term;
use crate::decorrelate::{Decorrelation, NoisePart, check_kernel, compose};
use crate::fourier::{even_fast_size, fast_size};
use crate::pair::{REPEATS, SOURCE_SHARE, Search, UNUSUAL, check_pair, psfs, settled};
use crate::system::{System, WeightedNormal};
use crate::zogy::{finish_zogy, prepare_zogy};
use crate::{Changes, Error, Exposure, Model, PairDifference, Solution, Zogy, ZogyDifference};

/// The grid on which the PSFs of a difference are worked out.
const PSF_GRID: (usize, usize) = (512, 512);

// The types and functions of cuda/sfft.h.

#[repr(C)]
struct RawExposure {
    image: *const f32,
    variance: *const f32,
    sources: *const bool,
    sky_sigma: f64,
    ny: i64,
    nx: i64,
}

#[repr(C)]
struct RawKernel {
    values: *const f64,
    ny: i64,
    nx: i64,
}

#[repr(C)]
struct RawTerms {
    y: *const f64,
    x: *const f64,
    n: i64,
}

#[repr(C)]
struct RawMatch {
    science: RawExposure,
    reference: RawExposure,
    lattice: *const [f64; 2],
    lattice_shape: [i64; 2],
    lanczos: i32,
    source_share: f64,
    science_psf: RawKernel,
    reference_psf: RawKernel,
    half_width: i64,
    planes: RawTerms,
    n_kernel: i64,
    scaling: *const i64,
    n_scaling: i64,
    background: RawTerms,
    grid: [i64; 2],
}

#[repr(C)]
struct RawChanges {
    kernels: *const f64,
    background: *const f64,
    taper: *const f64,
    n_taper: i64,
    variances: [f64; 2],
    share: f64,
    unusual: f64,
    reach: i64,
    usable: i64,
    settled: i64,
}

#[repr(C)]
struct RawSubtract {
    kernels: *const f64,
    background: *const f64,
    sigma: [f64; 2],
    noise: [RawKernel; 2],
    grid: [i64; 2],
}

#[repr(C)]
struct RawZogyTile {
    start_y: i32,
    start_x: i32,
    size_y: i32,
    size_x: i32,
    filter_idx: i32,
    is_whole: i32,
}

#[repr(C)]
struct RawZogyFilter {
    diff0: *const f64,
    diff1: *const f64,
    flux0: *const f64,
    flux1: *const f64,
    cover: *const f64,
    k_side: i32,
    c_ny: i32,
    c_nx: i32,
}

#[repr(C)]
struct RawZogy {
    science: *const f32,
    reference: *const f32,
    science_var: *const f32,
    reference_var: *const f32,
    valid: *const f32,
    ny: i64,
    nx: i64,
    half: i32,
    fft_n0: i32,
    fft_n1: i32,
    lead: i32,
    position_error: f64,
    covered_min: f64,
    filters: *const RawZogyFilter,
    n_filters: i32,
    tiles: *const RawZogyTile,
    n_tiles: i32,
}

type ZogyFn = unsafe extern "C" fn(
    *mut c_void,
    *const RawZogy,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
) -> i32;

/// One pixel sample of an undersampled scene tile, laid out to match `SfftSceneSample`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SceneSample {
    pub y: u8,
    pub x: u8,
    pub img_idx: u8,
    pub pad: u8,
    pub part_y: f32,
    pub part_x: f32,
    pub value: f32,
    pub variance: f32,
    pub weight: f32,
    pub share: f32,
}

/// Per-tile metadata for a GPU scene batch, laid out to match `SfftSceneTile`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SceneTile {
    pub sample_offset: i32,
    pub sample_count: i32,
    pub h: i32,
    pub w: i32,
    pub hold: f32,
    pub typical: f32,
}

/// Scalar parameters for solving a batch of undersampled scene tiles on the GPU.
#[derive(Clone, Copy)]
pub struct SceneParams {
    pub likeness: [f32; 15],
    pub dark: f32,
    pub clip: f32,
    pub inexact: f32,
    pub iterations: usize,
}

/// Host output buffers for a GPU scene batch.
pub struct SceneOutput<'a> {
    pub light: &'a mut [f32],
    pub depth: &'a mut [f32],
    pub weight: &'a mut [f32],
    pub misfit: &'a mut [f32],
    pub outlier_flags: &'a mut [u8],
}

#[repr(C)]
struct RawSceneBatch {
    samples: *const SceneSample,
    total_samples: i64,
    row_offsets: *const i32,
    tiles: *const SceneTile,
    n_tiles: i32,
    likeness: [f32; 15],
    dark: f32,
    clip: f32,
    inexact: f32,
    iterations: i32,
}

type SceneBatchFn = unsafe extern "C" fn(
    *mut c_void,
    *const RawSceneBatch,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
) -> i32;

struct Functions {
    device_count: unsafe extern "C" fn() -> i32,
    open: unsafe extern "C" fn(i32) -> *mut c_void,
    close: unsafe extern "C" fn(*mut c_void),
    error: unsafe extern "C" fn() -> *const c_char,
    fit: unsafe extern "C" fn(*mut c_void, *const RawMatch, *mut f64, *mut i64) -> i32,
    refit: unsafe extern "C" fn(
        *mut c_void,
        *const RawMatch,
        *const RawChanges,
        *mut f64,
        *mut i64,
    ) -> i32,
    matched: unsafe extern "C" fn(*mut c_void, *mut f64, *mut f64, *mut bool) -> i32,
    subtract:
        unsafe extern "C" fn(*mut c_void, *const RawSubtract, *mut f32, *mut f32, *mut f32) -> i32,
    zogy: ZogyFn,
    scene_batch: SceneBatchFn,
}

impl Functions {
    fn load() -> Result<Functions, libloading::Error> {
        let path = std::env::var_os("SFFT_CUDA_LIBRARY");
        let path = path.unwrap_or_else(|| "libsfft_cuda.so".into());
        // SAFETY: the library has the functions of cuda/sfft.h, and stays loaded
        // for as long as the program runs.
        unsafe {
            let library: &'static Library = Box::leak(Box::new(Library::new(path)?));
            Ok(Functions {
                device_count: *library.get(b"sfft_device_count\0")?,
                open: *library.get(b"sfft_open\0")?,
                close: *library.get(b"sfft_close\0")?,
                error: *library.get(b"sfft_error\0")?,
                fit: *library.get(b"sfft_match\0")?,
                refit: *library.get(b"sfft_refit\0")?,
                matched: *library.get(b"sfft_matched\0")?,
                subtract: *library.get(b"sfft_subtract\0")?,
                zogy: *library.get(b"sfft_zogy\0")?,
                scene_batch: *library.get(b"sfft_scene_batch\0")?,
            })
        }
    }

    fn get() -> Result<&'static Functions, Error> {
        static FUNCTIONS: OnceLock<Result<Functions, String>> = OnceLock::new();
        let functions = FUNCTIONS.get_or_init(|| Functions::load().map_err(|e| e.to_string()));
        functions.as_ref().map_err(|e| Error::Gpu(e.clone()))
    }

    fn last_error(&self) -> Error {
        // SAFETY: the library keeps the message until its next one in this thread.
        let message = unsafe { CStr::from_ptr((self.error)()) };
        Error::Gpu(message.to_string_lossy().into_owned())
    }

    fn check(&self, status: i32) -> Result<(), Error> {
        if status == 0 {
            Ok(())
        } else {
            Err(self.last_error())
        }
    }
}

/// The number of GPUs that can be used; zero without the library or a driver.
pub fn device_count() -> usize {
    // SAFETY: the function has no requirements.
    Functions::get().map_or(0, |f| unsafe { (f.device_count)() }.max(0) as usize)
}

/// A GPU, with memory and transforms that are kept from one pair to the next.
///
/// Several threads can share a GPU if each has a `Gpu` of its own, which keeps
/// it busy while images are read and sent.
pub struct Gpu {
    functions: &'static Functions,
    state: *mut c_void,
}

// SAFETY: the library selects the GPU in each call, whatever the thread.
unsafe impl Send for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: `state` came from `open` and is not used again.
        unsafe { (self.functions.close)(self.state) }
    }
}

impl Gpu {
    /// The GPU of this number, from zero.
    pub fn new(device: usize) -> Result<Gpu, Error> {
        let functions = Functions::get()?;
        // SAFETY: any number is allowed.
        let state = unsafe { (functions.open)(i32::try_from(device).unwrap_or(i32::MAX)) };
        if state.is_null() {
            return Err(functions.last_error());
        }
        Ok(Gpu { functions, state })
    }

    /// [`subtract_pair`](crate::subtract_pair), with the same result but for
    /// rounding errors.
    pub fn subtract_pair(
        &mut self,
        model: &Model,
        science: &Exposure<f32>,
        reference: &Exposure<f32>,
        to_reference: Option<&Mapping>,
        interpolation: Interpolation,
        changes: Option<&Changes>,
    ) -> Result<PairDifference<f32>, Error> {
        let (ny, nx) = science.image.dim();
        let shape = [ny, nx];
        model.check(shape)?;
        check_pair(science, reference, to_reference)?;
        let [science_psf, reference_psf] = psfs(science, reference, to_reference, interpolation);
        check_kernel(science_psf.view(), shape)?;
        check_kernel(reference_psf.view(), shape)?;

        let small = shape.map(|n| fast_size(n + 2 * model.half_width));
        let system = System::new(model, shape, small);
        let n = system.unknowns.len();
        let (planes, background) = (Terms::new(&system.planes), Terms::new(&system.background));
        let scaling: Vec<i64> = system.scaling.iter().map(|s| *s as i64).collect();
        let (science_, reference_) = (Contiguous::new(science), Contiguous::new(reference));
        let grid = |padding: usize| shape.map(|n| even_fast_size(n + padding) as i64);
        let widest = science_psf.nrows().max(science_psf.ncols());
        let widest = widest.max(reference_psf.nrows()).max(reference_psf.ncols());
        let input = RawMatch {
            science: science_.raw(),
            reference: reference_.raw(),
            lattice: to_reference.map_or(null(), |m| m.lattice.as_ptr()),
            lattice_shape: to_reference.map_or([0; 2], |m| {
                [m.lattice.nrows() as i64, m.lattice.ncols() as i64]
            }),
            lanczos: i32::from(interpolation == Interpolation::Lanczos3),
            source_share: SOURCE_SHARE,
            science_psf: raw_kernel(&science_psf),
            reference_psf: raw_kernel(&reference_psf),
            half_width: model.half_width as i64,
            planes: planes.raw(),
            n_kernel: system.unknowns.kernel as i64,
            scaling: scaling.as_ptr(),
            n_scaling: scaling.len() as i64,
            background: background.raw(),
            grid: grid(Decorrelation::least_padding().max(widest / 2)),
        };
        let mut sums = vec![0.0; (n + 1) * (n + 1)];
        let mut fitted = 0;
        // SAFETY: every pointer is to as many values as the shapes beside it say,
        // and all of them outlive the call.
        self.functions.check(unsafe {
            (self.functions.fit)(self.state, &input, sums.as_mut_ptr(), &mut fitted)
        })?;
        let mut solution = self.solution(model, &system, shape, &sums, fitted)?;
        let usable = fitted;

        let center = shape.map(|n| (n as f64 - 1.0) / 2.0);
        let kernels = |solution: &Solution| -> (Vec<f64>, Array2<f64>) {
            let kernels = system.kernels(&solution.unknowns);
            let at_center = compose(science_psf.view(), solution.kernel_at(center).view());
            (
                kernels.iter().flatten().copied().collect(),
                at_center.as_standard_layout().into_owned(),
            )
        };
        let first_background = n - system.background.len();
        let search = changes.map(|c| Search::new(c, &science_psf, &reference_psf));
        let rounds = search.iter().flat_map(|search| [search; REPEATS]);
        for (round, search) in rounds.enumerate() {
            let (kernels, reference_kernel) = kernels(&solution);
            let changes = RawChanges {
                kernels: kernels.as_ptr(),
                background: solution.unknowns[first_background..].as_ptr(),
                taper: search.taper.as_ptr(),
                n_taper: search.taper.len() as i64,
                variances: search.variances(&reference_psf, &reference_kernel),
                share: search.share,
                unusual: UNUSUAL,
                reach: search.reach as i64,
                usable,
                settled: settled(round, usable as usize) as i64,
            };
            let mut again = 0;
            // SAFETY: as above.
            self.functions.check(unsafe {
                (self.functions.refit)(self.state, &input, &changes, sums.as_mut_ptr(), &mut again)
            })?;
            if again < 0 {
                break;
            }
            fitted = again;
            solution = self.solution(model, &system, shape, &sums, fitted)?;
        }

        let (kernels, reference_kernel) = kernels(&solution);
        let parts = [
            (science.sky_sigma, &reference_psf),
            (reference.sky_sigma, &reference_kernel),
        ];
        let noise = parts.map(|(sigma, kernel)| NoisePart {
            sigma,
            kernel: Some(kernel.view()),
        });
        let input = RawSubtract {
            kernels: kernels.as_ptr(),
            background: solution.unknowns[first_background..].as_ptr(),
            sigma: parts.map(|p| p.0),
            noise: parts.map(|p| raw_kernel(p.1)),
            grid: grid(Decorrelation::padding(&noise)?),
        };
        let [mut image, mut variance, mut science] =
            std::array::from_fn(|_| prefaulted_zeros(ny, nx));
        // SAFETY: as above; the images have the shape of the last match.
        self.functions.check(unsafe {
            (self.functions.subtract)(
                self.state,
                &input,
                image.as_mut_ptr(),
                variance.as_mut_ptr(),
                science.as_mut_ptr(),
            )
        })?;
        let decorrelation = Decorrelation::periodic(PSF_GRID, &noise)?;
        decorrelation.complete_variance(&mut variance);
        Ok(PairDifference {
            image,
            variance,
            science,
            fitted: fitted as usize,
            changed: (usable - fitted) as usize,
            decorrelation,
            solution,
            reference_psf,
        })
    }

    /// The solution from the sums over the `fitted` pixels of the last fit.
    fn solution(
        &mut self,
        model: &Model,
        system: &System,
        shape: [usize; 2],
        sums: &[f64],
        fitted: i64,
    ) -> Result<Solution, Error> {
        if fitted == 0 {
            return Err(Error::Weights);
        }
        let sums = WeightedNormal::new(sums, system.unknowns.len(), true);
        match model.fit_sums(system, shape, sums, fitted as f64)? {
            Some(solution) => Ok(solution),
            None => self.fit_on_cpu(model, (shape[0], shape[1])),
        }
    }

    /// The fit for a system that is nearly singular, which takes many products
    /// with images.
    fn fit_on_cpu(&mut self, model: &Model, shape: (usize, usize)) -> Result<Solution, Error> {
        let mut reference = Array2::<f64>::zeros(shape);
        let mut science = Array2::<f64>::zeros(shape);
        let mut fitted = Array2::from_elem(shape, false);
        // SAFETY: the images have the shape of the last match.
        self.functions.check(unsafe {
            (self.functions.matched)(
                self.state,
                reference.as_mut_ptr(),
                science.as_mut_ptr(),
                fitted.as_mut_ptr(),
            )
        })?;
        let weights = fitted.mapv(|fit| f32::from(u8::from(fit)));
        model.fit_from_sample(reference.view(), science.view(), weights.view(), None, None)
    }

    /// [`subtract_zogy`](crate::subtract_zogy) on the GPU, with the same result up to
    /// floating-point rounding.
    pub fn subtract_zogy(
        &mut self,
        settings: &Zogy,
        science: &Exposure<f32>,
        reference: &Exposure<f32>,
        to_reference: Option<&Mapping>,
        interpolation: Interpolation,
    ) -> Result<ZogyDifference<f32>, Error> {
        let prepared = prepare_zogy(settings, science, reference, to_reference, interpolation)?;
        let (ny, nx) = prepared.shape;
        let sci = contiguous(prepared.science.view());
        let ref_img = contiguous(prepared.reference.view());
        let svar = contiguous(prepared.science_var.view());
        let rvar = contiguous(prepared.reference_var.view());
        let valid = contiguous(prepared.valid.view());

        let raw_filters: Vec<RawZogyFilter> = prepared
            .filters
            .iter()
            .map(|f| RawZogyFilter {
                diff0: f.kernels[0].as_slice().expect("contiguous kernel").as_ptr(),
                diff1: f.kernels[1].as_slice().expect("contiguous kernel").as_ptr(),
                flux0: f.flux[0].as_slice().expect("contiguous kernel").as_ptr(),
                flux1: f.flux[1].as_slice().expect("contiguous kernel").as_ptr(),
                cover: f.cover.as_slice().expect("contiguous cover").as_ptr(),
                k_side: f.kernels[0].nrows() as i32,
                c_ny: f.cover.nrows() as i32,
                c_nx: f.cover.ncols() as i32,
            })
            .collect();
        let raw_tiles: Vec<RawZogyTile> = prepared
            .tiles
            .iter()
            .map(|t| RawZogyTile {
                start_y: t.start[0] as i32,
                start_x: t.start[1] as i32,
                size_y: t.size.0 as i32,
                size_x: t.size.1 as i32,
                filter_idx: t.filter_idx.map_or(-1, |i| i as i32),
                is_whole: i32::from(t.is_whole),
            })
            .collect();

        let input = RawZogy {
            science: sci.as_ptr(),
            reference: ref_img.as_ptr(),
            science_var: svar.as_ptr(),
            reference_var: rvar.as_ptr(),
            valid: valid.as_ptr(),
            ny: ny as i64,
            nx: nx as i64,
            half: prepared.half as i32,
            fft_n0: prepared.blocks.fft.n0 as i32,
            fft_n1: prepared.blocks.fft.n1 as i32,
            lead: prepared.blocks.lead() as i32,
            position_error: prepared.position_error,
            covered_min: prepared.covered_min,
            filters: if raw_filters.is_empty() {
                null()
            } else {
                raw_filters.as_ptr()
            },
            n_filters: raw_filters.len() as i32,
            tiles: if raw_tiles.is_empty() {
                null()
            } else {
                raw_tiles.as_ptr()
            },
            n_tiles: raw_tiles.len() as i32,
        };

        let [
            mut image,
            mut variance,
            mut seen,
            mut flux,
            mut error,
            mut score,
            mut covered,
        ] = std::array::from_fn(|_| prefaulted_zeros(ny, nx));

        // SAFETY: all input/output buffers match `(ny, nx)` and filter/tile counts, and
        // outlive the synchronous `sfft_zogy` call.
        self.functions.check(unsafe {
            (self.functions.zogy)(
                self.state,
                &input,
                image.as_mut_ptr(),
                variance.as_mut_ptr(),
                seen.as_mut_ptr(),
                flux.as_mut_ptr(),
                error.as_mut_ptr(),
                score.as_mut_ptr(),
                covered.as_mut_ptr(),
            )
        })?;
        Ok(finish_zogy(
            prepared, image, variance, seen, flux, error, score, covered,
        ))
    }

    /// Solves a batch of undersampled scene tiles deterministically on the GPU.
    pub fn solve_scene_batch(
        &mut self,
        samples: &[SceneSample],
        row_offsets: &[i32],
        tiles: &[SceneTile],
        params: &SceneParams,
        output: &mut SceneOutput<'_>,
    ) -> Result<(), Error> {
        let nt = tiles.len();
        if nt == 0 {
            return Ok(());
        }
        const ROW_BUCKETS: usize = 152;
        const LIGHT_TILE: usize = 128 * 128;
        const PIX_TILE: usize = 64 * 64;
        assert_eq!(row_offsets.len(), nt * (ROW_BUCKETS + 1));
        assert!(output.light.len() >= nt * LIGHT_TILE);
        assert!(output.depth.len() >= nt * PIX_TILE);
        assert!(output.weight.len() >= nt * PIX_TILE);
        assert!(output.misfit.len() >= nt * PIX_TILE);
        assert!(output.outlier_flags.len() >= samples.len());

        let batch = RawSceneBatch {
            samples: if samples.is_empty() {
                null()
            } else {
                samples.as_ptr()
            },
            total_samples: samples.len() as i64,
            row_offsets: row_offsets.as_ptr(),
            tiles: tiles.as_ptr(),
            n_tiles: nt as i32,
            likeness: params.likeness,
            dark: params.dark,
            clip: params.clip,
            inexact: params.inexact,
            iterations: params.iterations as i32,
        };
        // SAFETY: all slices match the counts checked above and outlive the synchronous call.
        self.functions.check(unsafe {
            (self.functions.scene_batch)(
                self.state,
                &batch,
                output.light.as_mut_ptr(),
                output.depth.as_mut_ptr(),
                output.weight.as_mut_ptr(),
                output.misfit.as_mut_ptr(),
                output.outlier_flags.as_mut_ptr(),
            )
        })
    }
}

/// Allocates a zeroed `(ny, nx)` image with its virtual pages faulted in parallel across CPU
/// cores so synchronous device-to-host copies run at memory bandwidth instead of serial page-fault
/// speed.
fn prefaulted_zeros(ny: usize, nx: usize) -> Array2<f32> {
    let mut buf = vec![0.0f32; ny * nx];
    buf.par_chunks_mut(1024)
        .for_each(|c| c[0] = std::hint::black_box(0.0));
    Array2::from_shape_vec((ny, nx), buf).expect("buffer matches shape")
}

/// An exposure whose images are stored row by row without gaps.
struct Contiguous<'a> {
    image: CowArray<'a, f32, Ix2>,
    variance: CowArray<'a, f32, Ix2>,
    sources: CowArray<'a, bool, Ix2>,
    sky_sigma: f64,
}

fn contiguous<T: Clone>(image: ArrayView2<'_, T>) -> CowArray<'_, T, Ix2> {
    if image.is_standard_layout() {
        image.into()
    } else {
        image.as_standard_layout().into_owned().into()
    }
}

impl<'a> Contiguous<'a> {
    fn new(exposure: &Exposure<'a, f32>) -> Self {
        Contiguous {
            image: contiguous(exposure.image),
            variance: contiguous(exposure.variance),
            sources: contiguous(exposure.sources),
            sky_sigma: exposure.sky_sigma,
        }
    }

    fn raw(&self) -> RawExposure {
        RawExposure {
            image: self.image.as_ptr(),
            variance: self.variance.as_ptr(),
            sources: self.sources.as_ptr(),
            sky_sigma: self.sky_sigma,
            ny: self.image.nrows() as i64,
            nx: self.image.ncols() as i64,
        }
    }
}

/// The factors of several terms along each axis, one term after the other.
struct Terms {
    y: Vec<f64>,
    x: Vec<f64>,
    n: usize,
}

impl Terms {
    fn new(terms: &[Term]) -> Terms {
        Terms {
            y: terms.iter().flat_map(|t| &t.y).copied().collect(),
            x: terms.iter().flat_map(|t| &t.x).copied().collect(),
            n: terms.len(),
        }
    }

    fn raw(&self) -> RawTerms {
        RawTerms {
            y: self.y.as_ptr(),
            x: self.x.as_ptr(),
            n: self.n as i64,
        }
    }
}

/// The kernel must be stored row by row.
fn raw_kernel(kernel: &Array2<f64>) -> RawKernel {
    RawKernel {
        values: kernel.as_ptr(),
        ny: kernel.nrows() as i64,
        nx: kernel.ncols() as i64,
    }
}
