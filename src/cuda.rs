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
use crate::{Changes, Error, Exposure, Model, PairDifference, Solution};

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
        let [mut image, mut variance, mut science] = std::array::from_fn(|_| {
            // Fault pages in parallel across CPU cores so the D2H staging copy hits RAM speed
            // rather than serial Linux minor page faults.
            let mut buf = vec![0.0f32; ny * nx];
            buf.par_chunks_mut(1024)
                .for_each(|c| c[0] = std::hint::black_box(0.0));
            Array2::from_shape_vec((ny, nx), buf).expect("buffer matches shape")
        });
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
