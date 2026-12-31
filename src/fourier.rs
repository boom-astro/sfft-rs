//! Two-dimensional transforms of real images. A spectrum is stored column by
//! column (`n1 / 2 + 1` columns of `n0` values), so that the second pass of a
//! transform runs over contiguous memory.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{
    Fft, FftPlanner,
    num_complex::{Complex32, Complex64},
};

use crate::Pixel;

pub(crate) type Spectrum = Vec<Complex64>;
pub(crate) type Spectrum32 = Vec<Complex32>;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ZERO32: Complex32 = Complex32::new(0.0, 0.0);
/// Columns or rows moved together when switching between the two orders.
const BLOCK: usize = 16;

struct Plans64 {
    real_fwd: HashMap<usize, Arc<dyn RealToComplex<f64>>>,
    real_inv: HashMap<usize, Arc<dyn ComplexToReal<f64>>>,
    cpx_fwd: HashMap<usize, Arc<dyn Fft<f64>>>,
    cpx_inv: HashMap<usize, Arc<dyn Fft<f64>>>,
    real_planner: RealFftPlanner<f64>,
    cpx_planner: FftPlanner<f64>,
}

fn plans_64() -> &'static Mutex<Plans64> {
    static CACHE: OnceLock<Mutex<Plans64>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(Plans64 {
            real_fwd: HashMap::new(),
            real_inv: HashMap::new(),
            cpx_fwd: HashMap::new(),
            cpx_inv: HashMap::new(),
            real_planner: RealFftPlanner::new(),
            cpx_planner: FftPlanner::new(),
        })
    })
}

struct Plans32 {
    real_fwd: HashMap<usize, Arc<dyn RealToComplex<f32>>>,
    real_inv: HashMap<usize, Arc<dyn ComplexToReal<f32>>>,
    cpx_fwd: HashMap<usize, Arc<dyn Fft<f32>>>,
    cpx_inv: HashMap<usize, Arc<dyn Fft<f32>>>,
    real_planner: RealFftPlanner<f32>,
    cpx_planner: FftPlanner<f32>,
}

fn plans_32() -> &'static Mutex<Plans32> {
    static CACHE: OnceLock<Mutex<Plans32>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(Plans32 {
            real_fwd: HashMap::new(),
            real_inv: HashMap::new(),
            cpx_fwd: HashMap::new(),
            cpx_inv: HashMap::new(),
            real_planner: RealFftPlanner::new(),
            cpx_planner: FftPlanner::new(),
        })
    })
}

/// Buffers for the transforms of one thread.
pub(crate) struct Work {
    row: Vec<f64>,
    rows: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

pub(crate) struct Work32 {
    row: Vec<f32>,
    rows: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

pub(crate) struct Fft2 {
    pub n0: usize,
    pub n1: usize,
    n_columns: usize,
    row_forward: Arc<dyn RealToComplex<f64>>,
    row_inverse: Arc<dyn ComplexToReal<f64>>,
    column_forward: Arc<dyn Fft<f64>>,
    column_inverse: Arc<dyn Fft<f64>>,
}

impl Fft2 {
    pub fn new([n0, n1]: [usize; 2]) -> Self {
        let mut cache = plans_64().lock().expect("fft plan cache poisoned");
        let Plans64 {
            real_fwd,
            real_inv,
            cpx_fwd,
            cpx_inv,
            real_planner,
            cpx_planner,
        } = &mut *cache;
        let row_forward = real_fwd
            .entry(n1)
            .or_insert_with(|| real_planner.plan_fft_forward(n1))
            .clone();
        let row_inverse = real_inv
            .entry(n1)
            .or_insert_with(|| real_planner.plan_fft_inverse(n1))
            .clone();
        let column_forward = cpx_fwd
            .entry(n0)
            .or_insert_with(|| cpx_planner.plan_fft_forward(n0))
            .clone();
        let column_inverse = cpx_inv
            .entry(n0)
            .or_insert_with(|| cpx_planner.plan_fft_inverse(n0))
            .clone();
        Fft2 {
            n0,
            n1,
            n_columns: n1 / 2 + 1,
            row_forward,
            row_inverse,
            column_forward,
            column_inverse,
        }
    }

    /// The transform of the image whose rows `fill` writes into zeroed buffers, or
    /// for which it returns false when they are zeros.
    pub fn forward(&self, fill: impl Fn(usize, &mut [f64]) -> bool + Sync) -> Spectrum {
        let nc = self.n_columns;
        let mut row_spectra = vec![ZERO; self.n0 * nc];
        let mut active = vec![0u8; self.n0];
        let work = || (vec![0.0; self.n1], self.row_forward.make_scratch_vec());
        row_spectra
            .par_chunks_mut(nc)
            .zip(active.par_iter_mut())
            .enumerate()
            .for_each_init(work, |(row, scratch), (y, (out, is_active))| {
                row.fill(0.0);
                if fill(y, row) {
                    self.row_forward
                        .process_with_scratch(row, out, scratch)
                        .expect("row buffers match the plan");
                    *is_active = 1;
                }
            });
        let active_rows: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(y, &a)| (a != 0).then_some(y))
            .collect();
        let mut spectrum = vec![ZERO; self.n0 * nc];
        let dense = active_rows.len() * 2 >= self.n0;
        spectrum
            .par_chunks_mut(self.n0 * BLOCK)
            .enumerate()
            .for_each_init(
                || vec![ZERO; self.column_forward.get_inplace_scratch_len()],
                |scratch, (block, out)| {
                    let first = block * BLOCK;
                    let width = out.len() / self.n0;
                    if dense {
                        let mut tile = [[ZERO; BLOCK]; BLOCK];
                        for y0 in (0..self.n0).step_by(BLOCK) {
                            let h = BLOCK.min(self.n0 - y0);
                            for r in 0..h {
                                let y = y0 + r;
                                if active[y] == 0 {
                                    for col in tile.iter_mut().take(width) {
                                        col[r] = ZERO;
                                    }
                                } else {
                                    let src = &row_spectra[y * nc + first..][..width];
                                    for (col, &val) in tile.iter_mut().zip(src) {
                                        col[r] = val;
                                    }
                                }
                            }
                            for (c, col) in tile.iter().enumerate().take(width) {
                                out[c * self.n0 + y0..][..h].copy_from_slice(&col[..h]);
                            }
                        }
                    } else {
                        for &y in &active_rows {
                            let src = &row_spectra[y * nc + first..][..width];
                            for c in 0..width {
                                out[c * self.n0 + y] = src[c];
                            }
                        }
                    }
                    self.column_forward.process_with_scratch(out, scratch);
                },
            );
        spectrum
    }

    /// The image whose spectrum has the columns that `fill` writes into zeroed
    /// buffers.
    pub fn inverse(&self, fill: impl Fn(usize, &mut [Complex64]) + Sync) -> Array2<f64> {
        self.inverse_with_init(|| (), |_, c, out| fill(c, out))
    }

    /// [`inverse`](Self::inverse) with per-thread scratch state.
    pub fn inverse_with_init<S>(
        &self,
        init: impl Fn() -> S + Sync + Send,
        fill: impl Fn(&mut S, usize, &mut [Complex64]) + Sync,
    ) -> Array2<f64> {
        let mut columns = vec![ZERO; self.n0 * self.n_columns];
        columns.par_chunks_mut(self.n0).enumerate().for_each_init(
            || {
                (
                    init(),
                    vec![ZERO; self.column_inverse.get_inplace_scratch_len()],
                )
            },
            |(state, scratch), (c, column)| {
                fill(state, c, column);
                self.column_inverse.process_with_scratch(column, scratch);
            },
        );
        let nc = self.n_columns;
        let mut image = vec![0.0; self.n0 * self.n1];
        image
            .par_chunks_mut(self.n1 * BLOCK)
            .enumerate()
            .for_each_init(
                || (vec![ZERO; nc * BLOCK], self.row_inverse.make_scratch_vec()),
                |(rows, scratch), (block, out)| {
                    let first = block * BLOCK;
                    let height = out.len() / self.n1;
                    let mut tile = [[ZERO; BLOCK]; BLOCK];
                    for c0 in (0..nc).step_by(BLOCK) {
                        let width = BLOCK.min(nc - c0);
                        for c in 0..width {
                            tile[c][..height]
                                .copy_from_slice(&columns[(c0 + c) * self.n0 + first..][..height]);
                        }
                        for r in 0..height {
                            let dst = &mut rows[r * nc + c0..][..width];
                            for c in 0..width {
                                dst[c] = tile[c][r];
                            }
                        }
                    }
                    for (row, out) in rows
                        .chunks_exact_mut(nc)
                        .take(height)
                        .zip(out.chunks_exact_mut(self.n1))
                    {
                        self.inverse_row(row, out, scratch);
                    }
                },
            );
        Array2::from_shape_vec((self.n0, self.n1), image).expect("the buffer has the grid's size")
    }

    pub fn work(&self) -> Work {
        let scratch = [
            self.column_forward.get_inplace_scratch_len(),
            self.column_inverse.get_inplace_scratch_len(),
            self.row_forward.get_scratch_len(),
            self.row_inverse.get_scratch_len(),
        ];
        Work {
            row: vec![0.0; self.n1],
            rows: vec![ZERO; self.n_columns * BLOCK],
            scratch: vec![ZERO; scratch.into_iter().max().unwrap_or(0)],
        }
    }

    /// [`forward`](Self::forward) on one thread. `fill` writes all of a row, or
    /// returns false for a row of zeros.
    pub fn forward_rows(
        &self,
        spectrum: &mut Spectrum,
        work: &mut Work,
        fill: impl Fn(usize, &mut [f64]) -> bool,
    ) {
        let nc = self.n_columns;
        spectrum.resize(self.n0 * nc, ZERO);
        let mut tile = [[ZERO; BLOCK]; BLOCK];
        for first in (0..self.n0).step_by(BLOCK) {
            let height = BLOCK.min(self.n0 - first);
            for (y, out) in work.rows.chunks_exact_mut(nc).take(height).enumerate() {
                if !fill(first + y, &mut work.row) {
                    out.fill(ZERO);
                    continue;
                }
                let scratch = &mut work.scratch[..self.row_forward.get_scratch_len()];
                self.row_forward
                    .process_with_scratch(&mut work.row, out, scratch)
                    .expect("row buffers match the plan");
            }
            for c0 in (0..nc).step_by(BLOCK) {
                let width = BLOCK.min(nc - c0);
                for (r, row) in work.rows.chunks_exact(nc).take(height).enumerate() {
                    for (col, &val) in tile.iter_mut().zip(&row[c0..c0 + width]) {
                        col[r] = val;
                    }
                }
                for (c, col) in tile.iter().enumerate().take(width) {
                    spectrum[(c0 + c) * self.n0 + first..][..height]
                        .copy_from_slice(&col[..height]);
                }
            }
        }
        let scratch = &mut work.scratch[..self.column_forward.get_inplace_scratch_len()];
        self.column_forward.process_with_scratch(spectrum, scratch);
    }

    /// Undoes [`forward_rows`](Self::forward_rows) and hands over each row. The
    /// spectrum is used up.
    pub fn inverse_rows(
        &self,
        spectrum: &mut Spectrum,
        work: &mut Work,
        mut take: impl FnMut(usize, &[f64]),
    ) {
        let nc = self.n_columns;
        let scratch = &mut work.scratch[..self.column_inverse.get_inplace_scratch_len()];
        self.column_inverse.process_with_scratch(spectrum, scratch);
        let mut tile = [[ZERO; BLOCK]; BLOCK];
        for first in (0..self.n0).step_by(BLOCK) {
            let height = BLOCK.min(self.n0 - first);
            for c0 in (0..nc).step_by(BLOCK) {
                let width = BLOCK.min(nc - c0);
                for (c, col) in tile.iter_mut().enumerate().take(width) {
                    col[..height]
                        .copy_from_slice(&spectrum[(c0 + c) * self.n0 + first..][..height]);
                }
                for (r, row) in work.rows.chunks_exact_mut(nc).take(height).enumerate() {
                    for (dst, col) in row[c0..c0 + width].iter_mut().zip(tile.iter()) {
                        *dst = col[r];
                    }
                }
            }
            for (y, row) in work.rows.chunks_exact_mut(nc).take(height).enumerate() {
                let scratch = &mut work.scratch[..self.row_inverse.get_scratch_len()];
                self.inverse_row(row, &mut work.row, scratch);
                take(first + y, &work.row);
            }
        }
    }

    /// The transform of an image that fits in the grid, zero beyond it.
    pub fn image<P: Pixel>(&self, image: ArrayView2<P>) -> Spectrum {
        self.forward(|y, row| {
            if y >= image.nrows() {
                return false;
            }
            row.iter_mut()
                .zip(image.row(y))
                .for_each(|(r, v)| *r = v.value());
            true
        })
    }

    /// The transform of a small kernel centred on the origin.
    pub fn kernel(&self, kernel: ArrayView2<f64>) -> Spectrum {
        let nc = self.n_columns;
        let (ky, kx) = kernel.dim();
        let (h0, h1) = (ky / 2, kx / 2);
        let mut active_rows: Vec<(usize, Vec<Complex64>)> = Vec::with_capacity(ky);
        let mut row = vec![0.0; self.n1];
        let mut scratch = self.row_forward.make_scratch_vec();
        for k in 0..ky {
            let y = (k + self.n0 - h0) % self.n0;
            row.fill(0.0);
            for (j, &v) in kernel.row(k).iter().enumerate() {
                row[(j + self.n1 - h1) % self.n1] = v;
            }
            let mut out = vec![ZERO; nc];
            self.row_forward
                .process_with_scratch(&mut row, &mut out, &mut scratch)
                .expect("row buffers match the plan");
            active_rows.push((y, out));
        }
        let mut spectrum = vec![ZERO; self.n0 * nc];
        spectrum
            .par_chunks_mut(self.n0 * BLOCK)
            .enumerate()
            .for_each_init(
                || vec![ZERO; self.column_forward.get_inplace_scratch_len()],
                |scratch, (block, out)| {
                    let first = block * BLOCK;
                    let width = out.len() / self.n0;
                    for (y, r) in &active_rows {
                        let src = &r[first..first + width];
                        for c in 0..width {
                            out[c * self.n0 + *y] = src[c];
                        }
                    }
                    self.column_forward.process_with_scratch(out, scratch);
                },
            );
        spectrum
    }

    pub fn image_of(&self, spectrum: &Spectrum) -> Array2<f64> {
        self.inverse(|c, out| out.copy_from_slice(&spectrum[c * self.n0..(c + 1) * self.n0]))
    }

    /// The correlation `sum_x a(x + lag) b(x)` for lags up to `m` along each
    /// axis, as a `(2m + 1, 2m + 1)` array with zero lag at its centre.
    pub fn correlation(&self, a: &Spectrum, b: &Spectrum, m: usize) -> Array2<f64> {
        let side = 2 * m + 1;
        let mut kept = vec![ZERO; self.n_columns * side];
        kept.par_chunks_mut(side).enumerate().for_each_init(
            || {
                let scratch = self.column_inverse.get_inplace_scratch_len();
                (vec![ZERO; self.n0], vec![ZERO; scratch])
            },
            |(column, scratch), (c, kept)| {
                let range = c * self.n0..(c + 1) * self.n0;
                let pairs = a[range.clone()].iter().zip(&b[range]);
                for (out, (a, b)) in column.iter_mut().zip(pairs) {
                    *out = a * b.conj();
                }
                self.column_inverse.process_with_scratch(column, scratch);
                for (lag, kept) in kept.iter_mut().enumerate() {
                    *kept = column[(lag + self.n0 - m) % self.n0];
                }
            },
        );
        let mut window = Array2::zeros((side, side));
        let mut row = vec![ZERO; self.n_columns];
        let mut line = vec![0.0; self.n1];
        let mut scratch = self.row_inverse.make_scratch_vec();
        for (lag, mut out) in window.rows_mut().into_iter().enumerate() {
            for (value, column) in row.iter_mut().zip(kept.chunks_exact(side)) {
                *value = column[lag];
            }
            self.inverse_row(&mut row, &mut line, &mut scratch);
            for (lag, out) in out.iter_mut().enumerate() {
                *out = line[(lag + self.n1 - m) % self.n1];
            }
        }
        window
    }

    fn inverse_row(&self, row: &mut [Complex64], out: &mut [f64], scratch: &mut [Complex64]) {
        // The plan refuses the rounding errors left in terms that are real.
        row[0].im = 0.0;
        if self.n1.is_multiple_of(2) {
            row[self.n_columns - 1].im = 0.0;
        }
        self.row_inverse
            .process_with_scratch(row, out, scratch)
            .expect("row buffers match the plan");
        let norm = 1.0 / (self.n0 * self.n1) as f64;
        out.iter_mut().for_each(|v| *v *= norm);
    }

    /// Writes into `out` column `c` of the spectrum of a small kernel centred on
    /// the origin.
    pub fn kernel_column(
        &self,
        kernel: &Array2<f64>,
        c: usize,
        out: &mut [Complex64],
        scratch: &mut Vec<Complex64>,
    ) {
        let m = kernel.nrows() / 2;
        let side = kernel.ncols();
        let mut phases = [ZERO; 32];
        let phases_vec;
        let phase_slice: &mut [Complex64] = if side <= phases.len() {
            &mut phases[..side]
        } else {
            phases_vec = vec![ZERO; side];
            // Fallback for unusually wide kernels
            let mut v = phases_vec;
            for (b, ph) in v.iter_mut().enumerate() {
                let turns = c as f64 * (b as f64 - m as f64) / self.n1 as f64;
                *ph = Complex64::from_polar(1.0, -std::f64::consts::TAU * turns);
            }
            out.fill(ZERO);
            for (a, row) in kernel.rows().into_iter().enumerate() {
                let y = (a + self.n0 - m) % self.n0;
                let mut sum = ZERO;
                for (value, ph) in row.iter().zip(&v) {
                    sum += *ph * *value;
                }
                out[y] = sum;
            }
            scratch.resize(self.column_forward.get_inplace_scratch_len(), ZERO);
            self.column_forward.process_with_scratch(out, scratch);
            return;
        };
        for (b, ph) in phase_slice.iter_mut().enumerate() {
            let turns = c as f64 * (b as f64 - m as f64) / self.n1 as f64;
            *ph = Complex64::from_polar(1.0, -std::f64::consts::TAU * turns);
        }
        out.fill(ZERO);
        for (a, row) in kernel.rows().into_iter().enumerate() {
            let y = (a + self.n0 - m) % self.n0;
            let mut sum = ZERO;
            for (value, ph) in row.iter().zip(phase_slice.iter()) {
                sum += *ph * *value;
            }
            out[y] = sum;
        }
        scratch.resize(self.column_forward.get_inplace_scratch_len(), ZERO);
        self.column_forward.process_with_scratch(out, scratch);
    }
}

/// Single-precision 2D FFT for strictly positive / non-amplifying convolutions
/// (e.g. `psf_flux` and `Decorrelation::variance_of` on `f32` images).
pub(crate) struct Fft2f32 {
    pub n0: usize,
    pub n1: usize,
    n_columns: usize,
    row_forward: Arc<dyn RealToComplex<f32>>,
    row_inverse: Arc<dyn ComplexToReal<f32>>,
    column_forward: Arc<dyn Fft<f32>>,
    column_inverse: Arc<dyn Fft<f32>>,
}

impl Fft2f32 {
    pub fn new([n0, n1]: [usize; 2]) -> Self {
        let mut cache = plans_32().lock().expect("fft32 plan cache poisoned");
        let Plans32 {
            real_fwd,
            real_inv,
            cpx_fwd,
            cpx_inv,
            real_planner,
            cpx_planner,
        } = &mut *cache;
        let row_forward = real_fwd
            .entry(n1)
            .or_insert_with(|| real_planner.plan_fft_forward(n1))
            .clone();
        let row_inverse = real_inv
            .entry(n1)
            .or_insert_with(|| real_planner.plan_fft_inverse(n1))
            .clone();
        let column_forward = cpx_fwd
            .entry(n0)
            .or_insert_with(|| cpx_planner.plan_fft_forward(n0))
            .clone();
        let column_inverse = cpx_inv
            .entry(n0)
            .or_insert_with(|| cpx_planner.plan_fft_inverse(n0))
            .clone();
        Fft2f32 {
            n0,
            n1,
            n_columns: n1 / 2 + 1,
            row_forward,
            row_inverse,
            column_forward,
            column_inverse,
        }
    }

    pub fn work(&self) -> Work32 {
        let scratch = [
            self.column_forward.get_inplace_scratch_len(),
            self.column_inverse.get_inplace_scratch_len(),
            self.row_forward.get_scratch_len(),
            self.row_inverse.get_scratch_len(),
        ];
        Work32 {
            row: vec![0.0; self.n1],
            rows: vec![ZERO32; self.n_columns * BLOCK],
            scratch: vec![ZERO32; scratch.into_iter().max().unwrap_or(0)],
        }
    }

    pub fn forward(&self, fill: impl Fn(usize, &mut [f32]) -> bool + Sync) -> Spectrum32 {
        let nc = self.n_columns;
        let mut row_spectra = vec![ZERO32; self.n0 * nc];
        let mut active = vec![0u8; self.n0];
        let work = || (vec![0.0f32; self.n1], self.row_forward.make_scratch_vec());
        row_spectra
            .par_chunks_mut(nc)
            .zip(active.par_iter_mut())
            .enumerate()
            .for_each_init(work, |(row, scratch), (y, (out, is_active))| {
                row.fill(0.0);
                if fill(y, row) {
                    self.row_forward
                        .process_with_scratch(row, out, scratch)
                        .expect("row buffers match the plan");
                    *is_active = 1;
                }
            });
        let active_rows: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(y, &a)| (a != 0).then_some(y))
            .collect();
        let mut spectrum = vec![ZERO32; self.n0 * nc];
        let dense = active_rows.len() * 2 >= self.n0;
        spectrum
            .par_chunks_mut(self.n0 * BLOCK)
            .enumerate()
            .for_each_init(
                || vec![ZERO32; self.column_forward.get_inplace_scratch_len()],
                |scratch, (block, out)| {
                    let first = block * BLOCK;
                    let width = out.len() / self.n0;
                    if dense {
                        let mut tile = [[ZERO32; BLOCK]; BLOCK];
                        for y0 in (0..self.n0).step_by(BLOCK) {
                            let h = BLOCK.min(self.n0 - y0);
                            for r in 0..h {
                                let y = y0 + r;
                                if active[y] == 0 {
                                    for col in tile.iter_mut().take(width) {
                                        col[r] = ZERO32;
                                    }
                                } else {
                                    let src = &row_spectra[y * nc + first..][..width];
                                    for (col, &val) in tile.iter_mut().zip(src) {
                                        col[r] = val;
                                    }
                                }
                            }
                            for (c, col) in tile.iter().enumerate().take(width) {
                                out[c * self.n0 + y0..][..h].copy_from_slice(&col[..h]);
                            }
                        }
                    } else {
                        for &y in &active_rows {
                            let src = &row_spectra[y * nc + first..][..width];
                            for c in 0..width {
                                out[c * self.n0 + y] = src[c];
                            }
                        }
                    }
                    self.column_forward.process_with_scratch(out, scratch);
                },
            );
        spectrum
    }

    pub fn inverse(&self, fill: impl Fn(usize, &mut [Complex32]) + Sync) -> Array2<f32> {
        let mut columns = vec![ZERO32; self.n0 * self.n_columns];
        columns.par_chunks_mut(self.n0).enumerate().for_each_init(
            || vec![ZERO32; self.column_inverse.get_inplace_scratch_len()],
            |scratch, (c, column)| {
                fill(c, column);
                self.column_inverse.process_with_scratch(column, scratch);
            },
        );
        let nc = self.n_columns;
        let mut image = vec![0.0f32; self.n0 * self.n1];
        image
            .par_chunks_mut(self.n1 * BLOCK)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![ZERO32; nc * BLOCK],
                        self.row_inverse.make_scratch_vec(),
                    )
                },
                |(rows, scratch), (block, out)| {
                    let first = block * BLOCK;
                    let height = out.len() / self.n1;
                    let mut tile = [[ZERO32; BLOCK]; BLOCK];
                    for c0 in (0..nc).step_by(BLOCK) {
                        let width = BLOCK.min(nc - c0);
                        for c in 0..width {
                            tile[c][..height]
                                .copy_from_slice(&columns[(c0 + c) * self.n0 + first..][..height]);
                        }
                        for r in 0..height {
                            let dst = &mut rows[r * nc + c0..][..width];
                            for c in 0..width {
                                dst[c] = tile[c][r];
                            }
                        }
                    }
                    for (row, out) in rows
                        .chunks_exact_mut(nc)
                        .take(height)
                        .zip(out.chunks_exact_mut(self.n1))
                    {
                        self.inverse_row(row, out, scratch);
                    }
                },
            );
        Array2::from_shape_vec((self.n0, self.n1), image).expect("the buffer has the grid's size")
    }

    pub fn forward_rows(
        &self,
        spectrum: &mut Spectrum32,
        work: &mut Work32,
        fill: impl Fn(usize, &mut [f32]) -> bool,
    ) {
        let nc = self.n_columns;
        spectrum.resize(self.n0 * nc, ZERO32);
        let mut tile = [[ZERO32; BLOCK]; BLOCK];
        for first in (0..self.n0).step_by(BLOCK) {
            let height = BLOCK.min(self.n0 - first);
            for (y, out) in work.rows.chunks_exact_mut(nc).take(height).enumerate() {
                if !fill(first + y, &mut work.row) {
                    out.fill(ZERO32);
                    continue;
                }
                let scratch = &mut work.scratch[..self.row_forward.get_scratch_len()];
                self.row_forward
                    .process_with_scratch(&mut work.row, out, scratch)
                    .expect("row buffers match the plan");
            }
            for c0 in (0..nc).step_by(BLOCK) {
                let width = BLOCK.min(nc - c0);
                for (r, row) in work.rows.chunks_exact(nc).take(height).enumerate() {
                    for (col, &val) in tile.iter_mut().zip(&row[c0..c0 + width]) {
                        col[r] = val;
                    }
                }
                for (c, col) in tile.iter().enumerate().take(width) {
                    spectrum[(c0 + c) * self.n0 + first..][..height]
                        .copy_from_slice(&col[..height]);
                }
            }
        }
        let scratch = &mut work.scratch[..self.column_forward.get_inplace_scratch_len()];
        self.column_forward.process_with_scratch(spectrum, scratch);
    }

    pub fn inverse_rows(
        &self,
        spectrum: &mut Spectrum32,
        work: &mut Work32,
        mut take: impl FnMut(usize, &[f32]),
    ) {
        let nc = self.n_columns;
        let scratch = &mut work.scratch[..self.column_inverse.get_inplace_scratch_len()];
        self.column_inverse.process_with_scratch(spectrum, scratch);
        let mut tile = [[ZERO32; BLOCK]; BLOCK];
        for first in (0..self.n0).step_by(BLOCK) {
            let height = BLOCK.min(self.n0 - first);
            for c0 in (0..nc).step_by(BLOCK) {
                let width = BLOCK.min(nc - c0);
                for (c, col) in tile.iter_mut().enumerate().take(width) {
                    col[..height]
                        .copy_from_slice(&spectrum[(c0 + c) * self.n0 + first..][..height]);
                }
                for (r, row) in work.rows.chunks_exact_mut(nc).take(height).enumerate() {
                    for (dst, col) in row[c0..c0 + width].iter_mut().zip(tile.iter()) {
                        *dst = col[r];
                    }
                }
            }
            for (y, row) in work.rows.chunks_exact_mut(nc).take(height).enumerate() {
                let scratch = &mut work.scratch[..self.row_inverse.get_scratch_len()];
                self.inverse_row(row, &mut work.row, scratch);
                take(first + y, &work.row);
            }
        }
    }

    pub fn image<P: Pixel>(&self, image: ArrayView2<P>) -> Spectrum32 {
        self.forward(|y, row| {
            if y >= image.nrows() {
                return false;
            }
            row.iter_mut()
                .zip(image.row(y))
                .for_each(|(r, v)| *r = v.value() as f32);
            true
        })
    }

    pub fn kernel(&self, kernel: ArrayView2<f64>) -> Spectrum32 {
        let nc = self.n_columns;
        let (ky, kx) = kernel.dim();
        let (h0, h1) = (ky / 2, kx / 2);
        let mut active_rows: Vec<(usize, Vec<Complex32>)> = Vec::with_capacity(ky);
        let mut row = vec![0.0f32; self.n1];
        let mut scratch = self.row_forward.make_scratch_vec();
        for k in 0..ky {
            let y = (k + self.n0 - h0) % self.n0;
            row.fill(0.0);
            for (j, &v) in kernel.row(k).iter().enumerate() {
                row[(j + self.n1 - h1) % self.n1] = v as f32;
            }
            let mut out = vec![ZERO32; nc];
            self.row_forward
                .process_with_scratch(&mut row, &mut out, &mut scratch)
                .expect("row buffers match the plan");
            active_rows.push((y, out));
        }
        let mut spectrum = vec![ZERO32; self.n0 * nc];
        spectrum
            .par_chunks_mut(self.n0 * BLOCK)
            .enumerate()
            .for_each_init(
                || vec![ZERO32; self.column_forward.get_inplace_scratch_len()],
                |scratch, (block, out)| {
                    let first = block * BLOCK;
                    let width = out.len() / self.n0;
                    for (y, r) in &active_rows {
                        let src = &r[first..first + width];
                        for c in 0..width {
                            out[c * self.n0 + *y] = src[c];
                        }
                    }
                    self.column_forward.process_with_scratch(out, scratch);
                },
            );
        spectrum
    }

    pub fn image_of(&self, spectrum: &Spectrum32) -> Array2<f32> {
        self.inverse(|c, out| out.copy_from_slice(&spectrum[c * self.n0..(c + 1) * self.n0]))
    }

    fn inverse_row(&self, row: &mut [Complex32], out: &mut [f32], scratch: &mut [Complex32]) {
        row[0].im = 0.0;
        if self.n1.is_multiple_of(2) {
            row[self.n_columns - 1].im = 0.0;
        }
        self.row_inverse
            .process_with_scratch(row, out, scratch)
            .expect("row buffers match the plan");
        let norm = 1.0f32 / (self.n0 * self.n1) as f32;
        out.iter_mut().for_each(|v| *v *= norm);
    }
}

/// The smallest size of at least `n` whose only prime factors are 2, 3 and 5.
pub(crate) fn fast_size(n: usize) -> usize {
    (n..)
        .find(|&size| {
            let mut rest = size.max(1);
            for p in [2, 3, 5] {
                while rest.is_multiple_of(p) {
                    rest /= p;
                }
            }
            rest == 1
        })
        .expect("a power of two follows every size")
}

/// [`fast_size`], and even: transforms of rows of odd length take twice as long.
pub(crate) fn even_fast_size(n: usize) -> usize {
    2 * fast_size(n.div_ceil(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(n0: usize, n1: usize, seed: usize) -> Array2<f64> {
        Array2::from_shape_fn((n0, n1), |(y, x)| ((y * 31 + x * 17 + seed) % 23) as f64)
    }

    fn spectrum(fft: &Fft2, image: &Array2<f64>) -> Spectrum {
        fft.image(image.view())
    }

    #[test]
    fn inverse_undoes_forward_for_even_and_odd_sizes() {
        for (n0, n1) in [(40, 36), (37, 45)] {
            let (fft, image) = (Fft2::new([n0, n1]), image(n0, n1, 3));
            let s = spectrum(&fft, &image);
            let back = fft.inverse(|c, out| out.copy_from_slice(&s[c * n0..(c + 1) * n0]));
            assert!((back - image).iter().all(|d| d.abs() < 1e-12));
        }
    }

    #[test]
    fn correlation_is_the_periodic_sum() {
        let (n0, n1, m) = (30, 25, 2);
        let fft = Fft2::new([n0, n1]);
        let (a, b) = (image(n0, n1, 1), image(n0, n1, 8));
        let window = fft.correlation(&spectrum(&fft, &a), &spectrum(&fft, &b), m);
        for ((i, j), value) in window.indexed_iter() {
            let sum: f64 = b
                .indexed_iter()
                .map(|((y, x), b)| a[[(y + i + n0 - m) % n0, (x + j + n1 - m) % n1]] * b)
                .sum();
            assert!((value - sum).abs() < 1e-8);
        }
    }

    #[test]
    fn fast_sizes_have_small_factors() {
        assert_eq!(fast_size(4088 + 8), 4096);
        assert_eq!(fast_size(97), 100);
        assert_eq!(fast_size(1), 1);
    }
}
