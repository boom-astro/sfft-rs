//! The least-squares system of a model on a grid: each unknown is the
//! coefficient of an image, and those images are the reference times a smooth
//! function, shifted by a kernel pixel.

use faer::linalg::matmul::triangular;
use ndarray::{Array2, ArrayView1, ArrayView2, Zip, s};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

use crate::basis::Term;
use crate::fourier::{Fft2, Spectrum};
use crate::model::{Unknown, Unknowns};
use crate::wide::with_avx2;
use crate::{Error, Model, Pixel};

pub(crate) struct System {
    pub unknowns: Unknowns,
    shape: [usize; 2],
    fft: Fft2,
    /// The distinct smooth functions that multiply the reference; the kernel's
    /// come first.
    pub planes: Vec<Term>,
    /// The plane of each flux-scale term.
    pub scaling: Vec<usize>,
    pub background: Vec<Term>,
}

impl System {
    /// The image sits at the origin of a periodic grid of `padded` pixels.
    pub fn new(model: &Model, shape: [usize; 2], padded: [usize; 2]) -> Self {
        let mut planes = model.kernel.terms(shape);
        let scaling = model
            .scaling_basis()
            .terms(shape)
            .into_iter()
            .map(|term| {
                planes.iter().position(|p| *p == term).unwrap_or_else(|| {
                    planes.push(term);
                    planes.len() - 1
                })
            })
            .collect();
        System {
            unknowns: model.unknowns(),
            shape,
            fft: Fft2::new(padded),
            planes,
            scaling,
            background: model
                .background
                .as_ref()
                .map_or_else(Vec::new, |b| b.terms(shape)),
        }
    }

    fn half_width(&self) -> usize {
        self.unknowns.side / 2
    }

    /// The transform of a term, multiplied by an image if there is one.
    fn product<P: Pixel>(&self, term: &Term, image: Option<ArrayView2<P>>) -> Spectrum {
        self.fft.forward(|y, out| {
            if y >= self.shape[0] {
                return false;
            }
            let out = &mut out[..self.shape[1]];
            for (out, x) in out.iter_mut().zip(&term.x) {
                *out = term.y[y] * x;
            }
            if let Some(image) = image {
                for (out, v) in out.iter_mut().zip(image.row(y)) {
                    *out *= v.value();
                }
            }
            true
        })
    }

    pub fn planes<P: Pixel>(&self, reference: ArrayView2<P>) -> Vec<Spectrum> {
        self.planes
            .iter()
            .map(|term| self.product(term, Some(reference)))
            .collect()
    }

    /// The products of every pair of the system's images summed over a grid
    /// without padding: the lower triangle, column by column.
    pub fn normal(&self, planes: &[Spectrum]) -> Vec<f64> {
        let m = self.half_width();
        let pairs: Vec<Vec<Array2<f64>>> = (0..planes.len())
            .map(|i| {
                (0..=i)
                    .map(|j| self.fft.correlation(&planes[i], &planes[j], 2 * m))
                    .collect()
            })
            .collect();
        let with_background: Vec<Vec<Array2<f64>>> = self
            .background
            .iter()
            .map(|term| {
                let spectrum = self.product::<f64>(term, None);
                planes
                    .iter()
                    .map(|plane| self.fft.correlation(plane, &spectrum, m))
                    .collect()
            })
            .collect();

        let center = self.unknowns.center();
        let side = self.unknowns.side;
        let offset = |pixel: usize| [(pixel / side) as isize, (pixel % side) as isize];
        let zero = offset(center);
        // sum_x P_k(x - a) P_l(x - b)
        let planes_at = |k: usize, a: [isize; 2], l: usize, b: [isize; 2]| {
            let lag = [b[0] - a[0], b[1] - a[1]];
            let at = |d: isize| (d + 2 * m as isize) as usize;
            if k >= l {
                pairs[k][l][[at(lag[0]), at(lag[1])]]
            } else {
                pairs[l][k][[at(-lag[0]), at(-lag[1])]]
            }
        };
        // sum_x P_k(x - a) T(x)
        let background_at = |k: usize, a: [isize; 2], term: usize| {
            let m = m as isize;
            with_background[term][k][[(2 * m - a[0]) as usize, (2 * m - a[1]) as usize]]
        };

        let n = self.unknowns.len();
        let mut matrix = vec![0.0; n * n];
        matrix
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(j, column)| {
                let second = self.unknowns.get(j);
                for (i, out) in column.iter_mut().enumerate().skip(j) {
                    *out = match (second, self.unknowns.get(i)) {
                        (
                            Unknown::Pixel { term: k, pixel: a },
                            Unknown::Pixel { term: l, pixel: b },
                        ) => {
                            let (a, b) = (offset(a), offset(b));
                            planes_at(k, a, l, b)
                                - planes_at(k, a, l, zero)
                                - planes_at(k, zero, l, b)
                                + planes_at(k, zero, l, zero)
                        }
                        (Unknown::Pixel { term: k, pixel: a }, Unknown::Scale { term: s }) => {
                            let s = self.scaling[s];
                            planes_at(k, offset(a), s, zero) - planes_at(k, zero, s, zero)
                        }
                        (Unknown::Pixel { term: k, pixel: a }, Unknown::Background { term }) => {
                            background_at(k, offset(a), term) - background_at(k, zero, term)
                        }
                        (Unknown::Scale { term: s }, Unknown::Scale { term: t }) => {
                            planes_at(self.scaling[s], zero, self.scaling[t], zero)
                        }
                        (Unknown::Scale { term: s }, Unknown::Background { term }) => {
                            background_at(self.scaling[s], zero, term)
                        }
                        (Unknown::Background { term: s }, Unknown::Background { term: t }) => {
                            let (s, t) = (&self.background[s], &self.background[t]);
                            dot(&s.y, &t.y) * dot(&s.x, &t.x)
                        }
                        _ => unreachable!("the unknowns come in this order"),
                    };
                }
            });
        matrix
    }

    /// The number of pixels to sum over in [`weighted_normal`](Self::weighted_normal):
    /// about a second's worth on one core, and enough for the fit to converge quickly.
    pub fn affordable_pixels(&self) -> usize {
        const OPERATIONS: usize = 50_000_000_000;
        const PIXELS_PER_UNKNOWN: usize = 30;
        let n = self.unknowns.len();
        (OPERATIONS / (n * n)).max(PIXELS_PER_UNKNOWN * n)
    }

    /// The same sums over the pixels of nonzero weight, each times its weight,
    /// and the sums of the products with the science image. With more than
    /// `wanted` such pixels they are estimated from a sample, drawn more often
    /// where the reference is bright.
    pub fn weighted_normal<P: Pixel, W: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        weights: ArrayView2<W>,
        wanted: usize,
    ) -> WeightedNormal {
        let n = self.unknowns.len();
        let (pixels, exact) = self.sample(reference, weights, wanted);
        let sums = self.normal_sums(reference, science, &pixels);
        WeightedNormal::new(&sums, n, exact)
    }

    /// Accumulates the lower-triangular `(n+1) x (n+1)` normal-equation sums
    /// (column-major) over `pixels` with their weights.
    pub(crate) fn normal_sums<P: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        pixels: &[([usize; 2], f64)],
    ) -> Vec<f64> {
        const CHUNK: usize = 4096;
        let n = self.unknowns.len();
        let columns = n + 1;
        if pixels.is_empty() {
            return vec![0.0; columns * columns];
        }
        let free = self.unknowns.side * self.unknowns.side - 1;
        let center_idx = self.unknowns.center();
        let half = self.half_width() as isize;
        let side = self.unknowns.side;

        struct ChunkWork {
            sums: Vec<f64>,
            values: Vec<f64>,
            centers: Vec<f64>,
            shifted_ref: Vec<f64>,
            roots: Vec<f64>,
            runs: Vec<Run>,
        }
        let init = || ChunkWork {
            sums: vec![0.0; columns * columns],
            values: vec![0.0; CHUNK * columns],
            centers: vec![0.0; CHUNK * self.planes.len()],
            shifted_ref: vec![0.0; CHUNK],
            roots: vec![0.0; CHUNK],
            runs: Vec::with_capacity(CHUNK / 4),
        };
        let process_chunk = |state: &mut ChunkWork, chunk: &[([usize; 2], f64)]| {
            let ChunkWork {
                sums,
                values: values_buf,
                centers: centers_buf,
                shifted_ref: ref_buf,
                roots: roots_buf,
                runs: runs_buf,
            } = state;
            let len = chunk.len();
            let values = &mut values_buf[..len * columns];
            let centers = &mut centers_buf[..len * self.planes.len()];
            let shifted_ref = &mut ref_buf[..len];
            fill_runs(chunk, runs_buf);
            let unweighted = chunk.iter().all(|&(_, w)| w == 1.0);
            let roots: &[f64] = if unweighted {
                &[]
            } else {
                let r = &mut roots_buf[..len];
                for (out, &(_, w)) in r.iter_mut().zip(chunk) {
                    *out = w.sqrt();
                }
                r
            };

            // Center reference values shared across all planes.
            fetch_shifted(reference, runs_buf, [0, 0], shifted_ref);
            for (plane, center) in self.planes.iter().zip(centers.chunks_mut(len)) {
                scale_by_plane(shifted_ref, plane, runs_buf, [0, 0], center);
            }

            // Kernel pixel unknowns grouped by shift so reference is read once per kernel pixel.
            for pixel_idx in 0..free {
                let pixel = pixel_idx + usize::from(pixel_idx >= center_idx);
                let shift = [pixel / side, pixel % side].map(|p| half - p as isize);
                fetch_shifted(reference, runs_buf, shift, shifted_ref);
                for term in 0..self.unknowns.kernel {
                    let col_idx = term * free + pixel_idx;
                    let col = &mut values[col_idx * len..(col_idx + 1) * len];
                    let center = &centers[term * len..(term + 1) * len];
                    scale_sub_plane(
                        shifted_ref,
                        &self.planes[term],
                        runs_buf,
                        shift,
                        center,
                        col,
                    );
                    if !unweighted {
                        for (v, &r) in col.iter_mut().zip(roots) {
                            *v *= r;
                        }
                    }
                }
            }

            // Scale unknowns.
            let scale_start = self.unknowns.n_pixels();
            for term in 0..self.unknowns.scaling {
                let col_idx = scale_start + term;
                let col = &mut values[col_idx * len..(col_idx + 1) * len];
                let center = &centers[self.scaling[term] * len..(self.scaling[term] + 1) * len];
                if unweighted {
                    col.copy_from_slice(center);
                } else {
                    for ((out, &c), &r) in col.iter_mut().zip(center).zip(roots) {
                        *out = c * r;
                    }
                }
            }

            // Background unknowns.
            let bg_start = scale_start + self.unknowns.scaling;
            for (term_idx, term) in self.background.iter().enumerate() {
                let col_idx = bg_start + term_idx;
                let col = &mut values[col_idx * len..(col_idx + 1) * len];
                if unweighted {
                    for (out, &([y, x], _)) in col.iter_mut().zip(chunk) {
                        *out = term.y[y] * term.x[x];
                    }
                } else {
                    for ((out, &([y, x], _)), &r) in col.iter_mut().zip(chunk).zip(roots) {
                        *out = term.y[y] * term.x[x] * r;
                    }
                }
            }

            // Science column (last).
            let sci_col = &mut values[n * len..(n + 1) * len];
            if unweighted {
                for (out, &(p, _)) in sci_col.iter_mut().zip(chunk) {
                    *out = science[p].value();
                }
            } else {
                for ((out, &(p, _)), &r) in sci_col.iter_mut().zip(chunk).zip(roots) {
                    *out = science[p].value() * r;
                }
            }

            let mat = faer::MatRef::from_column_major_slice(values, len, columns);
            triangular::matmul(
                faer::MatMut::from_column_major_slice_mut(sums, columns, columns),
                triangular::BlockStructure::TriangularLower,
                faer::Accum::Add,
                mat.transpose(),
                triangular::BlockStructure::Rectangular,
                mat,
                triangular::BlockStructure::Rectangular,
                1.0,
                faer::Par::Seq,
            );
        };

        if pixels.len() <= CHUNK {
            let mut state = init();
            process_chunk(&mut state, pixels);
            return state.sums;
        }

        // Fixed deterministic partition count (independent of thread count) avoids
        // cloning `columns x columns` per 4096-pixel chunk while keeping bit-exactness.
        const MAX_PARTS: usize = 32;
        let n_parts = pixels.len().div_ceil(CHUNK).min(MAX_PARTS);
        let part_len = pixels.len().div_ceil(n_parts);
        let partials: Vec<Vec<f64>> = pixels
            .par_chunks(part_len)
            .map(|part| {
                let mut state = init();
                for chunk in part.chunks(CHUNK) {
                    process_chunk(&mut state, chunk);
                }
                state.sums
            })
            .collect();
        let mut sums = vec![0.0; columns * columns];
        for partial in partials {
            for col in 0..columns {
                let base = col * columns;
                let dst = &mut sums[base + col..base + columns];
                let src = &partial[base + col..base + columns];
                for (a, &b) in dst.iter_mut().zip(src) {
                    *a += b;
                }
            }
        }
        sums
    }

    /// About `wanted` of the pixels of nonzero weight, with their weights
    /// raised to stand for the pixels left out; whether these are all of them.
    fn sample<P: Pixel, W: Pixel>(
        &self,
        reference: ArrayView2<P>,
        weights: ArrayView2<W>,
        wanted: usize,
    ) -> (Vec<([usize; 2], f64)>, bool) {
        const TILES: usize = 8;
        let row_pixels: Vec<Vec<([usize; 2], f64)>> = weights
            .axis_iter(ndarray::Axis(0))
            .into_par_iter()
            .enumerate()
            .map(|(y, row)| {
                let mut out = Vec::new();
                for (x, w) in row.iter().enumerate() {
                    let w = w.value();
                    if w > 0.0 {
                        out.push(([y, x], w));
                    }
                }
                out
            })
            .collect();
        let total_len: usize = row_pixels.iter().map(Vec::len).sum();
        let mut pixels = Vec::with_capacity(total_len);
        for row in row_pixels {
            pixels.extend(row);
        }
        if pixels.len() <= wanted {
            return (pixels, true);
        }
        // The light under the kernel, which decides how much a pixel tells:
        // over the image, and within its part of the image, where it may be
        // all there is to go by.
        let m = self.half_width();
        let light: Vec<f64> = pixels
            .par_iter()
            .map(|&([y, x], w)| {
                let rows = y.saturating_sub(m)..(y + m + 1).min(self.shape[0]);
                let columns = x.saturating_sub(m)..(x + m + 1).min(self.shape[1]);
                let footprint = reference.slice(s![rows, columns]);
                w * footprint.iter().map(|v| v.value().powi(2)).sum::<f64>()
            })
            .collect();
        let tile =
            |[y, x]: [usize; 2]| y * TILES / self.shape[0] * TILES + x * TILES / self.shape[1];
        let mut tiles = vec![0.0; TILES * TILES];
        for ((position, _), light) in pixels.iter().zip(&light) {
            tiles[tile(*position)] += light;
        }
        let lit = tiles.iter().filter(|t| **t > 0.0).count() as f64;
        let (light_sum, weight_sum): (f64, f64) =
            (light.iter().sum(), pixels.iter().map(|p| p.1).sum());
        let share = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };

        let mut drawn = Vec::with_capacity(wanted);
        let mut sum = 0.5;
        for ((position, w), light) in pixels.into_iter().zip(light) {
            let mean = (share(w, weight_sum)
                + share(light, light_sum)
                + share(light, tiles[tile(position)] * lit))
                / 3.0;
            let chance = (mean * wanted as f64).min(1.0);
            sum += chance;
            if sum >= 1.0 {
                sum -= 1.0;
                drawn.push((position, w / chance));
            }
        }
        (drawn, false)
    }

    /// The kernel that multiplies each plane, for a vector of unknowns.
    pub fn kernels(&self, x: &[f64]) -> Vec<Array2<f64>> {
        let side = self.unknowns.side;
        let center = self.unknowns.center();
        let mut kernels = vec![Array2::<f64>::zeros((side, side)); self.planes.len()];
        for (i, &value) in x.iter().enumerate() {
            match self.unknowns.get(i) {
                Unknown::Pixel { term, pixel } => {
                    kernels[term][[pixel / side, pixel % side]] = value;
                    kernels[term][[center / side, center % side]] -= value;
                }
                Unknown::Scale { term } => {
                    kernels[self.scaling[term]][[center / side, center % side]] += value;
                }
                Unknown::Background { .. } => break,
            }
        }
        kernels
    }

    /// The distinct functions of x among the planes, and which of them each
    /// plane has.
    fn across(&self) -> (Vec<&[f64]>, Vec<usize>) {
        let mut distinct: Vec<&[f64]> = Vec::new();
        let index = self
            .planes
            .iter()
            .map(|plane| {
                let known = distinct.iter().position(|x| *x == plane.x);
                known.unwrap_or_else(|| {
                    distinct.push(&plane.x);
                    distinct.len() - 1
                })
            })
            .collect();
        (distinct, index)
    }

    /// Whether summing over the kernel at every pixel takes less time than the
    /// transforms.
    pub fn is_small(&self) -> bool {
        const PRODUCTS: usize = 600;
        self.unknowns.side.pow(2) * self.across().0.len() <= PRODUCTS
    }

    /// [`evaluate`](Self::evaluate) by summing over the kernel at every pixel.
    pub fn evaluate_directly<P: Pixel>(&self, reference: ArrayView2<P>, x: &[f64]) -> Array2<P> {
        const BAND: usize = 64;
        let kernels = self.kernels(x);
        let (across, index) = self.across();
        let n_across = across.len();
        let side = self.unknowns.side;
        let m = side / 2;
        let [ny, nx] = self.shape;
        let [n0, n1] = [self.fft.n0, self.fft.n1];
        let line_len = nx + 2 * m;

        // Pre-group planes per across index.
        let groups: Vec<Vec<usize>> = (0..n_across)
            .map(|j| {
                index
                    .iter()
                    .enumerate()
                    .filter_map(|(p, &idx)| (idx == j).then_some(p))
                    .collect()
            })
            .collect();

        let mut image = Array2::from_elem((ny, nx), P::from_value(0.0));
        let fill_line = |from: usize, factor: &[f64], line: &mut [f64]| {
            let row = reference.row(from);
            multiply_row(row, factor, &mut line[m..m + nx]);
            for i in 0..m {
                let at = |xx: usize| {
                    if xx < nx {
                        row[xx].value() * factor[xx]
                    } else {
                        0.0
                    }
                };
                line[i] = at((i + n1 - m) % n1);
                line[m + nx + i] = at((nx + i) % n1);
            }
        };

        image
            .axis_chunks_iter_mut(ndarray::Axis(0), BAND)
            .into_par_iter()
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0; side * n_across * line_len],
                        vec![usize::MAX; side],
                        vec![0.0; side],
                        vec![0.0; nx],
                    )
                },
                |(ring, cached_from, taps, sum), (band_idx, mut band)| {
                    cached_from.fill(usize::MAX);
                    let y_start = band_idx * BAND;
                    for (dy, mut out) in band.outer_iter_mut().enumerate() {
                        let y = y_start + dy;
                        sum.fill(0.0);
                        for a in 0..side {
                            let from = (y + n0 + m - a) % n0;
                            if from >= ny {
                                continue;
                            }
                            let slot = from % side;
                            if cached_from[slot] != from {
                                for (j, factor) in across.iter().enumerate() {
                                    let base = (slot * n_across + j) * line_len;
                                    fill_line(from, factor, &mut ring[base..base + line_len]);
                                }
                                cached_from[slot] = from;
                            }
                            for (j, plane_indices) in groups.iter().enumerate() {
                                taps.fill(0.0);
                                for &p in plane_indices {
                                    let py = self.planes[p].y[from];
                                    for (tap, k) in taps.iter_mut().zip(kernels[p].row(a)) {
                                        *tap += k * py;
                                    }
                                }
                                let base = (slot * n_across + j) * line_len;
                                add_convolved(sum, &ring[base..base + line_len], taps);
                            }
                        }
                        self.add_background(y, x, sum);
                        for (out, v) in out.iter_mut().zip(sum.iter()) {
                            *out = P::from_value(*v);
                        }
                    }
                },
            );
        image
    }

    fn add_background(&self, y: usize, x: &[f64], out: &mut [f64]) {
        let coefficients = &x[self.unknowns.len() - self.unknowns.background..];
        for (term, c) in self.background.iter().zip(coefficients) {
            for (out, x) in out.iter_mut().zip(&term.x) {
                *out += c * term.y[y] * x;
            }
        }
    }

    /// The model for a vector of unknowns.
    pub fn evaluate(&self, planes: &[Spectrum], x: &[f64]) -> Array2<f64> {
        let kernels = self.kernels(x);
        let n0 = self.fft.n0;
        let image = self.fft.inverse_with_init(
            || (vec![Complex64::default(); n0], Vec::new()),
            |(column, scratch), c, out| {
                for (plane, kernel) in planes.iter().zip(&kernels) {
                    self.fft.kernel_column(kernel, c, column, scratch);
                    let plane = &plane[c * n0..(c + 1) * n0];
                    for ((out, k), p) in out.iter_mut().zip(column.iter()).zip(plane) {
                        *out += k * p;
                    }
                }
            },
        );
        let mut image = image.slice_move(s![..self.shape[0], ..self.shape[1]]);
        image
            .outer_iter_mut()
            .into_par_iter()
            .enumerate()
            .for_each(|(y, mut row)| {
                self.add_background(y, x, row.as_slice_mut().expect("rows are contiguous"));
            });
        image
    }

    /// The sum over the image of `values` times each term.
    pub fn project<P: Pixel>(&self, planes: &[Spectrum], values: ArrayView2<P>) -> Vec<f64> {
        let m = self.half_width();
        let spectrum = self.fft.image(values);
        let shifted: Vec<Array2<f64>> = planes
            .iter()
            .map(|plane| self.fft.correlation(&spectrum, plane, m))
            .collect();
        let background: Vec<f64> = self
            .background
            .par_iter()
            .map(|term| {
                let rows = values.rows().into_iter().zip(&term.y);
                rows.map(|(row, y)| {
                    y * row
                        .iter()
                        .zip(&term.x)
                        .map(|(v, x)| v.value() * x)
                        .sum::<f64>()
                })
                .sum()
            })
            .collect();
        let side = self.unknowns.side;
        (0..self.unknowns.len())
            .map(|i| match self.unknowns.get(i) {
                Unknown::Pixel { term, pixel } => {
                    shifted[term][[pixel / side, pixel % side]] - shifted[term][[m, m]]
                }
                Unknown::Scale { term } => shifted[self.scaling[term]][[m, m]],
                Unknown::Background { term } => background[term],
            })
            .collect()
    }
}

/// Pixels that follow each other along a row: the first one, and how many.
type Run = ([usize; 2], usize);

fn fill_runs(pixels: &[([usize; 2], f64)], runs: &mut Vec<Run>) {
    runs.clear();
    for &([y, x], _) in pixels {
        match runs.last_mut() {
            Some(([row, first], n)) if *row == y && *first + *n == x => *n += 1,
            _ => runs.push(([y, x], 1)),
        }
    }
}

with_avx2! {
/// Fetches shifted reference values along contiguous runs; zero outside the image.
fn fetch_shifted[P: Pixel](
    reference: ArrayView2<P>,
    runs: &[Run],
    shift: [isize; 2],
    out: &mut [f64],
) {
    let (ny, nx) = reference.dim();
    let pixels = reference.as_slice();
    let mut rest = out;
    for &([y, x], n) in runs {
        let (out, after) = rest.split_at_mut(n);
        rest = after;
        let y = y.wrapping_add_signed(shift[0]);
        let first = x.wrapping_add_signed(shift[1]);
        if let Some(pixels) = pixels
            && y < ny
            && first < nx
            && first + n <= nx
        {
            let row = &pixels[y * nx + first..][..n];
            for (out, v) in out.iter_mut().zip(row) {
                *out = v.value();
            }
        } else {
            for (i, out) in out.iter_mut().enumerate() {
                let x = (x + i).wrapping_add_signed(shift[1]);
                *out = reference.get([y, x]).map_or(0.0, |v| v.value());
            }
        }
    }
}

fn scale_by_plane(
    shifted_ref: &[f64],
    plane: &Term,
    runs: &[Run],
    shift: [isize; 2],
    out: &mut [f64],
) {
    let ny = plane.y.len();
    let nx = plane.x.len();
    let mut src = shifted_ref;
    let mut dst = out;
    for &([y, x], n) in runs {
        let (s, s_after) = src.split_at(n);
        let (d, d_after) = dst.split_at_mut(n);
        src = s_after;
        dst = d_after;
        let y = y.wrapping_add_signed(shift[0]);
        let first = x.wrapping_add_signed(shift[1]);
        if y < ny && first < nx && first + n <= nx {
            let fy = plane.y[y];
            for ((out, &v), &px) in d.iter_mut().zip(s).zip(&plane.x[first..first + n]) {
                *out = v * fy * px;
            }
        } else {
            for (i, (out, &v)) in d.iter_mut().zip(s).enumerate() {
                let x = (x + i).wrapping_add_signed(shift[1]);
                *out = if y < ny && x < nx {
                    v * plane.y[y] * plane.x[x]
                } else {
                    0.0
                };
            }
        }
    }
}

fn scale_sub_plane(
    shifted_ref: &[f64],
    plane: &Term,
    runs: &[Run],
    shift: [isize; 2],
    center: &[f64],
    out: &mut [f64],
) {
    let ny = plane.y.len();
    let nx = plane.x.len();
    let mut src = shifted_ref;
    let mut ctr = center;
    let mut dst = out;
    for &([y, x], n) in runs {
        let (s, s_after) = src.split_at(n);
        let (c, c_after) = ctr.split_at(n);
        let (d, d_after) = dst.split_at_mut(n);
        src = s_after;
        ctr = c_after;
        dst = d_after;
        let y = y.wrapping_add_signed(shift[0]);
        let first = x.wrapping_add_signed(shift[1]);
        if y < ny && first < nx && first + n <= nx {
            let fy = plane.y[y];
            for (((out, &v), &px), &cv) in d
                .iter_mut()
                .zip(s)
                .zip(&plane.x[first..first + n])
                .zip(c)
            {
                *out = v * fy * px - cv;
            }
        } else {
            for (i, ((out, &v), &cv)) in d.iter_mut().zip(s).zip(c).enumerate() {
                let x = (x + i).wrapping_add_signed(shift[1]);
                *out = if y < ny && x < nx {
                    v * plane.y[y] * plane.x[x] - cv
                } else {
                    -cv
                };
            }
        }
    }
}

fn multiply_row[P: Pixel](row: ArrayView1<P>, factor: &[f64], out: &mut [f64]) {
    Zip::from(out).and(row).and(factor).for_each(|out, v, f| *out = v.value() * f);
}

/// Adds `sum_b taps[b] * line[x + taps.len() - 1 - b]` to each `out[x]`.
pub(crate) fn add_convolved(out: &mut [f64], line: &[f64], taps: &[f64]) {
    add_in_groups(out, line, taps);
}

/// Single-precision [`add_convolved`] for source/change smoothing.
pub(crate) fn add_convolved_f32(out: &mut [f32], line: &[f32], taps: &[f32]) {
    add_in_groups_f32(out, line, taps);
}

/// Single-precision [`add_rows`] for source/change smoothing.
pub(crate) fn add_rows_f32(out: &mut [f32], rows: &[(&[f32], f32)]) {
    let (fours, rest) = rows.as_chunks::<4>();
    for [(a, ka), (b, kb), (c, kc), (d, kd)] in fours {
        let rows = a.iter().zip(*b).zip(c.iter().zip(*d));
        for (out, ((a, b), (c, d))) in out.iter_mut().zip(rows) {
            *out += ka * a + kb * b + kc * c + kd * d;
        }
    }
    for (row, factor) in rest {
        out.iter_mut().zip(*row).for_each(|(out, v)| *out += factor * v);
    }
}
}

#[inline(always)]
fn add_in_groups_f32(out: &mut [f32], line: &[f32], taps: &[f32]) {
    let (fours, rest) = taps.as_chunks::<4>();
    for (i, taps) in fours.iter().rev().enumerate() {
        add_taps_f32(out, &line[4 * i + rest.len()..], taps);
    }
    match *rest {
        [a] => add_taps_f32(out, line, &[a]),
        [a, b] => add_taps_f32(out, line, &[a, b]),
        [a, b, c] => add_taps_f32(out, line, &[a, b, c]),
        _ => {}
    }
}

#[inline(always)]
fn add_taps_f32<const N: usize>(out: &mut [f32], line: &[f32], taps: &[f32; N]) {
    let line = &line[..out.len() + N - 1];
    for (x, out) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (b, tap) in taps.iter().enumerate() {
            sum += tap * line[x + N - 1 - b];
        }
        *out += sum;
    }
}

/// Several taps at a time, to load and store `out` less often.
#[inline(always)]
fn add_in_groups(out: &mut [f64], line: &[f64], taps: &[f64]) {
    let (fours, rest) = taps.as_chunks::<4>();
    for (i, taps) in fours.iter().rev().enumerate() {
        add_taps(out, &line[4 * i + rest.len()..], taps);
    }
    match *rest {
        [a] => add_taps(out, line, &[a]),
        [a, b] => add_taps(out, line, &[a, b]),
        [a, b, c] => add_taps(out, line, &[a, b, c]),
        _ => {}
    }
}

#[inline(always)]
fn add_taps<const N: usize>(out: &mut [f64], line: &[f64], taps: &[f64; N]) {
    let line = &line[..out.len() + N - 1];
    for (x, out) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (b, tap) in taps.iter().enumerate() {
            sum += tap * line[x + N - 1 - b];
        }
        *out += sum;
    }
}

/// The normal equations of a weighted fit.
pub(crate) struct WeightedNormal {
    /// The lower triangle, column by column.
    pub matrix: Vec<f64>,
    pub right: Vec<f64>,
    /// False when they are estimates from a sample of the pixels.
    pub exact: bool,
}

impl WeightedNormal {
    /// `sums` holds the lower triangle, column by column, of the products of
    /// the `n` images of the system and the science image, which comes last.
    pub fn new(sums: &[f64], n: usize, exact: bool) -> Self {
        let columns = || sums.chunks_exact(n + 1).take(n);
        WeightedNormal {
            matrix: columns().flat_map(|c| &c[..n]).copied().collect(),
            right: columns().map(|c| c[n]).collect(),
            exact,
        }
    }
}

/// The factors of a symmetric positive matrix, scaled to a unit diagonal.
pub(crate) struct Factor {
    scale: Vec<f64>,
    factor: Kind,
    /// Whether the matrix is far enough from singular that its own rounding
    /// errors do not show in a solution.
    pub steady: bool,
}

/// The least diagonal of the triangular factor for that.
const STEADY: f64 = 1e-3;

enum Kind {
    Cholesky(faer::linalg::solvers::Llt<f64>),
    Pivoted(faer::linalg::solvers::Lblt<f64>),
}

impl Factor {
    /// `matrix` holds the lower triangle, column by column.
    pub fn new(mut matrix: Vec<f64>, n: usize) -> Result<Self, Error> {
        let scale: Vec<f64> = (0..n).map(|i| 1.0 / matrix[i * n + i].sqrt()).collect();
        if scale.iter().any(|s| !s.is_finite()) {
            return Err(Error::Singular);
        }
        matrix
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(j, column)| {
                for (value, s) in column.iter_mut().zip(&scale) {
                    *value *= s * scale[j];
                }
            });
        let matrix = faer::MatRef::from_column_major_slice(&matrix, n, n);
        let mut steady = false;
        // Rounding can leave a nearly singular matrix slightly indefinite.
        let factor = match matrix.llt(faer::Side::Lower) {
            Ok(llt) => {
                steady = (0..n).all(|i| llt.L()[(i, i)] > STEADY);
                Kind::Cholesky(llt)
            }
            Err(_) => Kind::Pivoted(matrix.lblt(faer::Side::Lower)),
        };
        Ok(Factor {
            scale,
            factor,
            steady,
        })
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        use faer::linalg::solvers::Solve;
        let mut x = faer::Mat::from_fn(b.len(), 1, |i, _| b[i] * self.scale[i]);
        match &self.factor {
            Kind::Cholesky(f) => f.solve_in_place(x.as_mut()),
            Kind::Pivoted(f) => f.solve_in_place(x.as_mut()),
        }
        self.scale
            .iter()
            .enumerate()
            .map(|(i, s)| s * x[(i, 0)])
            .collect()
    }
}

/// Minimizes over `x` with conjugate gradients, given the product of the
/// system's matrix with a vector and the factors of a matrix close to it.
pub(crate) fn conjugate_gradients(
    apply: impl Fn(&[f64]) -> Vec<f64>,
    near: &Factor,
    b: &[f64],
) -> Result<(Vec<f64>, usize), Error> {
    const TOLERANCE: f64 = 1e-11;
    const ACCEPTED: f64 = 1e-7;
    const MAX_ITERATIONS: usize = 300;

    let mut x = near.solve(b);
    let start = dot(b, &x);
    if start == 0.0 {
        return Ok((x, 0));
    }
    let mut r: Vec<f64> = b.iter().zip(apply(&x)).map(|(b, a)| b - a).collect();
    let mut z = near.solve(&r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut iterations = 0;
    // Relative to the fitted light, whatever the units of the images.
    let size = |rz: f64| (rz / start).abs().sqrt();
    while size(rz) > TOLERANCE && iterations < MAX_ITERATIONS {
        let ap = apply(&p);
        let step = rz / dot(&p, &ap);
        for i in 0..x.len() {
            x[i] += step * p[i];
            r[i] -= step * ap[i];
        }
        z = near.solve(&r);
        let next = dot(&r, &z);
        for (p, z) in p.iter_mut().zip(&z) {
            *p = z + next / rz * *p;
        }
        rz = next;
        iterations += 1;
    }
    let residual = size(rz);
    if residual.is_nan() {
        return Err(Error::Singular);
    }
    if residual > ACCEPTED {
        return Err(Error::NotConverged {
            iterations,
            residual,
        });
    }
    Ok((x, iterations))
}

/// The product of a symmetric matrix, given by its lower triangle, and a vector.
pub(crate) fn symmetric_product(matrix: &[f64], x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for (j, column) in matrix.chunks_exact(x.len()).enumerate() {
        out[j] += column[j] * x[j];
        for i in j + 1..x.len() {
            out[i] += column[i] * x[j];
            out[j] += column[i] * x[i];
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn multiply<A: Pixel, B: Pixel>(a: ArrayView2<A>, b: ArrayView2<B>) -> Array2<f64> {
    Zip::from(a)
        .and(b)
        .par_map_collect(|a, b| a.value() * b.value())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Basis, Model, Scaling};

    #[test]
    fn weighted_normal_is_repeatable() {
        let shape = (128, 128);
        let model = Model {
            half_width: 1,
            kernel: Basis::Polynomial { degree: 1 },
            scaling: Scaling::Constant,
            background: None,
            regularization: None,
        };
        let system = System::new(&model, [shape.0, shape.1], [shape.0, shape.1]);
        let science = Array2::from_shape_fn(shape, |(y, x)| ((y * 7 + x * 13) % 97) as f32 * 0.1);
        let reference = Array2::from_shape_fn(shape, |(y, x)| ((y * 11 + x * 5) % 89) as f32 * 0.1);
        let pixels: Vec<([usize; 2], f64)> = (2..shape.0 - 2)
            .flat_map(|y| (2..shape.1 - 2).map(move |x| ([y, x], 1.0)))
            .collect();
        let first = system.normal_sums(science.view(), reference.view(), &pixels);
        for _ in 0..4 {
            let again = system.normal_sums(science.view(), reference.view(), &pixels);
            assert_eq!(first, again);
        }
        // Independent of Rayon thread count.
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| system.normal_sums(science.view(), reference.view(), &pixels))
        };
        assert_eq!(run(2), run(6));
    }
}
