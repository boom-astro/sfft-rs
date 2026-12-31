use std::f64::consts::{FRAC_PI_3, TAU};
use std::ops::Range;

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, ArrayViewMut1, Axis, CowArray, Ix2};
use rustfft::num_complex::Complex64;

use crate::fourier::{Fft2, even_fast_size};
use crate::subtract::fill;
use crate::wide::with_avx2;
use crate::{Pixel, Wcs};

/// Pixels between the positions that are projected exactly.
const STEP: usize = 16;
/// A share of the light too small for its pixel to matter.
const NEGLIGIBLE: f64 = 1e-6;
/// Positions whose weights are found together.
const BLOCK: usize = 64;
/// The pixels that tell where between the other image's pixels this one's fall.
const PLACES: usize = 256;
const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;

/// How a value between pixels is found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    #[default]
    Bilinear,
    /// Keeps more of the sharpness, and rings around sharp features.
    Lanczos3,
}

impl Interpolation {
    /// The weights of the pixels around a position `t` past one of them, and how
    /// many pixels before that one they start.
    fn weights(self, t: f64) -> ([f64; 6], usize, usize) {
        match self {
            Interpolation::Bilinear => ([1.0 - t, t, 0.0, 0.0, 0.0, 0.0], 2, 0),
            Interpolation::Lanczos3 => (lanczos(&[t]).map(|[weight]| weight), 6, 2),
        }
    }
}

/// The six Lanczos-3 weights for fractional offset `t` in `[0, 1)`.
#[inline]
pub(crate) fn lanczos_weights(t: f64) -> [f64; 6] {
    lanczos(&[t]).map(|[w]| w)
}

/// The weights of the six pixels around each position `t` past the third.
#[inline(always)]
fn lanczos<const N: usize>(t: &[f64; N]) -> [[f64; N]; 6] {
    let mut weights = [[0.0; N]; 6];
    for (p, t) in t.iter().enumerate() {
        // The nearest pixel's distance is the one whose sine must be exact.
        let nearest = if *t < 0.5 { 0.0 } else { 1.0 };
        let near = t - nearest;
        let near = if near.abs() < f64::EPSILON {
            f64::EPSILON
        } else {
            near
        };
        // Up to a shared factor, the others' are thirds of a turn away.
        let (sin, cos) = sin_cos(near * FRAC_PI_3);
        let (half, side) = (-0.5 * sin, HALF_SQRT_3 * cos);
        let sines = if nearest == 0.0 {
            [half + side, half - side, sin]
        } else {
            [sin, half + side, half - side]
        };
        let mut sum = 0.0;
        for i in 0..6 {
            let d = near + (nearest + 2.0 - i as f64);
            weights[i][p] = sines[i % 3] / (d * d);
            sum += weights[i][p];
        }
        for weight in &mut weights {
            weight[p] /= sum;
        }
    }
    weights
}

/// The sine and cosine of an angle up to a twelfth of a turn, from their series:
/// unlike the library's, several can be found at once.
#[inline(always)]
fn sin_cos(angle: f64) -> (f64, f64) {
    let square = angle * angle;
    let series = |first: f64| {
        let mut sum = 1.0;
        for i in (0..7).rev() {
            let n = first + 2.0 * i as f64;
            sum = 1.0 - square * (1.0 / (n * (n + 1.0))) * sum;
        }
        sum
    };
    (angle * series(2.0), series(1.0))
}

/// Where the pixels of one image fall on another.
#[derive(Debug, Clone)]
pub struct Mapping {
    pub(crate) shape: (usize, usize),
    /// Positions of every `STEP`th pixel, from one step before the first.
    pub(crate) lattice: Array2<[f64; 2]>,
}

impl Mapping {
    /// From an image of the given shape to another one, through the sky.
    pub fn between(from: &Wcs, to: &Wcs, shape: (usize, usize)) -> Mapping {
        Mapping::new(shape, |position| to.locate(from.direction(position)))
    }

    /// From a function that takes a position `[y, x]` of one image to the other;
    /// it is evaluated at every 16th pixel and must be smooth.
    pub fn new(
        shape: (usize, usize),
        project: impl Fn([f64; 2]) -> Option<[f64; 2]> + Sync,
    ) -> Mapping {
        let nodes = |n: usize| n.saturating_sub(1) / STEP + 4;
        let mut lattice = Array2::from_elem((nodes(shape.0), nodes(shape.1)), [f64::NAN; 2]);
        let pixel = |node: usize| node as f64 * STEP as f64 - STEP as f64;
        lattice
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(i, mut row)| {
                for (j, out) in row.iter_mut().enumerate() {
                    *out = project([pixel(i), pixel(j)]).unwrap_or([f64::NAN; 2]);
                }
            });
        Mapping { shape, lattice }
    }

    /// The position in the other image of a position in this one.
    pub fn at(&self, position: [f64; 2]) -> [f64; 2] {
        let (first_y, wy) = cubic(position[0], self.lattice.nrows());
        let (first_x, wx) = cubic(position[1], self.lattice.ncols());
        let mut out = [0.0; 2];
        if let Some(slice) = self.lattice.as_slice() {
            let nx = self.lattice.ncols();
            for (i, &wyi) in wy.iter().enumerate() {
                let row = &slice[(first_y + i) * nx + first_x..][..4];
                let ry0 =
                    wx[0] * row[0][0] + wx[1] * row[1][0] + wx[2] * row[2][0] + wx[3] * row[3][0];
                let ry1 =
                    wx[0] * row[0][1] + wx[1] * row[1][1] + wx[2] * row[2][1] + wx[3] * row[3][1];
                out[0] += wyi * ry0;
                out[1] += wyi * ry1;
            }
        } else {
            for (i, wy) in wy.iter().enumerate() {
                for (j, wx) in wx.iter().enumerate() {
                    let node = self.lattice[[first_y + i, first_x + j]];
                    out[0] += wy * wx * node[0];
                    out[1] += wy * wx * node[1];
                }
            }
        }
        out
    }

    /// Both [`at`](Self::at) and the analytical [`jacobian`](Self::jacobian) from a single
    /// 4x4 lattice lookup.
    pub fn at_and_jacobian(&self, position: [f64; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
        let (first_y, wy, dwy) = cubic_with_deriv(position[0], self.lattice.nrows());
        let (first_x, wx, dwx) = cubic_with_deriv(position[1], self.lattice.ncols());
        let (mut val, mut dy, mut dx) = ([0.0; 2], [0.0; 2], [0.0; 2]);
        if let Some(slice) = self.lattice.as_slice() {
            let nx = self.lattice.ncols();
            for i in 0..4 {
                let row = &slice[(first_y + i) * nx + first_x..][..4];
                let (mut r0, mut r1, mut dr0, mut dr1) = (0.0, 0.0, 0.0, 0.0);
                for j in 0..4 {
                    let n = row[j];
                    r0 += wx[j] * n[0];
                    r1 += wx[j] * n[1];
                    dr0 += dwx[j] * n[0];
                    dr1 += dwx[j] * n[1];
                }
                val[0] += wy[i] * r0;
                val[1] += wy[i] * r1;
                dy[0] += dwy[i] * r0;
                dy[1] += dwy[i] * r1;
                dx[0] += wy[i] * dr0;
                dx[1] += wy[i] * dr1;
            }
        } else {
            for i in 0..4 {
                let (mut r0, mut r1, mut dr0, mut dr1) = (0.0, 0.0, 0.0, 0.0);
                for j in 0..4 {
                    let n = self.lattice[[first_y + i, first_x + j]];
                    r0 += wx[j] * n[0];
                    r1 += wx[j] * n[1];
                    dr0 += dwx[j] * n[0];
                    dr1 += dwx[j] * n[1];
                }
                val[0] += wy[i] * r0;
                val[1] += wy[i] * r1;
                dy[0] += dwy[i] * r0;
                dy[1] += dwy[i] * r1;
                dx[0] += wy[i] * dr0;
                dx[1] += wy[i] * dr1;
            }
        }
        (val, [[dy[0], dx[0]], [dy[1], dx[1]]])
    }

    /// The change in the other image's `[y, x]` per pixel along this one's y and
    /// x: element `[i][j]` is the derivative of coordinate `i` along axis `j`.
    pub fn jacobian(&self, position: [f64; 2]) -> [[f64; 2]; 2] {
        self.at_and_jacobian(position).1
    }

    /// The other image on this one's pixels.
    ///
    /// Values are interpolated as they are, as a surface brightness. A pixel is
    /// NaN where one of the four around its position is missing or outside.
    pub fn resample<P: Pixel>(
        &self,
        image: ArrayView2<P>,
        interpolation: Interpolation,
    ) -> Array2<P> {
        let mut out = Array2::from_elem(self.shape, P::from_value(0.0));
        let sampler = Sampler::new(image, interpolation);
        self.rows(out.axis_iter_mut(Axis(0)).into_par_iter(), |out, places| {
            sampler.row(places, out);
        });
        out
    }

    /// The other image, its variance and the pixels of its sources on this one's
    /// pixels. A pixel is a source's when `share` of it is.
    pub(crate) fn resample_exposure<P: Pixel>(
        &self,
        image: ArrayView2<P>,
        variance: ArrayView2<P>,
        sources: ArrayView2<bool>,
        interpolation: Interpolation,
        share: f64,
    ) -> (Array2<P>, Array2<P>, Array2<bool>) {
        let mut out = Array2::from_elem(self.shape, P::from_value(0.0));
        let mut out_variance = out.clone();
        let mut out_sources = Array2::from_elem(self.shape, false);
        let image = Sampler::new(image, interpolation);
        // Interpolated variance leaves out the noise that neighbouring pixels
        // then share, but keeps the noise of a sum over many pixels right.
        let variance = Sampler::new(variance, Interpolation::Bilinear);
        let rows = (
            out.axis_iter_mut(Axis(0)),
            out_variance.axis_iter_mut(Axis(0)),
            out_sources.axis_iter_mut(Axis(0)),
        );
        self.rows(
            rows.into_par_iter(),
            |(out, out_variance, mut out_sources), places| {
                image.row(places, out);
                variance.row(places, out_variance);
                find_sources(sources, share, places, contiguous(&mut out_sources));
            },
        );
        (out, out_variance, out_sources)
    }

    /// Calls `each` with every row and the places of its pixels in the other
    /// image.
    fn rows<R: Send>(
        &self,
        rows: impl IndexedParallelIterator<Item = R>,
        each: impl Fn(R, &[Place]) + Sync,
    ) {
        let columns: Vec<_> = (0..self.shape.1)
            .map(|x| cubic(x as f64, self.lattice.ncols()))
            .collect();
        rows.enumerate().for_each_init(
            || {
                (
                    vec![[0.0; 2]; self.lattice.ncols()],
                    vec![Place::default(); columns.len()],
                )
            },
            |(line, places), (y, row)| {
                let (first, wy) = cubic(y as f64, self.lattice.nrows());
                for (j, node) in line.iter_mut().enumerate() {
                    let at = |i: usize, k: usize| self.lattice[[first + i, j]][k];
                    *node = std::array::from_fn(|k| (0..4).map(|i| wy[i] * at(i, k)).sum());
                }
                find_places(line, &columns, places);
                each(row, places);
            },
        );
    }

    /// A PSF stamp of the other image as it looks at a position of this one:
    /// turned and stretched as the pixels are, its total flux kept.
    pub fn resample_psf(
        &self,
        psf: ArrayView2<f64>,
        position: [f64; 2],
        interpolation: Interpolation,
    ) -> Array2<f64> {
        let [[a, b], [c, d]] = self.jacobian(position);
        let area = (a * d - b * c).abs();
        let center = [psf.nrows(), psf.ncols()].map(|n| (n as f64 - 1.0) / 2.0);
        let psf = psf.as_standard_layout();
        Array2::from_shape_fn(psf.dim(), |(y, x)| {
            let (dy, dx) = (y as f64 - center[0], x as f64 - center[1]);
            let there = [center[0] + a * dy + b * dx, center[1] + c * dy + d * dx];
            area * interpolate(&psf, there, interpolation, Outside::Zero)
        })
    }

    /// The PSF, of unit sum, that the sources of the other image have after
    /// [`resample`](Self::resample) on some rows and columns of this one: turned and
    /// stretched as the pixels are in their middle, and smoothed as much as the
    /// interpolation does there on average.
    pub(crate) fn psf_after_resampling(
        &self,
        psf: ArrayView2<f64>,
        [rows, columns]: [Range<usize>; 2],
        interpolation: Interpolation,
    ) -> Array2<f64> {
        let middle = [&rows, &columns].map(|r| (r.start + r.end) as f64 / 2.0 - 0.5);
        let [[a, b], [c, d]] = self.jacobian(middle);
        // Places without a pattern, which could repeat the same part of a pixel.
        let place = |pixels: &Range<usize>, k: usize, step: f64| {
            (pixels.start as f64 + (k as f64 * step).fract() * pixels.len() as f64).floor()
        };
        let places = (0..PLACES).map(|k| {
            let at = [
                place(&rows, k, 0.618_033_988_749_895),
                place(&columns, k, 0.414_213_562_373_095),
            ];
            self.at(at).map(|v| v - v.floor())
        });
        let places: Vec<[f64; 2]> = places.filter(|p| p.iter().all(|v| v.is_finite())).collect();

        // Room for the corners of a stamp that is turned.
        let side = even_fast_size(2 * psf.nrows().max(psf.ncols()));
        let fft = Fft2::new([side; 2]);
        let frequency = |k: usize| {
            let f = k as f64 / side as f64;
            if 2 * k < side { f } else { f - 1.0 }
        };
        let wave = |turns: f64| Complex64::from_polar(1.0, TAU * turns);
        let smoothing = |axis: usize| -> Vec<Complex64> {
            let factor = |k: usize| {
                let sum: Complex64 = places
                    .iter()
                    .flat_map(|past| {
                        let past = past[axis];
                        let (weights, n, before) = interpolation.weights(past);
                        (0..n).map(move |i| {
                            weights[i] * wave(frequency(k) * (i as f64 - before as f64 - past))
                        })
                    })
                    .sum();
                sum / places.len() as f64
            };
            (0..side).map(factor).collect()
        };
        let smoothing = [smoothing(0), smoothing(1)];
        let mut spectrum = fft.kernel(psf);
        for (c, column) in spectrum.chunks_exact_mut(side).enumerate() {
            // A column stands for the one of the opposite frequency too.
            let times = if c == 0 || 2 * c == side { 1.0 } else { 2.0 };
            for (value, along_y) in column.iter_mut().zip(&smoothing[0]) {
                *value *= times * along_y * smoothing[1][c];
            }
        }
        let center = [psf.nrows() / 2, psf.ncols() / 2].map(|n| n as f64);
        let out = Array2::from_shape_fn(psf.dim(), |(y, x)| {
            let (dy, dx) = (y as f64 - center[0], x as f64 - center[1]);
            let there = [a * dy + b * dx, c * dy + d * dx];
            let along_y: Vec<Complex64> =
                (0..side).map(|k| wave(frequency(k) * there[0])).collect();
            let columns = spectrum.chunks_exact(side).enumerate().map(|(c, column)| {
                let sum: Complex64 = column.iter().zip(&along_y).map(|(v, w)| v * w).sum();
                (sum * wave(frequency(c) * there[1])).re
            });
            columns.sum::<f64>()
        });
        let sum = out.sum();
        out / sum
    }
}

/// The first of the four lattice nodes around a pixel, and their weights in the
/// cubic through them.
fn cubic(position: f64, nodes: usize) -> (usize, [f64; 4]) {
    let cells = position / STEP as f64;
    let first = (cells.floor().max(0.0) as usize).min(nodes - 4);
    let t = cells - first as f64;
    let weights = [
        -t * (t - 1.0) * (t - 2.0) / 6.0,
        (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
        -(t + 1.0) * t * (t - 2.0) / 2.0,
        (t + 1.0) * t * (t - 1.0) / 6.0,
    ];
    (first, weights)
}

/// [`cubic`] together with the derivative of its weights with respect to `position`.
fn cubic_with_deriv(position: f64, nodes: usize) -> (usize, [f64; 4], [f64; 4]) {
    let inv_step = 1.0 / STEP as f64;
    let cells = position * inv_step;
    let first = (cells.floor().max(0.0) as usize).min(nodes - 4);
    let t = cells - first as f64;
    let t2 = t * t;
    let weights = [
        -t * (t - 1.0) * (t - 2.0) / 6.0,
        (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
        -(t + 1.0) * t * (t - 2.0) / 2.0,
        (t + 1.0) * t * (t - 1.0) / 6.0,
    ];
    let derivs = [
        (-3.0 * t2 + 6.0 * t - 2.0) * (inv_step / 6.0),
        (3.0 * t2 - 4.0 * t - 1.0) * (inv_step / 2.0),
        (-3.0 * t2 + 2.0 * t + 2.0) * (inv_step / 2.0),
        (3.0 * t2 - 1.0) * (inv_step / 6.0),
    ];
    (first, weights, derivs)
}

/// Reads an image between its pixels.
enum Sampler<'a, P> {
    Bilinear(ArrayView2<'a, P>),
    Lanczos3 {
        image: ArrayView2<'a, P>,
        filled: CowArray<'a, P, Ix2>,
        has_nan: bool,
    },
}

impl<'a, P: Pixel> Sampler<'a, P> {
    fn new(image: ArrayView2<'a, P>, interpolation: Interpolation) -> Self {
        match interpolation {
            Interpolation::Bilinear => Sampler::Bilinear(image),
            Interpolation::Lanczos3 => {
                let filled = fill(image, 3);
                let has_nan = filled.is_owned();
                Sampler::Lanczos3 {
                    image,
                    filled,
                    has_nan,
                }
            }
        }
    }

    fn row(&self, places: &[Place], mut out: ArrayViewMut1<P>) {
        let out = contiguous(&mut out);
        match self {
            Sampler::Bilinear(image) => bilinear_row(*image, places, out),
            Sampler::Lanczos3 {
                image,
                filled,
                has_nan,
            } => {
                lanczos_row(*image, filled.view(), *has_nan, places, out);
            }
        }
    }
}

fn contiguous<'a, T>(row: &'a mut ArrayViewMut1<T>) -> &'a mut [T] {
    row.as_slice_mut().expect("images are stored row by row")
}

with_avx2! {
/// The place of each pixel of a row, given the lattice nodes along it and the
/// weights of the four around each pixel.
fn find_places(line: &[[f64; 2]], columns: &[(usize, [f64; 4])], out: &mut [Place]) {
    for (out, (first, weights)) in out.iter_mut().zip(columns) {
        let mut position = [0.0; 2];
        for (node, w) in line[*first..first + 4].iter().zip(weights) {
            position[0] += w * node[0];
            position[1] += w * node[1];
        }
        *out = Place::new(position);
    }
}

fn find_sources(sources: ArrayView2<bool>, share: f64, places: &[Place], out: &mut [bool]) {
    let pixels = sources.as_slice();
    let nx = sources.ncols();
    for (out, place) in out.iter_mut().zip(places) {
        *out = place.bilinear_slice(&sources, pixels, nx, |s| f64::from(u8::from(s))) >= share;
    }
}

fn bilinear_row[P: Pixel](image: ArrayView2<P>, places: &[Place], out: &mut [P]) {
    let pixels = image.as_slice();
    let nx = image.ncols();
    for (out, place) in out.iter_mut().zip(places) {
        *out = P::from_value(place.bilinear_slice(&image, pixels, nx, P::value));
    }
}

/// NaN where [`bilinear_row`] is; `filled` has values in the missing pixels.
fn lanczos_row[P: Pixel](
    image: ArrayView2<P>,
    filled: ArrayView2<P>,
    has_nan: bool,
    places: &[Place],
    out: &mut [P],
) {
    let dim = image.dim();
    let img_pixels = image.as_slice();
    let filled_pixels = filled.as_slice();
    let nx = filled.ncols();
    for (out, places) in out.chunks_mut(BLOCK).zip(places.chunks(BLOCK)) {
        let mut past = [[0.0; BLOCK]; 2];
        for (p, place) in places.iter().enumerate() {
            past[0][p] = place.past[0];
            past[1][p] = place.past[1];
        }
        let weights = [lanczos(&past[0]), lanczos(&past[1])];
        for (p, (out, place)) in out.iter_mut().zip(places).enumerate() {
            let missing = if !has_nan {
                if place.first(dim, 2, 0).is_some() {
                    false
                } else {
                    place.bilinear(&image, P::value).is_nan()
                }
            } else if let (Some([y, x]), Some(pixels)) = (place.first(dim, 2, 0), img_pixels) {
                let r0 = y * nx + x;
                let r1 = r0 + nx;
                let sum = pixels[r0].value()
                    + pixels[r0 + 1].value()
                    + pixels[r1].value()
                    + pixels[r1 + 1].value();
                if sum.is_finite() {
                    false
                } else {
                    place.bilinear(&image, P::value).is_nan()
                }
            } else {
                place.bilinear(&image, P::value).is_nan()
            };
            *out = P::from_value(if missing {
                f64::NAN
            } else {
                place.lanczos(&filled, filled_pixels, nx, &weights, p)
            });
        }
    }
}
}

/// A position in an image: the pixel at or before it along each axis, and how
/// far past that one it is.
#[derive(Clone, Copy, Default)]
struct Place {
    corner: [f64; 2],
    past: [f64; 2],
}

impl Place {
    #[inline(always)]
    fn new([y, x]: [f64; 2]) -> Place {
        let corner = [y.floor(), x.floor()];
        Place {
            corner,
            past: [y - corner[0], x - corner[1]],
        }
    }

    /// The first of `n` pixels along each axis, `before` of them before the
    /// corner, if the image has them all.
    #[inline(always)]
    fn first(&self, (ny, nx): (usize, usize), n: usize, before: usize) -> Option<[usize; 2]> {
        let (y, x) = (
            self.corner[0] - before as f64,
            self.corner[1] - before as f64,
        );
        let inside = y >= 0.0 && x >= 0.0 && y + n as f64 <= ny as f64 && x + n as f64 <= nx as f64;
        inside.then_some([y as usize, x as usize])
    }

    /// The value between four pixels; NaN if one that matters is missing or
    /// outside. Uses contiguous slice indexing when available.
    #[inline(always)]
    fn bilinear_slice<T: Copy>(
        &self,
        image: &ArrayView2<T>,
        pixels: Option<&[T]>,
        nx: usize,
        value: impl Fn(T) -> f64,
    ) -> f64 {
        let [ty, tx] = self.past;
        let weights = [
            (1.0 - ty) * (1.0 - tx),
            (1.0 - ty) * tx,
            ty * (1.0 - tx),
            ty * tx,
        ];
        if let Some([y, x]) = self.first(image.dim(), 2, 0) {
            let sum = if let Some(pixels) = pixels {
                let r0 = y * nx + x;
                let r1 = r0 + nx;
                weights[0] * value(pixels[r0])
                    + weights[1] * value(pixels[r0 + 1])
                    + weights[2] * value(pixels[r1])
                    + weights[3] * value(pixels[r1 + 1])
            } else {
                weights[0] * value(image[[y, x]])
                    + weights[1] * value(image[[y, x + 1]])
                    + weights[2] * value(image[[y + 1, x]])
                    + weights[3] * value(image[[y + 1, x + 1]])
            };
            if sum.is_finite() {
                return sum;
            }
        }
        self.bilinear_of_some(image, weights, value)
    }

    #[inline(always)]
    fn bilinear<T: Copy>(&self, image: &ArrayView2<T>, value: impl Fn(T) -> f64) -> f64 {
        self.bilinear_slice(image, image.as_slice(), image.ncols(), value)
    }

    #[cold]
    fn bilinear_of_some<T: Copy>(
        &self,
        image: &ArrayView2<T>,
        weights: [f64; 4],
        value: impl Fn(T) -> f64,
    ) -> f64 {
        let [top, left] = self.corner;
        let (mut sum, mut total) = (0.0, 0.0);
        for (k, weight) in weights.into_iter().enumerate() {
            let (y, x) = (top + (k / 2) as f64, left + (k % 2) as f64);
            let inside = y >= 0.0 && x >= 0.0;
            let pixel = inside
                .then(|| image.get([y as usize, x as usize]))
                .flatten();
            match pixel.map(|v| value(*v)).filter(|v| v.is_finite()) {
                Some(v) => {
                    sum += weight * v;
                    total += weight;
                }
                None if weight <= NEGLIGIBLE => {}
                // Also where the position is not a number.
                None => return f64::NAN,
            }
        }
        sum / total
    }

    /// The value between 36 pixels, given the weights along each axis of this
    /// position and others.
    #[inline(always)]
    fn lanczos<P: Pixel>(
        &self,
        image: &ArrayView2<P>,
        pixels: Option<&[P]>,
        nx: usize,
        weights: &[[[f64; BLOCK]; 6]; 2],
        p: usize,
    ) -> f64 {
        let (Some([y, x]), Some(pixels)) = (self.first(image.dim(), 6, 2), pixels) else {
            return self.lanczos_at_edge(image);
        };
        let wy = [
            weights[0][0][p],
            weights[0][1][p],
            weights[0][2][p],
            weights[0][3][p],
            weights[0][4][p],
            weights[0][5][p],
        ];
        let wx = [
            weights[1][0][p],
            weights[1][1][p],
            weights[1][2][p],
            weights[1][3][p],
            weights[1][4][p],
            weights[1][5][p],
        ];
        let mut columns = [0.0f64; 6];
        let mut base = y * nx + x;
        for w in wy {
            let row = &pixels[base..base + 6];
            for j in 0..6 {
                columns[j] += w * row[j].value();
            }
            base += nx;
        }
        let mut sum = 0.0;
        for j in 0..6 {
            sum += columns[j] * wx[j];
        }
        sum
    }

    #[cold]
    fn lanczos_at_edge<P: Pixel>(&self, image: &ArrayView2<P>) -> f64 {
        let position = [self.corner[0] + self.past[0], self.corner[1] + self.past[1]];
        interpolate(image, position, Interpolation::Lanczos3, Outside::Edge)
    }
}

/// What lies beyond an image's edge.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Outside {
    Zero,
    Edge,
}

pub(crate) fn interpolate<P: Pixel, S: ndarray::Data<Elem = P>>(
    image: &ndarray::ArrayBase<S, ndarray::Ix2>,
    position: [f64; 2],
    interpolation: Interpolation,
    outside: Outside,
) -> f64 {
    let corner = position.map(f64::floor);
    let (wy, n, before) = interpolation.weights(position[0] - corner[0]);
    let (wx, ..) = interpolation.weights(position[1] - corner[1]);
    let index = |corner: f64, i: usize, size: usize| {
        let p = corner as i64 + i as i64 - before as i64;
        let inside = p.clamp(0, size as i64 - 1);
        (outside == Outside::Edge || inside == p).then_some(inside as usize)
    };
    let mut sum = 0.0;
    for (i, wy) in wy[..n].iter().enumerate() {
        let Some(y) = index(corner[0], i, image.nrows()) else {
            continue;
        };
        for (j, wx) in wx[..n].iter().enumerate() {
            if let Some(x) = index(corner[1], j, image.ncols()) {
                sum += wy * wx * image[[y, x]].value();
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(shape: (usize, usize)) -> Array2<f64> {
        Array2::from_shape_fn(shape, |(y, x)| 2.0 * y as f64 - 3.0 * x as f64)
    }

    #[test]
    fn a_shift_reads_the_values_at_the_shifted_positions() {
        let shift = Mapping::new((40, 50), |[y, x]| Some([y + 2.25, x - 1.5]));
        for interpolation in [Interpolation::Bilinear, Interpolation::Lanczos3] {
            let out = shift.resample(ramp((40, 50)).view(), interpolation);
            for ((y, x), v) in out.indexed_iter() {
                let expected = 2.0 * (y as f64 + 2.25) - 3.0 * (x as f64 - 1.5);
                let inside = y + 3 < 40 && x >= 2;
                assert_eq!(v.is_finite(), inside, "{y} {x}");
                // Lanczos weights keep a constant but not quite a slope.
                let tolerance = if interpolation == Interpolation::Bilinear {
                    1e-9
                } else {
                    0.1
                };
                if (3..35).contains(&y) && x > 4 {
                    assert!((v - expected).abs() < tolerance, "{v} {expected}");
                }
            }
        }
    }

    #[test]
    fn an_identical_grid_changes_nothing_and_keeps_missing_pixels() {
        let same = Mapping::new((33, 20), |p| Some(p.map(|v| v + 1e-10)));
        let mut image = ramp((33, 20));
        image[[7, 9]] = f64::NAN;
        let out = same.resample(image.view(), Interpolation::Lanczos3);
        for ((p, v), expected) in out.indexed_iter().zip(&image) {
            assert_eq!(v.is_nan(), expected.is_nan(), "{p:?}");
            assert!(v.is_nan() || (v - expected).abs() < 1e-7, "{p:?}");
        }
    }

    #[test]
    fn a_psf_keeps_its_flux_when_the_pixels_differ_in_size() {
        let psf = Array2::from_shape_fn((41, 41), |(y, x)| {
            let r2 = (y as f64 - 20.0).powi(2) + (x as f64 - 20.0).powi(2);
            (-r2 / 2.0 / 9.0).exp() / std::f64::consts::TAU / 9.0
        });
        let map = Mapping::new((100, 100), |[y, x]| {
            Some([1.3 * y + 0.2 * x, 0.9 * x - 0.1 * y])
        });
        let out = map.resample_psf(psf.view(), [50.0, 50.0], Interpolation::Bilinear);
        assert!((out.sum() - 1.0).abs() < 1e-3, "{}", out.sum());
    }

    #[test]
    fn a_resampled_star_has_the_psf_that_is_predicted() {
        let star = |shape: (usize, usize), at: [f64; 2]| {
            Array2::from_shape_fn(shape, |(y, x)| {
                let r2 = (y as f64 - at[0]).powi(2) + (x as f64 - at[1]).powi(2);
                (-r2 / 2.0 / 1.21).exp() / std::f64::consts::TAU / 1.21
            })
        };
        let psf = star((25, 25), [12.0; 2]);
        let there = |[y, x]: [f64; 2]| [0.9 * y - 0.45 * x + 60.0, 0.44 * y + 0.92 * x - 5.0];
        let turned = Mapping::new((100, 100), |p| Some(there(p)));
        let whole = || [0..100, 0..100];
        for interpolation in [Interpolation::Bilinear, Interpolation::Lanczos3] {
            let predicted = turned.psf_after_resampling(psf.view(), whole(), interpolation);
            // The mean of stars on the centres of pixels all over the image.
            let mut mean = Array2::<f64>::zeros((25, 25));
            for (y, x) in (0..10).flat_map(|y| (0..10).map(move |x| (20 + 6 * y, 20 + 6 * x))) {
                let image = star((140, 150), there([y as f64, x as f64]));
                let image = turned.resample(image.view(), interpolation);
                mean += &image.slice(ndarray::s![y - 12..y + 13, x - 12..x + 13]);
            }
            mean /= mean.sum();
            let apart = |psf: &Array2<f64>| {
                (psf - &mean).iter().map(|v| v.abs()).fold(0.0, f64::max) / mean[[12, 12]]
            };
            let without = turned.resample_psf(psf.view(), [49.5; 2], interpolation);
            let (with, without) = (apart(&predicted), apart(&(&without / without.sum())));
            println!("{interpolation:?}: {with:.1e} off, {without:.1e} without the smoothing");
            assert!(with < 0.004 && without > 4.0 * with);
        }
        let same = Mapping::new((100, 100), |p| Some(p.map(|v| v + 3.0)));
        let kept = same.psf_after_resampling(psf.view(), whole(), Interpolation::Lanczos3);
        assert!((kept - &psf / psf.sum()).iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn positions_behind_the_sky_have_no_value() {
        let none = Mapping::new((20, 20), |_| None);
        let out = none.resample(ramp((20, 20)).view(), Interpolation::Bilinear);
        assert!(out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn at_and_jacobian_matches_finite_differences() {
        // Smooth nonlinear distortion spanning multiple STEP=16 cells.
        let warp = Mapping::new((128, 128), |[y, x]| {
            Some([
                1.05 * y - 0.12 * x + 1e-4 * y * x + 5.0,
                0.11 * y + 0.96 * x - 8e-5 * x * x + 3.0,
            ])
        });
        for pos in [[10.3, 14.7], [47.9, 64.0], [80.2, 95.6], [112.5, 31.1]] {
            let (at, jac) = warp.at_and_jacobian(pos);
            assert_eq!(at, warp.at(pos));
            let eps = 1e-4;
            let dy = [
                (warp.at([pos[0] + eps, pos[1]])[0] - warp.at([pos[0] - eps, pos[1]])[0])
                    / (2.0 * eps),
                (warp.at([pos[0] + eps, pos[1]])[1] - warp.at([pos[0] - eps, pos[1]])[1])
                    / (2.0 * eps),
            ];
            let dx = [
                (warp.at([pos[0], pos[1] + eps])[0] - warp.at([pos[0], pos[1] - eps])[0])
                    / (2.0 * eps),
                (warp.at([pos[0], pos[1] + eps])[1] - warp.at([pos[0], pos[1] - eps])[1])
                    / (2.0 * eps),
            ];
            let expected = [[dy[0], dx[0]], [dy[1], dx[1]]];
            for i in 0..2 {
                for j in 0..2 {
                    assert!(
                        (jac[i][j] - expected[i][j]).abs() < 1e-6,
                        "pos={pos:?} [{i}][{j}]: got={} expected={}",
                        jac[i][j],
                        expected[i][j]
                    );
                }
            }
        }
    }
}
