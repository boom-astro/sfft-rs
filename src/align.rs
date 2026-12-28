use std::f64::consts::FRAC_PI_3;

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, ArrayViewMut1, Axis, CowArray, Ix2};

use crate::subtract::fill;
use crate::{Pixel, Wcs};

/// Pixels between the positions that are projected exactly.
const STEP: usize = 16;
/// A share of the light too small for its pixel to matter.
const NEGLIGIBLE: f64 = 1e-6;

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
            Interpolation::Lanczos3 => {
                // The nearest pixel's distance is the one whose sine must be exact.
                let nearest = t.round();
                let near = t - nearest;
                let mut weights = [0.0; 6];
                if near.abs() < f64::EPSILON {
                    weights[2 + nearest as usize] = 1.0;
                    return (weights, 6, 2);
                }
                // Up to a shared factor, the others' are thirds of a turn away.
                let (sin, cos) = (near * FRAC_PI_3).sin_cos();
                let (half, side) = (-0.5 * sin, 0.75f64.sqrt() * cos);
                let sines = [sin, half - side, half + side];
                for (i, weight) in weights.iter_mut().enumerate() {
                    let pixels = 2 + nearest as usize + 3 - i;
                    let d = near + pixels as f64 - 3.0;
                    *weight = sines[pixels % 3] / (d * d);
                }
                let sum: f64 = weights.iter().sum();
                weights.iter_mut().for_each(|w| *w /= sum);
                (weights, 6, 2)
            }
        }
    }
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
        for (i, wy) in wy.iter().enumerate() {
            for (j, wx) in wx.iter().enumerate() {
                let node = self.lattice[[first_y + i, first_x + j]];
                out[0] += wy * wx * node[0];
                out[1] += wy * wx * node[1];
            }
        }
        out
    }

    /// The change in the other image's `[y, x]` per pixel along this one's y and
    /// x: element `[i][j]` is the derivative of coordinate `i` along axis `j`.
    pub fn jacobian(&self, [y, x]: [f64; 2]) -> [[f64; 2]; 2] {
        let along = |a: [f64; 2], b: [f64; 2]| {
            let (a, b) = (self.at(a), self.at(b));
            [b[0] - a[0], b[1] - a[1]]
        };
        let dy = along([y - 0.5, x], [y + 0.5, x]);
        let dx = along([y, x - 0.5], [y, x + 0.5]);
        [[dy[0], dx[0]], [dy[1], dx[1]]]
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
        self.rows(out.axis_iter_mut(Axis(0)).into_par_iter(), |out, at| {
            sampler.row(at, out);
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
            |(out, out_variance, mut out_sources), at| {
                image.row(at, out);
                variance.row(at, out_variance);
                for (out, &at) in out_sources.iter_mut().zip(at) {
                    let light = bilinear(&sources, at, |s| f64::from(u8::from(s)));
                    *out = light >= share;
                }
            },
        );
        (out, out_variance, out_sources)
    }

    /// Calls `each` with every row and the positions of its pixels in the other
    /// image.
    fn rows<R: Send>(
        &self,
        rows: impl IndexedParallelIterator<Item = R>,
        each: impl Fn(R, &[[f64; 2]]) + Sync,
    ) {
        let columns: Vec<_> = (0..self.shape.1)
            .map(|x| cubic(x as f64, self.lattice.ncols()))
            .collect();
        rows.enumerate().for_each_init(
            || {
                (
                    vec![[0.0; 2]; self.lattice.ncols()],
                    vec![[0.0; 2]; columns.len()],
                )
            },
            |(line, positions), (y, row)| {
                let (first, wy) = cubic(y as f64, self.lattice.nrows());
                for (j, node) in line.iter_mut().enumerate() {
                    let at = |i: usize, k: usize| self.lattice[[first + i, j]][k];
                    *node = std::array::from_fn(|k| (0..4).map(|i| wy[i] * at(i, k)).sum());
                }
                for (position, (first, wx)) in positions.iter_mut().zip(&columns) {
                    let nodes = &line[*first..first + 4];
                    *position = std::array::from_fn(|k| (0..4).map(|j| wx[j] * nodes[j][k]).sum());
                }
                each(row, positions);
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

/// Reads an image between its pixels.
enum Sampler<'a, P> {
    Bilinear(ArrayView2<'a, P>),
    Lanczos3 {
        image: ArrayView2<'a, P>,
        filled: CowArray<'a, P, Ix2>,
    },
}

impl<'a, P: Pixel> Sampler<'a, P> {
    fn new(image: ArrayView2<'a, P>, interpolation: Interpolation) -> Self {
        match interpolation {
            Interpolation::Bilinear => Sampler::Bilinear(image),
            Interpolation::Lanczos3 => Sampler::Lanczos3 {
                image,
                filled: fill(image, 3),
            },
        }
    }

    fn row(&self, positions: &[[f64; 2]], mut out: ArrayViewMut1<P>) {
        for (out, &at) in out.iter_mut().zip(positions) {
            *out = P::from_value(match self {
                Sampler::Bilinear(image) => bilinear(image, at, P::value),
                Sampler::Lanczos3 { image, filled } => {
                    if bilinear(image, at, P::value).is_nan() {
                        f64::NAN
                    } else {
                        interpolate(filled, at, Interpolation::Lanczos3, Outside::Edge)
                    }
                }
            });
        }
    }
}

/// The value at a position between four pixels; NaN if one that matters is
/// missing or outside.
fn bilinear<T: Copy>(image: &ArrayView2<T>, [y, x]: [f64; 2], value: impl Fn(T) -> f64) -> f64 {
    let (top, left) = (y.floor(), x.floor());
    let (ty, tx) = (y - top, x - left);
    let weights = [
        (1.0 - ty) * (1.0 - tx),
        (1.0 - ty) * tx,
        ty * (1.0 - tx),
        ty * tx,
    ];
    let (ny, nx) = image.dim();
    if top >= 0.0 && left >= 0.0 && y < ny as f64 - 1.0 && x < nx as f64 - 1.0 {
        let (y, x) = (top as usize, left as usize);
        let sum = weights[0] * value(image[[y, x]])
            + weights[1] * value(image[[y, x + 1]])
            + weights[2] * value(image[[y + 1, x]])
            + weights[3] * value(image[[y + 1, x + 1]]);
        if sum.is_finite() {
            return sum;
        }
    }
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
    fn positions_behind_the_sky_have_no_value() {
        let none = Mapping::new((20, 20), |_| None);
        let out = none.resample(ramp((20, 20)).view(), Interpolation::Bilinear);
        assert!(out.iter().all(|v| v.is_nan()));
    }
}
