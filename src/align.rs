use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis};

use crate::Wcs;
use crate::subtract::fill;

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
                let sinc = |v: f64| {
                    let v = v * std::f64::consts::PI;
                    if v == 0.0 { 1.0 } else { v.sin() / v }
                };
                let mut weights = std::array::from_fn(|i| {
                    let d = t + 2.0 - i as f64;
                    if d.abs() < 3.0 {
                        sinc(d) * sinc(d / 3.0)
                    } else {
                        0.0
                    }
                });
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
    shape: (usize, usize),
    /// Positions of every `STEP`th pixel, from one step before the first.
    lattice: Array2<[f64; 2]>,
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
    pub fn resample(&self, image: ArrayView2<f64>, interpolation: Interpolation) -> Array2<f64> {
        let filled = fill(image, 3);
        let mut out = Array2::from_elem(self.shape, f64::NAN);
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(y, mut row)| {
                let (first, wy) = cubic(y as f64, self.lattice.nrows());
                let line: Vec<[f64; 2]> = (0..self.lattice.ncols())
                    .map(|j| {
                        let node = |i: usize| self.lattice[[first + i, j]];
                        std::array::from_fn(|k| (0..4).map(|i| wy[i] * node(i)[k]).sum())
                    })
                    .collect();
                for (x, out) in row.iter_mut().enumerate() {
                    let (first, wx) = cubic(x as f64, line.len());
                    let position =
                        std::array::from_fn(|k| (0..4).map(|j| wx[j] * line[first + j][k]).sum());
                    if has_value(image, position) {
                        *out = interpolate(&filled, position, interpolation, Outside::Edge);
                    }
                }
            });
        out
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

/// Whether the pixels around a position that share in its bilinear value all
/// have one.
fn has_value(image: ArrayView2<f64>, position: [f64; 2]) -> bool {
    if !position.iter().all(|p| p.is_finite()) {
        return false;
    }
    let corner = position.map(f64::floor);
    let share = |axis: usize, step: usize| {
        let t = position[axis] - corner[axis];
        if step == 0 { 1.0 - t } else { t }
    };
    (0..4).all(|k| {
        let (dy, dx) = (k / 2, k % 2);
        let (y, x) = (corner[0] + dy as f64, corner[1] + dx as f64);
        share(0, dy) * share(1, dx) <= NEGLIGIBLE
            || (y >= 0.0
                && x >= 0.0
                && image
                    .get([y as usize, x as usize])
                    .is_some_and(|v| v.is_finite()))
    })
}

/// What lies beyond an image's edge.
#[derive(Clone, Copy, PartialEq)]
enum Outside {
    Zero,
    Edge,
}

fn interpolate<S: ndarray::Data<Elem = f64>>(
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
                sum += wy * wx * image[[y, x]];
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
