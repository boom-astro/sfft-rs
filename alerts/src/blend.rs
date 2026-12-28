//! Matches the sky of earlier images to the PSF of a new one.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::Error;
use crate::scene::{FINE, Scene};

/// The kernel has nodes of the fine grid up to this far from its middle, and changes
/// across the image as a polynomial of this degree.
const HALF: usize = 2;
const DEGREE: usize = 2;
const TAPS: usize = (2 * HALF + 1) * (2 * HALF + 1);
const SHAPES: usize = (DEGREE + 1) * (DEGREE + 2) / 2;
const UNKNOWNS: usize = TAPS * SHAPES;
/// Pixels are fitted with this error relative to their light, on top of their noise,
/// and left out beyond this many times both.
const INEXACT: f64 = 0.03;
const CLIP: f64 = 5.0;
/// The first round fits one kernel for the whole image, from which outliers stand out
/// in the corners too.
const ROUNDS: usize = 4;
/// The most pixels that are fitted.
const MOST: usize = 150_000;
/// How strongly the kernel is held to a single node, as the nodes are not independent.
const HOLD: f64 = 1e-5;
/// How strongly its sum is held to be the same everywhere, against all pixels together.
const HOLD_SUM: f64 = 10.0;

/// The kernel that makes the sky of the references look as in the new image.
pub struct Blend {
    coefficients: Vec<f64>,
    shape: (usize, usize),
}

impl Blend {
    /// Fits the pixels that are `true` in `sources`.
    pub fn fit(
        image: ArrayView2<f32>,
        variance: ArrayView2<f32>,
        sources: ArrayView2<bool>,
        scene: &Scene,
    ) -> Result<Blend, Error> {
        let shape = image.dim();
        let edge = HALF.div_ceil(FINE);
        let mut pixels: Vec<(usize, usize)> = sources
            .indexed_iter()
            .filter(|((y, x), source)| {
                let inside = |c: usize, n: usize| c >= edge && c + edge < n;
                **source && inside(*y, shape.0) && inside(*x, shape.1)
            })
            .map(|(p, _)| p)
            .filter(|p| image[*p].is_finite() && scene.depth[*p] > 0.5)
            .filter(|&(y, x)| taps(scene, y, x).iter().all(|v| v.is_finite()))
            .collect();
        let step = pixels.len().div_ceil(MOST).max(1);
        pixels = pixels.into_iter().step_by(step).collect();
        if pixels.len() < 10 * UNKNOWNS {
            let few = format!("{} pixels are too few to match the images", pixels.len());
            return Err(Error::Input(few));
        }
        let mut blend = Blend {
            coefficients: Vec::new(),
            shape,
        };
        let mut used = pixels.clone();
        for round in 0..ROUNDS {
            blend.coefficients = solve(blend.normal(image, variance, scene, &used, round == 0))?;
            let fits = |&&(y, x): &&(usize, usize)| {
                let v = f64::from(image[[y, x]]);
                let light = blend.value(scene, y, x);
                let error = f64::from(variance[[y, x]])
                    .sqrt()
                    .hypot(3.0 * INEXACT * light);
                (v - light).abs() < CLIP * error
            };
            used = pixels.par_iter().filter(fits).copied().collect();
        }
        Ok(blend)
    }

    /// The sums that the best coefficients solve, with the right side last. The kernel is
    /// the same everywhere if `same`.
    fn normal(
        &self,
        image: ArrayView2<f32>,
        variance: ArrayView2<f32>,
        scene: &Scene,
        pixels: &[(usize, usize)],
        same: bool,
    ) -> Vec<f64> {
        const N: usize = UNKNOWNS + 1;
        let sums = pixels.par_chunks(4096).map(|pixels| {
            let mut sum = vec![0.0_f64; N * N];
            let mut row = [0.0; N];
            for &(y, x) in pixels {
                let taps = taps(scene, y, x);
                let shapes = shapes(self.shape, y, x);
                for (i, tap) in taps.iter().enumerate() {
                    for (j, shape) in shapes.iter().enumerate() {
                        row[i * SHAPES + j] = f64::from(*tap) * shape;
                    }
                }
                row[N - 1] = f64::from(image[[y, x]]);
                let light = INEXACT * f64::from(taps[TAPS / 2]);
                let weight = 1.0 / (f64::from(variance[[y, x]]) + light * light);
                for i in 0..N {
                    let part = weight * row[i];
                    let of = &mut sum[i * N + i..(i + 1) * N];
                    of.iter_mut()
                        .zip(&row[i..])
                        .for_each(|(s, v)| *s += part * v);
                }
            }
            sum
        });
        let add = |mut a: Vec<f64>, b: Vec<f64>| {
            a.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
            a
        };
        let mut sum = sums.reduce(|| vec![0.0; N * N], add);
        // Held to the middle node, with a weight of one everywhere.
        let middle = (TAPS / 2) * SHAPES;
        let all = sum[middle * N + middle];
        for i in 0..UNKNOWNS {
            let hold = HOLD * all;
            sum[i * N + i] += hold;
            if i == middle {
                sum[i * N + N - 1] += hold;
            }
            if i % SHAPES == 0 {
                continue;
            }
            if same {
                sum[i * N + i] += HOLD_SUM * all;
            }
            for k in (i..UNKNOWNS).step_by(SHAPES) {
                sum[i * N + k] += HOLD_SUM * all;
            }
        }
        sum
    }

    /// The light of the references at a pixel of the new image.
    pub fn value(&self, scene: &Scene, y: usize, x: usize) -> f64 {
        let shapes = shapes(self.shape, y, x);
        let taps = taps(scene, y, x);
        let (kernel, _) = self.coefficients.as_chunks::<SHAPES>();
        let sum = taps.iter().zip(kernel).map(|(tap, c)| {
            f64::from(*tap) * c.iter().zip(&shapes).map(|(c, s)| c * s).sum::<f64>()
        });
        sum.sum()
    }

    /// The references as the new image would show them; NaN where they have no light.
    pub fn apply(&self, scene: &Scene) -> Array2<f32> {
        let edge = HALF.div_ceil(FINE);
        let mut out = Array2::from_elem(self.shape, f32::NAN);
        let (ny, nx) = self.shape;
        let rows = out.axis_iter_mut(ndarray::Axis(0)).into_par_iter();
        rows.enumerate()
            .filter(|(y, _)| (edge..ny - edge).contains(y))
            .for_each(|(y, mut row)| {
                for x in edge..nx - edge {
                    if scene.depth[[y, x]] > 0.5 {
                        row[x] = self.value(scene, y, x) as f32;
                    }
                }
            });
        out
    }
}

/// The light at the nodes around a pixel; the pixel must not be at the edge.
fn taps(scene: &Scene, y: usize, x: usize) -> [f32; TAPS] {
    const ACROSS: usize = 2 * HALF + 1;
    let mut out = [0.0; TAPS];
    for (j, out) in out.as_chunks_mut::<ACROSS>().0.iter_mut().enumerate() {
        for (k, out) in out.iter_mut().enumerate() {
            *out = scene.light[[FINE * y + j - HALF, FINE * x + k - HALF]];
        }
    }
    out
}

/// The polynomials at a pixel.
fn shapes(shape: (usize, usize), y: usize, x: usize) -> [f64; SHAPES] {
    let at = |c: usize, n: usize| 2.0 * c as f64 / n as f64 - 1.0;
    let (y, x) = (at(y, shape.0), at(x, shape.1));
    [1.0, x, y, x * x, x * y, y * y]
}

/// Solves the sums by Cholesky's method.
fn solve(mut a: Vec<f64>) -> Result<Vec<f64>, Error> {
    const N: usize = UNKNOWNS + 1;
    for i in 0..UNKNOWNS {
        for k in 0..i {
            let (above, rest) = a.split_at_mut(i * N);
            let part = above[k * N + i];
            let above = &above[k * N + i..(k + 1) * N];
            let here = &mut rest[i..N];
            here.iter_mut().zip(above).for_each(|(v, u)| *v -= part * u);
        }
        let pivot = a[i * N + i];
        if pivot.is_nan() || pivot <= 0.0 {
            return Err(Error::Input("the images do not tell a kernel".into()));
        }
        let root = pivot.sqrt();
        a[i * N + i..(i + 1) * N]
            .iter_mut()
            .for_each(|v| *v /= root);
    }
    let mut x = vec![0.0; UNKNOWNS];
    for i in (0..UNKNOWNS).rev() {
        let rest: f64 = (i + 1..UNKNOWNS).map(|j| a[i * N + j] * x[j]).sum();
        x[i] = (a[i * N + N - 1] - rest) / a[i * N + i];
    }
    Ok(x)
}
