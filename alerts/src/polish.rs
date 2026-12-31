//! What a PSF measured from a few stars, the same everywhere, misses of other sources.

use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

/// Each pixel of a source changes those up to this far from it, by parts that change across
/// the image as a polynomial of the second degree.
const HALF: usize = 2;
const ACROSS: usize = 2 * HALF + 1;
const TAPS: usize = ACROSS * ACROSS;
const SHAPES: usize = 6;
const UNKNOWNS: usize = TAPS * SHAPES;
const N: usize = UNKNOWNS + 1;
/// The most pixels that are fitted.
const MOST: usize = 150_000;
/// They are fitted with this error of their light on top of their noise, and left out
/// beyond this many times both.
const INEXACT: f32 = 0.02;
const CLIP: f32 = 4.0;
const ROUNDS: usize = 4;
/// How large the parts are expected to be.
const USUAL: f64 = 0.05;

/// What to add to light with the PSF to have what is in the image.
pub struct Missed {
    parts: Vec<f64>,
}

impl Missed {
    /// Makes `left`, which the light of stars leaves of an image, least in the pixels with
    /// more of that light than their error. The light must have no noise, which would make
    /// this a blur.
    pub fn fit(
        stars: &Array2<f32>,
        left: ArrayView2<f32>,
        variance: ArrayView2<f32>,
    ) -> Option<Missed> {
        let (ny, nx) = stars.dim();
        let row_pixels: Vec<Vec<(usize, usize)>> = (HALF..ny.saturating_sub(HALF))
            .into_par_iter()
            .map(|y| {
                let s_row = stars.row(y);
                let l_row = left.row(y);
                let v_row = variance.row(y);
                let mut out = Vec::new();
                for x in HALF..nx.saturating_sub(HALF) {
                    let lit = s_row[x];
                    if l_row[x].is_finite() && lit > 0.0 && lit * lit > v_row[x] {
                        out.push((y, x));
                    }
                }
                out
            })
            .collect();
        let total_px: usize = row_pixels.iter().map(Vec::len).sum();
        let mut pixels = Vec::with_capacity(total_px);
        for r in row_pixels {
            pixels.extend(r);
        }
        let step = pixels.len().div_ceil(MOST).max(1);
        if step > 1 {
            pixels = pixels.into_iter().step_by(step).collect();
        }
        let mut parts = vec![0.0; UNKNOWNS];
        for _ in 0..ROUNDS {
            let used: Vec<(usize, usize)> = pixels
                .par_iter()
                .copied()
                .filter(|&p| {
                    let error2 = variance[p] + (INEXACT * stars[p]).powi(2);
                    let rest = left[p] - value(&parts, stars, p);
                    rest * rest < CLIP * CLIP * error2
                })
                .collect();
            parts = solve(sums(stars, left, variance, &used))?;
        }
        Some(Missed { parts })
    }

    pub fn add_to(&self, light: &mut Array2<f32>) {
        let (ny, nx) = light.dim();
        let mut more = Array2::zeros((ny, nx));
        let chunks: &[[f64; SHAPES]] = self.parts.as_chunks::<SHAPES>().0;
        let inv_ny = 2.0 / ny as f64;
        let inv_nx = 2.0 / nx as f64;
        let src = light.as_slice().expect("light is contiguous");
        more.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(y, mut row_out)| {
                if y < HALF || y + HALF >= ny {
                    return;
                }
                let py = y as f64 * inv_ny - 1.0;
                let py2 = py * py;
                // Pre-collapse y-dependence per tap: k(x) = a0 + a1 * x + a2 * x^2
                let mut a0 = [0.0f64; TAPS];
                let mut a1 = [0.0f64; TAPS];
                let mut a2 = [0.0f64; TAPS];
                for t in 0..TAPS {
                    let c = &chunks[t];
                    a0[t] = c[0] + c[2] * py + c[5] * py2;
                    a1[t] = c[1] + c[4] * py;
                    a2[t] = c[3];
                }
                let r0 = &src[(y - 2) * nx..(y - 1) * nx];
                let r1 = &src[(y - 1) * nx..y * nx];
                let r2 = &src[y * nx..(y + 1) * nx];
                let r3 = &src[(y + 1) * nx..(y + 2) * nx];
                let r4 = &src[(y + 2) * nx..(y + 3) * nx];
                let out_slice = row_out.as_slice_mut().expect("row is contiguous");
                for (x, out) in out_slice
                    .iter_mut()
                    .enumerate()
                    .take(nx.saturating_sub(HALF))
                    .skip(HALF)
                {
                    let x0 = x - HALF;
                    let t_vals = [
                        r0[x0],
                        r0[x0 + 1],
                        r0[x0 + 2],
                        r0[x0 + 3],
                        r0[x0 + 4],
                        r1[x0],
                        r1[x0 + 1],
                        r1[x0 + 2],
                        r1[x0 + 3],
                        r1[x0 + 4],
                        r2[x0],
                        r2[x0 + 1],
                        r2[x0 + 2],
                        r2[x0 + 3],
                        r2[x0 + 4],
                        r3[x0],
                        r3[x0 + 1],
                        r3[x0 + 2],
                        r3[x0 + 3],
                        r3[x0 + 4],
                        r4[x0],
                        r4[x0 + 1],
                        r4[x0 + 2],
                        r4[x0 + 3],
                        r4[x0 + 4],
                    ];
                    let px = x as f64 * inv_nx - 1.0;
                    let px2 = px * px;
                    let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
                    for t in 0..TAPS {
                        let v = f64::from(t_vals[t]);
                        s0 += v * a0[t];
                        s1 += v * a1[t];
                        s2 += v * a2[t];
                    }
                    *out = (s0 + s1 * px + s2 * px2) as f32;
                }
            });
        Zip::from(light).and(&more).par_for_each(|l, &m| *l += m);
    }
}

fn taps(light: &Array2<f32>, (y, x): (usize, usize)) -> [f32; TAPS] {
    std::array::from_fn(|i| light[[y + i / ACROSS - HALF, x + i % ACROSS - HALF]])
}

/// The polynomials at a pixel.
fn shapes((ny, nx): (usize, usize), (y, x): (usize, usize)) -> [f64; SHAPES] {
    let at = |c: usize, n: usize| 2.0 * c as f64 / n as f64 - 1.0;
    let (y, x) = (at(y, ny), at(x, nx));
    [1.0, x, y, x * x, x * y, y * y]
}

fn value(parts: &[f64], light: &Array2<f32>, p: (usize, usize)) -> f32 {
    let taps = taps(light, p);
    if taps.iter().all(|v| *v == 0.0) {
        return 0.0;
    }
    let shapes = shapes(light.dim(), p);
    let of = parts.as_chunks::<SHAPES>().0.iter().zip(taps);
    let sum =
        of.map(|(c, tap)| f64::from(tap) * c.iter().zip(&shapes).map(|(c, s)| c * s).sum::<f64>());
    sum.sum::<f64>() as f32
}

/// The sums that the best parts solve, with the right side last.
fn sums(
    light: &Array2<f32>,
    left: ArrayView2<f32>,
    variance: ArrayView2<f32>,
    pixels: &[(usize, usize)],
) -> Vec<f64> {
    let sums = pixels.par_chunks(4096).map(|pixels| {
        let mut sum = vec![0.0_f64; N * N];
        let mut row = [0.0; N];
        for &p in pixels {
            let shapes = shapes(light.dim(), p);
            for (row, tap) in row
                .as_chunks_mut::<SHAPES>()
                .0
                .iter_mut()
                .zip(taps(light, p))
            {
                *row = shapes.map(|shape| f64::from(tap) * shape);
            }
            row[N - 1] = f64::from(left[p]);
            let weight = f64::from(variance[p] + (INEXACT * light[p]).powi(2)).recip();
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
    (0..UNKNOWNS).for_each(|i| sum[i * N + i] += USUAL.powi(-2));
    sum
}

/// Solves the sums by Cholesky's method.
fn solve(mut a: Vec<f64>) -> Option<Vec<f64>> {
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
            return None;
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
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stars_wider_on_one_side_are_matched() {
        const SIDE: usize = 300;
        let field = |wider: f32| {
            Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
                let from = |v: usize| (v % 20) as f32 - 10.0;
                let r2 = from(y).powi(2) + from(x).powi(2);
                let width = 1.0 + wider * x as f32 / SIDE as f32;
                1e4 * (-r2 / (2.0 * width * width)).exp() / (width * width)
            })
        };
        let (mut stars, truth) = (field(0.0), field(0.05));
        let variance = truth.mapv(|v| 100.0 + v);
        let far = |stars: &Array2<f32>| {
            let off = (stars - &truth).mapv(f32::abs);
            off.iter().copied().fold(0.0, f32::max)
        };
        let before = far(&stars);
        let left = &truth - &stars;
        let missed = Missed::fit(&stars, left.view(), variance.view()).unwrap();
        missed.add_to(&mut stars);
        assert!(far(&stars) < 0.15 * before, "{} {before}", far(&stars));
    }
}
