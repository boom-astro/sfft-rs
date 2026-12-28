//! Matches the sky of earlier images to the PSF of a new one.

use ndarray::Array2;
use rayon::prelude::*;

use crate::points::solve;
use crate::scene::{FINE, Scene};

/// The kernel has nodes of the fine grid up to this far from its middle.
const HALF: usize = 3;
const ACROSS: usize = 2 * HALF + 1;
const TAPS: usize = ACROSS * ACROSS;
/// The PSFs are compared up to this many nodes from their centres, and between nodes.
const REACH: isize = 14;
/// How strongly the kernel is held to a single node, as it must not raise the noise.
const HOLD: f64 = 1e-3;

/// The kernel that makes the sky of the references look as in the new image.
pub struct Blend([f64; TAPS]);

impl Blend {
    /// From what a source of flux 1 shows this far from its centre, in pixels `[y, x]`, in
    /// the references and in the new image.
    pub fn between(old: impl Fn([f64; 2]) -> f64, new: impl Fn([f64; 2]) -> f64) -> Blend {
        const FINER: isize = 2;
        let part = 1.0 / (FINE as isize * FINER) as f64;
        let side = 2 * (REACH + HALF as isize) * FINER + 1;
        let middle = side / 2;
        let light = Array2::from_shape_fn((side as usize, side as usize), |(y, x)| {
            old([y, x].map(|v| (v as isize - middle) as f64 * part))
        });
        let (mut a, mut b) = ([[0.0; TAPS]; TAPS], [0.0; TAPS]);
        let ends = -REACH * FINER..=REACH * FINER;
        for y in ends.clone() {
            for x in ends.clone() {
                let taps: [f64; TAPS] = std::array::from_fn(|i| {
                    let step =
                        [i / ACROSS, i % ACROSS].map(|v| (v as isize - HALF as isize) * FINER);
                    light[[
                        (middle + y + step[0]) as usize,
                        (middle + x + step[1]) as usize,
                    ]]
                });
                let v = new([y as f64 * part, x as f64 * part]);
                for i in 0..TAPS {
                    b[i] += taps[i] * v;
                    (0..TAPS).for_each(|j| a[i][j] += taps[i] * taps[j]);
                }
            }
        }
        let hold = HOLD * a[TAPS / 2][TAPS / 2];
        (0..TAPS).for_each(|i| a[i][i] += hold);
        b[TAPS / 2] += hold;
        let mut one = [0.0; TAPS];
        one[TAPS / 2] = 1.0;
        Blend(solve(a, b).unwrap_or(one))
    }

    /// The light of the references as the new image would show it; NaN where they have
    /// none.
    pub fn apply(&self, scene: &Scene) -> Array2<f32> {
        let edge = HALF.div_ceil(FINE);
        let (ny, nx) = scene.depth.dim();
        let mut out = Array2::from_elem((ny, nx), f32::NAN);
        let kernel = self.0.map(|v| v as f32);
        let rows = out.axis_iter_mut(ndarray::Axis(0)).into_par_iter();
        rows.enumerate()
            .filter(|(y, _)| (edge..ny - edge).contains(y))
            .for_each(|(y, mut row)| {
                for x in edge..nx - edge {
                    if scene.depth[[y, x]] > 0.5 {
                        let taps = kernel.as_chunks::<ACROSS>().0.iter().enumerate();
                        let along = |(j, taps): (usize, &[f32; ACROSS])| -> f32 {
                            let taps = taps.iter().enumerate();
                            taps.map(|(k, v)| {
                                v * scene.light[[FINE * y + j - HALF, FINE * x + k - HALF]]
                            })
                            .sum()
                        };
                        row[x] = taps.map(along).sum();
                    }
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wider_psf_takes_a_kernel_with_the_same_light() {
        let star = |width: f64| {
            move |[y, x]: [f64; 2]| {
                (-(y * y + x * x) / (2.0 * width * width)).exp()
                    / (std::f64::consts::TAU * width * width)
            }
        };
        let (old, new) = (star(0.7), star(0.9));
        let blend = Blend::between(old, new);
        assert!((blend.0.iter().sum::<f64>() - 1.0).abs() < 0.02);
        for at in [[0.0, 0.0], [0.3, -0.4], [1.0, 0.7]] {
            let made: f64 = (0..TAPS)
                .map(|i| {
                    let step = [i / ACROSS, i % ACROSS].map(|v| (v as f64 - HALF as f64) / 2.0);
                    blend.0[i] * old([at[0] + step[0], at[1] + step[1]])
                })
                .sum();
            assert!(
                (made - new(at)).abs() < 0.02 * new([0.0; 2]),
                "{made} {}",
                new(at)
            );
        }
    }
}
