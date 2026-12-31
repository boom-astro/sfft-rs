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
                    let ti = taps[i];
                    b[i] += ti * v;
                    for j in i..TAPS {
                        a[i][j] += ti * taps[j];
                    }
                }
            }
        }
        for i in 0..TAPS {
            let (before, after) = a.split_at_mut(i + 1);
            let row = &before[i];
            for (offset, dst) in after.iter_mut().enumerate() {
                dst[i] = row[i + 1 + offset];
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
        if ny <= 2 * edge || nx <= 2 * edge {
            return out;
        }
        let kernel: [[f32; ACROSS]; ACROSS] =
            std::array::from_fn(|j| std::array::from_fn(|k| self.0[j * ACROSS + k] as f32));
        let depth_slice = scene.depth.as_slice().expect("depth is contiguous");
        let light_slice = scene.light.as_slice().expect("light is contiguous");
        let l_nx = scene.light.ncols();
        let rows = out.axis_iter_mut(ndarray::Axis(0)).into_par_iter();
        rows.enumerate()
            .filter(|(y, _)| (edge..ny - edge).contains(y))
            .for_each(|(y, mut row)| {
                let d_row = &depth_slice[y * nx..(y + 1) * nx];
                let fy = FINE * y - HALF;
                let l_rows: [&[f32]; ACROSS] =
                    std::array::from_fn(|j| &light_slice[(fy + j) * l_nx..(fy + j + 1) * l_nx]);
                let out_slice = row.as_slice_mut().expect("row is contiguous");
                apply_row(out_slice, d_row, l_rows, &kernel, edge, nx - edge);
            });
        out
    }
}

fn apply_row(
    out_slice: &mut [f32],
    d_row: &[f32],
    l_rows: [&[f32]; ACROSS],
    kernel: &[[f32; ACROSS]; ACROSS],
    x_start: usize,
    x_end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn wide(
            out_slice: &mut [f32],
            d_row: &[f32],
            l_rows: [&[f32]; ACROSS],
            kernel: &[[f32; ACROSS]; ACROSS],
            x_start: usize,
            x_end: usize,
        ) {
            apply_row_inner(out_slice, d_row, l_rows, kernel, x_start, x_end);
        }
        // SAFETY: the processor has these instructions.
        return unsafe { wide(out_slice, d_row, l_rows, kernel, x_start, x_end) };
    }
    apply_row_inner(out_slice, d_row, l_rows, kernel, x_start, x_end);
}

#[inline(always)]
fn apply_row_inner(
    out_slice: &mut [f32],
    d_row: &[f32],
    l_rows: [&[f32]; ACROSS],
    kernel: &[[f32; ACROSS]; ACROSS],
    x_start: usize,
    x_end: usize,
) {
    for x in x_start..x_end {
        if d_row[x] > 0.5 {
            let lx = FINE * x - HALF;
            let mut sum = 0.0f32;
            for j in 0..ACROSS {
                let lr = &l_rows[j][lx..lx + ACROSS];
                let kr = &kernel[j];
                sum += kr[0] * lr[0]
                    + kr[1] * lr[1]
                    + kr[2] * lr[2]
                    + kr[3] * lr[3]
                    + kr[4] * lr[4]
                    + kr[5] * lr[5]
                    + kr[6] * lr[6];
            }
            out_slice[x] = sum;
        }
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
