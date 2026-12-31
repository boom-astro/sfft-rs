use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis};
use serde::Deserialize;

use crate::{Cutouts, Error};

/// The softening of the light in a cutout, in units of what the network was trained on.
const SCALE: f32 = 2.5;

/// Convolutions over the three images of a cutout, whose result joins the features of
/// the candidate in the last layers.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    side: usize,
    convolutions: Vec<Layer>,
    /// The convolutions after which only the largest of 2×2 pixels stay.
    pools: Vec<usize>,
    /// What features are multiplied by and then moved by.
    scales: Array2<f32>,
    features: Vec<Layer>,
    last: Vec<Layer>,
}

/// Weights and what is added.
#[derive(Debug, Clone, PartialEq)]
struct Layer(Array2<f32>, Array1<f32>);

#[derive(Deserialize)]
struct Shapes {
    side: usize,
    pools: Vec<usize>,
    /// Inputs and outputs of the layers.
    convolutions: Vec<[usize; 2]>,
    features: Vec<[usize; 2]>,
    last: Vec<[usize; 2]>,
}

impl Network {
    /// The shapes as one line of JSON, and then each table of weights as its step and
    /// the whole numbers of steps.
    pub fn parse(file: &[u8]) -> Result<Network, Error> {
        let bad = || Error::Input("the network is broken".into());
        let end = file.iter().position(|b| *b == b'\n').ok_or_else(bad)?;
        let shapes: Shapes = serde_json::from_slice(&file[..end])?;
        let mut rest = &file[end + 1..];
        let mut table = |rows: usize, columns: usize| {
            let (step, after) = rest.split_first_chunk::<4>().ok_or_else(bad)?;
            let (steps, after) = after.split_at_checked(2 * rows * columns).ok_or_else(bad)?;
            rest = after;
            let step = f32::from_le_bytes(*step);
            let values = steps.as_chunks().0.iter();
            let values = values.map(|b| step * f32::from(i16::from_le_bytes(*b)));
            Array2::from_shape_vec((rows, columns), values.collect()).map_err(|_| bad())
        };
        let mut layers = |shapes: &[[usize; 2]], pixels: usize| {
            let layer = |&[from, to]: &[usize; 2]| {
                let weights = table(to, pixels * from)?;
                Ok(Layer(weights, table(1, to)?.remove_axis(Axis(0))))
            };
            shapes.iter().map(layer).collect::<Result<Vec<_>, Error>>()
        };
        let convolutions = layers(&shapes.convolutions, 9)?;
        let features = layers(&shapes.features, 1)?;
        let last = layers(&shapes.last, 1)?;
        let scales = table(2, shapes.features.first().ok_or_else(bad)?[0])?;
        Ok(Network {
            side: shapes.side,
            convolutions,
            pools: shapes.pools,
            scales,
            features,
            last,
        })
    }

    /// The logarithm of the odds that a candidate is real. `noise` is that of a pixel.
    pub fn odds(&self, features: &[f32], cutouts: &Cutouts, noise: f64) -> Option<f64> {
        if cutouts.side != self.side {
            return None;
        }
        let inv_noise = 1.0 / noise as f32;
        let mut side = self.side;
        let mut channels = 3usize;
        let mut buf_a: Vec<f32> = cutouts
            .values
            .iter()
            .map(|&v| {
                let y = (v * inv_noise).asinh() / SCALE;
                if y.is_finite() { y } else { 0.0 }
            })
            .collect();
        if buf_a.len() != channels * side * side {
            return None;
        }
        let mut col_buf: Vec<f32> = Vec::new();
        let mut buf_b: Vec<f32> = Vec::new();
        for (i, Layer(weights, plus)) in self.convolutions.iter().enumerate() {
            let pixels = side * side;
            let col_rows = 9 * channels;
            col_buf.clear();
            col_buf.resize(col_rows * pixels, 0.0);
            around_into(&buf_a, channels, side, &mut col_buf);
            let out_ch = weights.nrows();
            buf_b.resize(out_ch * pixels, 0.0);
            let col_view = ArrayView2::from_shape((col_rows, pixels), &col_buf).ok()?;
            let mut out_view = ArrayViewMut2::from_shape((out_ch, pixels), &mut buf_b).ok()?;
            ndarray::linalg::general_mat_mul(1.0, weights, &col_view, 0.0, &mut out_view);
            let plus_slice = plus.as_slice().expect("contiguous bias");
            for (row, &bias) in buf_b.chunks_exact_mut(pixels).zip(plus_slice) {
                for v in row {
                    *v = bend(*v + bias);
                }
            }
            std::mem::swap(&mut buf_a, &mut buf_b);
            channels = out_ch;
            if self.pools.contains(&i) {
                let half = side / 2;
                buf_b.resize(channels * half * half, 0.0);
                largest_into(&buf_a, channels, side, &mut buf_b);
                std::mem::swap(&mut buf_a, &mut buf_b);
                side = half;
            }
        }
        let pixels = side * side;
        if pixels == 0 {
            return None;
        }
        let middle = side / 2 * side + side / 2;
        let inv_pixels = 1.0 / pixels as f32;
        let mut seen = Vec::with_capacity(2 * channels + 64);
        for row in buf_a.chunks_exact(pixels) {
            seen.push(row.iter().copied().sum::<f32>() * inv_pixels);
        }
        for row in buf_a.chunks_exact(pixels) {
            seen.push(row[middle]);
        }

        let s0 = self.scales.row(0);
        let s1 = self.scales.row(1);
        let mut known_a = Vec::with_capacity(features.len() + 1);
        let mut any_nan = false;
        for (i, &v) in features.iter().enumerate() {
            let x = if v.is_finite() {
                v.abs().ln_1p().copysign(v)
            } else {
                any_nan = true;
                0.0
            };
            known_a.push(x * s0[i] + s1[i]);
        }
        let flag = f32::from(u8::from(any_nan));
        known_a.push(flag * s0[features.len()] + s1[features.len()]);
        let mut known_b = Vec::new();
        for layer in &self.features {
            layer.apply_bend(&known_a, &mut known_b);
            std::mem::swap(&mut known_a, &mut known_b);
        }
        seen.extend_from_slice(&known_a);

        let (end, before) = self.last.split_last()?;
        let mut x_a = seen;
        let mut x_b = Vec::new();
        for layer in before {
            layer.apply_bend(&x_a, &mut x_b);
            std::mem::swap(&mut x_a, &mut x_b);
        }
        let mut out = Vec::new();
        end.apply_linear(&x_a, &mut out);
        Some(f64::from(out[0]))
    }
}

impl Layer {
    fn apply_linear(&self, x: &[f32], out: &mut Vec<f32>) {
        let cols = self.0.ncols();
        let weights = self.0.as_slice().expect("contiguous layer weights");
        let bias = self.1.as_slice().expect("contiguous layer bias");
        out.clear();
        out.reserve(bias.len());
        for (row, &b) in weights.chunks_exact(cols).zip(bias) {
            let sum: f32 = row.iter().zip(x).map(|(&w, &v)| w * v).sum();
            out.push(sum + b);
        }
    }

    fn apply_bend(&self, x: &[f32], out: &mut Vec<f32>) {
        let cols = self.0.ncols();
        let weights = self.0.as_slice().expect("contiguous layer weights");
        let bias = self.1.as_slice().expect("contiguous layer bias");
        out.clear();
        out.reserve(bias.len());
        for (row, &b) in weights.chunks_exact(cols).zip(bias) {
            let sum: f32 = row.iter().zip(x).map(|(&w, &v)| w * v).sum();
            out.push(bend(sum + b));
        }
    }
}

/// x / (1 + e⁻ˣ)
fn bend(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Writes the 3×3 im2col expansion of `image` (`channels × side²`) into a zeroed `out`.
fn around_into(image: &[f32], channels: usize, side: usize, out: &mut [f32]) {
    let pixels = side * side;
    for layer in 0..channels {
        let src = &image[layer * pixels..(layer + 1) * pixels];
        for dy in 0..3 {
            let top = usize::from(dy == 0);
            let bottom = side - usize::from(dy == 2);
            for dx in 0..3 {
                let left = usize::from(dx == 0);
                let right = side - usize::from(dx == 2);
                let dst = &mut out[(layer * 9 + dy * 3 + dx) * pixels..][..pixels];
                let len = right - left;
                for y in top..bottom {
                    let src_off = (y + dy - 1) * side + left + dx - 1;
                    let dst_off = y * side + left;
                    dst[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
                }
            }
        }
    }
}

/// Writes the 2×2 max-pooled image into `out`.
fn largest_into(image: &[f32], channels: usize, side: usize, out: &mut [f32]) {
    let half = side / 2;
    let in_pixels = side * side;
    let out_pixels = half * half;
    for layer in 0..channels {
        let src = &image[layer * in_pixels..(layer + 1) * in_pixels];
        let dst = &mut out[layer * out_pixels..(layer + 1) * out_pixels];
        for y in 0..half {
            let r0 = &src[2 * y * side..];
            let r1 = &src[(2 * y + 1) * side..];
            let out_row = &mut dst[y * half..(y + 1) * half];
            for (x, out_px) in out_row.iter_mut().enumerate() {
                let x2 = 2 * x;
                *out_px = r0[x2].max(r0[x2 + 1]).max(r1[x2]).max(r1[x2 + 1]);
            }
        }
    }
}

#[cfg(test)]
fn around(image: ArrayView2<f32>, side: usize) -> Array2<f32> {
    let mut out = vec![0.0; 9 * image.nrows() * side * side];
    around_into(
        image.as_slice().expect("contiguous test image"),
        image.nrows(),
        side,
        &mut out,
    );
    Array2::from_shape_vec((9 * image.nrows(), side * side), out).unwrap()
}

#[cfg(test)]
fn largest(image: ArrayView2<f32>, side: usize) -> Array2<f32> {
    let half = side / 2;
    let mut out = vec![0.0; image.nrows() * half * half];
    largest_into(
        image.as_slice().expect("contiguous test image"),
        image.nrows(),
        side,
        &mut out,
    );
    Array2::from_shape_vec((image.nrows(), half * half), out).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(steps: &[i16]) -> Vec<u8> {
        let steps = steps.iter().flat_map(|v| v.to_le_bytes());
        1.0_f32.to_le_bytes().into_iter().chain(steps).collect()
    }

    #[test]
    fn a_network_sees_the_middle_of_the_difference() {
        // One convolution that takes the pixel to the right in the third image.
        let mut file =
            br#"{"side":5,"pools":[],"convolutions":[[3,1]],"features":[[2,1]],"last":[[3,1]]}"#
                .to_vec();
        file.push(b'\n');
        let mut weights = [0; 27];
        weights[18 + 5] = 1;
        for steps in [
            &weights[..],
            &[0],
            &[1, 0],
            &[0],
            &[0, 1, 0],
            &[0],
            &[1, 1, 0, 0],
        ] {
            file.extend(table(steps));
        }
        let network = Network::parse(&file).unwrap();
        let mut values = vec![0.0; 75];
        values[50 + 2 * 5 + 3] = 7.0;
        values[0] = f32::NAN;
        let mut cutouts = Cutouts { side: 5, values };
        let odds = network.odds(&[0.0], &cutouts, 1.0).unwrap();
        let expected = bend(7.0_f32.asinh() / SCALE);
        assert!((odds - f64::from(expected)).abs() < 1e-6, "{odds}");
        cutouts.side = 0;
        assert_eq!(network.odds(&[0.0], &cutouts, 1.0), None);
    }

    #[test]
    fn pixels_beyond_the_edge_are_zero() {
        let image = Array2::from_shape_fn((1, 9), |(_, p)| 1.0 + p as f32);
        let near = around(image.view(), 3);
        // The pixels above on the left of each, and those below on the right.
        assert_eq!(near.row(0).to_vec(), [0., 0., 0., 0., 1., 2., 0., 4., 5.]);
        assert_eq!(near.row(8).to_vec(), [5., 6., 0., 8., 9., 0., 0., 0., 0.]);
        assert_eq!(largest(image.view(), 3).row(0).to_vec(), [5.0]);
    }
}
