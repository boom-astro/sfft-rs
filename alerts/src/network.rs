use ndarray::{Array1, Array2, ArrayView2, Axis, s};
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
            let values = steps.chunks_exact(2);
            let values = values.map(|b| step * f32::from(i16::from_le_bytes([b[0], b[1]])));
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
        let light = |v: &f32| match (v / noise as f32).asinh() / SCALE {
            v if v.is_finite() => v,
            _ => 0.0,
        };
        let mut side = self.side;
        let values = cutouts.values.iter().map(light).collect();
        let mut image = Array2::from_shape_vec((3, side * side), values).ok()?;
        for (i, Layer(weights, plus)) in self.convolutions.iter().enumerate() {
            image = weights.dot(&around(image.view(), side));
            for (mut row, plus) in image.outer_iter_mut().zip(plus) {
                row.mapv_inplace(|v| bend(v + plus));
            }
            if self.pools.contains(&i) {
                (image, side) = (largest(image.view(), side), side / 2);
            }
        }
        let middle = side / 2 * side + side / 2;
        let mut seen = image.mean_axis(Axis(1))?.to_vec();
        seen.extend(image.column(middle));

        let mut known: Vec<f32> = features
            .iter()
            .map(|v| {
                if v.is_finite() {
                    v.abs().ln_1p().copysign(*v)
                } else {
                    0.0
                }
            })
            .collect();
        known.push(f32::from(u8::from(features.iter().any(|v| !v.is_finite()))));
        let known = &Array1::from(known) * &self.scales.row(0) + self.scales.row(1);
        let known = self
            .features
            .iter()
            .fold(known, |x, layer| layer.of(&x).mapv(bend));
        seen.extend(known);

        let (end, before) = self.last.split_last()?;
        let x = before
            .iter()
            .fold(Array1::from(seen), |x, layer| layer.of(&x).mapv(bend));
        Some(f64::from(end.of(&x)[0]))
    }
}

impl Layer {
    fn of(&self, x: &Array1<f32>) -> Array1<f32> {
        self.0.dot(x) + &self.1
    }
}

/// x / (1 + e⁻ˣ)
fn bend(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// For each pixel, those of the 3×3 around it in all layers of an image, zero outside.
fn around(image: ArrayView2<f32>, side: usize) -> Array2<f32> {
    let mut out = Array2::zeros((9 * image.nrows(), side * side));
    for (i, mut row) in out.outer_iter_mut().enumerate() {
        let (layer, dy, dx) = (i / 9, i % 9 / 3, i % 3);
        let from = image.row(layer);
        let ends = |d: usize| (usize::from(d == 0), side - usize::from(d == 2));
        let ((top, bottom), (left, right)) = (ends(dy), ends(dx));
        for y in top..bottom {
            let there = (y + dy - 1) * side;
            row.slice_mut(s![y * side + left..y * side + right])
                .assign(&from.slice(s![there + left + dx - 1..there + right + dx - 1]));
        }
    }
    out
}

/// The largest of each 2×2 pixels.
fn largest(image: ArrayView2<f32>, side: usize) -> Array2<f32> {
    let half = side / 2;
    Array2::from_shape_fn((image.nrows(), half * half), |(layer, p)| {
        let at = p / half * 2 * side + p % half * 2;
        let row = image.row(layer);
        [at, at + 1, at + side, at + side + 1]
            .map(|p| row[p])
            .into_iter()
            .fold(f32::MIN, f32::max)
    })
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
