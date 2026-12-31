use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis};

use crate::decorrelate::check_shape;
use crate::{Error, Mapping, Pixel};

/// Pixels of a row that share the size they have on a tile.
const BLOCK: usize = 64;
/// The light is averaged up to this many times the smoothing from a pixel.
const REACH: f64 = 4.0;
/// The most of a pixel's light that may be missing.
const MISSING: f32 = 0.05;
/// The least smoothing, in pixels of a tile, that no light falls through.
const LEAST: f64 = 0.5;

/// Images with finer pixels as one image with coarser ones, such as survey tiles from
/// another telescope as the reference of a science image.
///
/// To read a sharp image at the centres of coarse pixels loses the light between
/// them. Here each pixel has the mean around its centre, weighted with a Gaussian, times
/// its area: the fluxes of sources stay as they are. Where tiles overlap, a pixel comes
/// from the one that misses the least of its light, and from the first of equal ones.
#[derive(Debug, Clone)]
pub struct Mosaic<P = f64> {
    /// NaN where the tiles so far have no value.
    pub image: Array2<P>,
    /// The noise that neighbouring pixels share is left out of it, so that the error of
    /// a star's flux is right or up to a fifth too large. Pixels scatter less than it says.
    pub variance: Array2<P>,
    missing: Array2<f32>,
    smoothing: f64,
}

impl<P: Pixel> Mosaic<P> {
    /// `smoothing` is the standard deviation of the Gaussian, in pixels of the mosaic.
    /// With 0.7, stars that are sharper than a pixel are still sampled well.
    pub fn new(shape: (usize, usize), smoothing: f64) -> Mosaic<P> {
        let empty = || Array2::from_elem(shape, P::from_value(f64::NAN));
        Mosaic {
            image: empty(),
            variance: empty(),
            missing: Array2::from_elem(shape, 1.0),
            smoothing,
        }
    }

    /// Adds an image, NaN where a pixel has no value; `to_tile` maps the pixels of the
    /// mosaic to its own.
    pub fn add(
        &mut self,
        image: ArrayView2<P>,
        variance: ArrayView2<P>,
        to_tile: &Mapping,
    ) -> Result<(), Error> {
        check_shape("the variance", variance.dim(), image.dim())?;
        check_shape("the mapping", to_tile.shape, self.image.dim())?;
        let smoothing = self.smoothing;
        if !(smoothing.is_finite() && smoothing > 0.0) {
            let reason = format!("a smoothing of {smoothing} pixels");
            return Err(Error::Model(reason));
        }
        // The tile may cover only a part of the mosaic.
        let (ny, nx) = self.image.dim();
        let blocks = |n: usize| (0..n).step_by(BLOCK).map(move |first| middle(first, n));
        let places = blocks(ny).flat_map(|y| blocks(nx).map(move |x| [y, x]));
        let smallest = places.map(|at| area(to_tile, at)).fold(f64::NAN, f64::min);
        let width = smoothing * smallest.sqrt();
        if width < LEAST {
            return Err(Error::Model(format!(
                "a smoothing of {smoothing} pixels is {width:.2} pixels of a tile, less than {LEAST}"
            )));
        }
        let rows = (
            self.image.axis_iter_mut(Axis(0)),
            self.variance.axis_iter_mut(Axis(0)),
            self.missing.axis_iter_mut(Axis(0)),
        );
        rows.into_par_iter().enumerate().for_each_init(
            || [Vec::new(), Vec::new()],
            |weights, (y, (mut out, mut out_variance, mut missing))| {
                let mut size = f64::NAN;
                for x in 0..out.len() {
                    if x % BLOCK == 0 {
                        size = area(to_tile, [y as f64, middle(x, out.len())]);
                    }
                    if missing[x] == 0.0 || !size.is_finite() {
                        continue;
                    }
                    let at = to_tile.at([y as f64, x as f64]);
                    let sigma = smoothing * size.sqrt();
                    let Some(mean) = Mean::around(image, variance, at, sigma, weights) else {
                        continue;
                    };
                    if mean.missing < missing[x] && mean.is_known(size) {
                        missing[x] = mean.missing;
                        out[x] = P::from_value(size * mean.value);
                        out_variance[x] = P::from_value(size * mean.variance);
                    }
                }
            },
        );
        Ok(())
    }
}

/// The middle of the block of pixels that begins at `first`, of `n` in all.
fn middle(first: usize, n: usize) -> f64 {
    (first + (first + BLOCK).min(n) - 1) as f64 / 2.0
}

/// The pixels of a tile that a pixel of the mosaic covers.
fn area(to_tile: &Mapping, position: [f64; 2]) -> f64 {
    let [[a, b], [c, d]] = to_tile.jacobian(position);
    (a * d - b * c).abs()
}

/// The mean around a position, weighted with a Gaussian.
struct Mean {
    value: f64,
    variance: f64,
    /// The share of the weights on pixels that have no value or are outside.
    missing: f32,
    /// The brightest pixel that has a value.
    highest: f64,
}

impl Mean {
    /// Whether what is missing cannot matter in a pixel of a size: it is a small share, and
    /// if it is as bright as the pixels near it, as in a saturated star, less than the noise.
    fn is_known(&self, size: f64) -> bool {
        let light = f64::from(self.missing) * (self.highest - self.value);
        self.missing <= MISSING && light <= (self.variance / size).sqrt()
    }

    /// `None` where the image is out of reach.
    fn around<P: Pixel>(
        image: ArrayView2<P>,
        variance: ArrayView2<P>,
        at: [f64; 2],
        sigma: f64,
        weights: &mut [Vec<f64>; 2],
    ) -> Option<Mean> {
        let reach = REACH * sigma;
        let shape = [image.nrows(), image.ncols()];
        let mut first = [0; 2];
        let mut all = [0.0; 2];
        for i in 0..2 {
            let (low, high) = ((at[i] - reach).ceil(), (at[i] + reach).floor());
            // Also false where the position is not a number.
            if !(high >= 0.0 && low < shape[i] as f64) {
                return None;
            }
            weights[i].clear();
            first[i] = low.max(0.0) as usize;
            for p in low as i64..=high as i64 {
                let weight = (-((p as f64 - at[i]) / sigma).powi(2) / 2.0).exp();
                all[i] += weight;
                if (0..shape[i] as i64).contains(&p) {
                    weights[i].push(weight);
                }
            }
        }
        let (mut sum, mut light, mut noise) = (0.0, 0.0, 0.0);
        let mut highest = f64::NEG_INFINITY;
        let columns = first[1]..first[1] + weights[1].len();
        for (y, wy) in (first[0]..).zip(&weights[0]) {
            let mut row = [0.0; 3];
            let pixels = columns.clone().zip(&weights[1]);
            for (x, wx) in pixels {
                let (v, variance) = (image[[y, x]].value(), variance[[y, x]].value());
                if v.is_finite() && variance.is_finite() && variance >= 0.0 {
                    row[0] += wx;
                    row[1] += wx * v;
                    row[2] += wx * variance;
                    highest = highest.max(v);
                }
            }
            sum += wy * row[0];
            light += wy * row[1];
            noise += wy * row[2];
        }
        let missing = 1.0 - sum / (all[0] * all[1]);
        Some(Mean {
            value: light / sum,
            variance: noise / sum,
            // Rounding leaves less than this of a complete one.
            missing: if missing < 1e-9 { 0.0 } else { missing as f32 },
            highest,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: f64 = 2.0;

    /// A star of flux 1 on pixels of a tile.
    fn star(shape: (usize, usize), at: [f64; 2]) -> Array2<f64> {
        Array2::from_shape_fn(shape, |(y, x)| {
            let r2 = (y as f64 - at[0]).powi(2) + (x as f64 - at[1]).powi(2);
            (-r2 / 2.0 / WIDTH.powi(2)).exp() / std::f64::consts::TAU / WIDTH.powi(2)
        })
    }

    /// Pixels four times as wide and turned, with the first `past` pixels of the tile
    /// before them.
    fn to_tile(shape: (usize, usize), past: f64) -> Mapping {
        Mapping::new(shape, move |[y, x]| {
            Some([
                3.8 * y - 1.2 * x + 40.0 + past,
                1.2 * y + 3.8 * x + 10.0 + past,
            ])
        })
    }

    #[test]
    fn stars_keep_their_flux_and_get_the_width_of_the_smoothing() {
        for at in [[100.0, 120.0], [101.3, 118.6], [98.8, 121.9]] {
            let tile = star((240, 240), at);
            let mut mosaic = Mosaic::new((40, 40), 0.7);
            let map = to_tile((40, 40), 0.0);
            mosaic.add(tile.view(), tile.view(), &map).unwrap();
            let size = 3.8 * 3.8 + 1.2 * 1.2;
            let light = |p: [f64; 2]| {
                let r2 = (p[0] - at[0]).powi(2) + (p[1] - at[1]).powi(2);
                let width2 = WIDTH.powi(2) + 0.49 * size;
                size * (-r2 / 2.0 / width2).exp() / std::f64::consts::TAU / width2
            };
            let mut sum = 0.0;
            for ((y, x), v) in mosaic.image.indexed_iter() {
                if v.is_finite() {
                    sum += v;
                    let expected = light(map.at([y as f64, x as f64]));
                    assert!((v - expected).abs() < 1e-4, "{v} {expected}");
                }
            }
            assert!((sum - 1.0).abs() < 0.002, "{sum}");
        }
    }

    #[test]
    fn the_noise_of_a_flux_is_right() {
        let mut seed = 1_u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as f64 / u64::MAX as f64
        };
        let noise = Array2::from_shape_simple_fn((1000, 1000), || {
            (0..12).map(|_| random()).sum::<f64>() - 6.0
        });
        let mut mosaic = Mosaic::new((240, 240), 0.7);
        let map = Mapping::new((240, 240), |p| Some(p.map(|v| 4.0 * v + 20.3)));
        let variance = Array2::ones((1000, 1000));
        mosaic.add(noise.view(), variance.view(), &map).unwrap();
        assert!((mosaic.variance[[100, 100]] - 16.0).abs() < 1e-9);
        // Fluxes of stars 1.5 pixels wide, on places apart.
        let width = 1.5_f64;
        let psf = Array2::from_shape_fn((11, 11), |(y, x)| {
            (-((y as f64 - 5.0).powi(2) + (x as f64 - 5.0).powi(2)) / 2.0 / width.powi(2)).exp()
        });
        let (sum, squares) = (psf.sum(), psf.iter().map(|v| v * v).sum::<f64>());
        let fluxes = (0..400).map(|k| {
            let (y, x) = (5 + k / 20 * 11, 5 + k % 20 * 11);
            let part = mosaic.image.slice(ndarray::s![y..y + 11, x..x + 11]);
            (&part * &psf).sum() * sum / squares
        });
        let scatter = (fluxes.map(|f| f * f).sum::<f64>() / 400.0).sqrt();
        let error = (16.0 / squares).sqrt() * sum;
        println!("{scatter:.1} and {error:.1} expected");
        assert!((0.75..1.05).contains(&(scatter / error)));
    }

    #[test]
    fn tiles_join_without_a_seam() {
        let whole = star((240, 240), [100.0, 120.0]);
        let mut mosaic = Mosaic::<f64>::new((40, 40), 0.7);
        let mut expected = mosaic.clone();
        let map = to_tile((40, 40), 0.0);
        expected.add(whole.view(), whole.view(), &map).unwrap();
        // The second begins 30 pixels before the end of the first.
        let first = whole.slice(ndarray::s![..130, ..]);
        mosaic.add(first, first, &map).unwrap();
        let empty = |m: &Mosaic| m.image.iter().filter(|v| v.is_nan()).count();
        assert!(empty(&mosaic) > empty(&expected) + 300);
        let second = whole.slice(ndarray::s![100.., ..]);
        let map = Mapping::new((40, 40), move |p| {
            let [y, x] = to_tile((40, 40), 0.0).at(p);
            Some([y - 100.0, x])
        });
        mosaic.add(second, second, &map).unwrap();
        for (v, expected) in mosaic.image.iter().zip(&expected.image) {
            assert_eq!(v.is_nan(), expected.is_nan());
            assert!(v.is_nan() || (v - expected).abs() < 1e-3 * expected.abs() + 1e-6);
        }
    }

    #[test]
    fn a_missing_pixel_matters_by_its_share_of_the_light() {
        let mut tile = Array2::from_elem((200, 200), 1.0);
        tile[[100, 100]] = f64::NAN;
        tile.slice_mut(ndarray::s![60..64, 60..64]).fill(f64::NAN);
        let mut mosaic = Mosaic::<f64>::new((40, 40), 0.7);
        let map = Mapping::new((40, 40), |p| Some(p.map(|v| 4.0 * v + 20.0)));
        mosaic.add(tile.view(), tile.view(), &map).unwrap();
        assert!((mosaic.image[[20, 20]] - 16.0).abs() < 1e-9);
        assert!(mosaic.image[[10, 10]].is_nan() && mosaic.image[[17, 10]].is_finite());
    }

    #[test]
    fn the_light_around_a_saturated_star_is_whole_or_missing() {
        let at = [100.0, 120.0];
        let flux = 1e4;
        let whole = star((240, 240), at) * flux;
        let mut tile = whole.clone();
        tile.iter_mut()
            .filter(|v| **v > 200.0)
            .for_each(|v| *v = f64::NAN);
        assert!(tile.iter().any(|v| v.is_nan()));
        let variance = Array2::from_elem((240, 240), 0.01);
        let map = to_tile((40, 40), 0.0);
        let [seen, expected] = [&tile, &whole].map(|image| {
            let mut mosaic = Mosaic::<f64>::new((40, 40), 0.7);
            mosaic.add(image.view(), variance.view(), &map).unwrap();
            mosaic.image
        });
        let left = |image: &Array2<f64>| image.iter().filter(|v| v.is_finite()).count();
        assert!((9..80).contains(&(left(&expected) - left(&seen))));
        for (v, expected) in seen.iter().zip(&expected) {
            assert!(v.is_nan() || (v - expected).abs() < 0.5, "{v} {expected}");
        }
    }

    #[test]
    fn the_last_pixels_of_a_row_have_their_own_size() {
        let map = Mapping::new((40, 70), |[y, x]| Some([4.0 * y, 4.0 * x + 0.01 * x * x]));
        let tile = Array2::<f64>::ones((200, 400));
        let mut mosaic = Mosaic::<f64>::new((40, 70), 0.7);
        mosaic.add(tile.view(), tile.view(), &map).unwrap();
        let size = 4.0 * (4.0 + 0.02 * 66.5);
        assert!((mosaic.image[[20, 66]] / size - 1.0).abs() < 1e-3);
    }

    #[test]
    fn a_smoothing_smaller_than_the_pixels_of_a_tile_is_refused() {
        let tile = Array2::<f64>::ones((50, 50));
        let same = Mapping::new((50, 50), Some);
        for smoothing in [0.3, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut mosaic = Mosaic::new((50, 50), smoothing);
            assert!(mosaic.add(tile.view(), tile.view(), &same).is_err());
        }
        // A tile that does not reach the middle.
        let corner = |p: [f64; 2]| (p[0] < 80.0 && p[1] < 80.0).then_some(p);
        let mut mosaic = Mosaic::new((200, 200), 0.3);
        let map = Mapping::new((200, 200), corner);
        assert!(mosaic.add(tile.view(), tile.view(), &map).is_err());
    }
}
