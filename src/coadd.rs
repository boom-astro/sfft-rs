use ndarray::parallel::prelude::*;
use ndarray::{Array2, Axis, s};

use crate::pair::{Exposure, SOURCE_SHARE};
use crate::{Error, Interpolation, Mapping, Pixel};

/// A pixel further than this from the median of three images or more, in units of its
/// noise, is left out.
const CLIP: f64 = 5.0;
/// The same for bright sources, as a share of their light beyond what their PSFs differ by.
const SHARE: f64 = 1.2;
/// As many as [`Coadded::used`] has bits for.
const MOST: usize = u32::BITS as usize;

/// Images of the same sky from the ground, added up on the pixels of another, such as the
/// reference of a science image.
///
/// Each counts by how deep it is for point sources. What only one of three or more images
/// has, such as a satellite, is left out. It takes up to 32 images.
pub struct Coadd<P = f64> {
    shape: (usize, usize),
    interpolation: Interpolation,
    layers: Vec<Layer<P>>,
}

struct Layer<P> {
    image: Array2<P>,
    variance: Array2<P>,
    sources: Array2<bool>,
    psf: Array2<f64>,
    sky_sigma: f64,
    weight: f64,
}

/// What [`Coadd::finish`] gives.
pub struct Coadded<P = f64> {
    pub image: Array2<P>,
    pub variance: Array2<P>,
    pub psf: Array2<f64>,
    pub sky_sigma: f64,
    pub sources: Array2<bool>,
    /// The images that each pixel is made of: bit `k` stands for the one added as number `k`.
    pub used: Array2<u32>,
    /// How much each image counts where it is used.
    pub weights: Vec<f64>,
}

impl<P: Pixel> Coadd<P> {
    pub fn new(shape: (usize, usize), interpolation: Interpolation) -> Coadd<P> {
        Coadd {
            shape,
            interpolation,
            layers: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Adds an image, with its fluxes times `scale`. `to_it` maps the pixels of the sum to
    /// its own.
    pub fn add(
        &mut self,
        exposure: &Exposure<P>,
        to_it: &Mapping,
        scale: f64,
    ) -> Result<(), Error> {
        if to_it.shape != self.shape {
            return Err(Error::Model("the mapping is for another image".into()));
        }
        if self.layers.len() == MOST {
            return Err(Error::Model(format!("more than {MOST} images")));
        }
        let (mut image, mut variance, sources) = to_it.resample_exposure(
            exposure.image,
            exposure.variance,
            exposure.sources,
            self.interpolation,
            SOURCE_SHARE,
        );
        if scale != 1.0 {
            image.par_mapv_inplace(|v| P::from_value(scale * v.value()));
            variance.par_mapv_inplace(|v| P::from_value(scale * scale * v.value()));
        }
        let center = [self.shape.0, self.shape.1].map(|n| (n as f64 - 1.0) / 2.0);
        let psf = to_it.resample_psf(exposure.psf, center, self.interpolation);
        let sky_sigma = scale * exposure.sky_sigma;
        let sharpness = psf.iter().map(|v| v * v).sum::<f64>() / psf.sum().powi(2);
        self.layers.push(Layer {
            image,
            variance,
            sources,
            weight: sharpness / sky_sigma.powi(2),
            psf,
            sky_sigma,
        });
        Ok(())
    }

    /// The sum; `None` if nothing was added.
    pub fn finish(mut self) -> Option<Coadded<P>> {
        if self.layers.len() < 2 {
            let layer = self.layers.pop()?;
            return Some(Coadded {
                used: layer.image.mapv(|v| u32::from(v.value().is_finite())),
                weights: vec![layer.weight],
                image: layer.image,
                variance: layer.variance,
                psf: layer.psf,
                sky_sigma: layer.sky_sigma,
                sources: layer.sources,
            });
        }
        let layers = &self.layers;
        let whole: f64 = layers.iter().map(|layer| layer.weight).sum();
        let psf = psf(layers);
        let noise = layers.iter().map(|l| (l.weight * l.sky_sigma).powi(2));
        let sky_sigma = noise.sum::<f64>().sqrt() / whole;
        // How much more light the sharpest image has in the middle of a star than the widest.
        let peaks = layers.iter().map(|l| highest(&l.psf) / l.psf.sum());
        let (low, high) = peaks.fold((f64::INFINITY, 0.0_f64), |(low, high), peak| {
            (low.min(peak), high.max(peak))
        });
        let share = SHARE * (high / low);
        let empty = || Array2::from_elem(self.shape, P::from_value(f64::NAN));
        let mut out = Coadded {
            image: empty(),
            variance: empty(),
            psf,
            sky_sigma,
            sources: Array2::from_elem(self.shape, false),
            used: Array2::zeros(self.shape),
            weights: layers.iter().map(|layer| layer.weight).collect(),
        };
        let rows = (
            out.image.axis_iter_mut(Axis(0)),
            out.variance.axis_iter_mut(Axis(0)),
            out.sources.axis_iter_mut(Axis(0)),
            out.used.axis_iter_mut(Axis(0)),
        );
        let here = || Vec::with_capacity(layers.len());
        rows.into_par_iter().enumerate().for_each_init(
            || (here(), Vec::with_capacity(layers.len())),
            |(here, sorted), (y, (mut image, mut variance, mut sources, mut used))| {
                for x in 0..image.len() {
                    here.clear();
                    let mut is_source = true;
                    for (k, layer) in layers.iter().enumerate() {
                        let [v, e] = [&layer.image, &layer.variance].map(|a| a[[y, x]].value());
                        if v.is_finite() && e.is_finite() {
                            here.push((v, e, layer.weight, k));
                            is_source &= layer.sources[[y, x]];
                        }
                    }
                    if here.len() > 2 {
                        sorted.clear();
                        sorted.extend(here.iter().map(|(v, ..)| *v));
                        sorted.sort_unstable_by(f64::total_cmp);
                        let n = sorted.len();
                        let middle = (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0;
                        let most = |e: f64| CLIP * e.sqrt() + share * middle.max(0.0);
                        here.retain(|(v, e, ..)| (v - middle).abs() <= most(*e));
                    }
                    let sum: f64 = here.iter().map(|(_, _, w, _)| w).sum();
                    if sum > 0.0 {
                        let mean = here.iter().map(|(v, _, w, _)| w * v).sum::<f64>() / sum;
                        let noise = here.iter().map(|(_, e, w, _)| w * w * e).sum::<f64>();
                        image[x] = P::from_value(mean);
                        variance[x] = P::from_value(noise / (sum * sum));
                        sources[x] = is_source;
                        used[x] = here.iter().fold(0, |used, (.., k)| used | 1 << k);
                    }
                }
            },
        );
        Some(out)
    }
}

fn highest(psf: &Array2<f64>) -> f64 {
    psf.iter().copied().fold(0.0, f64::max)
}

/// The PSF of the sum, on a stamp as large as the largest.
fn psf<P>(layers: &[Layer<P>]) -> Array2<f64> {
    let side = layers.iter().map(|l| l.psf.nrows().max(l.psf.ncols()));
    let side = side.max().unwrap_or(1);
    let mut sum = Array2::zeros((side, side));
    for layer in layers {
        let (ny, nx) = layer.psf.dim();
        let [top, left] = [ny, nx].map(|n| (side - n) / 2);
        let part = s![top..top + ny, left..left + nx];
        let weight = layer.weight / layer.psf.sum();
        sum.slice_mut(part).scaled_add(weight, &layer.psf);
    }
    let whole = sum.sum();
    sum / whole
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 64;

    fn star(width: f64, side: usize) -> Array2<f64> {
        let middle = (side as f64 - 1.0) / 2.0;
        let star = Array2::from_shape_fn((side, side), |(y, x)| {
            let (y, x) = (y as f64 - middle, x as f64 - middle);
            (-(y * y + x * x) / (2.0 * width * width)).exp()
        });
        let sum = star.sum();
        star / sum
    }

    /// Images with a star of a flux of 1000 in their middle, and a noise of 1.
    fn added(widths: &[f64], change: impl Fn(usize, &mut Array2<f64>)) -> Coadded {
        let same = Mapping::new((SIDE + 1, SIDE + 1), Some);
        let mut coadd = Coadd::new((SIDE + 1, SIDE + 1), Interpolation::Lanczos3);
        let variance = Array2::ones((SIDE + 1, SIDE + 1));
        let sources = Array2::from_elem((SIDE + 1, SIDE + 1), true);
        for (i, width) in widths.iter().enumerate() {
            let mut image = 1000.0 * star(*width, SIDE + 1);
            change(i, &mut image);
            let psf = star(*width, 25 + 2 * i);
            let exposure = Exposure {
                image: image.view(),
                variance: variance.view(),
                psf: psf.view(),
                sky_sigma: 1.0,
                sources: sources.view(),
            };
            coadd.add(&exposure, &same, 1.0).unwrap();
        }
        coadd.finish().unwrap()
    }

    #[test]
    fn a_sum_has_the_flux_and_the_psf_of_its_images() {
        let sum = added(&[1.5, 2.0, 2.5, 1.8], |_, _| {});
        let middle = SIDE / 2;
        let stamp = sum
            .image
            .slice(s![middle - 15..=middle + 15, middle - 15..=middle + 15]);
        let off = (&stamp - 1000.0 * &sum.psf).mapv(f64::abs);
        assert!(highest(&off) < 0.02 * 1000.0 * highest(&sum.psf));
        assert!((stamp.sum() - 1000.0).abs() < 1.0);
        // Four alike would give a half.
        assert!((0.5..0.55).contains(&sum.sky_sigma));
        let error = sum.variance[[20, 20]].sqrt();
        assert!((error - sum.sky_sigma).abs() < 1e-9);
    }

    #[test]
    fn what_one_image_has_is_left_out() {
        let sum = added(&[1.5, 1.5, 1.5], |i, image| {
            if i == 1 {
                image[[10, 12]] = 300.0;
                image[[20, 21]] = f64::NAN;
            }
        });
        assert!(sum.image[[10, 12]].abs() < 1e-3);
        assert_eq!((sum.used[[10, 12]], sum.used[[20, 21]]), (0b101, 0b101));
        assert_eq!(sum.used[[30, 30]], 0b111);
    }
}
