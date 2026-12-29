use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::align::{Interpolation, Mapping, Outside, interpolate};
use crate::decorrelate::{check_kernel, check_shape, psf_flux};
use crate::sources::psf_radius;
use crate::{Error, Pixel};

/// The light of a source may differ from the median of its layers by this share
/// without being taken for an artefact.
const VARIES: f64 = 0.5;
/// The most of its light that may not fit the PSF for a peak to be like a star.
const MISFIT: f64 = 0.3;
/// Where to look for light beside a peak, in radii of the PSF.
const BESIDE: [f64; 2] = [1.5, 2.5];
/// How many times its error the flux there may be by chance.
const DOUBT: f64 = 3.5;

/// A difference image with noise that is independent from pixel to pixel, for a
/// [`Stack`].
#[derive(Debug, Clone, Copy)]
pub struct Layer<'a, P = f64> {
    pub image: ArrayView2<'a, P>,
    pub variance: ArrayView2<'a, P>,
    /// Of a source in this image, as [`PairDifference::psf`](crate::PairDifference::psf)
    /// gives it.
    pub psf: ArrayView2<'a, f64>,
    /// What to multiply its fluxes with, so that those of all layers compare.
    pub scale: f64,
    /// From the stack's pixels to this image's; `None` when they are the same.
    pub from_stack: Option<&'a Mapping>,
    /// How much of the variance of a flux is common to all layers, because the
    /// same reference was subtracted from them
    /// ([`PairDifference::reference_share`](crate::PairDifference::reference_share)).
    pub shared: f64,
}

/// The fluxes of point sources in several differences together.
///
/// Each layer is weighted by its depth at each pixel, whatever its seeing.
pub struct Stack {
    /// The flux of a source at each pixel; NaN where no layer has one.
    pub flux: Array2<f32>,
    pub error: Array2<f32>,
    /// The number of layers that each flux comes from.
    pub used: Array2<u16>,
    clip: Option<f64>,
}

/// A peak in a difference, or a hole when its flux is negative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// `[y, x]` in the stack.
    pub position: [f64; 2],
    pub flux: f64,
    pub error: f64,
    /// The light that does not fit the PSF beyond doubt, within it or beside it,
    /// relative to the flux: near 0 for a star, and near 1 for a cosmic ray, a
    /// trail or the remains of a source that was not subtracted well.
    pub misfit: f64,
}

impl Detection {
    /// Whether it may be a real source.
    pub fn is_like_a_star(&self) -> bool {
        self.misfit < MISFIT
    }
}

/// The flux at one place in one layer, on the scale of the stack.
#[derive(Clone, Copy)]
struct Sample {
    flux: f64,
    variance: f64,
    shared: f64,
}

impl Stack {
    /// With `clip`, three layers or more are averaged without those that are this
    /// many times their error from the median, such as those with a cosmic ray or
    /// an asteroid there.
    pub fn new<P: Pixel>(
        shape: (usize, usize),
        layers: &[Layer<P>],
        clip: Option<f64>,
    ) -> Result<Stack, Error> {
        if layers.is_empty() || layers.len() > usize::from(u16::MAX) {
            return Err(Error::Model("a stack takes at least one layer".into()));
        }
        let maps = layers.iter().map(|layer| {
            layer.check(shape)?;
            let (flux, error) = psf_flux(layer.image, layer.variance, layer.psf)?;
            Ok(match layer.from_stack {
                Some(map) => (
                    map.resample(flux.view(), Interpolation::Lanczos3),
                    map.resample(error.view(), Interpolation::Bilinear),
                ),
                None => (flux, error),
            })
        });
        let maps: Vec<(Array2<P>, Array2<P>)> = maps.collect::<Result<_, Error>>()?;
        let mut stack = Stack {
            flux: Array2::zeros(shape),
            error: Array2::zeros(shape),
            used: Array2::zeros(shape),
            clip,
        };
        let rows = (
            stack.flux.axis_iter_mut(Axis(0)),
            stack.error.axis_iter_mut(Axis(0)),
            stack.used.axis_iter_mut(Axis(0)),
        );
        rows.into_par_iter().enumerate().for_each_init(
            Vec::new,
            |samples, (y, (flux, error, used))| {
                let out = Zip::indexed(flux).and(error).and(used);
                out.for_each(|x, flux, error, used| {
                    samples.clear();
                    let values = layers.iter().zip(&maps).map(|(layer, (flux, error))| {
                        let error = error[[y, x]].value();
                        layer.sample(flux[[y, x]].value(), error * error)
                    });
                    samples.extend(values.filter(Sample::is_usable));
                    let (mean, noise) = combine(samples, clip);
                    (*flux, *error, *used) = (mean as f32, noise as f32, samples.len() as u16);
                });
            },
        );
        Ok(stack)
    }

    /// The peaks above and below zero, more than `threshold` times their error.
    /// The `layers` are those of the stack; the PSF is fitted to each of them.
    pub fn find_transients<P: Pixel>(
        &self,
        layers: &[Layer<P>],
        threshold: f64,
    ) -> Result<Vec<Detection>, Error> {
        if threshold.is_nan() || threshold <= 0.0 {
            return Err(Error::Model("the threshold must be above zero".into()));
        }
        let radius = self.radius(layers)?;
        Ok(self
            .peaks(threshold, (radius.round() as usize).max(3))
            .into_par_iter()
            .filter_map(|peak| self.measure(layers, self.vertex(peak), radius))
            .collect())
    }

    /// What is at each of these positions, whether it stands out or not; `None`
    /// where no layer has a value.
    pub fn measure_at<P: Pixel>(
        &self,
        layers: &[Layer<P>],
        positions: &[[f64; 2]],
    ) -> Result<Vec<Option<Detection>>, Error> {
        let radius = self.radius(layers)?;
        let there = positions.par_iter();
        Ok(there.map(|at| self.measure(layers, *at, radius)).collect())
    }

    /// That of the widest PSF of the layers.
    fn radius<P: Pixel>(&self, layers: &[Layer<P>]) -> Result<f64, Error> {
        let shape = self.flux.dim();
        layers.iter().try_for_each(|layer| layer.check(shape))?;
        let radii = layers.iter().map(|layer| psf_radius(layer.psf));
        Ok(radii.fold(1.0, f64::max))
    }

    fn peaks(&self, threshold: f64, reach: usize) -> Vec<[usize; 2]> {
        let (ny, nx) = self.flux.dim();
        let height = |p: [usize; 2]| (f64::from(self.flux[p]) / f64::from(self.error[p])).abs();
        let is_highest = |[y, x]: [usize; 2], v: f64| {
            let near = |c: usize, n: usize| c.saturating_sub(reach)..(c + reach + 1).min(n);
            near(y, ny).all(|b| {
                near(x, nx).all(|a| {
                    let other = height([b, a]);
                    // The first of equal ones.
                    !(other > v || other == v && [b, a] < [y, x])
                })
            })
        };
        let rows = (0..ny).into_par_iter().flat_map_iter(|y| {
            (0..nx).filter_map(move |x| {
                let v = height([y, x]);
                (v > threshold && is_highest([y, x], v)).then_some([y, x])
            })
        });
        rows.collect()
    }

    /// Where the flux is highest next to a peak pixel.
    fn vertex(&self, peak: [usize; 2]) -> [f64; 2] {
        [0, 1].map(|axis| {
            let at = |step: isize| {
                let mut p = peak;
                p[axis] = p[axis].checked_add_signed(step)?;
                Some(f64::from(*self.flux.get(p)?).abs()).filter(|v| v.is_finite())
            };
            let shift = || {
                let (before, here, after) = (at(-1)?, at(0)?, at(1)?);
                let bend = before - 2.0 * here + after;
                (bend < 0.0).then(|| ((before - after) / 2.0 / bend).clamp(-0.5, 0.5))
            };
            peak[axis] as f64 + shift().unwrap_or(0.0)
        })
    }

    fn measure<P: Pixel>(
        &self,
        layers: &[Layer<P>],
        position: [f64; 2],
        radius: f64,
    ) -> Option<Detection> {
        let there = |layer: &Layer<P>, at| layer.from_stack.map_or(at, |map| map.at(at));
        let fits = layers.iter().filter_map(|layer| {
            let fit = layer.fit(there(layer, position))?;
            let sample = layer.sample(fit.flux, fit.variance);
            sample.is_usable().then_some((sample, (layer, fit)))
        });
        let (mut samples, mut fits): (Vec<Sample>, Vec<_>) = fits.unzip();
        let mut keeps = kept(&samples, self.clip).into_iter();
        fits.retain(|_| keeps.next().unwrap_or(false));
        let (flux, error) = combine(&mut samples, self.clip);

        let (mut excess, mut pixels, mut light) = (0.0, 0.0, 0.0);
        for (_, fit) in &fits {
            excess += fit.chi2 - fit.pixels;
            pixels += fit.pixels;
            light += fit.light;
        }
        // Noise alone scatters the squares by this much.
        let doubt = 2.0 * (2.0 * pixels).sqrt();
        let within = ((excess - doubt).max(0.0) / light).sqrt();

        // Light beside the peak, as cosmic rays and trails have.
        let mut beside: f64 = 0.0;
        let reach = BESIDE.map(|r| r * radius);
        let side = reach[1].ceil() as isize;
        let steps = (-side..=side).flat_map(|dy| (-side..=side).map(move |dx| [dy, dx]));
        let steps = steps.map(|step| step.map(|v| v as f64));
        for step in steps.filter(|[y, x]| (reach[0]..=reach[1]).contains(&y.hypot(*x))) {
            samples.clear();
            samples.extend(fits.iter().filter_map(|(layer, fit)| {
                let from = there(layer, position);
                let to = there(layer, [position[0] + step[0], position[1] + step[1]]);
                let (rest, variance) = fit.rest([to[0] - from[0], to[1] - from[1]])?;
                Some(layer.sample(rest, variance)).filter(Sample::is_usable)
            }));
            let (rest, noise) = combine(&mut samples, None);
            beside = beside.max(rest.abs() - DOUBT * noise);
        }
        (error > 0.0).then(|| Detection {
            position,
            flux,
            error,
            misfit: within.max(beside / flux.abs()),
        })
    }
}

/// The PSF at a position of a layer, fitted to all pixels that it covers.
pub(crate) struct Fit {
    pub flux: f64,
    pub variance: f64,
    /// What it leaves near the centre, how many pixels that are, and the square
    /// of the light in them, relative to their noise.
    chi2: f64,
    pixels: f64,
    light: f64,
    psf: Array2<f64>,
    /// What it leaves in every pixel and the variance there, zero where the layer
    /// has no value.
    left: Array2<[f64; 2]>,
}

impl Fit {
    /// The flux that is left at a step away from the source, and its variance;
    /// `None` where too few pixels have a value to tell.
    fn rest(&self, step: [f64; 2]) -> Option<(f64, f64)> {
        let [dy, dx] = step.map(|v| v.round() as isize);
        let all: f64 = self.psf.iter().map(|v| v * v).sum();
        let (mut top, mut bottom, mut spread) = (0.0, 0.0, 0.0);
        for ((y, x), [left, variance]) in self.left.indexed_iter() {
            let from = y.checked_add_signed(-dy).zip(x.checked_add_signed(-dx));
            let Some(model) = from.and_then(|p| self.psf.get(p)) else {
                continue;
            };
            if *variance > 0.0 {
                top += left * model;
                bottom += model * model;
                spread += variance * model * model;
            }
        }
        (bottom > all / 2.0).then_some((top / bottom, spread / (bottom * bottom)))
    }
}

impl<P: Pixel> Layer<'_, P> {
    fn check(&self, stack: (usize, usize)) -> Result<(), Error> {
        let shape = self.image.dim();
        check_shape("a layer's variance", self.variance.dim(), shape)?;
        check_kernel(self.psf, [shape.0, shape.1])?;
        match self.from_stack {
            Some(map) => check_shape("the mapping", map.shape, stack)?,
            None => check_shape("a layer", shape, stack)?,
        }
        if self.scale > 0.0 && self.scale.is_finite() && (0.0..=1.0).contains(&self.shared) {
            Ok(())
        } else {
            Err(Error::Model(
                "a layer needs a scale above zero and a shared part between 0 and 1".into(),
            ))
        }
    }

    fn sample(&self, flux: f64, variance: f64) -> Sample {
        Sample {
            flux: self.scale * flux,
            variance: self.scale * self.scale * variance,
            shared: self.shared,
        }
    }

    pub(crate) fn fit(&self, at: [f64; 2]) -> Option<Fit> {
        if !at.iter().all(|v| v.is_finite()) {
            return None;
        }
        let psf = self.psf.as_standard_layout();
        let near = at.map(f64::round);
        let half = [psf.nrows() / 2, psf.ncols() / 2].map(|n| n as f64);
        // From the source to the pixel beside each of the PSF.
        let off = |(y, x): (usize, usize)| {
            let step = [y as f64 - half[0], x as f64 - half[1]];
            [near[0] - at[0] + step[0], near[1] - at[1] + step[1]]
        };
        let core = psf_radius(self.psf) + 1.0;
        let model = Array2::from_shape_fn(psf.dim(), |p| {
            let off = off(p);
            let on = [off[0] + half[0], off[1] + half[1]];
            interpolate(&psf, on, Interpolation::Lanczos3, Outside::Zero)
        });
        let mut left = Array2::from_shape_fn(psf.dim(), |(y, x)| {
            let place = [near[0] - half[0] + y as f64, near[1] - half[1] + x as f64];
            let inside = place.iter().all(|v| *v >= 0.0);
            let place = place.map(|v| v as usize);
            let pixel = self.image.get(place).zip(self.variance.get(place));
            let pixel = pixel.map(|(v, noise)| [v.value(), noise.value()]);
            pixel
                .filter(|[v, noise]| inside && v.is_finite() && *noise > 0.0 && noise.is_finite())
                .unwrap_or([0.0; 2])
        });
        let (mut top, mut bottom, mut spread) = (0.0, 0.0, 0.0);
        for ([v, noise], model) in left.iter().zip(&model).filter(|(p, _)| p[1] > 0.0) {
            top += v * model;
            bottom += model * model;
            spread += noise * model * model;
        }
        let flux = top / bottom;
        let (mut chi2, mut pixels, mut light) = (0.0, 0.0, 0.0);
        for ((p, [v, noise]), model) in left.indexed_iter_mut().zip(&model) {
            if *noise > 0.0 {
                *v -= flux * model;
                let [dy, dx] = off(p);
                if dy.hypot(dx) <= core {
                    chi2 += *v * *v / *noise;
                    pixels += 1.0;
                    light += (flux * model).powi(2) / *noise;
                }
            }
        }
        (light > 0.0).then(|| Fit {
            flux,
            variance: spread / (bottom * bottom),
            chi2,
            pixels,
            light,
            psf: model,
            left,
        })
    }
}

impl Sample {
    fn is_usable(&self) -> bool {
        self.flux.is_finite() && self.variance > 0.0 && self.variance.is_finite()
    }
}

/// Which samples agree with their median.
fn kept(samples: &[Sample], clip: Option<f64>) -> Vec<bool> {
    let Some(clip) = clip.filter(|_| samples.len() > 2) else {
        return vec![true; samples.len()];
    };
    let mut fluxes: Vec<f64> = samples.iter().map(|s| s.flux).collect();
    fluxes.sort_unstable_by(f64::total_cmp);
    let n = fluxes.len();
    let median = (fluxes[(n - 1) / 2] + fluxes[n / 2]) / 2.0;
    let near = |s: &Sample| {
        (s.flux - median).powi(2) <= clip * clip * s.variance + (VARIES * median).powi(2)
    };
    samples.iter().map(near).collect()
}

/// The mean of the samples that agree, which are then those that are left, and
/// its error.
fn combine(samples: &mut Vec<Sample>, clip: Option<f64>) -> (f64, f64) {
    let mut keeps = kept(samples, clip).into_iter();
    samples.retain(|_| keeps.next().unwrap_or(false));
    // The noise that all share does not go down with their number.
    let (mut flux, mut weights, mut shared) = (0.0, 0.0, 0.0);
    for s in &*samples {
        let weight = 1.0 / (s.variance * (1.0 - s.shared).max(1e-3));
        weights += weight;
        flux += weight * s.flux;
        shared += weight * (s.variance * s.shared).sqrt();
    }
    let error = (1.0 / weights + (shared / weights).powi(2)).sqrt();
    if samples.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        (flux / weights, error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_noise_does_not_average_out() {
        let sample = |flux| Sample {
            flux,
            variance: 4.0,
            shared: 0.25,
        };
        let mut samples = vec![sample(10.0), sample(12.0), sample(11.0), sample(40.0)];
        let (flux, error) = combine(&mut samples, Some(4.0));
        assert_eq!(samples.len(), 3);
        assert!((flux - 11.0).abs() < 1e-12);
        assert!((error * error - (3.0 / 3.0 + 1.0)).abs() < 1e-12);
    }
}
