use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::align::{Interpolation, Mapping, lanczos_weights};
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
        if layers.len() == 1 {
            let layer = &layers[0];
            let (map_flux, map_error) = &maps[0];
            let scale = layer.scale;
            let error_factor = ((1.0 - layer.shared).max(1e-3) + layer.shared).sqrt() * scale;
            Zip::from(&mut stack.flux)
                .and(&mut stack.error)
                .and(&mut stack.used)
                .and(map_flux)
                .and(map_error)
                .par_for_each(|out_f, out_e, out_u, f, e| {
                    let fv = f.value();
                    let ev = e.value();
                    if fv.is_finite() && ev > 0.0 && ev.is_finite() {
                        *out_f = (scale * fv) as f32;
                        *out_e = (error_factor * ev) as f32;
                        *out_u = 1;
                    } else {
                        *out_f = f32::NAN;
                        *out_e = f32::NAN;
                        *out_u = 0;
                    }
                });
            return Ok(stack);
        }
        let rows = (
            stack.flux.axis_iter_mut(Axis(0)),
            stack.error.axis_iter_mut(Axis(0)),
            stack.used.axis_iter_mut(Axis(0)),
        );
        rows.into_par_iter().enumerate().for_each_init(
            || {
                (
                    Vec::with_capacity(layers.len()),
                    Vec::with_capacity(layers.len()),
                )
            },
            |(samples, scratch), (y, (mut flux, mut error, mut used))| {
                let flux_out = flux.as_slice_mut().expect("contiguous stack row");
                let err_out = error.as_slice_mut().expect("contiguous stack row");
                let used_out = used.as_slice_mut().expect("contiguous stack row");
                let row_maps: Vec<_> = maps.iter().map(|(f, e)| (f.row(y), e.row(y))).collect();
                for x in 0..shape.1 {
                    samples.clear();
                    for (layer, (f_row, e_row)) in layers.iter().zip(&row_maps) {
                        let err = e_row[x].value();
                        let sample = layer.sample(f_row[x].value(), err * err);
                        if sample.is_usable() {
                            samples.push(sample);
                        }
                    }
                    let (mean, noise) = combine_with(samples, clip, scratch);
                    flux_out[x] = mean as f32;
                    err_out[x] = noise as f32;
                    used_out[x] = samples.len() as u16;
                }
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
        let (radius, cores) = self.radii(layers)?;
        Ok(self
            .peaks(threshold, (radius.round() as usize).max(3))
            .into_par_iter()
            .filter_map(|peak| self.measure(layers, &cores, self.vertex(peak), radius))
            .collect())
    }

    /// What is at each of these positions, whether it stands out or not; `None`
    /// where no layer has a value.
    pub fn measure_at<P: Pixel>(
        &self,
        layers: &[Layer<P>],
        positions: &[[f64; 2]],
    ) -> Result<Vec<Option<Detection>>, Error> {
        let (radius, cores) = self.radii(layers)?;
        let there = positions.par_iter();
        Ok(there
            .map(|at| self.measure(layers, &cores, *at, radius))
            .collect())
    }

    /// Widest PSF radius across `layers`, plus each layer's core radius (`psf_radius + 1`).
    fn radii<P: Pixel>(&self, layers: &[Layer<P>]) -> Result<(f64, Vec<f64>), Error> {
        let shape = self.flux.dim();
        layers.iter().try_for_each(|layer| layer.check(shape))?;
        let mut radius = 1.0_f64;
        let mut cores = Vec::with_capacity(layers.len());
        for layer in layers {
            let r = psf_radius(layer.psf);
            radius = radius.max(r);
            cores.push(r + 1.0);
        }
        Ok((radius, cores))
    }

    fn peaks(&self, threshold: f64, reach: usize) -> Vec<[usize; 2]> {
        let (ny, nx) = self.flux.dim();
        let flux_slice = self.flux.as_slice().expect("contiguous stack flux");
        let err_slice = self.error.as_slice().expect("contiguous stack error");
        let height = |y: usize, x: usize| {
            let i = y * nx + x;
            (f64::from(flux_slice[i]) / f64::from(err_slice[i])).abs()
        };
        let is_highest = |[y, x]: [usize; 2], v: f64| {
            let y0 = y.saturating_sub(reach);
            let y1 = (y + reach + 1).min(ny);
            let x0 = x.saturating_sub(reach);
            let x1 = (x + reach + 1).min(nx);
            for b in y0..y1 {
                for a in x0..x1 {
                    let other = height(b, a);
                    // The first of equal ones.
                    if other > v || (other == v && [b, a] < [y, x]) {
                        return false;
                    }
                }
            }
            true
        };
        // Slight margin below threshold avoids rejecting borderline pixels from f32 rounding.
        let quick = (threshold * (1.0 - 1e-6)) as f32;
        (0..ny)
            .into_par_iter()
            .flat_map_iter(|y| {
                let f_row = &flux_slice[y * nx..(y + 1) * nx];
                let e_row = &err_slice[y * nx..(y + 1) * nx];
                (0..nx).filter_map(move |x| {
                    let e = e_row[x];
                    if !(e > 0.0 && f_row[x].abs() >= quick * e) {
                        return None;
                    }
                    let v = (f64::from(f_row[x]) / f64::from(e)).abs();
                    (v > threshold && is_highest([y, x], v)).then_some([y, x])
                })
            })
            .collect()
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
        cores: &[f64],
        position: [f64; 2],
        radius: f64,
    ) -> Option<Detection> {
        let there = |layer: &Layer<P>, at| layer.from_stack.map_or(at, |map| map.at(at));
        let fits = layers.iter().zip(cores).filter_map(|(layer, &core)| {
            let from = there(layer, position);
            let fit = layer.fit_with_core(from, core)?;
            let sample = layer.sample(fit.flux, fit.variance);
            sample.is_usable().then_some((sample, (layer, from, fit)))
        });
        let (mut samples, mut fits): (Vec<Sample>, Vec<_>) = fits.unzip();
        let mut scratch = Vec::with_capacity(samples.len());
        let mut keeps = kept_with(&samples, self.clip, &mut scratch).into_iter();
        fits.retain(|_| keeps.next().unwrap_or(false));
        let (flux, error) = combine_with(&mut samples, self.clip, &mut scratch);

        let (mut excess, mut pixels, mut light) = (0.0, 0.0, 0.0);
        for (_, _, fit) in &fits {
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
        let r0_sq = reach[0] * reach[0];
        let r1_sq = reach[1] * reach[1];
        let side = reach[1].ceil() as isize;
        for dy in -side..=side {
            let dy_f = dy as f64;
            for dx in -side..=side {
                let dx_f = dx as f64;
                let r2 = dy_f * dy_f + dx_f * dx_f;
                if !(r0_sq..=r1_sq).contains(&r2) {
                    continue;
                }
                samples.clear();
                for &(layer, from, ref fit) in &fits {
                    let to = there(layer, [position[0] + dy_f, position[1] + dx_f]);
                    if let Some((rest, variance)) = fit.rest([to[0] - from[0], to[1] - from[1]]) {
                        let sample = layer.sample(rest, variance);
                        if sample.is_usable() {
                            samples.push(sample);
                        }
                    }
                }
                let (rest, noise) = combine_with(&mut samples, None, &mut scratch);
                beside = beside.max(rest.abs() - DOUBT * noise);
            }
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
    psf_norm_sq: f64,
    /// What it leaves in every pixel and the variance there, zero where the layer
    /// has no value.
    left: Array2<[f64; 2]>,
}

impl Fit {
    /// The flux that is left at a step away from the source, and its variance;
    /// `None` where too few pixels have a value to tell.
    fn rest(&self, step: [f64; 2]) -> Option<(f64, f64)> {
        let [dy, dx] = step.map(|v| v.round() as isize);
        let (ny, nx) = self.left.dim();
        let y0 = dy.max(0) as usize;
        let y1 = (ny as isize + dy).min(ny as isize).max(0) as usize;
        let x0 = dx.max(0) as usize;
        let x1 = (nx as isize + dx).min(nx as isize).max(0) as usize;
        if y0 >= y1 || x0 >= x1 {
            return None;
        }
        let left_slice = self.left.as_slice().expect("contiguous left");
        let psf_slice = self.psf.as_slice().expect("contiguous psf");
        let (mut top, mut bottom, mut spread) = (0.0, 0.0, 0.0);
        for y in y0..y1 {
            let py = (y as isize - dy) as usize;
            let px0 = (x0 as isize - dx) as usize;
            let l_row = &left_slice[y * nx + x0..y * nx + x1];
            let p_row = &psf_slice[py * nx + px0..py * nx + px0 + (x1 - x0)];
            for (&[left, variance], &model) in l_row.iter().zip(p_row) {
                if variance > 0.0 {
                    let m2 = model * model;
                    top += left * model;
                    bottom += m2;
                    spread += variance * m2;
                }
            }
        }
        (bottom > self.psf_norm_sq / 2.0).then_some((top / bottom, spread / (bottom * bottom)))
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
        self.fit_with_core(at, psf_radius(self.psf) + 1.0)
    }

    fn fit_with_core(&self, at: [f64; 2], core: f64) -> Option<Fit> {
        if !at.iter().all(|v| v.is_finite()) {
            return None;
        }
        let psf = self.psf.as_standard_layout();
        let (py, px) = psf.dim();
        let near = at.map(f64::round);
        let half = [py / 2, px / 2].map(|n| n as f64);
        let shift = [near[0] - at[0], near[1] - at[1]];
        // Separable Lanczos-3 resampling: every pixel shares the same subpixel shift.
        let model = shift_lanczos3_zero(psf.view(), shift);
        let mut left = Array2::from_shape_fn((py, px), |(y, x)| {
            let place = [near[0] - half[0] + y as f64, near[1] - half[1] + x as f64];
            let inside = place[0] >= 0.0 && place[1] >= 0.0;
            let place = [place[0] as usize, place[1] as usize];
            let pixel = self.image.get(place).zip(self.variance.get(place));
            let pixel = pixel.map(|(v, noise)| [v.value(), noise.value()]);
            pixel
                .filter(|[v, noise]| inside && v.is_finite() && *noise > 0.0 && noise.is_finite())
                .unwrap_or([0.0; 2])
        });
        let (mut top, mut bottom, mut spread) = (0.0, 0.0, 0.0);
        let mut psf_norm_sq = 0.0;
        for (&[v, noise], &m) in left.iter().zip(&model) {
            let m2 = m * m;
            psf_norm_sq += m2;
            if noise > 0.0 {
                top += v * m;
                bottom += m2;
                spread += noise * m2;
            }
        }
        let flux = top / bottom;
        let core2 = core * core;
        let (mut chi2, mut pixels, mut light) = (0.0, 0.0, 0.0);
        let left_slice = left.as_slice_mut().expect("contiguous left");
        let model_slice = model.as_slice().expect("contiguous model");
        for y in 0..py {
            let dy = shift[0] + (y as f64 - half[0]);
            let dy2 = dy * dy;
            for x in 0..px {
                let idx = y * px + x;
                let noise = left_slice[idx][1];
                if noise > 0.0 {
                    let m = model_slice[idx];
                    let v = left_slice[idx][0] - flux * m;
                    left_slice[idx][0] = v;
                    let dx = shift[1] + (x as f64 - half[1]);
                    if dy2 + dx * dx <= core2 {
                        let inv_noise = 1.0 / noise;
                        chi2 += v * v * inv_noise;
                        pixels += 1.0;
                        light += (flux * m).powi(2) * inv_noise;
                    }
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
            psf_norm_sq,
            left,
        })
    }
}

/// Evaluates `psf` at `(y + shift[0], x + shift[1])` with Lanczos-3 and zero outside.
fn shift_lanczos3_zero(psf: ArrayView2<f64>, shift: [f64; 2]) -> Array2<f64> {
    let (ny, nx) = psf.dim();
    let base_y = shift[0].floor() as isize - 2;
    let base_x = shift[1].floor() as isize - 2;
    let wy = lanczos_weights(shift[0] - shift[0].floor());
    let wx = lanczos_weights(shift[1] - shift[1].floor());
    let psf_slice = psf.as_slice().expect("contiguous psf");
    let mut temp = vec![0.0; ny * nx];
    for y in 0..ny {
        let dst = &mut temp[y * nx..(y + 1) * nx];
        for (i, &w) in wy.iter().enumerate() {
            let sy = y as isize + base_y + i as isize;
            if sy >= 0 && (sy as usize) < ny {
                let src = &psf_slice[sy as usize * nx..(sy as usize + 1) * nx];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += w * s;
                }
            }
        }
    }
    let mut out = vec![0.0; ny * nx];
    for y in 0..ny {
        let src = &temp[y * nx..(y + 1) * nx];
        let dst = &mut out[y * nx..(y + 1) * nx];
        for (x, d) in dst.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &w) in wx.iter().enumerate() {
                let sx = x as isize + base_x + j as isize;
                if sx >= 0 && (sx as usize) < nx {
                    sum += w * src[sx as usize];
                }
            }
            *d = sum;
        }
    }
    Array2::from_shape_vec((ny, nx), out).expect("buffer matches psf shape")
}

impl Sample {
    fn is_usable(&self) -> bool {
        self.flux.is_finite() && self.variance > 0.0 && self.variance.is_finite()
    }
}

/// Median of `samples` fluxes using reusable `scratch`.
fn median_flux(samples: &[Sample], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(samples.iter().map(|s| s.flux));
    let n = scratch.len();
    let hi = n / 2;
    let (below, &mut upper, _) = scratch.select_nth_unstable_by(hi, f64::total_cmp);
    if !n.is_multiple_of(2) {
        upper
    } else {
        let lower = below.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lower + upper) / 2.0
    }
}

/// Which samples agree with their median.
fn kept_with(samples: &[Sample], clip: Option<f64>, scratch: &mut Vec<f64>) -> Vec<bool> {
    let Some(clip) = clip.filter(|_| samples.len() > 2) else {
        return vec![true; samples.len()];
    };
    let median = median_flux(samples, scratch);
    let clip2 = clip * clip;
    let varies2 = (VARIES * median).powi(2);
    samples
        .iter()
        .map(|s| (s.flux - median).powi(2) <= clip2 * s.variance + varies2)
        .collect()
}

/// The mean of the samples that agree, which are then those that are left, and
/// its error, reusing `scratch` to avoid per-pixel heap allocations.
fn combine_with(
    samples: &mut Vec<Sample>,
    clip: Option<f64>,
    scratch: &mut Vec<f64>,
) -> (f64, f64) {
    if let Some(clip) = clip.filter(|_| samples.len() > 2) {
        let median = median_flux(samples, scratch);
        let clip2 = clip * clip;
        let varies2 = (VARIES * median).powi(2);
        samples.retain(|s| (s.flux - median).powi(2) <= clip2 * s.variance + varies2);
    }
    if samples.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    // The noise that all share does not go down with their number.
    let (mut flux, mut weights, mut shared) = (0.0, 0.0, 0.0);
    for s in &*samples {
        let weight = 1.0 / (s.variance * (1.0 - s.shared).max(1e-3));
        weights += weight;
        flux += weight * s.flux;
        shared += weight * (s.variance * s.shared).sqrt();
    }
    let error = (1.0 / weights + (shared / weights).powi(2)).sqrt();
    (flux / weights, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::{Outside, interpolate};

    #[test]
    fn shared_noise_does_not_average_out() {
        let sample = |flux| Sample {
            flux,
            variance: 4.0,
            shared: 0.25,
        };
        let mut samples = vec![sample(10.0), sample(12.0), sample(11.0), sample(40.0)];
        let mut scratch = Vec::new();
        let (flux, error) = combine_with(&mut samples, Some(4.0), &mut scratch);
        assert_eq!(samples.len(), 3);
        assert!((flux - 11.0).abs() < 1e-12);
        assert!((error * error - (3.0 / 3.0 + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn separable_lanczos3_matches_pointwise_interpolate() {
        let psf = Array2::from_shape_fn((21, 21), |(y, x)| {
            let dy = y as f64 - 10.0;
            let dx = x as f64 - 10.0;
            (-(dy * dy + dx * dx) / 6.0).exp()
        });
        for shift in [[0.37, -0.41], [-0.12, 0.49], [0.0, 0.0]] {
            let fast = shift_lanczos3_zero(psf.view(), shift);
            for ((y, x), &got) in fast.indexed_iter() {
                let want = interpolate(
                    &psf,
                    [y as f64 + shift[0], x as f64 + shift[1]],
                    Interpolation::Lanczos3,
                    Outside::Zero,
                );
                assert!((got - want).abs() < 1e-14, "shift {shift:?} at ({y},{x})");
            }
        }
    }
}
