use std::sync::OnceLock;

use ndarray::{Array2, ArrayView2, Zip, s};
use phot::Exposure;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize};
use skydiff::{Detection, Stack, find_cosmic_rays};

use crate::beside::Beside;
use crate::look::Look;
use crate::subtract::Subtracted;
use crate::{Error, Neighbor, Shape, Span};

/// Detections closer than this many pixels are one.
const SAME: f64 = 1.0;
/// A change this many pixels from a known source or closer is its own.
const CENTERED: f64 = 0.5;
/// What is found where spikes of bright stars are left must be this many times clearer.
const ON_SPIKES: f64 = 3.0;
/// What a [`Candidate`]'s `features` are, in their order.
pub const FEATURES: [&str; 34] = [
    "snr",
    "positive",
    "chi2",
    "misfit",
    "peak",
    "elongation",
    "size",
    "naive_ratio",
    "naive_chi2",
    "naive_peak",
    "naive_alone",
    "science_snr",
    "reference_share",
    "reference_peak",
    "bright_near",
    "noise",
    "missing3",
    "missing7",
    "suspect3",
    "references",
    "reference_missing",
    "opposite",
    "others",
    "cosmic_ray",
    "sky",
    "moved",
    "fixed_low",
    "fixed_high",
    "light_before",
    "doubt",
    "disagreement",
    "streak",
    "streak_share",
    "glare",
];

/// A source that is brighter or fainter in the new image than in its references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// `[y, x]` on the detector.
    pub at: [f64; 2],
    pub at_error: [f64; 2],
    /// Right ascension and declination in degrees.
    pub sky: [f64; 2],
    /// In nanojanskys, new less reference.
    pub flux: f64,
    pub error: f64,
    pub chi2: f64,
    pub pixels: usize,
    /// At the same place in the new image and in the average reference, above the
    /// sky around it.
    pub science: Option<[f64; 2]>,
    pub reference: Option<[f64; 2]>,
    #[serde(deserialize_with = "with_gaps")]
    pub features: Vec<f32>,
    /// How likely it is to be real, from 0 to 1.
    pub score: Option<f64>,
    #[serde(default)]
    pub look: Option<Look>,
    /// The nearest stars and galaxies in the references, if they were looked for.
    #[serde(default)]
    pub near: Option<Vec<Neighbor>>,
    /// The images that it is measured in, if it is from many together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<Span>,
}

impl Candidate {
    /// One of its [`FEATURES`], if it could be measured.
    pub fn feature(&self, name: &str) -> Option<f64> {
        let i = FEATURES.iter().position(|own| *own == name)?;
        self.features
            .get(i)
            .filter(|v| v.is_finite())
            .map(|v| f64::from(*v))
    }
}

/// JSON has no NaN, so it is written as null.
fn with_gaps<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<f32>, D::Error> {
    let values = Vec::<Option<f32>>::deserialize(from)?;
    Ok(values.into_iter().map(|v| v.unwrap_or(f32::NAN)).collect())
}

/// The images that candidates are measured in.
struct Scene<'a> {
    science: &'a Exposure,
    subtracted: &'a Subtracted,
    variance: Array2<f32>,
    shape: &'a Shape,
    noise: f64,
    noise2: f32,
    flux_noise: f64,
    star_area: f64,
    rays: Array2<bool>,
    beside: &'a [Beside],
    /// Where the new image is bright, and how much, in units of its noise.
    lights: Vec<([f64; 2], f64)>,
    /// All detection positions sorted by `y` for O(log D) neighbor counts.
    by_y: Vec<[f64; 2]>,
}

/// Everything above `threshold` times its noise in the difference, or below zero by
/// as much. `shape` is that of a source in the difference, and `stack` its fluxes.
pub fn find(
    science: &Exposure,
    subtracted: &Subtracted,
    beside: &[Beside],
    shape: &Shape,
    stack: &Stack,
    threshold: f64,
) -> Result<Vec<Candidate>, Error> {
    let (places, rest) = changed(subtracted, shape, threshold);
    let layer = |image| skydiff::Layer {
        image,
        variance: subtracted.variance.view(),
        psf: shape.centered(),
        scale: 1.0,
        from_stack: None,
        shared: 0.0,
    };
    let known = stack.measure_at(&[layer(subtracted.image.view())], &places)?;
    let mut detections: Vec<Detection> = known.into_iter().flatten().collect();
    if let Some(rest) = rest {
        let rest = [layer(rest.view())];
        let new = Stack::new(subtracted.image.dim(), &rest, None)?;
        detections.extend(new.find_transients(&rest, threshold)?);
    } else {
        let same = [layer(subtracted.image.view())];
        detections.extend(stack.find_transients(&same, threshold)?);
    }
    let variance = Zip::from(&science.error).par_map_collect(|&e| e * e);
    let rays = find_cosmic_rays(science.image.view(), variance.view(), shape.centered())?;
    let mut by_y: Vec<[f64; 2]> = detections.iter().map(|d| d.position).collect();
    by_y.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let scene = Scene {
        science,
        subtracted,
        variance,
        shape,
        noise: science.noise,
        noise2: science.noise.powi(2) as f32,
        flux_noise: middle_par(&stack.error),
        star_area: star_moment_area(shape),
        rays,
        beside,
        lights: lights(science),
        by_y,
    };
    let fitted: Vec<(Detection, Candidate)> = detections
        .par_iter()
        .filter_map(|d| Some((*d, scene.measure(d, stack)?)))
        .filter(|(_, c)| {
            let at = c.at.map(|v| v.round() as usize);
            let spikes = subtracted.spikes.as_ref();
            let on_spikes = spikes.and_then(|spikes| spikes.get(at)) == Some(&true);
            let clear = if on_spikes { ON_SPIKES } else { 1.0 };
            (c.flux / c.error).abs() > clear * threshold
        })
        .collect();
    Ok(distinct(fitted.into_iter().map(|(_, c)| c).collect()))
}

/// Where known sources changed, and the difference without that (`None` if none changed).
/// It is least certain on top of a source, so that a change there can stand out more beside it.
fn changed(
    subtracted: &Subtracted,
    shape: &Shape,
    threshold: f64,
) -> (Vec<[f64; 2]>, Option<Array2<f32>>) {
    let variance = subtracted.variance.view();
    let fit = |image: ArrayView2<f32>, place: [f64; 2]| {
        let fit = shape.fit(image, variance, place, true)?;
        let moved = (fit.at[0] - place[0]).hypot(fit.at[1] - place[1]);
        (moved < CENTERED && fit.flux.abs() > threshold * fit.error).then_some(fit)
    };
    let img = subtracted.image.view();
    let mut changes: Vec<([f64; 2], crate::Fitted)> = subtracted
        .sources
        .par_iter()
        .filter_map(|&place| Some((place, fit(img, place)?)))
        .collect();
    if changes.is_empty() {
        return (Vec::new(), None);
    }
    let snr = |fit: &crate::Fitted| fit.flux.abs() / fit.error;
    changes.sort_by(|a, b| snr(&b.1).total_cmp(&snr(&a.1)));
    let mut rest = subtracted.image.clone();
    let mut places = Vec::with_capacity(changes.len());
    for (place, _) in changes {
        // Without the light of brighter changes near it.
        let Some(fit) = fit(rest.view(), place) else {
            continue;
        };
        shape.add(&mut rest, fit.at, -fit.flux);
        places.push(place);
    }
    let rest = (!places.is_empty()).then_some(rest);
    (places, rest)
}

/// The brighter of candidates at the same place.
fn distinct(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    candidates.sort_by(|a, b| a.at[0].total_cmp(&b.at[0]));
    let snr = |c: &Candidate| (c.flux / c.error).abs();
    let keep: Vec<bool> = (0..candidates.len())
        .map(|i| {
            let c = &candidates[i];
            let near = |o: &&Candidate| (o.at[0] - c.at[0]).abs() < SAME;
            let brighter = |j: usize, o: &Candidate| {
                (o.at[0] - c.at[0]).hypot(o.at[1] - c.at[1]) < SAME && (snr(o), j) > (snr(c), i)
            };
            let before = candidates[..i].iter().enumerate().rev();
            let after = candidates.iter().enumerate().skip(i + 1);
            !before
                .take_while(|(_, o)| near(o))
                .any(|(j, o)| brighter(j, o))
                && !after
                    .take_while(|(_, o)| near(o))
                    .any(|(j, o)| brighter(j, o))
        })
        .collect();
    let mut keep = keep.into_iter();
    candidates.retain(|_| keep.next().unwrap_or(true));
    candidates
}

impl Scene<'_> {
    fn measure(&self, d: &Detection, stack: &Stack) -> Option<Candidate> {
        let difference = &self.subtracted;
        let (image, variance) = (difference.image.view(), difference.variance.view());
        let fit = self.shape.fit(image, variance, d.position, true)?;
        let at = fit.at;
        let near = at.map(|v| v.round() as usize);
        let (ny, nx) = image.dim();
        if near[0] >= ny || near[1] >= nx {
            return None;
        }
        let sign = fit.flux.signum();
        let new = self
            .shape
            .fit(self.science.image.view(), self.variance.view(), at, false);

        // Compute naive difference and reference variance only on the local patch needed by fit/sky.
        let pad = (25.0 * self.shape.scale).ceil() as isize + 2;
        let y0 = (near[0] as isize - pad).max(0) as usize;
        let y1 = (near[0] as isize + pad + 1).min(ny as isize) as usize;
        let x0 = (near[1] as isize - pad).max(0) as usize;
        let x1 = (near[1] as isize + pad + 1).min(nx as isize) as usize;
        let patch = s![y0..y1, x0..x1];
        let local_at = [at[0] - y0 as f64, at[1] - x0 as f64];
        let local_near = [near[0] - y0, near[1] - x0];
        let ref_slice = difference.reference.slice(patch);
        let ref_var = difference
            .depth
            .slice(patch)
            .mapv(|n| self.noise2 / n.max(0.5));
        let old = self.shape.fit(ref_slice, ref_var.view(), local_at, false);
        let naive_patch = &self.science.image.slice(patch) - &ref_slice;
        let naive = self.shape.fit(
            naive_patch.view(),
            self.variance.slice(patch),
            local_at,
            false,
        );

        let offset = [at[0] - near[0] as f64, at[1] - near[1] as f64];
        let psf_around = self.shape.around(offset);
        let psf_reach = self.shape.reach();
        // The brightest pixel next to the source, over what the shape has there.
        let peak = |image: &Array2<f32>, at_near: [usize; 2], flux: f64, sky: f64| {
            let mut best = (f64::MIN, 0.0, [0; 2]);
            let mut sum = 0.0;
            for step in around(1) {
                let light = psf_around.pixel_light(step, psf_reach);
                let v = pixel(image, at_near, step).map_or(f64::NAN, f64::from);
                let v = (v - sky) * sign;
                if v.is_finite() {
                    sum += v;
                    if v > best.0 {
                        best = (v, light, step);
                    }
                }
            }
            (best.0 / (best.1 * flux.abs()), best.0 / sum, best.2)
        };
        let (sharp, ..) = peak(&difference.image, near, fit.flux, fit.sky);
        let none = (f64::NAN, f64::NAN, [0; 2]);
        let (naive_peak, naive_alone, step) =
            naive.map_or(none, |n| peak(&naive_patch, local_near, n.flux, n.sky));
        let brightest = [0, 1].map(|i| near[i].saturating_add_signed(step[i]));
        let fixed = Beside::fixed(self.beside, brightest);
        let (elongation, size) = self.moments(near, sign, fit.sky);

        let light = &self.subtracted.reference;
        let bright = around(2).filter_map(|step| pixel(light, near, step));
        let reference_peak = f64::from(bright.fold(f32::NAN, f32::max)) / fit.flux.abs();
        let bright_near = around(20)
            .filter_map(|step| {
                let r2 = (step[0].pow(2) + step[1].pow(2)) as f64;
                Some(f64::from(pixel(light, near, step)?) / (4.0 + r2) / self.noise)
            })
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max);
        // Once images are convolved, the difference has nothing far around each gap.
        let convolved = self.subtracted.shape.is_some();
        let gaps = if convolved {
            &self.science.image
        } else {
            &difference.image
        };
        let missing = |half: isize| {
            let bad = |step: &[isize; 2]| pixel(gaps, near, *step).is_none_or(|v| !v.is_finite());
            around(half).filter(bad).count() as f64
        };
        let suspect = self.science.suspect.as_ref().map_or(f64::NAN, |suspect| {
            let flagged = |step: &[isize; 2]| pixel(suspect, near, *step).unwrap_or(false);
            around(1).filter(flagged).count() as f64
        });
        let references = around(1).filter_map(|step| pixel(&difference.depth, near, step));
        let references = references.fold(f32::INFINITY, f32::min);
        let snr = (fit.flux / fit.error).abs();
        let opposite = around(5)
            .filter_map(|step| {
                let v = f64::from(pixel(&stack.flux, near, step)?)
                    / f64::from(pixel(&stack.error, near, step)?);
                v.is_finite().then_some(-v * sign / snr)
            })
            .fold(0.0, f64::max);
        let lo = self.by_y.partition_point(|p| p[0] < at[0] - 25.0);
        let hi = self.by_y.partition_point(|p| p[0] < at[0] + 25.0);
        let same2 = SAME * SAME;
        let far2 = 25.0 * 25.0;
        let others = self.by_y[lo..hi]
            .iter()
            .filter(|o| {
                let dy = o[0] - at[0];
                let dx = o[1] - at[1];
                let r2 = dy * dy + dx * dx;
                r2 >= same2 && r2 < far2
            })
            .count();
        let ray = around(2).any(|step| pixel(&self.rays, near, step).unwrap_or(false));
        let moved = (at[0] - d.position[0]).hypot(at[1] - d.position[1]);

        let mean = |of: &Array2<f32>| {
            let values = around(1).filter_map(|step| pixel(of, near, step));
            let (sum, n) = values.fold((0.0, 0.0), |(sum, n), v| (sum + v, n + 1.0));
            f64::from(sum / n)
        };

        let top = fit.flux.abs() * psf_around.pixel_light([0; 2], psf_reach);
        let (streak, level) = self.streak(near, sign, fit.sky);
        let streak_share = level / top;

        let value = |step| {
            let v = f64::from(pixel(&difference.image, near, step)?);
            let variance = f64::from(pixel(&difference.variance, near, step)?);
            v.is_finite().then_some(((v - fit.sky) * sign, variance))
        };
        let star = |step| psf_around.pixel_light(step, psf_reach);
        let look = Look::new(&value, offset, &star, self.shape.scale);

        let ratio = |of: Option<crate::Fitted>, by: f64| of.map_or(f64::NAN, |f| f.flux / by);
        let features = [
            snr,
            f64::from(u8::from(sign > 0.0)),
            fit.chi2,
            d.misfit,
            sharp,
            elongation,
            size,
            ratio(naive, fit.flux),
            naive.map_or(f64::NAN, |n| n.chi2),
            naive_peak,
            naive_alone,
            new.map_or(f64::NAN, |n| n.flux / n.error),
            ratio(old, fit.flux.abs()),
            reference_peak,
            bright_near,
            fit.error / self.flux_noise,
            missing(1),
            missing(3),
            suspect,
            f64::from(references),
            around(3)
                .filter(|step| pixel(&difference.depth, near, *step).unwrap_or(0.0) < 0.5)
                .count() as f64,
            opposite,
            others as f64,
            f64::from(u8::from(ray)),
            fit.sky / fit.error,
            moved,
            fixed.low,
            fixed.high,
            fixed.light,
            mean(&difference.doubt),
            mean(&difference.disagreement),
            streak,
            streak_share,
            self.glare(at),
        ];
        let flux_of = |f: Option<crate::Fitted>| f.map(|f| [f.flux, f.error]);
        Some(Candidate {
            at,
            at_error: fit.at_error,
            sky: self.science.wcs.sky(at),
            flux: fit.flux,
            error: fit.error,
            chi2: fit.chi2,
            pixels: fit.pixels,
            science: flux_of(new),
            reference: flux_of(old),
            features: features.map(|v| v as f32).to_vec(),
            score: None,
            look,
            near: None,
            span: None,
        })
    }

    /// The clearest line through a source: how many times its error the difference has on
    /// both sides of it, and how bright it is there.
    fn streak(&self, near: [usize; 2], sign: f64, sky: f64) -> (f64, f64) {
        const LINES: usize = 24;
        const STEPS: usize = 9; // 4..=12
        static RAYS: OnceLock<[[[[isize; 2]; STEPS]; 2]; LINES]> = OnceLock::new();
        let rays = RAYS.get_or_init(|| {
            std::array::from_fn(|i| {
                let (sin, cos) = (std::f64::consts::PI * i as f64 / LINES as f64).sin_cos();
                let trace = |way: [f64; 2]| {
                    std::array::from_fn(|k| {
                        let r = f64::from(4 + k as i32);
                        way.map(|w| (w * r).round() as isize)
                    })
                };
                [trace([sin, cos]), trace([-sin, -cos])]
            })
        });
        let side = |steps: &[[isize; 2]; STEPS]| {
            let (mut sum, mut variance, mut count) = (0.0, 0.0, 0.0);
            for &step in steps {
                let v = pixel(&self.subtracted.image, near, step).map_or(f64::NAN, f64::from);
                if v.is_finite() {
                    sum += (v - sky) * sign;
                    let v = pixel(&self.subtracted.variance, near, step);
                    variance += v.map_or(0.0, f64::from);
                    count += 1.0;
                }
            }
            if count < 4.0 {
                return (0.0, 0.0);
            }
            (sum / variance.sqrt(), sum / count)
        };
        let mut best = (f64::MIN, 0.0);
        for [pos, neg] in rays {
            let (a, b) = (side(pos), side(neg));
            let line = if a.0 < b.0 { a } else { b };
            if line.0 > best.0 {
                best = line;
            }
        }
        best
    }

    /// How strongly bright stars shine on a place, as a power of ten.
    fn glare(&self, at: [f64; 2]) -> f64 {
        let lights = self.lights.iter().map(|(from, light)| {
            let r2 = (from[0] - at[0]).powi(2) + (from[1] - at[1]).powi(2);
            light / (100.0 + r2)
        });
        lights.fold(1e-6, f64::max).log10()
    }

    /// How elongated the light is, and its area over that of a star.
    fn moments(&self, near: [usize; 2], sign: f64, sky: f64) -> (f64, f64) {
        let half = (3.0 * self.shape.scale).round() as isize;
        let image = &self.subtracted.image;
        let found = box_moments(half, |step| {
            let v = pixel(image, near, step).map_or(0.0, |v| (f64::from(v) - sky) * sign);
            if v.is_finite() { v } else { 0.0 }
        });
        let [yy, xx, xy] = found;
        let spread = ((yy - xx).powi(2) / 4.0 + xy * xy).sqrt();
        let (long, short) = ((yy + xx) / 2.0 + spread, (yy + xx) / 2.0 - spread);
        let elongation = (long / short.max(1e-3 * long)).sqrt();
        let area = (yy * xx - xy * xy).max(0.0).sqrt();
        (elongation, area / self.star_area)
    }
}

fn box_moments(half: isize, value: impl Fn([isize; 2]) -> f64) -> [f64; 3] {
    let (mut sum, mut mean, mut square) = (0.0, [0.0; 2], [0.0; 3]);
    for y in -half..=half {
        let yf = y as f64;
        for x in -half..=half {
            let v = value([y, x]).max(0.0);
            let xf = x as f64;
            sum += v;
            mean[0] += v * yf;
            mean[1] += v * xf;
            square[0] += v * yf * yf;
            square[1] += v * xf * xf;
            square[2] += v * xf * yf;
        }
    }
    let mean = mean.map(|m| m / sum);
    [
        square[0] / sum - mean[0] * mean[0],
        square[1] / sum - mean[1] * mean[1],
        square[2] / sum - mean[0] * mean[1],
    ]
}

fn star_moment_area(shape: &Shape) -> f64 {
    let half = (3.0 * shape.scale).round() as isize;
    let around_psf = shape.around([0.0; 2]);
    let reach = shape.reach();
    let [yy, xx, xy] = box_moments(half, |step| around_psf.pixel_light(step, reach));
    (yy * xx - xy * xy).max(0.0).sqrt()
}

/// The brightest pixels of cells of an image, where they are far brighter than its noise.
fn lights(image: &Exposure) -> Vec<([f64; 2], f64)> {
    const CELL: usize = 32;
    const BRIGHT: f64 = 300.0;
    let (ny, nx) = image.image.dim();
    let (rows, cols) = (ny / CELL, nx / CELL);
    let threshold = (BRIGHT * image.noise) as f32;
    let inv_noise = 1.0 / image.noise;
    (0..rows)
        .into_par_iter()
        .map(|cy| {
            let y0 = cy * CELL;
            let mut row_out = Vec::new();
            for cx in 0..cols {
                let x0 = cx * CELL;
                let mut best_v = f32::MIN;
                let mut best_at = [0usize; 2];
                for y in 0..CELL {
                    let row = image.image.row(y0 + y);
                    for x in 0..CELL {
                        let v = row[x0 + x];
                        if v > best_v {
                            best_v = v;
                            best_at = [y, x];
                        }
                    }
                }
                if best_v > threshold {
                    let light = f64::from(best_v) * inv_noise;
                    if light > BRIGHT {
                        row_out.push(([(y0 + best_at[0]) as f64, (x0 + best_at[1]) as f64], light));
                    }
                }
            }
            row_out
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// The steps to all pixels within a box around one.
fn around(half: isize) -> impl Iterator<Item = [isize; 2]> + Clone {
    (-half..=half).flat_map(move |y| (-half..=half).map(move |x| [y, x]))
}

fn pixel<T: Copy>(image: &Array2<T>, near: [usize; 2], step: [isize; 2]) -> Option<T> {
    let p = [
        near[0].checked_add_signed(step[0])?,
        near[1].checked_add_signed(step[1])?,
    ];
    image.get(p).copied()
}

fn middle_par(image: &Array2<f32>) -> f64 {
    let mut values: Vec<f32> = if let Some(slice) = image.as_slice() {
        let chunks: Vec<Vec<f32>> = slice
            .par_chunks(65_536)
            .map(|c| c.iter().copied().filter(|v| v.is_finite()).collect())
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for chunk in chunks {
            out.extend_from_slice(&chunk);
        }
        out
    } else {
        image.iter().copied().filter(|v| v.is_finite()).collect()
    };
    if values.is_empty() {
        return f64::NAN;
    }
    let k = values.len() / 2;
    f64::from(*values.select_nth_unstable_by(k, f32::total_cmp).1)
}
