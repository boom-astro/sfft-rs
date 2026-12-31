use ndarray::{Array2, ArrayView2};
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
    /// The new image less the average reference, without matching their PSFs.
    naive: Array2<f32>,
    variance: Array2<f32>,
    reference_variance: Array2<f32>,
    shape: &'a Shape,
    noise: f64,
    flux_noise: f64,
    rays: Array2<bool>,
    beside: &'a [Beside],
    /// Where the new image is bright, and how much, in units of its noise.
    lights: Vec<([f64; 2], f64)>,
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
    let rest = [layer(rest.view())];
    let new = Stack::new(subtracted.image.dim(), &rest, None)?;
    detections.extend(new.find_transients(&rest, threshold)?);
    let variance = science.error.mapv(|e| e * e);
    let rays = find_cosmic_rays(science.image.view(), variance.view(), shape.centered())?;
    let scene = Scene {
        science,
        subtracted,
        naive: &science.image - &subtracted.reference,
        reference_variance: (subtracted.depth).mapv(|n| science.noise.powi(2) as f32 / n.max(0.5)),
        variance,
        shape,
        noise: science.noise,
        flux_noise: middle(stack.error.iter().copied()),
        rays,
        beside,
        lights: lights(science),
    };
    let fitted: Vec<(Detection, Candidate)> = detections
        .par_iter()
        .filter_map(|d| Some((*d, scene.measure(d, &detections, stack)?)))
        .filter(|(_, c)| (c.flux / c.error).abs() > threshold)
        .collect();
    Ok(distinct(fitted.into_iter().map(|(_, c)| c).collect()))
}

/// Where known sources changed, and the difference without that. It is least certain
/// on top of a source, so that a change there can stand out more beside it.
fn changed(subtracted: &Subtracted, shape: &Shape, threshold: f64) -> (Vec<[f64; 2]>, Array2<f32>) {
    let mut rest = subtracted.image.clone();
    let variance = subtracted.variance.view();
    let fit = |image: &Array2<f32>, place: [f64; 2]| {
        let fit = shape.fit(image.view(), variance, place, true)?;
        let moved = (fit.at[0] - place[0]).hypot(fit.at[1] - place[1]);
        (moved < CENTERED && fit.flux.abs() > threshold * fit.error).then_some(fit)
    };
    let places = subtracted.sources.par_iter();
    let changes = places.filter_map(|&place| Some((place, fit(&rest, place)?)));
    let mut changes: Vec<([f64; 2], crate::Fitted)> = changes.collect();
    let snr = |fit: &crate::Fitted| fit.flux.abs() / fit.error;
    changes.sort_by(|a, b| snr(&b.1).total_cmp(&snr(&a.1)));
    let mut places = Vec::new();
    for (place, _) in changes {
        // Without the light of brighter changes near it.
        let Some(fit) = fit(&rest, place) else {
            continue;
        };
        shape.add(&mut rest, fit.at, -fit.flux);
        places.push(place);
    }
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
    fn measure(&self, d: &Detection, all: &[Detection], stack: &Stack) -> Option<Candidate> {
        let difference = &self.subtracted;
        let (image, variance) = (difference.image.view(), difference.variance.view());
        let fit = self.shape.fit(image, variance, d.position, true)?;
        let at = fit.at;
        let near = at.map(|v| v.round() as usize);
        if near[0] >= image.nrows() || near[1] >= image.ncols() {
            return None;
        }
        let sign = fit.flux.signum();
        let here = |image: ArrayView2<f32>, variance: ArrayView2<f32>| {
            self.shape.fit(image, variance, at, false)
        };
        let new = here(self.science.image.view(), self.variance.view());
        let old = here(
            self.subtracted.reference.view(),
            self.reference_variance.view(),
        );
        let naive = here(self.naive.view(), self.variance.view());

        let offset = [at[0] - near[0] as f64, at[1] - near[1] as f64];
        // The brightest pixel next to the source, over what the shape has there.
        let peak = |image: &Array2<f32>, shape: &Shape, flux: f64, sky: f64| {
            let mut best = (f64::MIN, 0.0, [0; 2]);
            let mut sum = 0.0;
            for step in around(1) {
                let light = shape.light(step, offset);
                let v = pixel(image, near, step).map_or(f64::NAN, f64::from);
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
        let (sharp, ..) = peak(&difference.image, self.shape, fit.flux, fit.sky);
        let none = (f64::NAN, f64::NAN, [0; 2]);
        let (naive_peak, naive_alone, step) =
            naive.map_or(none, |n| peak(&self.naive, self.shape, n.flux, n.sky));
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
        let missing = |half: isize| {
            let bad = |step: &[isize; 2]| {
                pixel(&self.science.image, near, *step).is_none_or(|v| !v.is_finite())
            };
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
        let others = all.iter().filter(|o| {
            let r = (o.position[0] - at[0]).hypot(o.position[1] - at[1]);
            (SAME..25.0).contains(&r)
        });
        let ray = around(2).any(|step| pixel(&self.rays, near, step).unwrap_or(false));
        let moved = (at[0] - d.position[0]).hypot(at[1] - d.position[1]);

        let mean = |of: &Array2<f32>| {
            let values = around(1).filter_map(|step| pixel(of, near, step));
            let (sum, n) = values.fold((0.0, 0.0), |(sum, n), v| (sum + v, n + 1.0));
            f64::from(sum / n)
        };

        let top = fit.flux.abs() * self.shape.light([0; 2], offset);
        let (streak, level) = self.streak(near, sign, fit.sky);
        let streak_share = level / top;

        let value = |step| {
            let v = f64::from(pixel(&difference.image, near, step)?);
            let variance = f64::from(pixel(&difference.variance, near, step)?);
            v.is_finite().then_some(((v - fit.sky) * sign, variance))
        };
        let star = |step| self.shape.light(step, offset);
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
            others.count() as f64,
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
        const REACH: std::ops::RangeInclusive<i32> = 4..=12;
        let side = |way: [f64; 2]| {
            let (mut sum, mut variance, mut count) = (0.0, 0.0, 0.0);
            for r in REACH {
                let step = way.map(|w| (w * f64::from(r)).round() as isize);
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
        let lines = (0..LINES).map(|i| {
            let (sin, cos) = (std::f64::consts::PI * i as f64 / LINES as f64).sin_cos();
            let (a, b) = (side([sin, cos]), side([-sin, -cos]));
            if a.0 < b.0 { a } else { b }
        });
        lines.fold(
            (f64::MIN, 0.0),
            |best, line| {
                if line.0 > best.0 { line } else { best }
            },
        )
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
        let moments = |value: &dyn Fn([isize; 2]) -> f64| {
            let (mut sum, mut mean, mut square) = (0.0, [0.0; 2], [0.0; 3]);
            for step in around(half) {
                let v = value(step).max(0.0);
                let [y, x] = step.map(|s| s as f64);
                sum += v;
                mean = [mean[0] + v * y, mean[1] + v * x];
                square = [
                    square[0] + v * y * y,
                    square[1] + v * x * x,
                    square[2] + v * x * y,
                ];
            }
            let mean = mean.map(|m| m / sum);
            [
                square[0] / sum - mean[0] * mean[0],
                square[1] / sum - mean[1] * mean[1],
                square[2] / sum - mean[0] * mean[1],
            ]
        };
        let image = &self.subtracted.image;
        let light = |step| pixel(image, near, step).map_or(0.0, |v| (f64::from(v) - sky) * sign);
        let star = |step| self.shape.light(step, [0.0; 2]);
        let area = |[yy, xx, xy]: [f64; 3]| (yy * xx - xy * xy).max(0.0).sqrt();
        let found = moments(&|step| {
            let v = light(step);
            if v.is_finite() { v } else { 0.0 }
        });
        let [yy, xx, xy] = found;
        let spread = ((yy - xx).powi(2) / 4.0 + xy * xy).sqrt();
        let (long, short) = ((yy + xx) / 2.0 + spread, (yy + xx) / 2.0 - spread);
        let elongation = (long / short.max(1e-3 * long)).sqrt();
        (elongation, area(found) / area(moments(&star)))
    }
}

/// The brightest pixels of cells of an image, where they are far brighter than its noise.
fn lights(image: &Exposure) -> Vec<([f64; 2], f64)> {
    const CELL: usize = 32;
    const BRIGHT: f64 = 300.0;
    let cells = image.image.exact_chunks((CELL, CELL));
    let mut out = Vec::new();
    let across = image.image.ncols() / CELL;
    for (i, cell) in cells.into_iter().enumerate() {
        let corner = [i / across * CELL, i % across * CELL];
        let start = ([0; 2], f64::MIN);
        let (at, light) = cell.indexed_iter().fold(start, |best, ((y, x), v)| {
            let v = f64::from(*v) / image.noise;
            if v > best.1 { ([y, x], v) } else { best }
        });
        if light > BRIGHT {
            out.push(([0, 1].map(|i| (corner[i] + at[i]) as f64), light));
        }
    }
    out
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

fn middle(values: impl Iterator<Item = f32>) -> f64 {
    let mut values: Vec<f32> = values.filter(|v| v.is_finite()).collect();
    if values.is_empty() {
        return f64::NAN;
    }
    let k = values.len() / 2;
    f64::from(*values.select_nth_unstable_by(k, f32::total_cmp).1)
}
