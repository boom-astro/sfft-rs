use ndarray::ArrayView2;
use phot::{CatalogStar, Source, find_sources};
use serde::{Deserialize, Serialize};

use crate::look::{PARTS, parts};
use crate::{Plate, Shape};

/// Stars and galaxies are looked for this far from a detection, in pixels (5
/// arcseconds), and this many of each are kept.
const RADIUS: f64 = 45.5;
const MOST: usize = 3;
/// A peak is a source of its own if the light between it and a brighter one falls by
/// this share of it, and by this many times the noise.
const DIP: f64 = 0.3;
const CLEAR: f64 = 3.0;
/// Steps of the profile along the radius, in pixels, and how far it goes: farther only
/// if there is still light.
const STEP: f64 = 0.1;
const REACH: [isize; 2] = [15, 45];
/// The part of a pixel that is looked at at once.
const PART: f64 = 1.0 / (PARTS * PARTS) as f64;
/// The aperture of SExtractor's MAG_AUTO, in Kron radii, and the least one.
const KRON: f64 = 2.5;
const LEAST: f64 = 3.5;
/// How far the share of light in the core differs between stars.
const INEXACT: f64 = 0.05;
/// The fewest stars to tell what it is.
const STARS: usize = 5;
/// The least signal-to-noise ratio.
const DETECTED: f64 = 5.0;

/// A star or a galaxy in the references near a detection, by the measures of
/// SExtractor. Lengths are in pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Neighbor {
    pub at: [f64; 2],
    pub sky: [f64; 2],
    /// All its light, in nanojanskys.
    pub flux: f64,
    pub error: f64,
    /// How likely it is to be a star.
    pub point: f64,
    pub elongation: Option<f64>,
    pub fwhm: Option<f64>,
    pub half_light: f64,
    /// The radius that `flux` was measured in, over the length of the source.
    pub kron: Option<f64>,
    /// 2: others are near, 8: at the edge, 16: some of its pixels have no value.
    pub flags: i32,
}

/// The sources of the references.
pub struct Neighbors<'a> {
    image: ArrayView2<'a, f32>,
    shape: &'a Shape,
    noise: f64,
    /// How much more the noise of a sum of pixels is than if they were independent.
    shared: f64,
    /// In the order of their rows.
    sources: Vec<Source>,
    /// The light that a PSF finds in stars over that around them.
    star: f64,
}

struct Profile {
    /// Light and area at each step of the radius.
    light: Vec<f64>,
    area: Vec<f64>,
    moments: Vec<[f64; 3]>,
    /// Where others were near, and where pixels had no value.
    others: Vec<bool>,
    missing: Vec<bool>,
}

impl<'a> Neighbors<'a> {
    pub fn new(
        image: ArrayView2<'a, f32>,
        shape: &'a Shape,
        stars: &[CatalogStar],
    ) -> Neighbors<'a> {
        let noise = spread(image.iter().step_by(17).map(|v| f64::from(*v)));
        const SIDE: usize = 5;
        let boxes = image.exact_chunks((SIDE, SIDE));
        let sums = boxes.into_iter().step_by(7).map(|b| f64::from(b.sum()));
        let mut neighbors = Neighbors {
            image,
            shape,
            noise,
            shared: (spread(sums) / (SIDE as f64 * noise)).max(1.0),
            sources: find_sources(image, noise, shape.scale),
            star: 1.0,
        };
        let shares = stars.iter().filter_map(|star| {
            let profile = neighbors.profile(star.at, &[], REACH[0]);
            let (share, error) = neighbors.core(star.at, &profile);
            (error < INEXACT).then_some(share)
        });
        let mut shares: Vec<f64> = shares.collect();
        if shares.len() >= STARS {
            let middle = shares.len() / 2;
            neighbors.star = *shares.select_nth_unstable_by(middle, f64::total_cmp).1;
        }
        neighbors
    }

    /// The nearest stars and galaxies, nearest first.
    pub fn around(&self, at: [f64; 2], plate: &Plate) -> Vec<Neighbor> {
        let distance = |s: &Source| (s.at[0] - at[0]).hypot(s.at[1] - at[1]);
        let start = |y: f64| self.sources.partition_point(|s| s.at[0] < y);
        // Those farther still can be what a near one is a part of.
        let near = &self.sources[start(at[0] - 2.0 * RADIUS)..start(at[0] + 2.0 * RADIUS)];
        let near = near.iter().filter(|s| distance(s) < 2.0 * RADIUS);
        let mut near: Vec<(&Source, f64)> = near.map(|s| (s, self.level(s.at))).collect();
        near.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut own: Vec<(&Source, f64)> = Vec::new();
        for (source, level) in near {
            if own
                .iter()
                .all(|(other, _)| self.apart(source.at, level, other.at))
            {
                own.push((source, level));
            }
        }
        own.sort_by(|a, b| distance(a.0).total_cmp(&distance(b.0)));
        let mut found: Vec<Neighbor> = Vec::new();
        for (source, _) in own.iter().take_while(|(s, _)| distance(s) < RADIUS) {
            let others = own.iter().map(|(s, _)| s.at).filter(|o| *o != source.at);
            let Some(neighbor) = self.measure(source.at, &others.collect::<Vec<_>>(), plate) else {
                continue;
            };
            let alike = |n: &&Neighbor| (n.point < 0.5) == (neighbor.point < 0.5);
            if found.iter().filter(alike).count() < MOST {
                found.push(neighbor);
            }
            if found.len() == 2 * MOST {
                break;
            }
        }
        found
    }

    fn value(&self, y: f64, x: f64) -> Option<f64> {
        let p = [y, x].map(|v| v.round());
        let v = (p[0] >= 0.0 && p[1] >= 0.0).then(|| [p[0] as usize, p[1] as usize]);
        let v = self.image.get(v?).copied().map(f64::from);
        v.filter(|v| v.is_finite())
    }

    /// The mean of the pixels around a position.
    fn level(&self, [y, x]: [f64; 2]) -> f64 {
        let near = (0..9)
            .filter_map(|i| self.value(y + f64::from(i / 3) - 1.0, x + f64::from(i % 3) - 1.0));
        let (sum, n) = near.fold((0.0, 0.0), |(sum, n), v| (sum + v, n + 1.0));
        if n > 0.0 { sum / n } else { 0.0 }
    }

    /// Whether the light falls between a peak and a brighter one.
    fn apart(&self, at: [f64; 2], level: f64, other: [f64; 2]) -> bool {
        let to = [other[0] - at[0], other[1] - at[1]];
        let length = to[0].hypot(to[1]);
        let steps = 1..length.ceil() as usize;
        let lowest = steps
            .map(|i| i as f64 / length)
            .map(|part| self.level([at[0] + part * to[0], at[1] + part * to[1]]))
            .fold(level, f64::min);
        level - lowest > (DIP * level).max(CLEAR * self.noise * self.shared / 3.0)
    }

    fn profile(&self, at: [f64; 2], others: &[[f64; 2]], reach: isize) -> Profile {
        let pixel = at.map(f64::round);
        let offset = [at[0] - pixel[0], at[1] - pixel[1]];
        let bins = (reach as f64 / STEP) as usize;
        let mut profile = Profile {
            light: vec![0.0; bins],
            area: vec![0.0; bins],
            moments: vec![[0.0; 3]; bins],
            others: vec![false; bins],
            missing: vec![false; bins],
        };
        let limit = 2.0 * reach as f64;
        let near = |o: &&[f64; 2]| (o[0] - at[0]).hypot(o[1] - at[1]) < limit;
        let others: Vec<[f64; 2]> = others.iter().filter(near).copied().collect();
        let mut last = ([isize::MAX; 2], None, false);
        for (step, [y, x]) in parts(reach, offset) {
            let bin = (y.hypot(x) / STEP) as usize;
            if bin >= bins {
                continue;
            }
            if step != last.0 {
                let p = [0, 1].map(|i| pixel[i] + step[i] as f64);
                let from = |o: &[f64; 2]| (p[0] - o[0]).hypot(p[1] - o[1]);
                let foreign = others.iter().any(|o| from(o) < from(&at));
                let own = self.value(p[0], p[1]).filter(|_| !foreign);
                // What is of another source, or missing, is as on the other side.
                let across = || self.value(2.0 * at[0] - p[0], 2.0 * at[1] - p[1]);
                last = (step, own.or_else(across), foreign);
                profile.missing[bin] |= !foreign && own.is_none();
            }
            profile.others[bin] |= last.2;
            let Some(v) = last.1 else {
                continue;
            };
            let v = v * PART;
            profile.light[bin] += v;
            profile.area[bin] += PART;
            let moments = &mut profile.moments[bin];
            *moments = [
                moments[0] + v * x * x,
                moments[1] + v * y * y,
                moments[2] + v * x * y,
            ];
        }
        profile
    }

    /// `None` if it is not clearly there.
    fn measure(&self, at: [f64; 2], others: &[[f64; 2]], plate: &Plate) -> Option<Neighbor> {
        let noise = self.noise * self.shared;
        let ring = (1.0 / STEP) as usize;
        let (mut profile, mut end) = (self.profile(at, others, REACH[0]), None);
        for reach in REACH {
            if end.is_some() {
                break;
            }
            if reach != REACH[0] {
                profile = self.profile(at, others, reach);
            }
            let rings = profile.light.chunks(ring).zip(profile.area.chunks(ring));
            let dark = |(light, area): (&[f64], &[f64])| {
                let area = area.iter().sum::<f64>();
                light.iter().sum::<f64>() < 2.0 * noise * area.sqrt()
            };
            end = rings.skip(2).map(dark).position(|dark| dark).map(|i| i + 2);
        }
        let end = end.unwrap_or(REACH[1] as usize) * ring;
        let sum = |of: &[f64]| of.iter().sum::<f64>();
        let light = sum(&profile.light[..end]);
        let radius = |bin: usize| (bin as f64 + 0.5) * STEP;
        let weighted = profile.light[..end].iter().enumerate();
        let first = weighted.map(|(i, v)| v * radius(i)).sum::<f64>() / light;
        let auto = (KRON * first).max(LEAST * self.shape.scale);
        let bins = ((auto / STEP) as usize).min(profile.light.len());
        let flux = sum(&profile.light[..bins]);
        let error = noise * sum(&profile.area[..bins]).sqrt();
        if flux.is_nan() || flux < DETECTED * error {
            return None;
        }
        let half_light = radius(rise(&profile.light, flux / 2.0));

        let mut moments = [0.0; 3];
        for part in &profile.moments[..end] {
            (0..3).for_each(|i| moments[i] += part[i] / light);
        }
        let [xx, yy, xy] = moments;
        let (mean, apart) = ((xx + yy) / 2.0, ((xx - yy) / 2.0).hypot(xy));
        let known = mean > apart;
        let long = (mean + apart).sqrt();

        let level = |k: usize| {
            let bins = k * ring / 2..(k + 1) * ring / 2;
            sum(&profile.light[bins.clone()]) / sum(&profile.area[bins])
        };
        let middle = level(0);
        let fwhm = (1..2 * end / ring)
            .find(|k| level(*k) < middle / 2.0)
            .map(|k| {
                let (before, after) = (level(k - 1), level(k));
                k as f64 - 0.5 + (before - middle / 2.0) / (before - after)
            });

        let flagged = |of: &[bool], flag: i32| flag * i32::from(of[..bins].contains(&true));
        let (ny, nx) = self.image.dim();
        let to_edge = at[0]
            .min(at[1])
            .min(ny as f64 - at[0])
            .min(nx as f64 - at[1]);
        Some(Neighbor {
            at,
            sky: plate.sky(at),
            flux,
            error,
            point: self.point(at, &profile),
            elongation: known.then(|| ((mean + apart) / (mean - apart)).sqrt()),
            fwhm,
            half_light,
            kron: known.then_some(auto / long),
            flags: flagged(&profile.others, 2)
                + 8 * i32::from(to_edge < auto)
                + flagged(&profile.missing, 16),
        })
    }

    /// The light that a PSF finds over that around, and the error of it.
    fn core(&self, at: [f64; 2], profile: &Profile) -> (f64, f64) {
        let noise = self.noise * self.shared;
        let pixel = at.map(f64::round);
        let offset = [at[0] - pixel[0], at[1] - pixel[1]];
        let core = (2.0 * self.shape.scale).round() as isize;
        let radius = 4.0 * self.shape.scale;
        let (mut top, mut bottom) = (0.0, 0.0);
        for step in (-core..=core).flat_map(|y| (-core..=core).map(move |x| [y, x])) {
            let p = [0, 1].map(|i| pixel[i] + step[i] as f64);
            if let Some(v) = self.value(p[0], p[1]) {
                let light = self.shape.light(step, offset);
                top += v * light;
                bottom += light * light;
            }
        }
        let inside = parts(radius.ceil() as isize + 1, offset);
        let inside = inside.filter(|(_, [y, x])| y.hypot(*x) < radius);
        let share = inside
            .map(|(step, _)| self.shape.light(step, offset) * PART)
            .sum::<f64>();
        let bins = (radius / STEP) as usize;
        let around = profile.light[..bins].iter().sum::<f64>() / share;
        let area = profile.area[..bins].iter().sum::<f64>();
        let errors = [1.0 / bottom.sqrt(), area.sqrt() / share].map(|e| e * noise / around);
        (top / bottom / around, errors[0].hypot(errors[1]))
    }

    /// How likely it is a star. Of galaxies, all shares in the core up to that of a star
    /// are as frequent.
    fn point(&self, at: [f64; 2], profile: &Profile) -> f64 {
        let (share, error) = self.core(at, profile);
        let (share, error) = (share / self.star, INEXACT.hypot(error / self.star));
        let star = (-0.5 * ((1.0 - share).max(0.0) / error).powi(2)).exp();
        let star = star / (error * std::f64::consts::TAU.sqrt());
        star / (star + 1.0)
    }
}

/// Where the sum of values reaches a level.
fn rise(values: &[f64], level: f64) -> usize {
    let mut sum = 0.0;
    let mut reached = values.iter().map(|v| {
        sum += v;
        sum >= level
    });
    reached.position(|reached| reached).unwrap_or(values.len())
}

/// The standard deviation of most values, 0 if there are none.
fn spread(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<f64> = values.filter(|v| v.is_finite()).collect();
    if values.is_empty() {
        return 0.0;
    }
    // Sources are brighter than the sky, so what is below it tells more.
    let mut at = |part: f64| {
        let k = (part * (values.len() - 1) as f64) as usize;
        *values.select_nth_unstable_by(k, f64::total_cmp).1
    };
    at(0.5) - at(0.158_655)
}
