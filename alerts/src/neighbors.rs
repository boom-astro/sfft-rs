use ndarray::ArrayView2;
use phot::{CatalogStar, Source, find_sources};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::look::PARTS;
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
        let mut shares: Vec<f64> = stars
            .par_iter()
            .filter_map(|star| {
                let (share, error) = neighbors.core_direct(star.at);
                (error < INEXACT).then_some(share)
            })
            .collect();
        if shares.len() >= STARS {
            let middle = shares.len() / 2;
            neighbors.star = *shares.select_nth_unstable_by(middle, f64::total_cmp).1;
        }
        neighbors
    }

    /// The nearest stars and galaxies, nearest first.
    pub fn around(&self, at: [f64; 2], plate: &Plate) -> Vec<Neighbor> {
        let dist2 = |s: &Source| {
            let dy = s.at[0] - at[0];
            let dx = s.at[1] - at[1];
            dy * dy + dx * dx
        };
        let start = |y: f64| self.sources.partition_point(|s| s.at[0] < y);
        // Those farther still can be what a near one is a part of.
        let far = 2.0 * RADIUS;
        let far2 = far * far;
        let near = &self.sources[start(at[0] - far)..start(at[0] + far)];
        let mut near: Vec<(&Source, f64)> = near
            .iter()
            .filter(|s| dist2(s) < far2)
            .map(|s| (s, self.level(s.at)))
            .collect();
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
        own.sort_by(|a, b| dist2(a.0).total_cmp(&dist2(b.0)));
        let r2 = RADIUS * RADIUS;
        let mut found: Vec<Neighbor> = Vec::new();
        for (source, _) in own.iter().take_while(|(s, _)| dist2(s) < r2) {
            let others: Vec<[f64; 2]> = own
                .iter()
                .map(|(s, _)| s.at)
                .filter(|o| *o != source.at)
                .collect();
            let Some(neighbor) = self.measure(source.at, &others, plate) else {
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
        let (iy, ix) = (y.round() as isize, x.round() as isize);
        let (ny, nx) = self.image.dim();
        let (mut sum, mut n) = (0.0, 0.0);
        for dy in -1..=1 {
            let py = iy + dy;
            if py < 0 || py >= ny as isize {
                continue;
            }
            for dx in -1..=1 {
                let px = ix + dx;
                if px < 0 || px >= nx as isize {
                    continue;
                }
                let v = f64::from(self.image[[py as usize, px as usize]]);
                if v.is_finite() {
                    sum += v;
                    n += 1.0;
                }
            }
        }
        if n > 0.0 { sum / n } else { 0.0 }
    }

    /// Whether the light falls between a peak and a brighter one.
    fn apart(&self, at: [f64; 2], level: f64, other: [f64; 2]) -> bool {
        let to = [other[0] - at[0], other[1] - at[1]];
        let length = to[0].hypot(to[1]);
        let dip = (DIP * level).max(CLEAR * self.noise * self.shared / 3.0);
        let inv_len = 1.0 / length;
        (1..length.ceil() as usize).any(|i| {
            let part = i as f64 * inv_len;
            level - self.level([at[0] + part * to[0], at[1] + part * to[1]]) > dip
        })
    }

    /// Extends `profile` from its current bin count out to `reach`, skipping pixels
    /// entirely inside the existing radius or entirely outside the new radius.
    fn extend_profile(
        &self,
        profile: &mut Profile,
        at: [f64; 2],
        others: &[[f64; 2]],
        reach: isize,
    ) {
        const SUBS: [f64; PARTS] = [-0.4, -0.2, 0.0, 0.2, 0.4];
        let pixel = at.map(f64::round);
        let offset = [at[0] - pixel[0], at[1] - pixel[1]];
        let old_bins = profile.light.len();
        let new_bins = (reach as f64 / STEP) as usize;
        profile.light.resize(new_bins, 0.0);
        profile.area.resize(new_bins, 0.0);
        profile.moments.resize(new_bins, [0.0; 3]);
        profile.others.resize(new_bins, false);
        profile.missing.resize(new_bins, false);

        let limit = 2.0 * reach as f64;
        let limit2 = limit * limit;
        let near_others: Vec<[f64; 2]> = others
            .iter()
            .filter(|o| {
                let dy = o[0] - at[0];
                let dx = o[1] - at[1];
                dy * dy + dx * dx < limit2
            })
            .copied()
            .collect();

        let old_r = old_bins as f64 * STEP;
        let old_r2 = old_r * old_r;
        let new_r = new_bins as f64 * STEP;
        let new_r2 = new_r * new_r;
        let inv_step = 1.0 / STEP;

        for sy in -reach..=reach {
            let dy = sy as f64 - offset[0];
            let near_y = (dy.abs() - 0.5).max(0.0);
            let near_y2 = near_y * near_y;
            if near_y2 >= new_r2 {
                continue;
            }
            let far_y = dy.abs() + 0.5;
            let far_y2 = far_y * far_y;
            let py = pixel[0] + sy as f64;
            let ys = SUBS.map(|s| dy + s);
            let ys2 = ys.map(|v| v * v);
            for sx in -reach..=reach {
                let dx = sx as f64 - offset[1];
                let near_x = (dx.abs() - 0.5).max(0.0);
                if near_y2 + near_x * near_x >= new_r2 {
                    continue;
                }
                let far_x = dx.abs() + 0.5;
                if old_bins > 0 && far_y2 + far_x * far_x < old_r2 {
                    continue;
                }
                let px = pixel[1] + sx as f64;
                let d2_at = (py - at[0]).powi(2) + (px - at[1]).powi(2);
                let foreign = near_others
                    .iter()
                    .any(|o| (py - o[0]).powi(2) + (px - o[1]).powi(2) < d2_at);
                let own = if foreign { None } else { self.value(py, px) };
                // What is of another source, or missing, is as on the other side.
                let val = own.or_else(|| self.value(2.0 * at[0] - py, 2.0 * at[1] - px));
                let is_missing = !foreign && own.is_none();
                let xs = SUBS.map(|s| dx + s);
                let xs2 = xs.map(|v| v * v);
                let mut marked_missing = false;
                for iy in 0..PARTS {
                    let y = ys[iy];
                    let y2 = ys2[iy];
                    for ix in 0..PARTS {
                        let r2 = y2 + xs2[ix];
                        if r2 >= new_r2 {
                            continue;
                        }
                        let bin = (r2.sqrt() * inv_step) as usize;
                        if bin < old_bins || bin >= new_bins {
                            continue;
                        }
                        if is_missing && !marked_missing {
                            profile.missing[bin] = true;
                            marked_missing = true;
                        }
                        if foreign {
                            profile.others[bin] = true;
                        }
                        if let Some(v) = val {
                            let x = xs[ix];
                            let vp = v * PART;
                            profile.light[bin] += vp;
                            profile.area[bin] += PART;
                            let moments = &mut profile.moments[bin];
                            moments[0] += vp * x * x;
                            moments[1] += vp * y * y;
                            moments[2] += vp * x * y;
                        }
                    }
                }
            }
        }
    }

    /// `None` if it is not clearly there.
    fn measure(&self, at: [f64; 2], others: &[[f64; 2]], plate: &Plate) -> Option<Neighbor> {
        let noise = self.noise * self.shared;
        let ring = (1.0 / STEP) as usize;
        let mut profile = Profile {
            light: Vec::new(),
            area: Vec::new(),
            moments: Vec::new(),
            others: Vec::new(),
            missing: Vec::new(),
        };
        let mut end = None;
        for reach in REACH {
            if end.is_some() {
                break;
            }
            self.extend_profile(&mut profile, at, others, reach);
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
        let radius = 4.0 * self.shape.scale;
        let bins = (radius / STEP) as usize;
        let around_light: f64 = profile.light[..bins].iter().sum();
        let around_area: f64 = profile.area[..bins].iter().sum();
        self.core_from_sums(at, around_light, around_area)
    }

    /// Computes `core` directly within `4 * scale` without building a full 15-pixel profile.
    fn core_direct(&self, at: [f64; 2]) -> (f64, f64) {
        const SUBS: [f64; PARTS] = [-0.4, -0.2, 0.0, 0.2, 0.4];
        let pixel = at.map(f64::round);
        let offset = [at[0] - pixel[0], at[1] - pixel[1]];
        let radius = 4.0 * self.shape.scale;
        let bins = (radius / STEP) as usize;
        let bin_r = bins as f64 * STEP;
        let bin_r2 = bin_r * bin_r;
        let reach = radius.ceil() as isize + 1;
        let (mut around_light, mut around_area) = (0.0, 0.0);
        for sy in -reach..=reach {
            let dy = sy as f64 - offset[0];
            let near_y = (dy.abs() - 0.5).max(0.0);
            if near_y * near_y >= bin_r2 {
                continue;
            }
            let far_y = dy.abs() + 0.5;
            let py = pixel[0] + sy as f64;
            let ys2 = SUBS.map(|s| (dy + s).powi(2));
            for sx in -reach..=reach {
                let dx = sx as f64 - offset[1];
                let near_x = (dx.abs() - 0.5).max(0.0);
                if near_y * near_y + near_x * near_x >= bin_r2 {
                    continue;
                }
                let far_x = dx.abs() + 0.5;
                let count = if far_y * far_y + far_x * far_x < bin_r2 {
                    PARTS * PARTS
                } else {
                    let xs2 = SUBS.map(|s| (dx + s).powi(2));
                    let mut c = 0usize;
                    for &y2 in &ys2 {
                        for &x2 in &xs2 {
                            if y2 + x2 < bin_r2 {
                                c += 1;
                            }
                        }
                    }
                    c
                };
                if count == 0 {
                    continue;
                }
                let px = pixel[1] + sx as f64;
                if let Some(v) = self
                    .value(py, px)
                    .or_else(|| self.value(2.0 * at[0] - py, 2.0 * at[1] - px))
                {
                    let frac = count as f64 * PART;
                    around_light += v * frac;
                    around_area += frac;
                }
            }
        }
        self.core_from_sums(at, around_light, around_area)
    }

    fn core_from_sums(&self, at: [f64; 2], around_light: f64, around_area: f64) -> (f64, f64) {
        const SUBS: [f64; PARTS] = [-0.4, -0.2, 0.0, 0.2, 0.4];
        let noise = self.noise * self.shared;
        let pixel = at.map(f64::round);
        let offset = [at[0] - pixel[0], at[1] - pixel[1]];
        let core = (2.0 * self.shape.scale).round() as isize;
        let radius = 4.0 * self.shape.scale;
        let radius2 = radius * radius;
        let around_psf = self.shape.around(offset);
        let psf_reach = self.shape.reach();
        let (mut top, mut bottom) = (0.0, 0.0);
        for sy in -core..=core {
            let py = pixel[0] + sy as f64;
            for sx in -core..=core {
                let px = pixel[1] + sx as f64;
                if let Some(v) = self.value(py, px) {
                    let light = around_psf.pixel_light([sy, sx], psf_reach);
                    top += v * light;
                    bottom += light * light;
                }
            }
        }
        let reach = radius.ceil() as isize + 1;
        let mut share = 0.0;
        for sy in -reach..=reach {
            let dy = sy as f64 - offset[0];
            let near_y = (dy.abs() - 0.5).max(0.0);
            if near_y * near_y >= radius2 {
                continue;
            }
            let far_y = dy.abs() + 0.5;
            let ys2 = SUBS.map(|s| (dy + s).powi(2));
            for sx in -reach..=reach {
                let dx = sx as f64 - offset[1];
                let near_x = (dx.abs() - 0.5).max(0.0);
                if near_y * near_y + near_x * near_x >= radius2 {
                    continue;
                }
                let far_x = dx.abs() + 0.5;
                let count = if far_y * far_y + far_x * far_x < radius2 {
                    PARTS * PARTS
                } else {
                    let xs2 = SUBS.map(|s| (dx + s).powi(2));
                    let mut c = 0usize;
                    for &y2 in &ys2 {
                        for &x2 in &xs2 {
                            if y2 + x2 < radius2 {
                                c += 1;
                            }
                        }
                    }
                    c
                };
                if count > 0 {
                    share += around_psf.pixel_light([sy, sx], psf_reach) * (count as f64 * PART);
                }
            }
        }
        let around = around_light / share;
        let errors = [1.0 / bottom.sqrt(), around_area.sqrt() / share].map(|e| e * noise / around);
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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use phot::{Light, Psf, Star};

    #[test]
    fn incremental_profile_and_core_direct_match_full_profile() {
        let side = 128;
        let at = [64.23, 63.71];
        let mut image = Array2::<f32>::zeros((side, side));
        for y in 0..side {
            for x in 0..side {
                let (dy, dx) = (y as f64 - at[0], x as f64 - at[1]);
                image[[y, x]] = (500.0 * (-0.5 * (dy * dy + dx * dx) / 4.0).exp()) as f32;
            }
        }
        image[[64, 65]] = f32::NAN;
        let error = Array2::<f32>::ones((side, side));
        let stars: Vec<Star> = (0..12)
            .map(|k| Star {
                at: [64.0 + (k % 3) as f64 * 0.1, 64.0 + (k / 3) as f64 * 0.1],
                flux: 1000.0,
            })
            .collect();
        let (psf, _) = Psf::from_stars(image.view(), error.view(), &stars, 1.0, Light::All)
            .unwrap_or_else(|_| {
                let mut g = Array2::<f32>::zeros((side, side));
                let mut s = Vec::new();
                for iy in 0..4 {
                    for ix in 0..4 {
                        let cy = 22.0 + iy as f64 * 26.0 + iy as f64 * 0.17;
                        let cx = 22.0 + ix as f64 * 26.0 + ix as f64 * 0.13;
                        s.push(Star {
                            at: [cy, cx],
                            flux: 5000.0,
                        });
                        for y in 0..side {
                            for x in 0..side {
                                let (dy, dx) = (y as f64 - cy, x as f64 - cx);
                                g[[y, x]] += (5000.0 / (2.0 * std::f64::consts::PI)
                                    * (-0.5 * (dy * dy + dx * dx)).exp())
                                    as f32;
                            }
                        }
                    }
                }
                Psf::from_stars(g.view(), error.view(), &s, 1.0, Light::All).unwrap()
            });
        let shape = Shape::new(&psf);
        let neighbors = Neighbors {
            image: image.view(),
            shape: &shape,
            noise: 1.0,
            shared: 1.0,
            sources: Vec::new(),
            star: 1.0,
        };
        let others = [[75.0, 72.0]];
        let mut inc = Profile {
            light: Vec::new(),
            area: Vec::new(),
            moments: Vec::new(),
            others: Vec::new(),
            missing: Vec::new(),
        };
        neighbors.extend_profile(&mut inc, at, &others, REACH[0]);
        neighbors.extend_profile(&mut inc, at, &others, REACH[1]);
        let mut full = Profile {
            light: Vec::new(),
            area: Vec::new(),
            moments: Vec::new(),
            others: Vec::new(),
            missing: Vec::new(),
        };
        neighbors.extend_profile(&mut full, at, &others, REACH[1]);
        for i in 0..full.light.len() {
            assert!(
                (inc.light[i] - full.light[i]).abs() < 1e-10,
                "bin {i}: {} vs {}",
                inc.light[i],
                full.light[i]
            );
            assert!((inc.area[i] - full.area[i]).abs() < 1e-12);
            assert_eq!(inc.others[i], full.others[i]);
            assert_eq!(inc.missing[i], full.missing[i]);
        }
        let mut p0 = Profile {
            light: Vec::new(),
            area: Vec::new(),
            moments: Vec::new(),
            others: Vec::new(),
            missing: Vec::new(),
        };
        neighbors.extend_profile(&mut p0, at, &[], REACH[0]);
        let (s_prof, e_prof) = neighbors.core(at, &p0);
        let (s_dir, e_dir) = neighbors.core_direct(at);
        assert!((s_prof - s_dir).abs() < 1e-12, "{s_prof} vs {s_dir}");
        assert!((e_prof - e_dir).abs() < 1e-12, "{e_prof} vs {e_dir}");
    }
}
