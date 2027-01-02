use phot::Exposure;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::Shape;

/// Pixels this many times brighter than the noise tell how much noise light brings.
const LIT: [f64; 2] = [30.0, 300.0];

/// The faintest light that sources are put on, in units of the noise, and the most
/// that a pixel counts for.
const HOST: [f32; 2] = [5.0, 100.0];

/// How much a pixel of a star differs from its PSF usually and at the most, over its
/// light. More is of other sources.
const OWN: [f64; 2] = [0.1, 0.3];

/// Light that is on fewer pixels than this part of those of a star comes from a cosmic ray.
const SHARP: f64 = 0.8;

/// Sources that are added are at least so many pixels apart, if a place for them is found
/// in so many tries.
const ALONE: f64 = 10.0;
const TRIES: usize = 100;

/// A source that is not there, to test what is found.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Fake {
    /// Right ascension and declination in degrees.
    pub sky: [f64; 2],
    /// Nanojanskys; below zero if the source is gone in the new image.
    pub flux: f64,
    /// If given, all images from this date (MJD) on have the source, references too.
    #[serde(default)]
    pub since: Option<f64>,
    /// If given, it is a change of a star with this flux in nanojanskys, and looks like
    /// the star does in the image.
    #[serde(default)]
    pub star: Option<f64>,
}

/// Chooses sources for a test with fluxes between two values, evenly in their
/// logarithm: a third anywhere, a third where there is light, and a third at the
/// centre of something bright. One in four is gone in the new image. They are fewer if
/// the image has no more places that are far enough from the others.
pub fn choose(image: &Exposure, count: usize, flux: [f64; 2], name: &str) -> Vec<Fake> {
    let mut random = Random::new(name);
    let noise = image.noise as f32;
    let (ny, nx) = image.image.dim();
    let stamp = image.psf.stamp([0.0; 2]);
    let (i, j) = (stamp.nrows() / 2, stamp.ncols() / 2);
    let star = stamp.slice(ndarray::s![i - 1..i + 2, j - 1..j + 2]).sum() / stamp[[i, j]];
    let mut lit = Vec::new();
    let mut centers = Vec::new();
    let mut sum = 0.0_f64;
    for ((y, x), v) in image.image.indexed_iter() {
        let v = v / noise;
        if v <= HOST[0] || y < 2 || x < 2 || y + 2 >= ny || x + 2 >= nx {
            continue;
        }
        let near = image.image.slice(ndarray::s![y - 1..y + 2, x - 1..x + 2]);
        // Light on fewer pixels comes from the detector.
        if near.iter().filter(|n| **n / noise > HOST[0]).count() < 5 {
            continue;
        }
        let peak = near.iter().fold(0.0, |a: f32, b| a.max(*b));
        if f64::from(near.sum()) < SHARP * star * f64::from(peak) {
            continue;
        }
        sum += f64::from(v.min(HOST[1]));
        lit.push((sum, [y as f64, x as f64]));
        if v > 4.0 * HOST[0] && near.iter().all(|n| *n / noise <= v) {
            let light: f64 = near.iter().map(|v| f64::from(*v)).sum();
            let mean = |axis: usize| {
                let steps = near.indexed_iter().map(|((a, b), v)| {
                    let step = [a, b][axis] as f64 - 1.0;
                    step * f64::from(*v) / light
                });
                steps.sum::<f64>()
            };
            centers.push([y as f64 + mean(0), x as f64 + mean(1)]);
        }
    }
    let mut fakes = Vec::new();
    let mut taken: Vec<[f64; 2]> = Vec::new();
    for i in 0..count {
        let mut place = || {
            let anywhere = [random.uniform() * ny as f64, random.uniform() * nx as f64];
            match i % 3 {
                1 if !lit.is_empty() => {
                    let part = random.uniform() * sum;
                    let k = lit.partition_point(|(sum, _)| *sum < part);
                    let at = lit[k.min(lit.len() - 1)].1;
                    at.map(|v| v + random.uniform() - 0.5)
                }
                2 if !centers.is_empty() => {
                    centers[(random.uniform() * centers.len() as f64) as usize]
                }
                _ => anywhere,
            }
        };
        let alone = |at: &[f64; 2]| {
            let far = |other: &[f64; 2]| (at[0] - other[0]).hypot(at[1] - other[1]) >= ALONE;
            taken.iter().all(far)
        };
        let Some(at) = (0..TRIES).map(|_| place()).find(alone) else {
            break;
        };
        taken.push(at);
        let bright = flux[0] * (flux[1] / flux[0]).powf(random.uniform());
        let gone = random.uniform() < 0.25;
        fakes.push(Fake {
            sky: image.wcs.sky(at),
            flux: if gone { -bright } else { bright },
            since: None,
            star: None,
        });
    }
    fakes
}

/// Chooses changes of the stars of an image for a test: by 0.05 to 10 times their light,
/// evenly in its logarithm, with as many bright stars as faint ones. Half of them get
/// fainter. None gets brighter than the brightest star that is measured.
pub fn vary(image: &Exposure, count: usize, name: &str) -> Vec<Fake> {
    const CLEAR: f64 = 20.0;
    const APART: f64 = 40.0;
    const CHANGE: [f64; 2] = [0.05, 10.0];
    let shape = Shape::new(&image.psf);
    let variance = image.error.mapv(|e| e * e);
    let star = |at: &[f64; 2]| {
        let star = shape.fit(image.image.view(), variance.view(), *at, true)?;
        let moved = (star.at[0] - at[0]).hypot(star.at[1] - at[1]);
        (moved < 0.3 && star.flux > CLEAR * star.error).then_some((star.at, star.flux))
    };
    let stars: Vec<([f64; 2], f64)> = image.sources.par_iter().filter_map(star).collect();

    let brightest = stars.iter().map(|(_, flux)| *flux).fold(0.0, f64::max);
    let mut random = Random::new(name);
    let mut order: Vec<(f64, usize)> = (0..stars.len()).map(|i| (random.uniform(), i)).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The first of each brightness, then the second of each, and so on.
    let mut each = std::collections::BTreeMap::new();
    let mut ranked: Vec<(usize, usize)> = order
        .iter()
        .map(|&(_, i)| {
            let rank = each.entry((2.0 * stars[i].1.log10()) as i64).or_insert(0);
            *rank += 1;
            (*rank, i)
        })
        .collect();
    ranked.sort_by_key(|(rank, _)| *rank);
    let mut chosen: Vec<[f64; 2]> = Vec::new();
    let mut fakes = Vec::new();
    for (_, i) in ranked {
        let (at, light) = stars[i];
        let near = |other: &[f64; 2]| (at[0] - other[0]).hypot(at[1] - other[1]) < APART;
        if fakes.len() == count || chosen.iter().any(near) {
            continue;
        }
        chosen.push(at);
        let most = (brightest / light - 1.0).clamp(2.0 * CHANGE[0], CHANGE[1]);
        let part = CHANGE[0] * (most / CHANGE[0]).powf(random.uniform());
        let fainter = random.uniform() < 0.5;
        fakes.push(Fake {
            sky: image.wcs.sky(at),
            flux: if fainter { -part * light } else { part * light },
            since: None,
            star: Some(light),
        });
    }
    fakes
}

/// Adds sources with the PSF of the image and the noise of their light: those that a
/// new image has, or those that are gone in it. The name of the image makes the noise
/// different from that of others.
pub fn add_fakes(image: &mut Exposure, fakes: &[Fake], name: &str, new: bool) {
    let there = |fake: &&Fake| match fake.since {
        Some(since) => image.mjd >= since,
        None => (fake.flux > 0.0) == new,
    };
    let fakes: Vec<&Fake> = fakes.iter().filter(there).collect();
    if fakes.is_empty() {
        return;
    }
    let photon = photon(image);
    let mut random = Random::new(name);
    let reach = image.psf.reach() as isize;
    let (ny, nx) = image.image.dim();
    for fake in fakes {
        let Some(at) = image.wcs.pixel(fake.sky) else {
            continue;
        };
        let near = at.map(|v| v.round() as isize);
        if near[0] < -reach || near[1] < -reach {
            continue;
        }
        let offset = [at[0] - near[0] as f64, at[1] - near[1] as f64];
        for ((y, x), share) in image.psf.stamp(offset).indexed_iter() {
            let p = [near[0] + y as isize - reach, near[1] + x as isize - reach];
            let on = |v: isize, n: usize| usize::try_from(v).ok().filter(|v| *v < n);
            let Some(p) = on(p[0], ny).zip(on(p[1], nx)) else {
                continue;
            };
            let light = match fake.star {
                Some(star) => {
                    let known = (star * share).max(0.0);
                    let [usual, most] = OWN.map(|part| part * known);
                    let error = f64::from(image.error[p]);
                    // Noise is not of the star.
                    let sure = usual.powi(2) / (usual.powi(2) + error.powi(2));
                    let own = (f64::from(image.image[p]) - known) * sure;
                    fake.flux.abs() / star * (known + own.clamp(-most, most))
                }
                None => fake.flux.abs() * share,
            };
            let variance = (light * photon).max(0.0);
            image.image[p] += (light + variance.sqrt() * random.normal()) as f32;
            let error = f64::from(image.error[p]);
            image.error[p] = (error * error + variance).sqrt() as f32;
        }
    }
}

/// The variance that light adds to a pixel, over the light.
fn photon(image: &Exposure) -> f64 {
    let limits = LIT.map(|l| l * image.noise);
    let pixels = image.image.iter().zip(&image.error);
    let mut slopes: Vec<f64> = pixels
        .map(|(v, error)| (f64::from(*v), f64::from(*error)))
        .filter(|(v, _)| *v > limits[0] && *v < limits[1])
        .map(|(v, error)| (error * error - image.noise * image.noise) / v)
        .collect();
    if slopes.is_empty() {
        return 0.0;
    }
    let middle = slopes.len() / 2;
    slopes
        .select_nth_unstable_by(middle, f64::total_cmp)
        .1
        .max(0.0)
}

/// Random numbers that a name determines.
pub(crate) struct Random(u64);

impl Random {
    pub fn new(name: &str) -> Random {
        // FNV-1a.
        let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
        Random(hash | 1)
    }

    /// Between 0 and 1.
    pub fn uniform(&mut self) -> f64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
