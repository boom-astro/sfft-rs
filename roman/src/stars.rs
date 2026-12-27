use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::sky::median;

/// Width of the Gaussian that sources are looked for with, in pixels.
const SIGMA: f64 = 0.64;
/// The least signal-to-noise ratio of a source, and the least peak of a star in
/// units of the sky noise.
const DETECTED: f64 = 5.0;
const BRIGHT: f64 = 50.0;
/// Pixels around a star without another source of more than this share of its
/// brightness, and without a bad pixel.
const ALONE: f64 = 10.0;
const FAINT: f32 = 0.05;
const CLEAN: usize = 4;
/// The stamp that a star's shape is judged on reaches this far.
const REACH: usize = 12;
/// The share of a star's light in its brightest pixel, roughly.
const PEAK_SHARE: f64 = 0.3;
/// The share of the brightest stars left out, as their cores may be saturated.
const BRIGHTEST: f64 = 0.03;

/// A peak in an image smoothed to the width of a star.
#[derive(Debug, Clone, Copy)]
pub struct Source {
    /// The position `[y, x]`.
    pub at: [f64; 2],
    pub height: f32,
}

/// A star alone on its part of the image.
#[derive(Debug, Clone, Copy)]
pub struct Star {
    /// The position `[y, x]`.
    pub at: [f64; 2],
    pub flux: f64,
}

/// The bright, isolated stars among the sources of an image, brightest first. The
/// image has its sky subtracted and is NaN where it has no value. Positions are
/// good to a tenth of a pixel, and fluxes to a factor of two.
pub fn find(image: ArrayView2<f32>, noise: f64, sources: &[Source]) -> Vec<Star> {
    let alone = isolated(sources);
    let (ny, nx) = image.dim();
    let mut candidates: Vec<(Star, f64)> = sources
        .iter()
        .zip(alone)
        .filter(|(_, alone)| *alone)
        .filter_map(|(&Source { at, .. }, _)| {
            let [y, x] = at.map(|v| v.round() as usize);
            let inside = |p: usize, n: usize| p > REACH && p + REACH + 1 < n;
            if !inside(y, ny) || !inside(x, nx) {
                return None;
            }
            let box_of = |r: usize| image.slice(ndarray::s![y - r..=y + r, x - r..=x + r]);
            let peak = f64::from(box_of(1).iter().copied().fold(f32::MIN, f32::max));
            let clean = !box_of(CLEAN).iter().any(|v| v.is_nan());
            (clean && peak > BRIGHT * noise).then(|| {
                let flux = peak / PEAK_SHARE;
                (Star { at, flux }, core_share(box_of(REACH), at))
            })
        })
        .collect();
    candidates.sort_by(|a, b| b.0.flux.total_cmp(&a.0.flux));
    let skipped = (BRIGHTEST * candidates.len() as f64) as usize;
    candidates.drain(..skipped);
    let Some(typical) = commonest(candidates.iter().map(|c| c.1)) else {
        return Vec::new();
    };
    candidates
        .into_iter()
        .filter(|(_, share)| (share - typical).abs() < 0.05)
        .map(|(star, _)| star)
        .collect()
}

/// Every source of an image, in the order of their rows.
pub fn sources(image: ArrayView2<f32>, noise: f64) -> Vec<Source> {
    let taper: [f64; 5] =
        std::array::from_fn(|i| (-(i as f64 - 2.0).powi(2) / (2.0 * SIGMA * SIGMA)).exp());
    let sum: f64 = taper.iter().sum();
    let taper = taper.map(|t| (t / sum) as f32);
    let smooth = smoothed(image, taper);
    let quieter: f64 = taper.iter().map(|&t| f64::from(t * t)).sum();
    let least = (DETECTED * noise * quieter) as f32;
    let (ny, nx) = image.dim();
    (1..ny.saturating_sub(1))
        .into_par_iter()
        .flat_map_iter(|y| {
            let smooth = &smooth;
            (1..nx.saturating_sub(1)).filter_map(move |x| {
                let v = smooth[[y, x]];
                let neighbours = |dy: usize, dx: usize| smooth[[y + dy - 1, x + dx - 1]];
                // Of equal neighbours, the last one is the peak.
                let is_peak = v > least
                    && (0..4).all(|i| v >= neighbours(i / 3, i % 3))
                    && (5..9).all(|i| v > neighbours(i / 3, i % 3));
                let vertex = |before: f32, after: f32| {
                    let bend = f64::from(before - 2.0 * v + after);
                    if bend < 0.0 {
                        f64::from(before - after) / (2.0 * bend)
                    } else {
                        0.0
                    }
                };
                is_peak.then(|| Source {
                    at: [
                        y as f64 + vertex(neighbours(0, 1), neighbours(2, 1)),
                        x as f64 + vertex(neighbours(1, 0), neighbours(1, 2)),
                    ],
                    height: v,
                })
            })
        })
        .collect()
}

/// The image convolved with a taper along both axes, missing pixels as zero.
fn smoothed(image: ArrayView2<f32>, taper: [f32; 5]) -> Array2<f32> {
    let (ny, nx) = image.dim();
    let value = |v: f32| if v.is_nan() { 0.0 } else { v };
    let mut along_y: Array2<f32> = Array2::zeros((ny, nx));
    Zip::indexed(along_y.axis_iter_mut(Axis(0))).par_for_each(|y, mut out| {
        for (i, t) in taper.iter().enumerate() {
            if let Some(from) = (y + i).checked_sub(2).filter(|&from| from < ny) {
                out.zip_mut_with(&image.row(from), |out, &v| *out += t * value(v));
            }
        }
    });
    let mut out: Array2<f32> = Array2::zeros((ny, nx));
    Zip::from(out.axis_iter_mut(Axis(0)))
        .and(along_y.axis_iter(Axis(0)))
        .par_for_each(|mut out, line| {
            for x in 2..nx.saturating_sub(2) {
                out[x] = (0..5).map(|i| taper[i] * line[x + i - 2]).sum();
            }
        });
    out
}

/// Whether each source has none within `ALONE` pixels that matters next to it.
fn isolated(sources: &[Source]) -> Vec<bool> {
    // The order of the rows is that of the pixels the sources were found in.
    let row = |i: usize| sources[i].at[0];
    (0..sources.len())
        .into_par_iter()
        .map(|i| {
            let near = |j: &usize| (row(*j) - row(i)).abs() < ALONE + 2.0;
            let close = |j: usize| {
                let [dy, dx] = [0, 1].map(|k| sources[i].at[k] - sources[j].at[k]);
                sources[j].height > FAINT * sources[i].height && dy.hypot(dx) < ALONE
            };
            !(0..i).rev().take_while(near).any(close)
                && !(i + 1..sources.len()).take_while(near).any(close)
        })
        .collect()
}

/// The part of a source's light within 6 pixels that lies within 1.5 pixels.
fn core_share(stamp: ArrayView2<f32>, at: [f64; 2]) -> f64 {
    let center = at.map(|v| REACH as f64 + v - v.round());
    let distance = |(y, x): (usize, usize)| (y as f64 - center[0]).hypot(x as f64 - center[1]);
    let values = |near: &dyn Fn(f64) -> bool| -> Vec<f64> {
        stamp
            .indexed_iter()
            .filter(|(p, v)| near(distance(*p)) && !v.is_nan())
            .map(|(_, &v)| f64::from(v))
            .collect()
    };
    let level = median(&mut values(&|r| r > 9.5));
    let light = |within: f64| -> f64 { values(&|r| r <= within).iter().map(|v| v - level).sum() };
    let total = light(6.0);
    if total > 0.0 { light(1.5) / total } else { 0.0 }
}

/// The commonest core share: galaxies fall below the stars' and hot pixels above.
fn commonest(shares: impl Iterator<Item = f64> + Clone) -> Option<f64> {
    let count = |center: f64| shares.clone().filter(|s| (s - center).abs() < 0.03).count();
    (0..90)
        .map(|i| 0.45 + 0.005 * f64::from(i))
        .map(|center| (count(center), center))
        .rev()
        .max_by_key(|c| c.0)
        .filter(|c| c.0 > 0)
        .map(|c| c.1)
}
