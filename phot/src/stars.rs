use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::Psf;
use crate::psf::{SHARP, reach, scale};
use crate::sky::median;

/// The least signal-to-noise ratio of a source, and the least peak of a star in
/// units of the sky noise if it is as sharp as `SHARP`.
const DETECTED: f64 = 5.0;
const BRIGHT: f64 = 50.0;
/// The flat top of a saturated star looks wider than this, in pixels.
const WIDEST: f64 = 20.0;
/// Where fewer stars than this are bright, their peaks may be this low.
const ENOUGH: usize = 50;
const DIM: f64 = 10.0;
// Lengths are in pixels, for a PSF whose scale is 1.
/// The distance to another source of more than this share of a star's brightness,
/// and to a bad pixel.
const ALONE: f64 = 10.0;
/// Crowded images have too few such stars, but enough at one of these distances.
const NEARER: [f64; 3] = [7.5, 6.0, 4.5];
/// It takes so many stars once the light of their neighbours is taken out, as some of it
/// remains.
const PLENTY: usize = 200;
const FAINT: f32 = 0.05;
const CLEAN: f64 = 4.0;
/// The share of a star's light in its brightest pixel, roughly, if it is as sharp
/// as `SHARP`.
const PEAK_SHARE: f64 = 0.3;
/// So many sources tell where an image with few stars is.
const LANDMARKS: usize = 200;
/// The core share of a cosmic ray's hit is this much larger than that of a star.
const SHARPER: f64 = 0.1;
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
/// good to a tenth of a pixel, and fluxes to a factor of two. What stars look like is known
/// from their `typical_share`, or from most of them.
pub fn find(
    image: ArrayView2<f32>,
    noise: f64,
    sources: &[Source],
    width: f64,
    typical: Option<f64>,
) -> Vec<Star> {
    find_enough(image, noise, sources, width, ENOUGH, typical)
}

/// More of the stars of a crowded image, with neighbours nearer to them.
pub fn find_plenty(
    image: ArrayView2<f32>,
    noise: f64,
    sources: &[Source],
    width: f64,
) -> Vec<Star> {
    find_enough(image, noise, sources, width, PLENTY, None)
}

fn find_enough(
    image: ArrayView2<f32>,
    noise: f64,
    sources: &[Source],
    width: f64,
    enough: usize,
    typical: Option<f64>,
) -> Vec<Star> {
    let crowded = are_crowded(sources, image.len(), width);
    let scale = scale(width);
    let alone = room(sources, ALONE * scale);
    let nearer = if crowded { &NEARER[..] } else { &[] };
    let mut most = Vec::new();
    for &distance in std::iter::once(&ALONE).chain(nearer) {
        let alone = alone.iter().map(|room| *room >= distance * scale);
        let stars = among(image, noise, sources, alone, width, enough, typical);
        if stars.len() > most.len() {
            most = stars;
        }
        if most.len() >= enough {
            break;
        }
    }
    most
}

/// Whether a source of an image with this many pixels usually has another so near that
/// it matters.
pub fn are_crowded(sources: &[Source], pixels: usize, width: f64) -> bool {
    let around = std::f64::consts::PI * (ALONE * scale(width)).powi(2);
    sources.len() as f64 * around > pixels as f64
}

/// The stars among the sources that are `alone`.
fn among(
    image: ArrayView2<f32>,
    noise: f64,
    sources: &[Source],
    alone: impl Iterator<Item = bool>,
    width: f64,
    enough: usize,
    typical: Option<f64>,
) -> Vec<Star> {
    let scale = scale(width);
    let (reach, clean) = (reach(scale), (CLEAN * scale).round() as usize);
    let peak_share = PEAK_SHARE * (SHARP / width).powi(2);
    // A wider star is as well measured with a lower peak.
    let least = |peak: f64| peak * (SHARP / width) * noise;
    let (ny, nx) = image.dim();
    let mut candidates: Vec<(Star, f64)> = sources
        .iter()
        .zip(alone)
        .filter(|(_, alone)| *alone)
        .filter_map(|(&Source { at, .. }, _)| {
            let [y, x] = at.map(|v| v.round() as usize);
            let inside = |p: usize, n: usize| p > reach && p + reach + 1 < n;
            if !inside(y, ny) || !inside(x, nx) {
                return None;
            }
            let box_of = |r: usize| image.slice(ndarray::s![y - r..=y + r, x - r..=x + r]);
            let peak = f64::from(box_of(1).iter().copied().fold(f32::MIN, f32::max));
            let clean = !box_of(clean).iter().any(|v| v.is_nan());
            (clean && peak > least(DIM)).then(|| {
                let flux = peak / peak_share;
                (Star { at, flux }, core_share(box_of(reach), at, scale))
            })
        })
        .collect();
    candidates.sort_by(|a, b| b.0.flux.total_cmp(&a.0.flux));
    let bright = |c: &(Star, f64)| c.0.flux * peak_share > least(BRIGHT);
    let first = candidates.partition_point(bright).max(enough);
    let skipped = (BRIGHTEST * first.min(candidates.len()) as f64) as usize;
    candidates.drain(..skipped);
    let shares = candidates.iter().take(first).map(|c| c.1);
    let Some(typical) = typical.or_else(|| commonest(shares)) else {
        return Vec::new();
    };
    candidates.retain(|(_, share)| (share - typical).abs() < 0.05);
    candidates.truncate(candidates.partition_point(bright).max(enough));
    candidates.into_iter().map(|(star, _)| star).collect()
}

/// The width of the stars in an image without its sky, as the standard deviation of
/// a Gaussian with the same peak; `None` without a bright one.
pub fn width(image: ArrayView2<f32>, noise: f64) -> Option<f64> {
    let sources = sources(image, noise, 1.0);
    let room = room(&sources, ALONE);
    let bright = sources.iter().zip(room).filter(|(_, room)| *room >= ALONE);
    let widths: Vec<f64> = bright
        .filter_map(|(source, _)| {
            let [y, x] = source.at.map(|v| v.round() as usize);
            let value = |y: usize, x: usize| image.get([y, x]).map_or(f64::NAN, |v| f64::from(*v));
            let (peak, up, left) = (value(y, x), y.checked_sub(1)?, x.checked_sub(1)?);
            // The logarithm of a Gaussian bends the same wherever its centre is.
            let bend = 4.0 * peak.ln()
                - [
                    value(up, x),
                    value(y + 1, x),
                    value(y, left),
                    value(y, x + 1),
                ]
                .map(f64::ln)
                .iter()
                .sum::<f64>();
            (peak > BRIGHT * noise && bend > 0.0).then(|| (2.0 / bend).sqrt())
        })
        .filter(|width| *width < WIDEST)
        .collect();
    // Galaxies are wider and cosmic rays narrower, but neither all by the same.
    let near = |width: f64| widths.iter().filter(move |w| (*w / width).ln().abs() < 0.1);
    let commonest = widths.iter().max_by_key(|width| near(**width).count())?;
    Some(median(&mut near(*commonest).copied().collect::<Vec<_>>()))
}

/// Every source of an image whose stars have a width, in the order of their rows.
pub fn sources(image: ArrayView2<f32>, noise: f64, width: f64) -> Vec<Source> {
    let half = (3.0 * width).ceil() as i32;
    let taper: Vec<f64> = (-half..=half)
        .map(|i| (-f64::from(i).powi(2) / (2.0 * width * width)).exp())
        .collect();
    let sum: f64 = taper.iter().sum();
    let taper: Vec<f32> = taper.iter().map(|t| (t / sum) as f32).collect();
    let smooth = smoothed(image, &taper);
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

/// The brightest sources of an image, stars or not, without most hits of cosmic rays, whose
/// light is closer together than that of a star.
pub fn landmarks(image: ArrayView2<f32>, sources: &[Source], psf: &Psf) -> Vec<[f64; 2]> {
    let reach = psf.reach();
    let most = typical_share(psf) + SHARPER;
    let (ny, nx) = image.dim();
    let is_wide = |source: &&Source| {
        let [y, x] = source.at.map(|v| v.round() as usize);
        let inside = |p: usize, n: usize| p >= reach && p + reach < n;
        inside(y, ny) && inside(x, nx) && {
            let part = ndarray::s![y - reach..=y + reach, x - reach..=x + reach];
            core_share(image.slice(part), source.at, psf.scale()) < most
        }
    };
    let mut brightest: Vec<&Source> = sources.iter().collect();
    brightest.sort_by(|a, b| b.height.total_cmp(&a.height));
    let wide = brightest.into_iter().filter(is_wide);
    wide.take(LANDMARKS).map(|source| source.at).collect()
}

/// The image convolved with a taper along both axes, missing pixels as zero.
fn smoothed(image: ArrayView2<f32>, taper: &[f32]) -> Array2<f32> {
    let (ny, nx) = image.dim();
    let half = taper.len() / 2;
    let value = |v: f32| if v.is_nan() { 0.0 } else { v };
    let mut along_y: Array2<f32> = Array2::zeros((ny, nx));
    Zip::indexed(along_y.axis_iter_mut(Axis(0))).par_for_each(|y, mut out| {
        for (i, t) in taper.iter().enumerate() {
            if let Some(from) = (y + i).checked_sub(half).filter(|&from| from < ny) {
                out.zip_mut_with(&image.row(from), |out, &v| *out += t * value(v));
            }
        }
    });
    let mut out: Array2<f32> = Array2::zeros((ny, nx));
    Zip::from(out.axis_iter_mut(Axis(0)))
        .and(along_y.axis_iter(Axis(0)))
        .par_for_each(|mut out, line| {
            for x in half..nx.saturating_sub(half) {
                let from = taper.iter().enumerate();
                out[x] = from.map(|(i, t)| t * line[x + i - half]).sum();
            }
        });
    out
}

/// How far each source is from the nearest that matters next to it, up to `most`.
fn room(sources: &[Source], most: f64) -> Vec<f64> {
    // The order of the rows is that of the pixels the sources were found in.
    let row = |i: usize| sources[i].at[0];
    (0..sources.len())
        .into_par_iter()
        .map(|i| {
            let near = |j: &usize| (row(*j) - row(i)).abs() < most + 2.0;
            let distance = |j: usize| {
                let [dy, dx] = [0, 1].map(|k| sources[i].at[k] - sources[j].at[k]);
                let matters = sources[j].height > FAINT * sources[i].height;
                matters.then(|| dy.hypot(dx))
            };
            let before = (0..i).rev().take_while(near).filter_map(distance);
            let after = (i + 1..sources.len()).take_while(near).filter_map(distance);
            before.chain(after).fold(most, f64::min)
        })
        .collect()
}

/// The part of a source's light within 6 pixels that lies within 1.5 pixels, where
/// the scale is 1.
fn core_share(stamp: ArrayView2<f32>, at: [f64; 2], scale: f64) -> f64 {
    let center = at.map(|v| (stamp.nrows() / 2) as f64 + v - v.round());
    let distance =
        |(y, x): (usize, usize)| (y as f64 - center[0]).hypot(x as f64 - center[1]) / scale;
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

/// The core share of a star with this PSF, wherever its centre falls in a pixel.
pub fn typical_share(psf: &Psf) -> f64 {
    let places = (0..16).map(|i| [i / 4, i % 4].map(|k| f64::from(k) / 4.0 - 0.375));
    let share = |at| core_share(psf.stamp(at).mapv(|v| v as f32).view(), at, psf.scale());
    places.map(share).sum::<f64>() / 16.0
}

/// The core share of the stars: galaxies fall below it and hot pixels above. Deep images
/// have more galaxies than stars, but spread over many values, so the stars are where
/// most stand out from the shares on both sides.
fn commonest(shares: impl Iterator<Item = f64> + Clone) -> Option<f64> {
    let count = |center: f64| shares.clone().filter(|s| (s - center).abs() < 0.03).count() as f64;
    (0..110)
        .map(|i| 0.45 + 0.005 * f64::from(i))
        .map(|center| {
            let [below, here, above] = [-0.06, 0.0, 0.06].map(|d| count(center + d));
            let excess = 2.0 * here - below - above;
            (
                excess / (4.0 * here + below + above).max(1.0).sqrt(),
                center,
            )
        })
        .rev()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|c| c.0 > 0.0)
        .map(|c| c.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As many deep Roman images: stars at 0.68, five times as many galaxies below.
    #[test]
    fn stars_are_found_among_more_galaxies() {
        let galaxies = (0..400).map(|i| 0.25 + 0.35 * f64::from(i) / 400.0);
        let stars = (0..80).map(|i| 0.65 + 0.06 * f64::from(i) / 80.0);
        let share = commonest(galaxies.chain(stars)).unwrap();
        assert!((share - 0.68).abs() < 0.02, "{share}");
    }

    #[test]
    fn a_flat_top_has_no_width() {
        let mut image = Array2::<f32>::zeros((80, 80));
        image.slice_mut(ndarray::s![37..44, 37..44]).fill(999.999);
        image[[40, 40]] = 1000.0;
        assert_eq!(width(image.view(), 1.0), None);
    }
}
