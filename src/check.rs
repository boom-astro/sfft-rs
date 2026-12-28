use ndarray::{Array2, ArrayView2, Zip};

use crate::align::{Interpolation, Mapping, Outside, interpolate};
use crate::decorrelate::{check_kernel, check_shape};
use crate::pair::check_pair;
use crate::stack::{Detection, Layer};
use crate::{Error, Exposure, Pixel};

/// The steps to the next pixel along the four lines through one.
const LINES: [[isize; 2]; 4] = [[0, 1], [1, 0], [1, 1], [1, -1]];
/// How much less light than the PSF says a source may have beside its brightest
/// pixel, relative to that. No PSF is exact.
const SHARPER: f64 = 0.15;
/// The least light of such a pixel, relative to the brightest.
const BRIGHT: f64 = 0.3;
/// A pixel with a cosmic ray is this many times its noise above zero, and above
/// what the pixels beside it allow.
const HIT: [f64; 2] = [6.0, 5.0];
/// The same for its fainter pixels, beside one that was found.
const FAINT: [f64; 2] = [3.0, 2.0];
/// How many pixels a hit is followed for.
const LENGTH: usize = 6;
/// How far a hit may be from the peak that it makes, in pixels.
const REACH: usize = 2;
/// How many times its error the flux in a hole is below zero.
const HOLE: f64 = 3.0;

/// Why a peak in a difference may not be real, from [`check_transients`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Doubts {
    /// The image that is subtracted from the one with the source is negative
    /// there, which leaves light where there is none.
    pub hole: bool,
    /// A cosmic ray hit the image with the source there.
    pub cosmic_ray: bool,
}

impl Doubts {
    pub fn any(&self) -> bool {
        self.hole || self.cosmic_ray
    }
}

/// Looks for what may have made each peak in the images of the pair, before the
/// convolutions that give it the shape of a star.
///
/// The detections are those in the difference of `science` and `reference`, on
/// the pixels of the science image. The images are those that were subtracted.
pub fn check_transients<P: Pixel>(
    detections: &[Detection],
    science: &Exposure<P>,
    reference: &Exposure<P>,
    to_reference: Option<&Mapping>,
) -> Result<Vec<Doubts>, Error> {
    check_pair(science, reference, to_reference)?;
    let hits = |e: &Exposure<P>| find_cosmic_rays(e.image, e.variance, e.psf);
    let hits = [hits(science)?, hits(reference)?];
    let layers = [layer(science), layer(reference)];
    let doubts = detections.iter().map(|detection| {
        let at = detection.position;
        let places = [at, to_reference.map_or(at, |map| map.at(at))];
        // A source that faded away is in the reference.
        let (with, without) = if detection.flux > 0.0 { (0, 1) } else { (1, 0) };
        let light = layers[without].fit(places[without]);
        Doubts {
            hole: light.is_some_and(|fit| fit.flux < -HOLE * fit.variance.sqrt()),
            cosmic_ray: is_near(&hits[with], places[with]),
        }
    });
    Ok(doubts.collect())
}

fn layer<'a, P: Pixel>(exposure: &'a Exposure<P>) -> Layer<'a, P> {
    Layer {
        image: exposure.image.view(),
        variance: exposure.variance.view(),
        psf: exposure.psf.view(),
        scale: 1.0,
        from_stack: None,
        shared: 0.0,
    }
}

fn is_near(hits: &Array2<bool>, at: [f64; 2]) -> bool {
    let reach = REACH as f64 + 0.5;
    let near = |c: f64, n: usize| {
        let ends = [c - reach, c + reach].map(|v| v.ceil().clamp(0.0, n as f64) as usize);
        ends[0]..ends[1]
    };
    near(at[0], hits.nrows()).any(|y| near(at[1], hits.ncols()).any(|x| hits[[y, x]]))
}

/// The pixels that cosmic rays hit: those that stand out more from the ones
/// beside them than light that went through the PSF can.
///
/// The image has its background subtracted, and has not been convolved. The
/// sharper its PSF, the fewer hits it tells from stars; with stars less than about
/// two pixels wide it finds only the strongest.
pub fn find_cosmic_rays<P: Pixel>(
    image: ArrayView2<P>,
    variance: ArrayView2<P>,
    psf: ArrayView2<f64>,
) -> Result<Array2<bool>, Error> {
    let shape = image.dim();
    check_shape("the variance", variance.dim(), shape)?;
    check_kernel(psf, [shape.0, shape.1])?;
    let limits = beside_peak(psf).map(|share| share - SHARPER);
    let pixel = |p: [usize; 2]| {
        let (v, noise) = (image.get(p)?.value(), variance.get(p)?.value());
        (v.is_finite() && noise > 0.0 && noise.is_finite()).then_some((v, noise))
    };
    // `is_hit` tells which of the pixels beside this one to take as dark.
    let is_too_sharp =
        |[y, x]: [usize; 2], least: [f64; 2], is_hit: &dyn Fn([usize; 2]) -> bool| {
            let Some((v, noise)) = pixel([y, x]).filter(|(v, noise)| *v > least[0] * noise.sqrt())
            else {
                return false;
            };
            LINES.iter().zip(limits).any(|([dy, dx], limit)| {
                let beside = |sign: isize| {
                    let y = y.checked_add_signed(sign * dy)?;
                    let p = [y, x.checked_add_signed(sign * dx)?];
                    pixel(p).map(|(v, noise)| (if is_hit(p) { 0.0 } else { v }, noise))
                };
                let Some(((a, noise_a), (b, noise_b))) = beside(-1).zip(beside(1)) else {
                    return false;
                };
                let spread = limit * limit * noise + (noise_a + noise_b) / 4.0;
                limit > 0.0 && limit * v - (a + b) / 2.0 > least[1] * spread.sqrt()
            })
        };
    let mut hits = Array2::from_elem(shape, false);
    Zip::indexed(&mut hits).par_for_each(|(y, x), hit| {
        *hit = is_too_sharp([y, x], HIT, &|_| false);
    });
    let all = hits.indexed_iter().filter(|(_, hit)| **hit);
    let mut latest: Vec<[usize; 2]> = all.map(|((y, x), _)| [y, x]).collect();
    for _ in 0..LENGTH {
        let mut next = Vec::new();
        for [y, x] in latest {
            for y in y.saturating_sub(1)..(y + 2).min(shape.0) {
                for x in x.saturating_sub(1)..(x + 2).min(shape.1) {
                    if !hits[[y, x]] && is_too_sharp([y, x], FAINT, &|p| hits[p]) {
                        next.push([y, x]);
                    }
                }
            }
        }
        next.iter().for_each(|&p| hits[p] = true);
        latest = next;
    }
    Ok(hits)
}

/// For each of the [`LINES`], the least light that the two pixels beside a bright
/// one of a star have on average, relative to it, wherever in a pixel the star is.
fn beside_peak(psf: ArrayView2<f64>) -> [f64; 4] {
    let psf = psf.as_standard_layout();
    let middle = [psf.nrows() / 2, psf.ncols() / 2].map(|n| n as f64);
    let mut least = [f64::INFINITY; 4];
    for (i, j) in (0..5).flat_map(|i| (0..5).map(move |j| (i, j))) {
        let offset = [i, j].map(|v| f64::from(v) / 4.0 - 0.5);
        let star = Array2::from_shape_fn((7, 7), |(y, x)| {
            let at = [y, x].map(|v| v as f64 - 3.0);
            let on = [0, 1].map(|axis| middle[axis] + at[axis] - offset[axis]);
            interpolate(&psf, on, Interpolation::Lanczos3, Outside::Zero)
        });
        let peak = star.iter().copied().fold(0.0, f64::max);
        for (y, x) in (1..6).flat_map(|y| (1..6).map(move |x| (y, x))) {
            let v = star[[y, x]];
            for (least, [dy, dx]) in least.iter_mut().zip(LINES) {
                let beside = |sign: isize| {
                    star[[
                        y.wrapping_add_signed(sign * dy),
                        x.wrapping_add_signed(sign * dx),
                    ]]
                };
                if v > BRIGHT * peak {
                    *least = least.min((beside(-1) + beside(1)) / 2.0 / v);
                }
            }
        }
    }
    least
}
