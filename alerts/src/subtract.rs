use ndarray::{Array2, ArrayView2, Axis, Zip, s};
use phot::{Exposure, Tie};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sfft::Mapping;

use crate::Error;
use crate::blend::Blend;
use crate::scene::{Earlier, Likeness, Scene};

/// Images show the same sky when they share this many stars, and this part of those
/// they should.
const STARS: usize = 8;
const STARS_SHARE: f64 = 0.5;
/// The largest error in the flux scale of a reference, and how many stars tell it.
const SCALE: f64 = 0.2;
const SCALE_STARS: usize = 5;

/// How well a reference matched the new image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quality {
    /// The stars that both images should have, and those that both do.
    pub expected: usize,
    pub found: usize,
    /// Where the reference has the stars, less where its coordinates place them, in
    /// pixels `[y, x]`.
    pub shift: [f64; 2],
    /// Where the reference's coordinates place what is at the middle of the new image,
    /// less where its own do, in degrees north and east.
    pub offset: [f64; 2],
    /// The flux scale of the new image over that of the reference.
    pub scale: f64,
}

/// Why a reference was not used.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Unused {
    #[error("too little of the same sky")]
    Elsewhere,
    #[error("{found} of {expected} stars are where they should be")]
    Stars { expected: usize, found: usize },
    #[error("its flux scale differs by a factor of {0:.2}")]
    Scale(f64),
}

/// A new image and the references that match it.
pub struct Subtraction<'a> {
    science: &'a Exposure,
    references: Vec<Earlier>,
}

/// A new image less its references.
pub struct Subtracted {
    /// NaN where the new image or all references have no value.
    pub image: Array2<f32>,
    /// With the errors of the references and of bright sources.
    pub variance: Array2<f32>,
    /// The references as the new image would show them.
    pub reference: Array2<f32>,
    /// How many references each pixel has.
    pub depth: Array2<f32>,
    /// The part of the variance from bright sources.
    pub doubt: Array2<f32>,
    /// How far the references differ from each other around each pixel, as the mean
    /// square over their variance.
    pub disagreement: Array2<f32>,
    /// The error on bright sources, relative to how much their light changes from
    /// pixel to pixel.
    pub inexact: f64,
}

impl<'a> Subtraction<'a> {
    /// The new image must be a whole detector.
    pub fn new(science: &'a Exposure) -> Subtraction<'a> {
        Subtraction {
            science,
            references: Vec::new(),
        }
    }

    /// Takes a reference, a whole detector too, if it matches.
    pub fn add(&mut self, reference: Exposure) -> Result<Quality, Unused> {
        let science = self.science;
        let tie = Tie::between(science, &reference).filter(|tie| tie.expected >= STARS);
        let tie = tie.ok_or(Unused::Elsewhere)?;
        let (expected, found) = (tie.expected, tie.found);
        if found < STARS || (found as f64) < STARS_SHARE * expected as f64 {
            return Err(Unused::Stars { expected, found });
        }
        let ratio = tie.ratio.filter(|(_, stars)| *stars >= SCALE_STARS);
        let scale = ratio.map_or(1.0, |(ratio, _)| 1.0 / ratio);
        if (scale - 1.0).abs() > SCALE {
            return Err(Unused::Scale(scale));
        }
        let shift = tie.shift;
        let back = Mapping::new(science.image.dim(), |at| {
            let q = reference.wcs.locate(science.wcs.direction(at))?;
            Some([q[0] + shift[0], q[1] + shift[1]])
        });
        let there = Mapping::new(reference.image.dim(), |q| {
            let at = [q[0] - shift[0], q[1] - shift[1]];
            science.wcs.locate(reference.wcs.direction(at))
        });
        let offset = offset(science, &reference, shift).unwrap_or_default();
        self.references.push(Earlier {
            image: reference.image.mapv_into(|v| v * scale as f32),
            variance: reference.error.mapv_into(|e| (e * scale as f32).powi(2)),
            there,
            back,
        });
        Ok(Quality {
            expected,
            found,
            shift,
            offset,
            scale,
        })
    }

    /// How many references were taken.
    pub fn len(&self) -> usize {
        self.references.len()
    }

    pub fn is_empty(&self) -> bool {
        self.references.is_empty()
    }

    pub fn finish(mut self) -> Result<Subtracted, Error> {
        if self.references.is_empty() {
            return Err(Error::Input("no reference matches the image".into()));
        }
        let science = self.science;
        let likeness = Likeness::new(|offset| science.psf.stamp(offset));
        let scene = Scene::new(science.image.dim(), &mut self.references, &likeness);
        drop(self.references);
        let own = science.error.mapv(|e| e * e);
        let blend = Blend::fit(science.image.view(), own.view(), science.fit.view(), &scene)?;
        let reference = blend.apply(&scene);
        let image = &science.image - &reference;
        let change = change(reference.view());
        let mut variance = own;
        // The noise of the references is known up to a factor, as neighbours share it.
        let shared = shared(&image, &variance, &scene.weight, &change, science.noise);
        Zip::from(&mut variance)
            .and(&scene.weight)
            .par_for_each(|v, weight| *v += shared / weight);
        let inexact = inexact(&image, &variance, &change, science.fit.view());
        let mut doubt = change;
        Zip::from(&mut variance)
            .and(&mut doubt)
            .par_for_each(|v, doubt| {
                let own = (inexact * *doubt).powi(2);
                *v += own;
                *doubt = own / *v;
            });
        Ok(Subtracted {
            image,
            variance,
            reference,
            depth: scene.depth,
            doubt,
            disagreement: scene.misfit,
            inexact: f64::from(inexact),
        })
    }
}

/// How much an image changes from each pixel to its neighbours.
fn change(image: ArrayView2<f32>) -> Array2<f32> {
    let (ny, nx) = image.dim();
    let mut out = Array2::zeros((ny, nx));
    let rows = out.axis_iter_mut(Axis(0)).into_par_iter();
    rows.enumerate()
        .for_each(|(y, mut row): (usize, ndarray::ArrayViewMut1<f32>)| {
            for (x, out) in row.iter_mut().enumerate() {
                let ends = |c: usize, n: usize| c.saturating_sub(1)..(c + 2).min(n);
                let near = image.slice(s![ends(y, ny), ends(x, nx)]);
                let near = near.iter().filter(|v| v.is_finite());
                let (low, high) =
                    near.fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
                *out = (high - low).max(0.0);
            }
        });
    out
}

/// The variance of the references times their weight, from pixels of blank sky.
fn shared(
    image: &Array2<f32>,
    variance: &Array2<f32>,
    weight: &Array2<f32>,
    change: &Array2<f32>,
    noise: f64,
) -> f32 {
    let blank = 2.0 * noise as f32;
    let mut excess: Vec<(f32, f32)> = Vec::new();
    for (p, v) in image.indexed_iter().step_by(17) {
        if v.is_finite() && change[p] < blank && weight[p] > 0.0 {
            excess.push((v * v / variance[p], 1.0 / (variance[p] * weight[p])));
        }
    }
    if excess.len() < 1000 {
        return 1.0;
    }
    // The factor that makes half of the squares less than their median should be.
    const MEDIAN: f32 = 0.454_936;
    let (mut low, mut high) = (0.0, 10.0);
    for _ in 0..20 {
        let factor = (low + high) / 2.0;
        let below = excess
            .iter()
            .filter(|(v, w)| *v < MEDIAN * (1.0 + factor * w));
        if 2 * below.count() < excess.len() {
            low = factor;
        } else {
            high = factor;
        }
    }
    (low + high) / 2.0
}

/// The share of the change from pixel to pixel that sources keep in the difference.
fn inexact(
    image: &Array2<f32>,
    variance: &Array2<f32>,
    change: &Array2<f32>,
    sources: ArrayView2<bool>,
) -> f32 {
    let mut left: Vec<(f32, f32, f32)> = sources
        .indexed_iter()
        .filter(|(p, source)| **source && image[*p].is_finite())
        .map(|(p, _)| (image[p].powi(2), variance[p], change[p].powi(2)))
        .filter(|(_, variance, change)| *change > 100.0 * variance)
        .collect();
    if left.len() < 100 {
        return 0.1;
    }
    left.truncate(1_000_000);
    const MEDIAN: f32 = 0.454_936;
    let (mut low, mut high) = (0.0_f32, 1.0);
    for _ in 0..20 {
        let share = (low + high) / 2.0;
        let small = |(v, variance, change): &&(f32, f32, f32)| {
            *v < MEDIAN * (variance + share * share * change)
        };
        if 2 * left.iter().filter(small).count() < left.len() {
            low = share;
        } else {
            high = share;
        }
    }
    (low + high) / 2.0
}

fn offset(science: &Exposure, reference: &Exposure, shift: [f64; 2]) -> Option<[f64; 2]> {
    let shape = science.image.dim();
    let middle = [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0);
    let own = science.wcs.sky(middle);
    let q = reference.wcs.locate(science.wcs.direction(middle))?;
    let there = reference.wcs.sky([q[0] + shift[0], q[1] + shift[1]]);
    let here = reference.wcs.sky(q);
    let east = (there[0] - here[0] + 540.0).rem_euclid(360.0) - 180.0;
    Some([there[1] - here[1], east * own[1].to_radians().cos()])
}
