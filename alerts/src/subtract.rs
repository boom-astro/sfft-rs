use ndarray::{Array2, ArrayView2, Axis, Zip, s};
use phot::{Exposure, Shift, Tie};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use skydiff::Mapping;

use crate::blend::Blend;
use crate::ground::{Ground, is_from_ground};
use crate::leftover::Spiky;
use crate::points::{self, Change, Frame};
use crate::polish::Missed;
use crate::sample::chosen;
use crate::scene::{Earlier, Likeness, Scene};
use crate::{Error, Plate, Shape};

/// Images show the same sky when they share this many stars, and this part of those
/// they should.
const STARS: usize = 8;
const STARS_SHARE: f64 = 0.75;
/// The largest error in the flux scale of a reference, and how many stars tell it.
const SCALE: f64 = 0.2;
const SCALE_STARS: usize = 5;
/// Stars whose fluxes in two images compare alike do so within this share.
const STEADY: f64 = 0.15;
/// With this many stars in both images, some must tell the scale if both are sharp.
const MANY: usize = 25;
/// The median of the square of a normal value.
pub(crate) const MEDIAN: f32 = 0.454_936;
/// The coordinates of images whose stars scatter less, in arcseconds, agree with each other.
const PLACED: f64 = 0.05;
/// A reference gives an image its coordinates if its stars tell them this well, in pixels, in
/// all corners.
const SURE: f64 = 0.2;
/// Cosmic rays leave light in the pixels beside those that are marked: about this many times
/// the noise.
const SPILLED: f32 = 3.0;
/// The light of a pixel of a bright star, over the noise.
const BRIGHT: f32 = 10.0;
/// Cosmic rays hit about one pixel in a hundred. Where more than this share is marked, as in
/// the bulge, the marks tell nothing.
const MARKED: f64 = 0.05;

/// How well a reference matched the new image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quality {
    /// The stars that both images should have, and those that both do.
    pub expected: usize,
    pub found: usize,
    /// Where the reference has the stars, less where its coordinates place them, in
    /// pixels `[y, x]` at its middle.
    pub shift: [f64; 2],
    /// Where the reference's coordinates place what is at the middle of the new image,
    /// less where its own do, in degrees north and east.
    pub offset: [f64; 2],
    /// The flux scale of the new image over that of the reference.
    pub scale: f64,
    /// How far the stars that gave the reference its coordinates are from them, in
    /// arcseconds.
    #[serde(default)]
    pub scatter: Option<f64>,
}

/// Whether the coordinates of an image can be trusted, by the scatter of its stars.
pub fn is_placed(scatter: Option<f64>) -> bool {
    scatter.is_none_or(|scatter| scatter < PLACED)
}

/// Coordinates that a reference gives an image whose own are poor.
#[derive(Debug, Clone)]
pub struct Placed {
    pub plate: Plate,
    /// What it moved the middle by, in degrees north and east.
    pub offset: [f64; 2],
    pub scatter: Option<f64>,
    /// The stars that tell.
    stars: usize,
}

/// Why a reference was not used.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Unused {
    #[error("too little of the same sky, or too few stars in it")]
    Elsewhere,
    #[error("{found} of {expected} stars are where they should be")]
    Stars { expected: usize, found: usize },
    #[error("its flux scale differs by a factor of {0:.2}")]
    Scale(f64),
    #[error("{0} stars are in both but none has the same shape")]
    Blurred(usize),
    #[error("{0}")]
    Unmatched(String),
}

/// A new image and the references that match it.
pub struct Subtraction<'a> {
    science: &'a Exposure,
    shape: Shape,
    /// Its stars with their fluxes, if it is crowded.
    stars: Vec<([f64; 2], f64)>,
    references: Vec<Earlier>,
    /// What a star looks like in each.
    shapes: Vec<Shape>,
    placed: Option<Placed>,
    /// The spikes of its stars, unless it is crowded.
    spikes: Option<Spiky>,
    /// The references of an image from the ground.
    ground: Option<Ground>,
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
    /// Where the sources of the new image are.
    pub sources: Vec<[f64; 2]>,
    /// Which references have no part in each pixel: a bit for each.
    pub holes: Array2<u32>,
    /// How much a pixel of each reference counts.
    pub weights: Vec<f32>,
    /// Better coordinates of the new image, if its own are poor.
    pub placed: Option<Placed>,
    /// Where spikes of bright stars are left.
    pub spikes: Option<Array2<bool>>,
    /// What a source looks like in the difference, if not as in the new image.
    pub shape: Option<Shape>,
    /// The reference without the filter of the difference, if there is one.
    pub plain: Option<Array2<f32>>,
}

impl<'a> Subtraction<'a> {
    /// The new image must be a whole detector.
    pub fn new(science: &'a Exposure) -> Subtraction<'a> {
        let shape = Shape::new(&science.psf);
        let stars = if science.crowded {
            let stars = science.stars.iter().map(|star| star.at);
            let fluxes = fluxes(science, &shape, stars.clone());
            stars
                .zip(fluxes)
                .filter_map(|(at, flux)| Some((at, flux?)))
                .collect()
        } else {
            Vec::new()
        };
        Subtraction {
            science,
            shape,
            stars,
            references: Vec::new(),
            shapes: Vec::new(),
            placed: None,
            spikes: Spiky::find(science),
            ground: is_from_ground(science).then(|| Ground::new(science)),
        }
    }

    /// Takes a reference, a whole detector too, if it matches.
    pub fn add(&mut self, reference: &Exposure) -> Result<Quality, Unused> {
        let science = self.science;
        let tie = Tie::between(science, reference).filter(|tie| tie.expected >= STARS);
        let tie = tie.ok_or(Unused::Elsewhere)?;
        let (expected, found) = (tie.expected, tie.found);
        // Of a few stars, more may be missing by chance.
        let share = STARS_SHARE - (STARS_SHARE * (1.0 - STARS_SHARE) / expected as f64).sqrt();
        if !tie.is_same_sky(STARS, share) {
            return Err(Unused::Stars { expected, found });
        }
        let shape = Shape::new(&reference.psf);
        // Of crowded stars, two images may choose different ones for their PSFs.
        let ratio = tie.ratio.filter(|(_, stars)| *stars >= SCALE_STARS);
        let ratio = ratio.or_else(|| self.ratio(reference, &shape, tie.shift));
        if ratio.is_none() && found >= MANY && tie.chance.is_none() {
            return Err(Unused::Blurred(found));
        }
        let scale = ratio.map_or(1.0, |(ratio, _)| 1.0 / ratio);
        if (scale - 1.0).abs() > SCALE {
            return Err(Unused::Scale(scale));
        }
        let shift = tie.shift;
        let (ny, nx) = reference.image.dim();
        let middle = [science.shape.0, science.shape.1].map(|n| (n as f64 - 1.0) / 2.0);
        let offset = |at| offset(science, reference, shift, at);
        let corners = [[0.0; 2], [1.0, 0.0], [0.0, 1.0], [1.0; 2]];
        let corners = corners.map(|[y, x]: [f64; 2]| [2.0 * y * middle[0], 2.0 * x * middle[1]]);
        let beside = |at: [f64; 2]| reference.wcs.locate(science.wcs.direction(at));
        let is_known = |at| beside(at).is_some_and(|q| shift.error(q) < SURE);
        let is_better = !is_placed(science.scatter)
            && is_placed(reference.scatter)
            && shift.is_sloped()
            && corners.iter().all(|at| is_known(*at))
            && self.placed.as_ref().is_none_or(|old| found > old.stars);
        if is_better {
            let sky = |at| beside(at).map(|q| reference.wcs.sky(shift.there(q)));
            if let (Ok(plate), Some(offset)) = (Plate::through(sky, science.shape), offset(middle))
            {
                self.placed = Some(Placed {
                    plate,
                    offset,
                    scatter: reference.scatter,
                    stars: found,
                });
            }
        }
        let offset = offset(middle).unwrap_or_default();
        let back = |at| {
            let q = reference.wcs.locate(science.wcs.direction(at))?;
            Some(shift.there(q))
        };
        let quality = Quality {
            expected,
            found,
            shift: shift.at([ny, nx].map(|n| (n as f64 - 1.0) / 2.0)),
            offset,
            scale,
            scatter: reference.scatter,
        };
        if let Some(ground) = &mut self.ground {
            let there = |q| science.wcs.locate(reference.wcs.direction(shift.back(q)));
            let added = ground.add(reference, back, there, scale);
            added.map_err(|why| Unused::Unmatched(why.to_string()))?;
            return Ok(quality);
        }
        let back = Mapping::new(science.image.dim(), back);
        let there = Mapping::new(reference.image.dim(), |q| {
            science.wcs.locate(reference.wcs.direction(shift.back(q)))
        });
        let mut variance: Array2<f32> =
            Zip::from(&reference.error).par_map_collect(|e| (e * scale as f32).powi(2));
        let noise = reference.noise as f32;
        let rays = reference.rays.as_ref();
        let struck = rays.and_then(|rays| struck(rays.view(), reference.image.view(), noise));
        if let Some(struck) = &struck {
            let spilled = (SPILLED * noise * scale as f32).powi(2);
            Zip::from(&mut variance).and(struck).for_each(|v, struck| {
                if *struck {
                    *v += spilled;
                }
            });
        }
        self.references.push(Earlier {
            image: Zip::from(&reference.image).par_map_collect(|v| v * scale as f32),
            variance,
            struck,
            there,
            back,
        });
        self.shapes.push(shape);
        if let (Some(spikes), Some(added)) = (&mut self.spikes, self.references.last()) {
            spikes.add(reference, added);
        }
        Ok(quality)
    }

    /// The flux of the new image's stars on a reference over that on the image itself,
    /// and how many tell.
    fn ratio(&self, reference: &Exposure, shape: &Shape, shift: Shift) -> Option<(f64, usize)> {
        let placed: Vec<([f64; 2], f64)> = self
            .stars
            .iter()
            .filter_map(|(at, flux)| {
                let q = reference.wcs.locate(self.science.wcs.direction(*at))?;
                Some((shift.there(q), *flux))
            })
            .collect();
        let there = fluxes(reference, shape, placed.iter().map(|(at, _)| *at));
        let ratios = there.into_iter().zip(&placed);
        let ratios = ratios.filter_map(|(there, (_, flux))| Some(there? / flux));
        let mut ratios: Vec<f64> = ratios.filter(|ratio| *ratio > 0.0).collect();
        if ratios.is_empty() {
            return None;
        }
        ratios.sort_by(f64::total_cmp);
        let ratio = ratios[ratios.len() / 2];
        let alike = |other: &&f64| (*other / ratio).ln().abs() < STEADY;
        let stars = ratios.iter().filter(alike).count();
        (stars >= SCALE_STARS && 2 * stars > ratios.len()).then_some((ratio, stars))
    }

    /// How many references were taken.
    pub fn len(&self) -> usize {
        let ground = self.ground.as_ref().map_or(0, Ground::len);
        self.references.len() + ground
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn finish(mut self) -> Result<Subtracted, Error> {
        if let Some(ground) = self.ground.take() {
            return ground.finish(self.science);
        }
        if self.references.is_empty() {
            return Err(Error::Input("no reference matches the image".into()));
        }
        let science = self.science;
        let weights = self
            .references
            .par_iter()
            .map(|e| usual(&e.variance).recip());
        let weights = weights.collect();
        let own = science.error.mapv(|e| e * e);
        let reference = self.reference(own.view());
        let shape = &self.shape;
        let image = &science.image - &reference.light;
        let (scene, sources, reference) = (reference.scene, reference.sources, reference.light);
        let change = change(reference.view());
        let mut variance = own;
        // The noise of the references is known up to a factor, as neighbours share it.
        let shared = shared(&image, &variance, &scene.weight, &change, science.noise);
        Zip::from(&mut variance)
            .and(&scene.weight)
            .par_for_each(|v, weight| *v += shared / weight);
        let spikes = self.spikes.map(|spikes| spikes.left(&image, &variance));
        let (mut variance, mut doubt, inexact) =
            with_doubt(science, shape, &image, variance, &reference);
        let spikes = spikes.map(|left| left.add_to(&mut variance, &mut doubt));
        Ok(Subtracted {
            image,
            variance,
            reference,
            depth: scene.depth,
            doubt,
            disagreement: scene.misfit,
            inexact,
            sources,
            holes: scene.holes,
            weights,
            placed: self.placed,
            spikes,
            shape: None,
            plain: None,
        })
    }
}

/// Adds what bright sources leave in a difference to its variance. Gives that, the part of it
/// from them, and how much of their light is left.
pub(crate) fn with_doubt(
    science: &Exposure,
    shape: &Shape,
    image: &Array2<f32>,
    mut variance: Array2<f32>,
    reference: &Array2<f32>,
) -> (Array2<f32>, Array2<f32>, f64) {
    let change = change(reference.view());
    let inexact = inexact(image, &variance, &change, science.fit.view());
    // Where stars crowd, what they leave also comes from those that nobody can tell apart.
    let left = science
        .crowded
        .then(|| Left::measure(image, &variance, &change))
        .flatten();
    let mut doubt = change.mapv_into(|change| match &left {
        Some(left) => left.variance(change),
        None => (inexact * change).powi(2),
    });
    let more = Alike::measure(science, shape, image, &variance, &doubt);
    Zip::from(&mut variance)
        .and(&mut doubt)
        .par_for_each(|v, doubt| {
            if *doubt > 0.0 {
                let own = more.factor(*doubt) * *doubt;
                *v += own;
                *doubt = own / *v;
            }
        });
    let inexact = inexact * (more.0[more.0.len() / 2].1 / 2.0).exp();
    (variance, doubt, f64::from(inexact))
}

/// The sky of the references.
struct Reference {
    scene: Scene,
    /// Where the sources are on the new image; the references tell it best for stars.
    sources: Vec<[f64; 2]>,
    /// As the new image would show it.
    light: Array2<f32>,
}

impl Subtraction<'_> {
    fn reference(&mut self, variance: ArrayView2<f32>) -> Reference {
        let (science, shape) = (self.science, &self.shape);
        let together = self.references.iter().zip(&self.shapes);
        let frames: Vec<Frame> = together.map(|(e, shape)| frame(e, shape)).collect();
        let (mut points, stars) = points::fit_and_render(&science.sources, &frames);
        let turns: Vec<[[f64; 2]; 2]> = {
            let middle = [science.image.nrows(), science.image.ncols()].map(|n| n as f64 / 2.0);
            let turns = self.references.iter().map(|e| e.back.jacobian(middle));
            turns.collect()
        };
        let new = Frame {
            image: science.image.view(),
            variance,
            shape,
            back: None,
        };
        let change = Change::between(&points, &new);
        self.references
            .par_iter_mut()
            .zip(stars)
            .for_each(|(e, stars)| {
                let back = Mapping::new(science.image.dim(), |at| {
                    let moved = change.shift(at);
                    Some(e.back.at([at[0] - moved[0], at[1] - moved[1]]))
                });
                let there = Mapping::new(e.image.dim(), |q| {
                    let at = e.there.at(q);
                    let moved = change.shift(at);
                    Some([at[0] + moved[0], at[1] + moved[1]])
                });
                (e.back, e.there) = (back, there);
                Zip::from(&mut e.image)
                    .and(&mut e.variance)
                    .and(&stars)
                    .for_each(|v, variance, star| {
                        *v -= star;
                        *variance += (points::INEXACT as f32 * star).powi(2);
                    });
            });
        for point in &mut points {
            let moved = change.shift(point.at);
            point.flux *= change.scale(point.at);
            point.at = [point.at[0] + moved[0], point.at[1] + moved[1]];
        }
        let likeness = Likeness::new(|offset| science.psf.stamp(offset));
        let judge = science.camera.dark_defects.then_some(science.image.view());
        let size = science.image.dim();
        let scene = Scene::new(size, &mut self.references, &likeness, judge);
        let old = |at: [f64; 2]| {
            let light = self.shapes.iter().zip(&turns).map(|(shape, turn)| {
                let along = |i: usize| turn[i][0] * at[0] + turn[i][1] * at[1];
                shape.away([along(0), along(1)])
            });
            light.sum::<f64>() / turns.len() as f64
        };
        let blend = Blend::between(old, |at| shape.away(at));
        let mut light = blend.apply(&scene);
        Zip::indexed(&mut light).par_for_each(|(y, x), v| {
            *v *= change.scale([y as f64, x as f64]) as f32;
        });
        let stars = points::render(&points, std::slice::from_ref(&new)).remove(0);
        let left = &science.image - &light - &stars;
        let missed = Missed::fit(&stars, left.view(), variance);
        light += &stars;
        if let Some(missed) = missed {
            missed.add_to(&mut light);
        }
        let places = points.iter().zip(&science.sources);
        let places = places.map(|(point, own)| if point.flux > 0.0 { point.at } else { *own });
        Reference {
            scene,
            sources: places.collect(),
            light,
        }
    }
}

fn frame<'a>(of: &'a Earlier, shape: &'a Shape) -> Frame<'a> {
    Frame {
        image: of.image.view(),
        variance: of.variance.view(),
        shape,
        back: Some(&of.back),
    }
}

/// The pixels that a cosmic ray hit and those beside them. In bright stars, which light the
/// pixels around too, most of the marks are false.
fn struck(rays: ArrayView2<bool>, image: ArrayView2<f32>, noise: f32) -> Option<Array2<bool>> {
    let marked = rays.iter().filter(|ray| **ray).count();
    if marked as f64 > MARKED * rays.len() as f64 {
        return None;
    }
    let mut struck = Array2::from_elem(rays.dim(), false);
    for ((y, x), _) in rays.indexed_iter().filter(|(_, ray)| **ray) {
        let rows = y.saturating_sub(1)..(y + 2).min(rays.nrows());
        let columns = x.saturating_sub(1)..(x + 2).min(rays.ncols());
        let around = s![rows, columns];
        let lit = |v: &&f32| **v >= BRIGHT * noise;
        let image = image.slice(around);
        if 2 * image.iter().filter(lit).count() < image.len() {
            struck.slice_mut(around).fill(true);
        }
    }
    Some(struck)
}

/// The median of some of the values.
pub(crate) fn usual(values: &Array2<f32>) -> f32 {
    let some = values.iter().step_by(101).copied();
    let mut some: Vec<f32> = some.filter(|v| v.is_finite()).collect();
    if some.is_empty() {
        return f32::INFINITY;
    }
    let middle = some.len() / 2;
    *some.select_nth_unstable_by(middle, f32::total_cmp).1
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
    const MOST: usize = 1_000_000;
    let steep: Vec<(usize, usize)> = sources
        .indexed_iter()
        .filter(|(p, source)| **source && image[*p].is_finite())
        .map(|(p, _)| p)
        .filter(|&p| change[p].powi(2) > 100.0 * variance[p])
        .collect();
    if steep.len() < 100 {
        return 0.1;
    }
    let some = steep.iter().filter(|&&p| chosen(p, MOST, steep.len()));
    let left: Vec<(f32, f32, f32)> = some
        .map(|&p| (image[p].powi(2), variance[p], change[p].powi(2)))
        .collect();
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

/// The variance that crowded stars leave in the difference, by the change of the light
/// from pixel to pixel: the logarithm of the change, and the variance.
struct Left(Vec<(f32, f32)>);

impl Left {
    fn measure(image: &Array2<f32>, variance: &Array2<f32>, change: &Array2<f32>) -> Option<Left> {
        const BINS: usize = 48;
        const ENOUGH: usize = 300;
        let mut bins = vec![Vec::new(); BINS];
        let all = image.iter().zip(variance).zip(change).step_by(5);
        for ((v, variance), change) in all {
            if v.is_finite() && *change > 0.0 {
                let bin = (2.0 * change.log2()).max(0.0) as usize;
                bins[bin.min(BINS - 1)].push((v * v, *variance, change.ln()));
            }
        }
        bins.retain(|bin| bin.len() >= ENOUGH);
        let of = |mut bin: Vec<(f32, f32, f32)>| {
            let mut middle = |f: fn(&(f32, f32, f32)) -> f32| {
                let k = bin.len() / 2;
                f(bin
                    .select_nth_unstable_by(k, |a, b| f(a).total_cmp(&f(b)))
                    .1)
            };
            let more = middle(|b| b.0) / MEDIAN - middle(|b| b.1);
            (middle(|b| b.2), more.max(0.0))
        };
        let left: Vec<(f32, f32)> = bins.into_par_iter().map(of).collect();
        (!left.is_empty()).then_some(Left(left))
    }

    fn variance(&self, change: f32) -> f32 {
        let (first, last) = (self.0[0], self.0[self.0.len() - 1]);
        let at = change.ln();
        if at <= first.0 {
            return first.1;
        }
        if at >= last.0 {
            return last.1 * (2.0 * (at - last.0)).exp();
        }
        let i = self.0.partition_point(|bin| bin.0 <= at);
        let (a, b) = (self.0[i - 1], self.0[i]);
        a.1 + (b.1 - a.1) * (at - a.0) / (b.0 - a.0)
    }
}

/// How many times larger or smaller the variance from sources must be for their fluxes to
/// vary by it, as what is left of one has a like sign in all of its pixels: the logarithms
/// of that variance and of the factor, for groups of sources from faint to bright.
struct Alike(Vec<(f32, f32)>);

impl Alike {
    fn measure(
        science: &Exposure,
        shape: &Shape,
        image: &Array2<f32>,
        variance: &Array2<f32>,
        doubt: &Array2<f32>,
    ) -> Alike {
        const MOST: usize = 5000;
        const ENOUGH: usize = 30;
        const GROUP: usize = 200;
        const USUAL: f32 = 4.0;
        // A few hundred sources still show a tenth of the variance.
        const LEAST: f32 = 0.1;
        let pixel = |at: [f64; 2]| (at[0].round() as usize, at[1].round() as usize);
        let bright: Vec<([f64; 2], f32)> = science
            .sources
            .iter()
            .filter_map(|&at| {
                let (own, variance) = (*doubt.get(pixel(at))?, *variance.get(pixel(at))?);
                (own > LEAST * variance).then_some((at, own))
            })
            .collect();
        let mut left: Vec<Remainder> = bright
            .par_iter()
            .filter(|(at, _)| chosen(pixel(*at), MOST, bright.len()))
            .filter_map(|&(at, own)| {
                let (flux, known, more) =
                    shape.fit_pair_errors(image.view(), variance.view(), doubt.view(), at)?;
                let [flux, known, more] = [flux, known, more].map(|v| (v * v) as f32);
                Some(Remainder {
                    at: own.ln(),
                    flux,
                    known,
                    more,
                })
            })
            .collect();
        if left.len() < ENOUGH {
            return Alike(vec![(0.0, USUAL.ln())]);
        }
        left.sort_by(|a, b| a.at.total_cmp(&b.at));
        let groups = (left.len() / GROUP).clamp(1, 8);
        let of = |i: usize| {
            let group = &left[i * left.len() / groups..(i + 1) * left.len() / groups];
            (group[group.len() / 2].at, factor(group).ln())
        };
        Alike((0..groups).map(of).collect())
    }

    fn factor(&self, doubt: f32) -> f32 {
        between(&self.0, doubt.ln()).exp()
    }
}

/// What a source leaves: the squares of its flux and of the errors of it.
struct Remainder {
    at: f32,
    flux: f32,
    known: f32,
    more: f32,
}

fn factor(group: &[Remainder]) -> f32 {
    let (mut low, mut high) = (0.05, 1000.0_f32);
    for _ in 0..20 {
        let factor = (low * high).sqrt();
        let small = |r: &&Remainder| r.flux < MEDIAN * (r.known + factor * r.more);
        if 2 * group.iter().filter(small).count() < group.len() {
            low = factor;
        } else {
            high = factor;
        }
    }
    (low * high).sqrt()
}

/// The value at `x` of a line through points, level beyond them.
fn between(points: &[(f32, f32)], x: f32) -> f32 {
    let i = points.partition_point(|p| p.0 <= x);
    if i == 0 || i == points.len() {
        return points[i.saturating_sub(1)].1;
    }
    let (a, b) = (points[i - 1], points[i]);
    a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
}

/// The fluxes of stars that are where they should be.
fn fluxes(of: &Exposure, shape: &Shape, stars: impl Iterator<Item = [f64; 2]>) -> Vec<Option<f64>> {
    let variance = of.error.mapv(|e| e * e);
    let (ny, nx) = of.image.dim();
    let inside = |at: [f64; 2]| {
        at[0] >= 0.0 && at[1] >= 0.0 && at[0] < ny as f64 - 1.0 && at[1] < nx as f64 - 1.0
    };
    let fit = |at: [f64; 2]| {
        let star = shape.fit(of.image.view(), variance.view(), at, true)?;
        let moved = (star.at[0] - at[0]).hypot(star.at[1] - at[1]);
        (moved < 0.5).then_some(star.flux)
    };
    stars
        .map(|at| inside(at).then(|| fit(at)).flatten())
        .collect()
}

/// Where the reference's coordinates place what is at a position of the new image, less where
/// its own do, in degrees north and east.
fn offset(
    science: &Exposure,
    reference: &Exposure,
    shift: Shift,
    at: [f64; 2],
) -> Option<[f64; 2]> {
    let own = science.wcs.sky(at);
    let q = reference.wcs.locate(science.wcs.direction(at))?;
    let there = reference.wcs.sky(shift.there(q));
    let here = reference.wcs.sky(q);
    let east = (there[0] - here[0] + 540.0).rem_euclid(360.0) - 180.0;
    Some([there[1] - here[1], east * own[1].to_radians().cos()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fakes::Random;

    #[test]
    fn what_crowded_stars_leave_is_measured_by_the_change_of_light() {
        let shape = (600, 600);
        let mut random = Random::new("left");
        // More than in proportion at small changes, and less at large ones.
        let left = |change: f32| 10.0 * change.powf(0.4);
        let change =
            Array2::from_shape_simple_fn(shape, || (3.0 + 6.0 * random.uniform()).exp() as f32);
        let variance = Array2::from_elem(shape, 900.0);
        let image = change.mapv(|c| (900.0 + left(c).powi(2)).sqrt() * random.normal() as f32);
        let found = Left::measure(&image, &variance, &change).unwrap();
        for change in [50.0, 200.0, 1000.0, 5000.0] {
            let ratio = found.variance(change).sqrt() / left(change);
            assert!((ratio - 1.0).abs() < 0.1, "{change}: {ratio}");
        }
    }

    #[test]
    fn marks_of_cosmic_rays_count_outside_bright_stars() {
        let mut image = Array2::zeros((20, 20));
        image.slice_mut(s![12..17, 12..17]).fill(500.0);
        image[[5, 6]] = 500.0;
        let mut rays = Array2::from_elem((20, 20), false);
        for at in [[0, 0], [5, 6], [14, 14]] {
            rays[at] = true;
        }
        let found = struck(rays.view(), image.view(), 1.0);
        let mut expected = Array2::from_elem((20, 20), false);
        expected.slice_mut(s![..2, ..2]).fill(true);
        expected.slice_mut(s![4..7, 5..8]).fill(true);
        assert_eq!(found, Some(expected));
        rays.slice_mut(s![.., ..2]).fill(true);
        assert_eq!(struck(rays.view(), image.view(), 1.0), None);
    }

    #[test]
    fn errors_follow_what_faint_and_bright_sources_leave() {
        let mut random = Random::new("alike");
        let mut group = |true_factor: f32| {
            let one = |_| {
                let (known, more) = (100.0, 400.0);
                let error = (known + true_factor * more).sqrt();
                let flux = (error * random.normal() as f32).powi(2);
                Remainder {
                    at: 0.0,
                    flux,
                    known,
                    more,
                }
            };
            factor(&(0..4000).map(one).collect::<Vec<_>>())
        };
        for expected in [0.4, 1.0, 8.0] {
            let found = group(expected);
            assert!((found / expected - 1.0).abs() < 0.2, "{expected}: {found}");
        }
        let line = [(1.0, 0.0), (3.0, 1.0)];
        let at = [0.0, 1.0, 2.0, 3.0, 4.0].map(|x| between(&line, x));
        assert_eq!(at, [0.0, 0.0, 0.5, 1.0, 1.0]);
    }
}
