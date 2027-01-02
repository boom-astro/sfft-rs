//! Images from the ground, where the PSF changes with the seeing, less one deep reference or
//! the sum of several. Their stars are wide enough to resample, so that SFFT can match the
//! two.

use std::collections::HashSet;

use ndarray::{Array2, Zip, s};
use phot::Exposure;
use skydiff::{
    Basis, Changes, Coadd, Mapping, Model, PairDifference, Regularization, Scaling, compose,
    subtract_pair,
};

use crate::subtract::{Subtracted, with_doubt};
use crate::{Error, Shape};

/// The degree of the flux scale's change across an image.
const SCALE_DEGREE: usize = 1;
/// Sources of two references are the same when they are in the same square of so many pixels
/// or in those beside it.
const SAME: f64 = 2.0;

/// The references of an image, on its pixels.
pub(crate) struct Ground {
    references: Coadd<f32>,
    shape: (usize, usize),
    /// The flux scale of the first.
    scale: f64,
    /// Their sources.
    sources: Vec<[f64; 2]>,
    taken: HashSet<[i64; 2]>,
}

/// Whether the seeing sets how wide the stars of an image are.
pub(crate) fn is_from_ground(image: &Exposure) -> bool {
    image.camera.width.is_none()
}

impl Ground {
    pub fn new(science: &Exposure) -> Ground {
        Ground {
            references: Coadd::new(science.image.dim(), science.camera.interpolation),
            shape: science.image.dim(),
            scale: 1.0,
            sources: Vec::new(),
            taken: HashSet::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.references.len()
    }

    /// `back` leads from the pixels of the image to those of the reference, and `there`
    /// the other way. `scale` brings the fluxes of the reference to those of the image.
    pub fn add(
        &mut self,
        reference: &Exposure,
        back: &Mapping,
        there: impl Fn([f64; 2]) -> Option<[f64; 2]>,
        scale: f64,
    ) -> Result<(), Error> {
        if self.references.is_empty() {
            self.scale = scale;
        }
        let (variance, psf) = parts(reference);
        let layer = exposure(reference, &variance, &psf);
        self.references.add(&layer, back, scale / self.scale)?;
        let (ny, nx) = self.shape;
        let inside = |at: &[f64; 2]| {
            (0.0..ny as f64 - 1.0).contains(&at[0]) && (0.0..nx as f64 - 1.0).contains(&at[1])
        };
        let square = |at: &[f64; 2]| at.map(|v| (v / SAME).floor() as i64);
        let sources = reference.sources.iter().filter_map(|at| there(*at));
        let sources = sources.filter(inside).filter(|at| {
            let [y, x] = square(at);
            let mut beside = (-1..=1).flat_map(|i| (-1..=1).map(move |j| [y + i, x + j]));
            !beside.any(|square| self.taken.contains(&square))
        });
        let sources: Vec<[f64; 2]> = sources.collect();
        self.taken.extend(sources.iter().map(square));
        self.sources.extend(sources);
        Ok(())
    }

    pub fn finish(self, science: &Exposure) -> Result<Subtracted, Error> {
        let none = || Error::Input("no reference matches the image".into());
        let reference = self.references.finish().ok_or_else(none)?;
        let model = Model {
            half_width: science.camera.half_width,
            kernel: Basis::Polynomial { degree: 0 },
            scaling: Scaling::Varying(Basis::Polynomial {
                degree: SCALE_DEGREE,
            }),
            background: None,
            regularization: None::<Regularization>,
        };
        let (variance, psf) = parts(science);
        let difference = subtract_pair(
            &model,
            &exposure(science, &variance, &psf),
            &skydiff::Exposure {
                image: reference.image.view(),
                variance: reference.variance.view(),
                psf: reference.psf.view(),
                sky_sigma: reference.sky_sigma,
                sources: reference.sources.view(),
            },
            None,
            science.camera.interpolation,
            Some(&Changes::default()),
        )?;
        let shape = shape(&difference, science)?;
        let PairDifference {
            image,
            variance,
            science: own,
            ..
        } = difference;
        let weights: Vec<f32> = reference.weights.iter().map(|w| *w as f32).collect();
        let (plain, used) = (reference.image, reference.used);
        let reference = own - &image;
        let depth = Zip::from(&image)
            .and(&used)
            .map_collect(|v, used| match v.is_finite() {
                true => used.count_ones() as f32,
                false => 0.0,
            });
        let all = u32::MAX >> (u32::BITS - weights.len() as u32);
        let holes = Zip::from(&image)
            .and(&science.image)
            .and(&used)
            .map_collect(|left, own, used| match (own.is_finite(), left.is_nan()) {
                (false, _) => 0,
                (true, true) => all,
                (true, false) => !used & all,
            });
        let (variance, doubt, inexact) = with_doubt(science, &shape, &image, variance, &reference);
        Ok(Subtracted {
            disagreement: Array2::zeros(image.dim()),
            image,
            variance,
            reference,
            depth,
            doubt,
            inexact,
            sources: self.sources,
            holes,
            weights,
            placed: None,
            spikes: None,
            shape: Some(shape),
            plain: Some(plain),
        })
    }
}

/// The variance of an image, and its PSF.
fn parts(image: &Exposure) -> (Array2<f32>, Array2<f64>) {
    (image.error.mapv(|e| e * e), image.psf.stamp([0.0; 2]))
}

fn exposure<'a>(
    image: &'a Exposure,
    variance: &'a Array2<f32>,
    psf: &'a Array2<f64>,
) -> skydiff::Exposure<'a, f32> {
    skydiff::Exposure {
        image: image.image.view(),
        variance: variance.view(),
        psf: psf.view(),
        sky_sigma: image.noise,
        sources: image.fit.view(),
    }
}

/// What a source looks like in the difference, which has the noise of an image but not
/// quite its PSF.
fn shape(difference: &PairDifference<f32>, science: &Exposure) -> Result<Shape, Error> {
    let reach = science.psf.reach();
    let mut point = Array2::zeros((2 * reach + 1, 2 * reach + 1));
    point[[reach, reach]] = 1.0;
    let spread = difference.psf(point.view())?;
    let stamp = |offset| {
        let wide = compose(science.psf.stamp(offset).view(), spread.view());
        wide.slice(s![reach..=3 * reach, reach..=3 * reach])
            .to_owned()
    };
    Ok(Shape::from_stamps(stamp, reach, science.psf.scale()))
}
