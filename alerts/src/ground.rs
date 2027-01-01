//! Images from the ground, where the PSF changes with the seeing, less one deep reference.
//! Their stars are wide enough to resample, so that SFFT can match the two.

use ndarray::{Array2, Zip, s};
use phot::Exposure;
use skydiff::{
    Basis, Changes, Mapping, Model, PairDifference, Regularization, Scaling, compose, subtract_pair,
};

use crate::subtract::{Subtracted, usual, with_doubt};
use crate::{Error, Shape};

/// The degree of the flux scale's change across an image.
const SCALE_DEGREE: usize = 1;

/// The difference of an image and its reference.
pub(crate) struct Ground {
    difference: PairDifference<f32>,
    /// The sources of the reference, on the image.
    sources: Vec<[f64; 2]>,
    /// The reference on the pixels of the image.
    plain: Array2<f32>,
    weight: f32,
}

/// Whether the seeing sets how wide the stars of an image are.
pub(crate) fn is_from_ground(image: &Exposure) -> bool {
    image.camera.width.is_none()
}

impl Ground {
    /// `back` leads from the pixels of the image to those of the reference, and `there`
    /// the other way.
    pub fn new(
        science: &Exposure,
        reference: &Exposure,
        back: &Mapping,
        there: impl Fn([f64; 2]) -> Option<[f64; 2]>,
    ) -> Result<Ground, Error> {
        let model = Model {
            half_width: science.camera.half_width,
            kernel: Basis::Polynomial { degree: 0 },
            scaling: Scaling::Varying(Basis::Polynomial {
                degree: SCALE_DEGREE,
            }),
            background: None,
            regularization: None::<Regularization>,
        };
        let variances = [science, reference].map(|image| image.error.mapv(|e| e * e));
        let psfs = [science, reference].map(|image| image.psf.stamp([0.0; 2]));
        let side = |k: usize| {
            let image = [science, reference][k];
            skydiff::Exposure {
                image: image.image.view(),
                variance: variances[k].view(),
                psf: psfs[k].view(),
                sky_sigma: image.noise,
                sources: image.fit.view(),
            }
        };
        let difference = subtract_pair(
            &model,
            &side(0),
            &side(1),
            Some(back),
            science.camera.interpolation,
            Some(&Changes::default()),
        )?;
        let (ny, nx) = science.image.dim();
        let inside = |at: &[f64; 2]| {
            (0.0..ny as f64 - 1.0).contains(&at[0]) && (0.0..nx as f64 - 1.0).contains(&at[1])
        };
        let sources = reference.sources.iter().filter_map(|at| there(*at));
        Ok(Ground {
            difference,
            sources: sources.filter(inside).collect(),
            plain: back.resample(reference.image.view(), science.camera.interpolation),
            weight: usual(&variances[1]).recip(),
        })
    }

    pub fn finish(self, science: &Exposure) -> Result<Subtracted, Error> {
        let shape = self.shape(science)?;
        let PairDifference {
            image,
            variance,
            science: own,
            ..
        } = self.difference;
        let reference = own - &image;
        let depth = image.mapv(|v| f32::from(u8::from(v.is_finite())));
        let holes = Zip::from(&image)
            .and(&science.image)
            .map_collect(|left, own| u32::from(left.is_nan() && own.is_finite()));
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
            weights: vec![self.weight],
            placed: None,
            spikes: None,
            shape: Some(shape),
            plain: Some(self.plain),
        })
    }

    /// What a source looks like in the difference, which has the noise of an image but
    /// not quite its PSF.
    fn shape(&self, science: &Exposure) -> Result<Shape, Error> {
        let reach = science.psf.reach();
        let mut point = Array2::zeros((2 * reach + 1, 2 * reach + 1));
        point[[reach, reach]] = 1.0;
        let spread = self.difference.psf(point.view())?;
        let stamp = |offset| {
            let wide = compose(science.psf.stamp(offset).view(), spread.view());
            wide.slice(s![reach..=3 * reach, reach..=3 * reach])
                .to_owned()
        };
        Ok(Shape::from_stamps(stamp, reach, science.psf.scale()))
    }
}
