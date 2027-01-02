//! Images from the ground, where the PSF changes with the seeing, less one deep reference or
//! the sum of several. Their stars are wide enough to resample, so that SFFT can match the
//! two.

use std::collections::HashSet;

use ndarray::{Array2, Ix2, SliceInfo, SliceInfoElem, Zip, s};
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

/// An image with more sky on each side. A difference has no values near the edges of what
/// it is made of. With so much more, it has them wherever a whole star is on the image.
#[derive(Clone, Copy)]
struct Frame {
    shape: (usize, usize),
    beyond: usize,
    /// The pixels this far from the edges help to match the images and to tell how well they
    /// match. The masks miss some bad ones that are nearer.
    far_in: usize,
}

impl Frame {
    fn wide(&self) -> (usize, usize) {
        let (ny, nx) = self.shape;
        (ny + 2 * self.beyond, nx + 2 * self.beyond)
    }

    /// The pixels of the image.
    fn inner(&self) -> SliceInfo<[SliceInfoElem; 2], Ix2, Ix2> {
        let (ny, nx) = self.shape;
        s![self.beyond..self.beyond + ny, self.beyond..self.beyond + nx]
    }

    fn edge_distance(&self, (y, x): (usize, usize)) -> usize {
        let (ny, nx) = self.shape;
        y.min(x).min(ny - 1 - y).min(nx - 1 - x)
    }

    fn is_far_in(&self, at: (usize, usize)) -> bool {
        self.edge_distance(at) >= self.far_in
    }

    fn widen<T: Copy>(&self, image: &Array2<T>, around: T) -> Array2<T> {
        let mut wide = Array2::from_elem(self.wide(), around);
        wide.slice_mut(self.inner()).assign(image);
        wide
    }
}

/// The references of an image, on its pixels and those around it.
pub(crate) struct Ground {
    references: Coadd<f32>,
    frame: Frame,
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
        let half = science.psf.stamp([0.0; 2]).nrows() / 2;
        let beyond = half + science.camera.half_width;
        let frame = Frame {
            shape: science.image.dim(),
            beyond,
            far_in: beyond + half,
        };
        Ground {
            references: Coadd::new(frame.wide(), science.camera.interpolation),
            frame,
            scale: 1.0,
            sources: Vec::new(),
            taken: HashSet::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.references.len()
    }

    /// `back` leads from a place on the image to that on the reference, and `there`
    /// the other way. `scale` brings the fluxes of the reference to those of the image.
    pub fn add(
        &mut self,
        reference: &Exposure,
        back: impl Fn([f64; 2]) -> Option<[f64; 2]> + Sync,
        there: impl Fn([f64; 2]) -> Option<[f64; 2]>,
        scale: f64,
    ) -> Result<(), Error> {
        if self.references.is_empty() {
            self.scale = scale;
        }
        let (variance, psf) = parts(reference);
        let layer = exposure(reference, &variance, &psf);
        let beyond = self.frame.beyond as f64;
        let back = Mapping::new(self.frame.wide(), |at| back(at.map(|v| v - beyond)));
        self.references.add(&layer, &back, scale / self.scale)?;
        let (ny, nx) = self.frame.shape;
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
        let (frame, reference) = (self.frame, self.references.finish().ok_or_else(none)?);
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
        let image = frame.widen(&science.image, f32::NAN);
        let fit = Array2::from_shape_fn(frame.shape, |at| science.fit[at] && frame.is_far_in(at));
        let fit = frame.widen(&fit, false);
        let variance = frame.widen(&variance, (science.noise as f32).powi(2));
        let difference = subtract_pair(
            &model,
            &skydiff::Exposure {
                image: image.view(),
                variance: variance.view(),
                psf: psf.view(),
                sky_sigma: science.noise,
                sources: fit.view(),
            },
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
        let inner = frame.inner();
        let [image, variance, own, plain] =
            [image, variance, own, reference.image].map(|wide| wide.slice(inner).to_owned());
        let used = reference.used.slice(inner);
        let weights: Vec<f32> = reference.weights.iter().map(|w| *w as f32).collect();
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
        let far_in = Array2::from_shape_fn(frame.shape, |at| match frame.is_far_in(at) {
            true => image[at],
            false => f32::NAN,
        });
        let (mut variance, mut doubt, inexact) =
            with_doubt(science, &shape, &far_in, variance, &reference);
        if let Some([more, over]) = science.camera.at_edges {
            Zip::indexed(&mut variance)
                .and(&mut doubt)
                .par_for_each(|at, v, doubt| {
                    if *doubt > 0.0 {
                        let far = frame.edge_distance(at) as f64;
                        let times = 1.0 + more * (-far / over).exp();
                        let usual = *doubt * *v;
                        let own = (times * times) as f32 * usual;
                        *v += own - usual;
                        *doubt = own / *v;
                    }
                });
        }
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
