use ndarray::{Array2, ArrayView2};

use crate::align::{Interpolation, Mapping};
use crate::decorrelate::{Decorrelation, NoisePart, compose, convolve_filled, keep_missing};
use crate::subtract::{difference, fill};
use crate::{Error, Model, Solution};

/// The least part of a pixel that a reference source must cover for the fit to
/// use it.
const SOURCE_SHARE: f64 = 0.1;

/// One image of a pair, on its own pixels.
#[derive(Debug, Clone, Copy)]
pub struct Exposure<'a> {
    /// The image with its background subtracted, NaN where a pixel has no value.
    pub image: ArrayView2<'a, f64>,
    pub variance: ArrayView2<'a, f64>,
    /// An odd number of pixels a side, with the source at the centre.
    pub psf: ArrayView2<'a, f64>,
    /// The noise of a pixel of blank sky.
    pub sky_sigma: f64,
    /// True on sources; the fit uses the pixels where both images have one.
    /// Leave out saturated stars with their wings, which bias the flux scale.
    pub sources: ArrayView2<'a, bool>,
}

/// The difference of a pair, on the pixels and the flux scale of the science
/// image, with noise that is independent from pixel to pixel.
pub struct PairDifference {
    /// NaN where either image has no value, and in a border as wide as the PSF
    /// and half the kernel together. Pixels within a PSF of a missing one carry
    /// the error of the value assumed there; [`near`](crate::near) finds them.
    pub image: Array2<f64>,
    pub variance: Array2<f64>,
    /// The science image filtered as the difference is, so that its stars have
    /// the PSF of a transient in the difference.
    pub science: Array2<f64>,
    pub solution: Solution,
    /// The number of pixels that entered the fit.
    pub fitted: usize,
    reference_psf: Array2<f64>,
    decorrelation: Decorrelation,
}

impl PairDifference {
    /// The PSF in the difference of a source whose PSF in the science image is
    /// `psf`, on stamps of the same size. A stamp made for a source off the
    /// centre of its pixel gives the PSF there.
    pub fn psf(&self, psf: ArrayView2<f64>) -> Result<Array2<f64>, Error> {
        let both = compose(psf, self.reference_psf.view());
        self.decorrelation.kernel(both.view(), psf.nrows())
    }
}

/// Subtracts a reference from a science image.
///
/// The reference is brought to the science pixels (`to_reference` maps those to
/// the reference's; `None` when they are the same), each image is convolved with
/// the other's PSF, the reference is matched to the science image with `model`,
/// and the noise of the difference is decorrelated. The PSFs, the kernel's effect
/// on the noise and the noise itself are taken to be those at the centre of the
/// image throughout. With stars several pixels wide that takes a small kernel, or
/// one that does not vary: a `half_width` of 1 is enough, because the PSFs are
/// matched already.
pub fn subtract_pair(
    model: &Model,
    science: &Exposure,
    reference: &Exposure,
    to_reference: Option<&Mapping>,
    interpolation: Interpolation,
) -> Result<PairDifference, Error> {
    let shape = science.image.dim();
    let center = [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0);
    let reference_sources = reference.sources.mapv(|s| f64::from(u8::from(s)));
    let (image, variance, sources, psf) = match to_reference {
        // Interpolated variance leaves out the noise that neighbouring pixels
        // then share, but keeps the noise of a sum over many pixels right.
        Some(map) => (
            map.resample(reference.image, interpolation),
            map.resample(reference.variance, Interpolation::Bilinear),
            map.resample(reference_sources.view(), Interpolation::Bilinear),
            map.resample_psf(reference.psf, center, interpolation),
        ),
        None => (
            reference.image.to_owned(),
            reference.variance.to_owned(),
            reference_sources,
            reference.psf.to_owned(),
        ),
    };
    let unit = |psf: ArrayView2<f64>| &psf / psf.sum();
    let (science_psf, reference_psf) = (unit(science.psf), unit(psf.view()));

    let reach = science.psf.nrows().max(science.psf.ncols()) / 2;
    // The images end this far from their edges, so that no light is cut off when
    // it is spread by the convolutions. The noise filter would amplify the cut.
    let border = reach + model.half_width;
    let (matched_science, assumed) = matched(science.image, reference_psf.view(), border)?;
    let (matched_reference, assumed_reference) = matched(image.view(), science_psf.view(), border)?;
    let edge = border + reach;
    let fit_pixels = Array2::from_shape_fn(shape, |p| {
        let inside = |p: usize, n: usize| p >= edge && p + edge < n;
        inside(p.0, shape.0)
            && inside(p.1, shape.1)
            && science.sources[p]
            && sources[p] >= SOURCE_SHARE
            && assumed[p] < science.sky_sigma
            && assumed_reference[p] < reference.sky_sigma
    });
    let d = difference(
        model,
        matched_reference.view(),
        matched_science.view(),
        fit_pixels.view(),
    )?;

    let kernel = d.solution.kernel_at(center);
    let reference_kernel = compose(science_psf.view(), kernel.view());
    let decorrelation = Decorrelation::new(
        shape,
        &[
            NoisePart {
                sigma: science.sky_sigma,
                kernel: Some(reference_psf.view()),
            },
            NoisePart {
                sigma: reference.sky_sigma,
                kernel: Some(reference_kernel.view()),
            },
        ],
    )?;
    // The filter would spread the edges of missing pixels, so they are taken out
    // after it.
    let mut decorrelated = decorrelation.image(d.image.view())?;
    keep_missing(&mut decorrelated, science.image);
    keep_missing(&mut decorrelated, image.view());
    clear(&mut decorrelated, edge, f64::NAN);
    Ok(PairDifference {
        image: decorrelated,
        variance: decorrelation.variance(&[science.variance, variance.view()])?,
        science: {
            let mut filtered = decorrelation.image(matched_science.view())?;
            keep_missing(&mut filtered, science.image);
            filtered
        },
        solution: d.solution,
        fitted: d.fitted,
        reference_psf,
        decorrelation,
    })
}

/// An image without its border convolved with the other's PSF, and how much of
/// each pixel's light comes from values assumed for missing pixels.
fn matched(
    image: ArrayView2<f64>,
    psf: ArrayView2<f64>,
    border: usize,
) -> Result<(Array2<f64>, Array2<f64>), Error> {
    let mut filled = fill(image, psf.nrows().max(psf.ncols()) / 2);
    clear(&mut filled, border, 0.0);
    let mut assumed = filled.mapv(f64::abs);
    assumed.zip_mut_with(&image, |a, v| {
        if v.is_finite() {
            *a = 0.0;
        }
    });
    Ok((
        convolve_filled(filled.view(), psf)?,
        convolve_filled(assumed.view(), psf)?,
    ))
}

/// Sets the pixels closer than `border` to an edge.
fn clear(image: &mut Array2<f64>, border: usize, value: f64) {
    let (ny, nx) = image.dim();
    for ((y, x), v) in image.indexed_iter_mut() {
        if y.min(x) < border || y + border >= ny || x + border >= nx {
            *v = value;
        }
    }
}
