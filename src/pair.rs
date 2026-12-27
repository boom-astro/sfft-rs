use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis};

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
    /// NaN where either image has no value. Pixels within a PSF of those carry
    /// the error of the values assumed there; [`near`](crate::near) finds them.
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
/// and the noise of the difference is decorrelated. The PSFs and the noise are
/// taken to be those at the centre of the image throughout.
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
    let unit = |psf: ArrayView2<f64>| psf.as_standard_layout().into_owned() / psf.sum();
    let (science_psf, reference_psf) = (unit(science.psf), unit(psf.view()));

    let half = |psf: &Array2<f64>| psf.nrows().max(psf.ncols()) / 2;
    let filled_science = fill(science.image, half(&reference_psf));
    let filled_reference = fill(image.view(), half(&science_psf));
    let matched_science = convolve_filled(filled_science.view(), reference_psf.view())?;
    let matched_reference = convolve_filled(filled_reference.view(), science_psf.view())?;
    let edge = science.psf.nrows().max(science.psf.ncols()) / 2;
    let assumed = [
        Assumed::new(science.image, &filled_science, &reference_psf),
        Assumed::new(image.view(), &filled_reference, &science_psf),
    ];
    let mut fit_pixels = Array2::from_elem(shape, false);
    fit_pixels
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .filter(|(y, _)| *y >= edge && y + edge < shape.0)
        .for_each_init(
            || [vec![0.0; shape.1], vec![0.0; shape.1]],
            |[in_science, in_reference], (y, mut row)| {
                // One past the last source pixel up to each column.
                let mut reach = vec![0; shape.1];
                let mut last = 0;
                for x in edge..shape.1.saturating_sub(edge) {
                    row[x] = science.sources[[y, x]] && sources[[y, x]] >= SOURCE_SHARE;
                    last = if row[x] { x + 1 } else { last };
                    reach[x] = last;
                }
                if last == 0 {
                    return;
                }
                reach[shape.1.saturating_sub(edge)..].fill(last);
                assumed[0].row(y, &reach, in_science);
                assumed[1].row(y, &reach, in_reference);
                for x in edge..last {
                    row[x] &=
                        in_science[x] < science.sky_sigma && in_reference[x] < reference.sky_sigma;
                }
            },
        );
    drop((assumed, filled_science, filled_reference));
    let mut d = difference(
        model,
        matched_reference.view(),
        matched_science.view(),
        fit_pixels.view(),
    )?;
    keep_missing(&mut d.image, science.image);
    keep_missing(&mut d.image, image.view());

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
    Ok(PairDifference {
        image: decorrelation.image(d.image.view())?,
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

/// The light assumed for the missing pixels of an image, which a convolution
/// then spreads.
struct Assumed<'a> {
    /// The place in its row and the size of each value, row by row.
    values: Vec<Vec<(usize, f64)>>,
    psf: &'a Array2<f64>,
}

impl<'a> Assumed<'a> {
    fn new(image: ArrayView2<f64>, filled: &Array2<f64>, psf: &'a Array2<f64>) -> Self {
        let rows = image.axis_iter(Axis(0)).into_par_iter();
        let values = rows
            .zip(filled.axis_iter(Axis(0)))
            .map(|(row, filled)| {
                let assumed = |(x, (v, f)): (usize, (&f64, &f64))| {
                    (!v.is_finite() && *f != 0.0).then_some((x, f.abs()))
                };
                row.iter()
                    .zip(filled)
                    .enumerate()
                    .filter_map(assumed)
                    .collect()
            })
            .collect();
        Assumed { values, psf }
    }

    /// How much of the light in row `y` of the convolved image is assumed, at
    /// the pixels asked for: `reach[x]` is one past the last of them up to `x`.
    fn row(&self, y: usize, reach: &[usize], out: &mut [f64]) {
        out.fill(0.0);
        let (above, left) = (self.psf.nrows() / 2, self.psf.ncols() / 2);
        for (i, taps) in self.psf.rows().into_iter().enumerate() {
            let Some(from) = (y + above).checked_sub(i) else {
                break;
            };
            let taps = taps.to_slice().expect("the PSF is stored row by row");
            for &(x, value) in self.values.get(from).into_iter().flatten() {
                let first = x.saturating_sub(left);
                if reach[(x + left).min(out.len() - 1)] <= first {
                    continue;
                }
                let taps = &taps[first + left - x..];
                for (out, tap) in out[first..].iter_mut().zip(taps) {
                    *out += value * tap;
                }
            }
        }
    }
}
