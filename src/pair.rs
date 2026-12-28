use std::ops::Range;

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis, CowArray, Ix2, s};

use crate::align::{Interpolation, Mapping};
use crate::decorrelate::{Decorrelation, NoisePart, compose, convolve_filled};
use crate::subtract::{difference_of_filled, fill_in_place, keep_missing};
use crate::{Error, Model, Pixel, Solution};

/// The least part of a pixel that a reference source must cover for the fit to
/// use it.
pub(crate) const SOURCE_SHARE: f64 = 0.1;

/// One image of a pair, on its own pixels.
#[derive(Debug, Clone, Copy)]
pub struct Exposure<'a, P = f64> {
    /// The image with its background subtracted, NaN where a pixel has no value.
    pub image: ArrayView2<'a, P>,
    pub variance: ArrayView2<'a, P>,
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
pub struct PairDifference<P = f64> {
    /// NaN where either image has no value, and in a border as wide as the PSF
    /// and half the kernel together. Pixels within a PSF of a missing one carry
    /// the error of the value assumed there; [`near`](crate::near) finds them.
    pub image: Array2<P>,
    pub variance: Array2<P>,
    /// The science image filtered as the difference is, so that its stars have
    /// the PSF of a transient in the difference.
    pub science: Array2<P>,
    pub solution: Solution,
    /// The number of pixels that entered the fit.
    pub fitted: usize,
    pub(crate) reference_psf: Array2<f64>,
    pub(crate) decorrelation: Decorrelation,
}

impl<P> PairDifference<P> {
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
pub fn subtract_pair<P: Pixel>(
    model: &Model,
    science: &Exposure<P>,
    reference: &Exposure<P>,
    to_reference: Option<&Mapping>,
    interpolation: Interpolation,
) -> Result<PairDifference<P>, Error> {
    match_pair(model, science, reference, to_reference, interpolation)?.decorrelate()
}

/// The steps of [`subtract_pair`] up to the fit and the subtraction. The noise
/// can then be decorrelated in a part of the image alone.
pub fn match_pair<'a, P: Pixel>(
    model: &Model,
    science: &Exposure<'a, P>,
    reference: &Exposure<P>,
    to_reference: Option<&Mapping>,
    interpolation: Interpolation,
) -> Result<MatchedPair<'a, P>, Error> {
    let shape = science.image.dim();
    let center = [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0);
    let (mut filled_reference, variance, sources) = match to_reference {
        Some(map) => map.resample_exposure(
            reference.image,
            reference.variance,
            reference.sources,
            interpolation,
            SOURCE_SHARE,
        ),
        None => (
            reference.image.to_owned(),
            reference.variance.to_owned(),
            reference.sources.to_owned(),
        ),
    };
    let [science_psf, reference_psf] = psfs(science, reference, to_reference, interpolation);
    let half = |psf: &Array2<f64>| psf.nrows().max(psf.ncols()) / 2;
    let mut filled_science = science.image.to_owned();
    let missing_science = fill_in_place(&mut filled_science, half(&reference_psf));
    let mut missing = fill_in_place(&mut filled_reference, half(&science_psf));
    // The images end this far from their edges, so that no light is cut off when
    // it is spread by the convolutions. The noise filter would amplify the cut.
    let border = half(&science_psf) + model.half_width;
    clear(&mut filled_science, border, P::from_value(0.0));
    clear(&mut filled_reference, border, P::from_value(0.0));
    let edge = border + half(&science_psf);
    let assumed = [
        Assumed::new(&missing_science, &filled_science, &reference_psf),
        Assumed::new(&missing, &filled_reference, &science_psf),
    ];
    // In double precision, because the noise filter amplifies rounding errors.
    let matched_science = convolve_filled::<_, f64>(filled_science.view(), reference_psf.view())?;
    drop(filled_science);
    let matched_reference = convolve_filled::<_, f64>(filled_reference.view(), science_psf.view())?;
    drop(filled_reference);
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
                    row[x] = science.sources[[y, x]] && sources[[y, x]];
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
    drop((assumed, sources));
    let d = difference_of_filled(
        model,
        matched_reference.into(),
        matched_science.view(),
        fit_pixels,
    )?;
    missing.zip_mut_with(&missing_science, |a, b| *a |= b);
    clear(&mut missing, edge, true);

    let kernel = d.solution.kernel_at(center);
    let reference_kernel = compose(science_psf.view(), kernel.view());
    Ok(MatchedPair {
        image: d.image,
        variances: [science.variance.into(), variance.into()],
        missing,
        science: matched_science,
        missing_science,
        solution: d.solution,
        fitted: d.fitted,
        noise: [
            (science.sky_sigma, reference_psf),
            (reference.sky_sigma, reference_kernel),
        ],
    })
}

/// Both PSFs at the centre of the science image, on its pixels and of unit sum.
pub(crate) fn psfs<P>(
    science: &Exposure<P>,
    reference: &Exposure<P>,
    to_reference: Option<&Mapping>,
    interpolation: Interpolation,
) -> [Array2<f64>; 2] {
    let (ny, nx) = science.image.dim();
    let center = [ny, nx].map(|n| (n as f64 - 1.0) / 2.0);
    let psf = match to_reference {
        Some(map) => map.resample_psf(reference.psf, center, interpolation),
        None => reference.psf.to_owned(),
    };
    [science.psf, psf.view()].map(|psf| psf.as_standard_layout().into_owned() / psf.sum())
}

/// A pair whose reference is subtracted, before the decorrelation.
pub struct MatchedPair<'a, P: Pixel> {
    pub solution: Solution,
    /// The number of pixels that entered the fit.
    pub fitted: usize,
    image: Array2<f64>,
    /// Pixels to take out after the noise filter, which would spread their edges.
    missing: Array2<bool>,
    /// Of the science image and of the aligned reference.
    variances: [CowArray<'a, P, Ix2>; 2],
    science: Array2<f64>,
    missing_science: Array2<bool>,
    /// The noise of each image and the kernel it was convolved with.
    noise: [(f64, Array2<f64>); 2],
}

impl<P: Pixel> MatchedPair<'_, P> {
    fn noise(&self) -> [NoisePart<'_>; 2] {
        self.noise.each_ref().map(|(sigma, kernel)| NoisePart {
            sigma: *sigma,
            kernel: Some(kernel.view()),
        })
    }

    pub fn decorrelate(self) -> Result<PairDifference<P>, Error> {
        let decorrelation = Decorrelation::new(self.image.dim(), &self.noise())?;
        let mut image = decorrelation.decorrelated(self.image.into())?;
        keep_missing(&mut image, &self.missing);
        let mut science = decorrelation.decorrelated(self.science.into())?;
        keep_missing(&mut science, &self.missing_science);
        let [(_, reference_psf), _] = self.noise;
        Ok(PairDifference {
            image,
            variance: decorrelation.variance_of(self.variances.into())?,
            science,
            solution: self.solution,
            fitted: self.fitted,
            reference_psf,
            decorrelation,
        })
    }

    /// The part of [`decorrelate`](Self::decorrelate)'s images on the given rows
    /// and columns. It takes less time where the stars are narrow; with broad ones
    /// the filter needs the whole image.
    pub fn decorrelate_part(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
    ) -> Result<PairDifference<P>, Error> {
        let (ny, nx) = self.image.dim();
        let margin = Decorrelation::margin(&self.noise())?.unwrap_or(ny.max(nx));
        let wide = |r: &Range<usize>, n| r.start.saturating_sub(margin)..(r.end + margin).min(n);
        let around = s![wide(&rows, ny), wide(&columns, nx)];
        let part = s![
            rows.start - wide(&rows, ny).start..rows.end - wide(&rows, ny).start,
            columns.start - wide(&columns, nx).start..columns.end - wide(&columns, nx).start
        ];
        let image = self.image.slice(around);
        let decorrelation = Decorrelation::new(image.dim(), &self.noise())?;
        let cut = |image: Array2<P>| image.slice(part).to_owned();
        let mut image = cut(decorrelation.decorrelated(image.into())?);
        let variances = self.variances.each_ref().map(|v| v.slice(around));
        let mut science = cut(decorrelation.decorrelated(self.science.slice(around).into())?);
        let missing = |of: &Array2<bool>| of.slice(s![rows.clone(), columns.clone()]).to_owned();
        keep_missing(&mut image, &missing(&self.missing));
        keep_missing(&mut science, &missing(&self.missing_science));
        Ok(PairDifference {
            image,
            variance: cut(decorrelation.variance(&variances)?),
            science,
            solution: self.solution.clone(),
            fitted: self.fitted,
            reference_psf: self.noise[0].1.clone(),
            decorrelation,
        })
    }
}

/// The light assumed for the missing pixels of an image, which a convolution
/// then spreads.
struct Assumed<'a> {
    /// The place in its row and the size of each value, row by row.
    values: Vec<Vec<(usize, f64)>>,
    psf: &'a Array2<f64>,
}

impl<'a> Assumed<'a> {
    fn new<P: Pixel>(missing: &Array2<bool>, filled: &Array2<P>, psf: &'a Array2<f64>) -> Self {
        let rows = missing.axis_iter(Axis(0)).into_par_iter();
        let values = rows
            .zip(filled.axis_iter(Axis(0)))
            .map(|(row, filled)| {
                let assumed = |(x, (missing, f)): (usize, (&bool, &P))| {
                    (*missing && f.value() != 0.0).then_some((x, f.value().abs()))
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

/// Sets the pixels closer than `border` to an edge.
fn clear<T: Copy>(image: &mut Array2<T>, border: usize, value: T) {
    let (ny, nx) = image.dim();
    for ((y, x), v) in image.indexed_iter_mut() {
        if y.min(x) < border || y + border >= ny || x + border >= nx {
            *v = value;
        }
    }
}
