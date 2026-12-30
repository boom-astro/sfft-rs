use ndarray::{Array2, ArrayView2, CowArray, Ix2, Zip, s};
use rayon::prelude::*;

use crate::blocks::Blocks;
use crate::fourier::{Fft2, Spectrum};
use crate::subtract::{fill, fill_in_place, keep_missing};
use crate::{Error, Pixel};

/// The grid on which the reach of the decorrelating filter is found.
pub(crate) const PROBE: usize = 256;
/// A filter that reaches farther than this many pixels is applied to the whole
/// image at once.
const MAX_REACH: usize = 96;
/// What the filter may leave out beyond its reach, relative to its centre.
const NEGLIGIBLE: f64 = 1e-10;
/// Missing pixels this close to a good one get a value before the filter.
const FILL_DEPTH: usize = 8;
/// The weakest a frequency may be, relative to the noise, before the filter
/// stops raising it.
const FLOOR: f64 = 1e-5;

/// One part of the noise of an image made from others: white noise of `sigma`
/// per pixel that was then convolved with `kernel`.
#[derive(Debug, Clone, Copy)]
pub struct NoisePart<'a> {
    pub sigma: f64,
    pub kernel: Option<ArrayView2<'a, f64>>,
}

/// The filter that makes the noise of a combined image independent from pixel to
/// pixel again. It keeps the total flux of a source and changes its PSF.
pub struct Decorrelation {
    shape: (usize, usize),
    blocks: Blocks,
    filter: Vec<f64>,
    /// How much of the variance is left where the filter stops raising the noise.
    kept: f64,
    kernels: Vec<Array2<f64>>,
    sigmas: Vec<f64>,
}

impl Decorrelation {
    /// The filter for images of the given shape whose noise is the sum of
    /// independent `parts`: the images of a difference, or of a stack.
    pub fn new(shape: (usize, usize), parts: &[NoisePart]) -> Result<Self, Error> {
        let kernels = kernels(parts)?;
        let reach = filter_reach(parts, &kernels)?;
        let image = [shape.0, shape.1];
        let blocks = if reach <= MAX_REACH {
            Blocks::new(image, reach)
        } else {
            Blocks::whole(image, room(reach))
        };
        Self::on_blocks(shape, blocks, parts, kernels)
    }

    /// How far around a pixel an image decides its decorrelated value; `None`
    /// when that may be all of the image.
    pub(crate) fn margin(parts: &[NoisePart]) -> Result<Option<usize>, Error> {
        let reach = filter_reach(parts, &kernels(parts)?)?;
        Ok((reach <= MAX_REACH).then_some(reach + FILL_DEPTH))
    }

    /// Raises a variance that does not count what the filter leaves out.
    #[cfg(feature = "cuda")]
    pub(crate) fn complete_variance(&self, variance: &mut Array2<f32>) {
        let more = (1.0 / self.kept) as f32;
        variance.par_mapv_inplace(|v| v * more);
    }

    /// The least that [`padding`](Self::padding) gives.
    #[cfg(feature = "cuda")]
    pub(crate) fn least_padding() -> usize {
        MAX_REACH
    }

    /// The pixels to add to an image for the filter to be applied to all of it
    /// at once.
    #[cfg(feature = "cuda")]
    pub(crate) fn padding(parts: &[NoisePart]) -> Result<usize, Error> {
        Ok(room(filter_reach(parts, &kernels(parts)?)?))
    }

    /// [`new`](Self::new) for images that wrap around at their edges, as in SFFT.
    pub fn periodic(shape: (usize, usize), parts: &[NoisePart]) -> Result<Self, Error> {
        Self::on_blocks(
            shape,
            Blocks::periodic([shape.0, shape.1]),
            parts,
            kernels(parts)?,
        )
    }

    fn on_blocks(
        shape: (usize, usize),
        blocks: Blocks,
        parts: &[NoisePart],
        kernels: Vec<Array2<f64>>,
    ) -> Result<Self, Error> {
        let sigmas = sigmas(parts);
        Ok(Decorrelation {
            shape,
            filter: filter(&blocks.fft, &sigmas, &kernels)?,
            kept: kept(&sigmas, &kernels)?,
            blocks,
            kernels,
            sigmas,
        })
    }

    /// The image with its noise decorrelated. Missing pixels stay missing. With
    /// broad stars the image must be in double precision, because the filter then
    /// amplifies rounding errors.
    pub fn image<P: Pixel>(&self, image: ArrayView2<P>) -> Result<Array2<P>, Error> {
        self.decorrelated(image.into())
    }

    /// [`image`](Self::image), which uses the memory of an image that it owns.
    pub(crate) fn decorrelated<P: Pixel, Q: Pixel>(
        &self,
        image: CowArray<P, Ix2>,
    ) -> Result<Array2<Q>, Error> {
        check_shape("the image to decorrelate", image.dim(), self.shape)?;
        let (image, missing) = filled(image);
        let mut out = self.blocks.convolve(&[(image.view(), &self.filter[..])]);
        if let Some(missing) = missing {
            keep_missing(&mut out, &missing);
        }
        Ok(out)
    }

    /// The PSF, or any other small kernel, that the filter turns `kernel` into,
    /// on `side` pixels a side.
    pub fn kernel(&self, kernel: ArrayView2<f64>, side: usize) -> Result<Array2<f64>, Error> {
        let fft = &self.blocks.fft;
        check_kernel(kernel, [fft.n0, fft.n1])?;
        let out = filtered(fft, &fft.kernel(kernel), &self.filter);
        let (n0, n1) = out.dim();
        if side.is_multiple_of(2) || side > n0.min(n1) {
            return Err(Error::Model(format!(
                "a stamp cannot be {side} pixels a side"
            )));
        }
        Ok(stamp(&out, side))
    }

    /// How much of the variance of a flux measured with `psf` in the decorrelated
    /// image each part of the noise makes, in the order the parts were given.
    pub fn shares(&self, psf: ArrayView2<f64>) -> Result<Vec<f64>, Error> {
        let fft = &self.blocks.fft;
        let turned = psf.slice(s![..;-1, ..;-1]);
        let parts = self
            .kernels
            .iter()
            .zip(&self.sigmas)
            .map(|(kernel, sigma)| {
                let seen = compose(kernel.view(), turned);
                check_kernel(seen.view(), [fft.n0, fft.n1])?;
                let seen = filtered(fft, &fft.kernel(seen.view()), &self.filter);
                Ok(sigma * sigma * seen.iter().map(|v| v * v).sum::<f64>())
            });
        let mut parts = parts.collect::<Result<Vec<f64>, Error>>()?;
        let total: f64 = parts.iter().sum();
        parts.iter_mut().for_each(|part| *part /= total);
        Ok(parts)
    }

    /// The variance of the decorrelated image, from the variance of each part
    /// before its convolution, in the order the parts were given.
    ///
    /// It gives the right errors for fluxes. With broad stars, the pixels scatter
    /// less: the finest details then stay without their noise, which would take
    /// raising rounding errors.
    pub fn variance<P: Pixel>(&self, parts: &[ArrayView2<P>]) -> Result<Array2<P>, Error> {
        self.variance_of(parts.iter().map(|v| (*v).into()).collect())
    }

    /// [`variance`](Self::variance), which uses the memory of images it owns.
    pub(crate) fn variance_of<P: Pixel>(
        &self,
        parts: Vec<CowArray<P, Ix2>>,
    ) -> Result<Array2<P>, Error> {
        if parts.len() != self.kernels.len() {
            return Err(Error::Model(format!(
                "{} variance images for {} parts",
                parts.len(),
                self.kernels.len()
            )));
        }
        for variance in &parts {
            check_shape("a variance image", variance.dim(), self.shape)?;
        }
        let shape = self.shape;
        let (mut squared, reach) = self.squares()?;
        squared.iter_mut().for_each(|k| *k /= self.kept);
        // Squares reach less far, so that smaller blocks do.
        let own;
        let blocks = if self.blocks.is_periodic() || 4 * reach > shape.0.min(shape.1) {
            &self.blocks
        } else {
            own = Blocks::new([shape.0, shape.1], reach);
            &own
        };
        let fft = &blocks.fft;
        let spectrum = |k: &Array2<f64>| {
            if k.dim() == (fft.n0, fft.n1) {
                fft.image(k.view())
            } else {
                fft.kernel(stamp(k, 2 * reach + 1).view())
            }
        };
        let squared: Vec<Spectrum> = squared.iter().map(spectrum).collect();
        let (parts, missing): (Vec<_>, Vec<_>) = parts.into_iter().map(filled).unzip();
        let pairs: Vec<_> = parts
            .iter()
            .zip(&squared)
            .map(|(v, k)| (v.view(), &k[..]))
            .collect();
        let mut out = blocks.convolve(&pairs);
        for missing in missing.iter().flatten() {
            keep_missing(&mut out, missing);
        }
        Ok(out)
    }

    /// The squares of what the filter turns each kernel into, on a periodic grid,
    /// and how far they reach.
    fn squares(&self) -> Result<(Vec<Array2<f64>>, usize), Error> {
        let on = |fft: &Fft2, filter: &[f64]| {
            let square =
                |k: &Array2<f64>| filtered(fft, &fft.kernel(k.view()), filter).mapv(|v| v * v);
            let squares: Vec<Array2<f64>> = self.kernels.iter().map(square).collect();
            let reach = squares.iter().map(reach).max().unwrap_or(0);
            (squares, reach)
        };
        let whole = &self.blocks.fft;
        let mut side = (2 * widest(&self.kernels)).next_power_of_two().max(PROBE);
        while side < whole.n0.min(whole.n1) && !self.blocks.is_periodic() {
            let fft = Fft2::new([side; 2]);
            let (squares, reach) = on(&fft, &filter(&fft, &self.sigmas, &self.kernels)?);
            if 4 * reach <= side {
                return Ok((squares, reach));
            }
            side *= 2;
        }
        Ok(on(whole, &self.filter))
    }
}

/// An image with values in its missing pixels, and which those are.
fn filled<P: Pixel>(image: CowArray<P, Ix2>) -> (CowArray<P, Ix2>, Option<Array2<bool>>) {
    if image.iter().all(|v| v.value().is_finite()) {
        return (image, None);
    }
    let mut image = image.into_owned();
    let missing = fill_in_place(&mut image, FILL_DEPTH);
    (image.into(), Some(missing))
}

fn kernels(parts: &[NoisePart]) -> Result<Vec<Array2<f64>>, Error> {
    if parts.is_empty() || !parts.iter().all(|p| p.sigma > 0.0 && p.sigma.is_finite()) {
        return Err(Error::Model(
            "decorrelation needs the positive noise of each part".into(),
        ));
    }
    let delta = Array2::ones((1, 1));
    Ok(parts
        .iter()
        .map(|p| p.kernel.map_or_else(|| delta.clone(), |k| k.to_owned()))
        .collect())
}

fn sigmas(parts: &[NoisePart]) -> Vec<f64> {
    parts.iter().map(|p| p.sigma).collect()
}

/// The longest side of any of the kernels.
fn widest(kernels: &[Array2<f64>]) -> usize {
    let sides = kernels.iter().map(|k| k.nrows().max(k.ncols()));
    sides.max().unwrap_or(0)
}

/// A few sizes for all reaches, so that a grid serves many images.
fn room(reach: usize) -> usize {
    if reach <= MAX_REACH {
        MAX_REACH
    } else {
        reach.next_multiple_of(PROBE / 2)
    }
}

/// How far the filter that decorrelates the noise of `parts` reaches.
fn filter_reach(parts: &[NoisePart], kernels: &[Array2<f64>]) -> Result<usize, Error> {
    if widest(kernels) >= PROBE / 2 {
        return Ok(PROBE);
    }
    let fft = Fft2::new([PROBE, PROBE]);
    let filter = filter(&fft, &sigmas(parts), kernels)?;
    let ones = vec![1.0.into(); filter.len()];
    Ok(reach(&filtered(&fft, &ones, &filter)))
}

/// The transform of the filter that decorrelates white noise of each of `sigmas`
/// after its kernel.
fn filter(fft: &Fft2, sigmas: &[f64], kernels: &[Array2<f64>]) -> Result<Vec<f64>, Error> {
    let (mut power, floor) = power(fft, sigmas, kernels)?;
    let zero = (power[0] + floor).sqrt();
    power
        .par_iter_mut()
        .for_each(|p| *p = zero / (*p + floor).sqrt());
    Ok(power)
}

/// The variance after the filter, relative to white noise as strong as that on
/// large scales. The grid depends on the kernels alone, so that every way to
/// subtract the same images gives the same variance.
fn kept(sigmas: &[f64], kernels: &[Array2<f64>]) -> Result<f64, Error> {
    let fft = Fft2::new([(2 * widest(kernels)).next_power_of_two().max(PROBE); 2]);
    let (power, floor) = power(&fft, sigmas, kernels)?;
    let left = |p: &f64| p / (p + floor);
    let columns = power.chunks_exact(fft.n0).enumerate().map(|(c, column)| {
        // A column stands for the one of the opposite frequency too.
        let times = if c == 0 || 2 * c == fft.n1 { 1.0 } else { 2.0 };
        times * column.iter().map(left).sum::<f64>()
    });
    Ok(columns.sum::<f64>() / (fft.n0 * fft.n1) as f64 / left(&power[0]))
}

/// The power of white noise of each of `sigmas` after its kernel, and the least
/// power that the filter still raises.
fn power(fft: &Fft2, sigmas: &[f64], kernels: &[Array2<f64>]) -> Result<(Vec<f64>, f64), Error> {
    let mut power = vec![0.0; fft.n0 * (fft.n1 / 2 + 1)];
    let mut total = 0.0;
    for (sigma, kernel) in sigmas.iter().zip(kernels) {
        check_kernel(kernel.view(), [fft.n0, fft.n1])?;
        let spectrum = fft.kernel(kernel.view());
        power
            .par_iter_mut()
            .zip(&spectrum)
            .for_each(|(p, k)| *p += sigma.powi(2) * k.norm_sqr());
        total += sigma;
    }
    Ok((power, (FLOOR * total).powi(2)))
}

/// The image whose transform is the product of a spectrum and a filter.
fn filtered(fft: &Fft2, spectrum: &Spectrum, filter: &[f64]) -> Array2<f64> {
    fft.inverse(|c, out| {
        let column = c * fft.n0..(c + 1) * fft.n0;
        let pairs = spectrum[column.clone()].iter().zip(&filter[column]);
        for (out, (s, f)) in out.iter_mut().zip(pairs) {
            *out = s * f;
        }
    })
}

/// The pixels around the origin of a periodic grid, `side` along each axis.
pub(crate) fn stamp(grid: &Array2<f64>, side: usize) -> Array2<f64> {
    let ((n0, n1), half) = (grid.dim(), side / 2);
    Array2::from_shape_fn((side, side), |(y, x)| {
        grid[[(y + n0 - half) % n0, (x + n1 - half) % n1]]
    })
}

/// How far from the origin of a periodic grid a filter still matters.
fn reach(filter: &Array2<f64>) -> usize {
    let (n0, n1) = filter.dim();
    let least = NEGLIGIBLE * filter[[0, 0]].abs();
    let far = |((y, x), v): ((usize, usize), &f64)| {
        (v.abs() > least).then_some(y.min(n0 - y).max(x.min(n1 - x)))
    };
    filter.indexed_iter().filter_map(far).max().unwrap_or(0)
}

/// An image convolved with a small kernel, such as another image's PSF. The
/// image counts as zero beyond its edges, and missing pixels stay missing.
pub fn convolve<P: Pixel>(
    image: ArrayView2<P>,
    kernel: ArrayView2<f64>,
) -> Result<Array2<P>, Error> {
    let half = kernel.nrows().max(kernel.ncols()) / 2;
    let mut out = convolve_filled(fill(image, half).view(), kernel)?;
    Zip::from(&mut out).and(image).par_for_each(|out, v| {
        if !v.value().is_finite() {
            *out = P::from_value(f64::NAN);
        }
    });
    Ok(out)
}

/// [`convolve`] for an image without missing pixels.
pub(crate) fn convolve_filled<P: Pixel, Q: Pixel>(
    image: ArrayView2<P>,
    kernel: ArrayView2<f64>,
) -> Result<Array2<Q>, Error> {
    let (ny, nx) = image.dim();
    let half = kernel.nrows().max(kernel.ncols()) / 2;
    check_kernel(kernel, [ny, nx])?;
    let blocks = Blocks::new([ny, nx], half);
    let spectrum = blocks.fft.kernel(kernel);
    Ok(blocks.convolve(&[(image, &spectrum[..])]))
}

/// The kernel that does the work of two in turn, large enough to hold it all.
pub fn compose(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let (ay, ax) = a.dim();
    let (by, bx) = b.dim();
    let mut out = Array2::zeros((ay + by - 1, ax + bx - 1));
    for ((y, x), v) in b.indexed_iter() {
        out.slice_mut(s![y..y + ay, x..x + ax]).scaled_add(*v, &a);
    }
    out
}

/// The flux of a point source at every pixel and its error, from a fit of the
/// PSF there. Their ratio is the image in which to look for sources.
///
/// The noise must be independent from pixel to pixel, as in a decorrelated
/// image. A pixel is NaN where the image or its variance is; beside missing
/// pixels, the fit uses the others.
pub fn psf_flux<P: Pixel>(
    image: ArrayView2<P>,
    variance: ArrayView2<P>,
    psf: ArrayView2<f64>,
) -> Result<(Array2<P>, Array2<P>), Error> {
    check_shape("the variance", variance.dim(), image.dim())?;
    let flipped = psf.slice(s![..;-1, ..;-1]);
    let squared = flipped.mapv(|v| v * v);
    let zero = P::from_value(0.0);
    let there = |of: &(dyn Fn(P, P) -> P + Sync)| {
        Zip::from(image).and(variance).par_map_collect(|v, noise| {
            let usable = v.value().is_finite() && noise.value().is_finite();
            if usable { of(*v, *noise) } else { zero }
        })
    };
    let mut flux: Array2<P> = convolve_filled(there(&|v, _| v).view(), flipped)?;
    let mut error: Array2<P> = convolve_filled(there(&|_, noise| noise).view(), squared.view())?;
    // The part of the PSF's squares that is on pixels with a value.
    let one = P::from_value(1.0);
    let norm: Array2<P> = convolve_filled(there(&|_, _| one).view(), squared.view())?;
    Zip::from(&mut flux)
        .and(&mut error)
        .and(&norm)
        .and(image)
        .and(variance)
        .par_for_each(|flux, error, norm, v, noise| {
            let norm = if v.value().is_finite() && noise.value().is_finite() {
                norm.value()
            } else {
                f64::NAN
            };
            *flux = P::from_value(flux.value() / norm);
            *error = P::from_value(error.value().max(0.0).sqrt() / norm);
        });
    Ok((flux, error))
}

pub(crate) fn check_shape(
    what: &'static str,
    found: (usize, usize),
    expected: (usize, usize),
) -> Result<(), Error> {
    if found == expected {
        Ok(())
    } else {
        Err(Error::Shape {
            what,
            found,
            expected,
        })
    }
}

pub(crate) fn check_kernel(kernel: ArrayView2<f64>, grid: [usize; 2]) -> Result<(), Error> {
    let (ny, nx) = kernel.dim();
    if ny.is_multiple_of(2) || nx.is_multiple_of(2) || ny > grid[0] || nx > grid[1] {
        return Err(Error::Model(format!(
            "a kernel of {ny} by {nx} pixels needs odd sides that fit in the image"
        )));
    }
    if !kernel.iter().all(|v| v.is_finite()) {
        return Err(Error::NotFinite("a kernel or PSF"));
    }
    Ok(())
}
