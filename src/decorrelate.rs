use ndarray::{Array2, ArrayView2, Zip, s};
use rayon::prelude::*;

use crate::Error;
use crate::fourier::{Fft2, Spectrum, fast_size};
use crate::subtract::fill;

/// Pixels added around an image for the decorrelating filter, which reaches
/// farther than the kernels it undoes.
const PAD: usize = 64;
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
    fft: Fft2,
    filter: Vec<f64>,
    kernels: Vec<Array2<f64>>,
}

impl Decorrelation {
    /// The filter for images of the given shape whose noise is the sum of
    /// independent `parts`: the images of a difference, or of a stack.
    pub fn new(shape: (usize, usize), parts: &[NoisePart]) -> Result<Self, Error> {
        let grid = [fast_size(shape.0 + PAD), fast_size(shape.1 + PAD)];
        Self::on_grid(shape, grid, parts)
    }

    /// [`new`](Self::new) for images that wrap around at their edges, as in SFFT.
    pub fn periodic(shape: (usize, usize), parts: &[NoisePart]) -> Result<Self, Error> {
        Self::on_grid(shape, [shape.0, shape.1], parts)
    }

    fn on_grid(
        shape: (usize, usize),
        grid: [usize; 2],
        parts: &[NoisePart],
    ) -> Result<Self, Error> {
        if parts.is_empty() || !parts.iter().all(|p| p.sigma > 0.0 && p.sigma.is_finite()) {
            return Err(Error::Model(
                "decorrelation needs the positive noise of each part".into(),
            ));
        }
        let delta = Array2::ones((1, 1));
        let kernels: Vec<Array2<f64>> = parts
            .iter()
            .map(|p| p.kernel.map_or_else(|| delta.clone(), |k| k.to_owned()))
            .collect();
        for kernel in &kernels {
            check_kernel(kernel.view(), grid)?;
        }
        let fft = Fft2::new(grid);
        let mut power = vec![0.0; grid[0] * (grid[1] / 2 + 1)];
        let mut total = 0.0;
        for (part, kernel) in parts.iter().zip(&kernels) {
            let spectrum = fft.kernel(kernel.view());
            power
                .par_iter_mut()
                .zip(&spectrum)
                .for_each(|(p, k)| *p += part.sigma.powi(2) * k.norm_sqr());
            total += part.sigma;
        }
        let floor = (FLOOR * total).powi(2);
        let zero = (power[0] + floor).sqrt();
        power
            .par_iter_mut()
            .for_each(|p| *p = zero / (*p + floor).sqrt());
        Ok(Decorrelation {
            shape,
            fft,
            filter: power,
            kernels,
        })
    }

    /// The image with its noise decorrelated. Missing pixels stay missing.
    pub fn image(&self, image: ArrayView2<f64>) -> Result<Array2<f64>, Error> {
        check_shape("the image to decorrelate", image.dim(), self.shape)?;
        let filled = fill(image, PAD / 8);
        let spectrum = self.fft.image(filled.view());
        let mut out = self
            .filtered(&spectrum)
            .slice_move(s![..self.shape.0, ..self.shape.1]);
        keep_missing(&mut out, image);
        Ok(out)
    }

    /// The PSF, or any other small kernel, that the filter turns `kernel` into,
    /// on `side` pixels a side.
    pub fn kernel(&self, kernel: ArrayView2<f64>, side: usize) -> Result<Array2<f64>, Error> {
        check_kernel(kernel, [self.fft.n0, self.fft.n1])?;
        let out = self.filtered(&self.fft.kernel(kernel));
        let (n0, n1) = out.dim();
        if side.is_multiple_of(2) || side > n0.min(n1) {
            return Err(Error::Model(format!(
                "a stamp cannot be {side} pixels a side"
            )));
        }
        let half = side / 2;
        Ok(Array2::from_shape_fn((side, side), |(y, x)| {
            out[[(y + n0 - half) % n0, (x + n1 - half) % n1]]
        }))
    }

    /// The variance of the decorrelated image, from the variance of each part
    /// before its convolution, in the order the parts were given.
    pub fn variance(&self, parts: &[ArrayView2<f64>]) -> Result<Array2<f64>, Error> {
        if parts.len() != self.kernels.len() {
            return Err(Error::Model(format!(
                "{} variance images for {} parts",
                parts.len(),
                self.kernels.len()
            )));
        }
        let mut sum: Spectrum = Vec::new();
        for (variance, kernel) in parts.iter().zip(&self.kernels) {
            check_shape("a variance image", variance.dim(), self.shape)?;
            let squared = self
                .filtered(&self.fft.kernel(kernel.view()))
                .mapv(|v| v * v);
            let squared = self.fft.image(squared.view());
            let mut part = self.fft.image(fill(*variance, PAD / 8).view());
            part.par_iter_mut().zip(&squared).for_each(|(v, k)| *v *= k);
            if sum.is_empty() {
                sum = part;
            } else {
                sum.par_iter_mut().zip(&part).for_each(|(s, v)| *s += v);
            }
        }
        let mut out = self
            .fft
            .image_of(&sum)
            .slice_move(s![..self.shape.0, ..self.shape.1]);
        for variance in parts {
            keep_missing(&mut out, *variance);
        }
        Ok(out)
    }

    fn filtered(&self, spectrum: &Spectrum) -> Array2<f64> {
        let n0 = self.fft.n0;
        self.fft.inverse(|c, out| {
            let column = c * n0..(c + 1) * n0;
            let pairs = spectrum[column.clone()].iter().zip(&self.filter[column]);
            for (out, (s, f)) in out.iter_mut().zip(pairs) {
                *out = s * f;
            }
        })
    }
}

/// An image convolved with a small kernel, such as another image's PSF. The
/// image counts as zero beyond its edges, and missing pixels stay missing.
pub fn convolve(image: ArrayView2<f64>, kernel: ArrayView2<f64>) -> Result<Array2<f64>, Error> {
    let mut out = convolve_filled(image, kernel)?;
    keep_missing(&mut out, image);
    Ok(out)
}

/// [`convolve`], with a value in the missing pixels too.
pub(crate) fn convolve_filled(
    image: ArrayView2<f64>,
    kernel: ArrayView2<f64>,
) -> Result<Array2<f64>, Error> {
    let (ny, nx) = image.dim();
    let half = kernel.nrows().max(kernel.ncols()) / 2;
    let grid = [fast_size(ny + half), fast_size(nx + half)];
    check_kernel(kernel, grid)?;
    let fft = Fft2::new(grid);
    let mut spectrum = fft.image(fill(image, half).view());
    let kernel = fft.kernel(kernel);
    spectrum
        .par_iter_mut()
        .zip(&kernel)
        .for_each(|(v, k)| *v *= k);
    Ok(fft.image_of(&spectrum).slice_move(s![..ny, ..nx]))
}

/// Marks as missing the pixels of `out` that `image` misses.
pub(crate) fn keep_missing(out: &mut Array2<f64>, image: ArrayView2<f64>) {
    Zip::from(out).and(image).for_each(|out, v| {
        if !v.is_finite() {
            *out = f64::NAN;
        }
    });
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
/// image. A pixel is NaN where the image is; other missing pixels count as zero.
pub fn psf_flux(
    image: ArrayView2<f64>,
    variance: ArrayView2<f64>,
    psf: ArrayView2<f64>,
) -> Result<(Array2<f64>, Array2<f64>), Error> {
    check_shape("the variance", variance.dim(), image.dim())?;
    let flipped = psf.slice(s![..;-1, ..;-1]);
    let norm: f64 = psf.iter().map(|v| v * v).sum();
    let zeroed = |a: ArrayView2<f64>| a.mapv(|v| if v.is_finite() { v } else { 0.0 });
    let mut flux = convolve(zeroed(image).view(), flipped)?;
    let squared = flipped.mapv(|v| v * v);
    let mut error = convolve(zeroed(variance).view(), squared.view())?;
    Zip::from(&mut flux)
        .and(&mut error)
        .and(image)
        .for_each(|flux, error, v| {
            if v.is_finite() {
                *flux /= norm;
                *error = error.max(0.0).sqrt() / norm;
            } else {
                (*flux, *error) = (f64::NAN, f64::NAN);
            }
        });
    Ok((flux, error))
}

fn check_shape(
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

fn check_kernel(kernel: ArrayView2<f64>, grid: [usize; 2]) -> Result<(), Error> {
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
