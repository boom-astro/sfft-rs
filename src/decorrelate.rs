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
        let sigmas = sigmas(parts);
        let (reach, precomputed_kept) = probe_reach_and_kept(&sigmas, &kernels)?;
        let image = [shape.0, shape.1];
        let blocks = if reach <= MAX_REACH {
            Blocks::new(image, reach)
        } else {
            Blocks::whole(image, room(reach))
        };
        Self::on_blocks_with_kept(shape, blocks, sigmas, kernels, precomputed_kept)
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
        let kernels = kernels(parts)?;
        let sigmas = sigmas(parts);
        Self::on_blocks_with_kept(
            shape,
            Blocks::periodic([shape.0, shape.1]),
            sigmas,
            kernels,
            None,
        )
    }

    fn on_blocks_with_kept(
        shape: (usize, usize),
        blocks: Blocks,
        sigmas: Vec<f64>,
        kernels: Vec<Array2<f64>>,
        precomputed_kept: Option<f64>,
    ) -> Result<Self, Error> {
        let kept_val = match precomputed_kept {
            Some(v) => v,
            None => kept(&sigmas, &kernels)?,
        };
        Ok(Decorrelation {
            shape,
            filter: filter(&blocks.fft, &sigmas, &kernels)?,
            kept: kept_val,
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
        let (parts, missing): (Vec<_>, Vec<_>) = parts.into_iter().map(filled).unzip();
        let mut out = if std::mem::size_of::<P>() == 4 {
            let fft32 = blocks.fft32();
            let spectrum = |k: &Array2<f64>| {
                if k.dim() == (fft32.n0, fft32.n1) {
                    fft32.image(k.view())
                } else {
                    fft32.kernel(stamp(k, 2 * reach + 1).view())
                }
            };
            let squared32: Vec<_> = squared.iter().map(spectrum).collect();
            let pairs: Vec<_> = parts
                .iter()
                .zip(&squared32)
                .map(|(v, k)| (v.view(), &k[..]))
                .collect();
            blocks.convolve_f32(&fft32, &pairs)
        } else {
            let fft = &blocks.fft;
            let spectrum = |k: &Array2<f64>| {
                if k.dim() == (fft.n0, fft.n1) {
                    fft.image(k.view())
                } else {
                    fft.kernel(stamp(k, 2 * reach + 1).view())
                }
            };
            let squared: Vec<Spectrum> = squared.iter().map(spectrum).collect();
            let pairs: Vec<_> = parts
                .iter()
                .zip(&squared)
                .map(|(v, k)| (v.view(), &k[..]))
                .collect();
            blocks.convolve(&pairs)
        };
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
    let all_finite = match image.as_slice() {
        Some(slice) => slice.par_iter().all(|v| v.value().is_finite()),
        None => image.iter().all(|v| v.value().is_finite()),
    };
    if all_finite {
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

/// How far the filter that decorrelates the noise of `parts` reaches, and also
/// `kept` when both use the same `PROBE` grid.
fn probe_reach_and_kept(
    sigmas: &[f64],
    kernels: &[Array2<f64>],
) -> Result<(usize, Option<f64>), Error> {
    if widest(kernels) >= PROBE / 2 {
        return Ok((PROBE, None));
    }
    let fft = Fft2::new([PROBE, PROBE]);
    let (mut pwr, floor) = power(&fft, sigmas, kernels)?;
    let kept_val = if (2 * widest(kernels)).next_power_of_two().max(PROBE) == PROBE {
        Some(kept_from_power(&fft, &pwr, floor))
    } else {
        None
    };
    let zero = (pwr[0] + floor).sqrt();
    pwr.par_iter_mut()
        .for_each(|p| *p = zero / (*p + floor).sqrt());
    let ones = vec![1.0.into(); pwr.len()];
    Ok((reach(&filtered(&fft, &ones, &pwr)), kept_val))
}

/// How far the filter that decorrelates the noise of `parts` reaches.
fn filter_reach(parts: &[NoisePart], kernels: &[Array2<f64>]) -> Result<usize, Error> {
    Ok(probe_reach_and_kept(&sigmas(parts), kernels)?.0)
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

fn kept_from_power(fft: &Fft2, power: &[f64], floor: f64) -> f64 {
    let left = |p: &f64| p / (p + floor);
    let columns = power.chunks_exact(fft.n0).enumerate().map(|(c, column)| {
        // A column stands for the one of the opposite frequency too.
        let times = if c == 0 || 2 * c == fft.n1 { 1.0 } else { 2.0 };
        times * column.iter().map(left).sum::<f64>()
    });
    columns.sum::<f64>() / (fft.n0 * fft.n1) as f64 / left(&power[0])
}

/// The variance after the filter, relative to white noise as strong as that on
/// large scales. The grid depends on the kernels alone, so that every way to
/// subtract the same images gives the same variance.
fn kept(sigmas: &[f64], kernels: &[Array2<f64>]) -> Result<f64, Error> {
    let fft = Fft2::new([(2 * widest(kernels)).next_power_of_two().max(PROBE); 2]);
    let (power, floor) = power(&fft, sigmas, kernels)?;
    Ok(kept_from_power(&fft, &power, floor))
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
    let (ny, nx) = image.dim();
    check_shape("the variance", variance.dim(), (ny, nx))?;
    check_kernel(psf, [ny, nx])?;
    let flipped = psf.slice(s![..;-1, ..;-1]);
    let squared = flipped.mapv(|v| v * v);
    let total_sq = squared.sum();
    let half = psf.nrows().max(psf.ncols()) / 2;
    let blocks = Blocks::new([ny, nx], half);
    let mut flux = Array2::from_elem((ny, nx), P::from_value(0.0));
    let mut error = Array2::from_elem((ny, nx), P::from_value(0.0));
    let lead = blocks.lead();
    let parts_f = blocks.cut(&mut flux);
    let parts_e = blocks.cut(&mut error);

    if std::mem::size_of::<P>() == 4 {
        let fft = blocks.fft32();
        let flipped_spec = fft.kernel(flipped);
        let squared_spec = fft.kernel(squared.view());
        let total_sq_f32 = total_sq as f32;
        parts_f
            .into_par_iter()
            .zip(parts_e.into_par_iter())
            .for_each_init(
                || (fft.work(), Vec::new(), Vec::new()),
                |(work, spec, norm_buf), ((start, mut out_f), (_, mut out_e))| {
                    let (out_ny, out_nx) = out_f.dim();
                    let top_first = start[0].saturating_sub(lead);
                    let top_last = (start[0] + fft.n0 - lead).min(ny);
                    let top = top_first + lead - start[0];
                    let left_first = start[1].saturating_sub(lead);
                    let left_last = (start[1] + fft.n1 - lead).min(nx);
                    let left = left_first + lead - start[1];
                    let img_sub = image.slice(s![top_first..top_last, left_first..left_last]);
                    let var_sub = variance.slice(s![top_first..top_last, left_first..left_last]);
                    let interior = start[0] >= half
                        && start[0] + out_ny + half <= ny
                        && start[1] >= half
                        && start[1] + out_nx + half <= nx;
                    let all_valid = Zip::from(img_sub)
                        .and(var_sub)
                        .all(|v, n| v.value().is_finite() && n.value().is_finite());

                    fft.forward_rows(spec, work, |y, row| {
                        let Some(y) = y.checked_sub(top).filter(|y| *y < img_sub.nrows()) else {
                            return false;
                        };
                        row[..left].fill(0.0);
                        row[left + img_sub.ncols()..].fill(0.0);
                        for ((r, v), n) in row[left..left + img_sub.ncols()]
                            .iter_mut()
                            .zip(img_sub.row(y))
                            .zip(var_sub.row(y))
                        {
                            let (vv, nn) = (v.value(), n.value());
                            *r = if vv.is_finite() && nn.is_finite() {
                                vv as f32
                            } else {
                                0.0
                            };
                        }
                        true
                    });
                    spec.iter_mut()
                        .zip(&flipped_spec)
                        .for_each(|(s, f)| *s *= *f);
                    blocks.rows_f32(&fft, spec, work, (out_ny, out_nx), 0, |y, row| {
                        out_f
                            .row_mut(y)
                            .iter_mut()
                            .zip(row)
                            .for_each(|(o, v)| *o = P::from_value(f64::from(*v)));
                    });

                    fft.forward_rows(spec, work, |y, row| {
                        let Some(y) = y.checked_sub(top).filter(|y| *y < var_sub.nrows()) else {
                            return false;
                        };
                        row[..left].fill(0.0);
                        row[left + var_sub.ncols()..].fill(0.0);
                        for ((r, v), n) in row[left..left + var_sub.ncols()]
                            .iter_mut()
                            .zip(img_sub.row(y))
                            .zip(var_sub.row(y))
                        {
                            let (vv, nn) = (v.value(), n.value());
                            *r = if vv.is_finite() && nn.is_finite() {
                                nn as f32
                            } else {
                                0.0
                            };
                        }
                        true
                    });
                    spec.iter_mut()
                        .zip(&squared_spec)
                        .for_each(|(s, f)| *s *= *f);
                    blocks.rows_f32(&fft, spec, work, (out_ny, out_nx), 0, |y, row| {
                        out_e
                            .row_mut(y)
                            .iter_mut()
                            .zip(row)
                            .for_each(|(o, v)| *o = P::from_value(f64::from(*v)));
                    });

                    if interior && all_valid {
                        let inv_norm = 1.0f64 / f64::from(total_sq_f32);
                        Zip::from(&mut out_f).and(&mut out_e).for_each(|f, e| {
                            *f = P::from_value(f.value() * inv_norm);
                            *e = P::from_value(e.value().max(0.0).sqrt() * inv_norm);
                        });
                    } else {
                        fft.forward_rows(spec, work, |y, row| {
                            let Some(y) = y.checked_sub(top).filter(|y| *y < img_sub.nrows())
                            else {
                                return false;
                            };
                            row[..left].fill(0.0);
                            row[left + img_sub.ncols()..].fill(0.0);
                            for ((r, v), n) in row[left..left + img_sub.ncols()]
                                .iter_mut()
                                .zip(img_sub.row(y))
                                .zip(var_sub.row(y))
                            {
                                *r = if v.value().is_finite() && n.value().is_finite() {
                                    1.0
                                } else {
                                    0.0
                                };
                            }
                            true
                        });
                        spec.iter_mut()
                            .zip(&squared_spec)
                            .for_each(|(s, f)| *s *= *f);
                        norm_buf.resize(out_ny * out_nx, 0.0f32);
                        blocks.rows_f32(&fft, spec, work, (out_ny, out_nx), 0, |y, row| {
                            norm_buf[y * out_nx..(y + 1) * out_nx].copy_from_slice(row);
                        });
                        let img_tile = image
                            .slice(s![start[0]..start[0] + out_ny, start[1]..start[1] + out_nx]);
                        let var_tile = variance
                            .slice(s![start[0]..start[0] + out_ny, start[1]..start[1] + out_nx]);
                        for y in 0..out_ny {
                            let n_row = &norm_buf[y * out_nx..(y + 1) * out_nx];
                            for x in 0..out_nx {
                                let v = img_tile[[y, x]].value();
                                let n = var_tile[[y, x]].value();
                                let norm = if v.is_finite() && n.is_finite() {
                                    f64::from(n_row[x])
                                } else {
                                    f64::NAN
                                };
                                out_f[[y, x]] = P::from_value(out_f[[y, x]].value() / norm);
                                out_e[[y, x]] =
                                    P::from_value(out_e[[y, x]].value().max(0.0).sqrt() / norm);
                            }
                        }
                    }
                },
            );
    } else {
        let fft = &blocks.fft;
        let flipped_spec = fft.kernel(flipped);
        let squared_spec = fft.kernel(squared.view());
        parts_f
            .into_par_iter()
            .zip(parts_e.into_par_iter())
            .for_each_init(
                || (fft.work(), Vec::new(), Vec::new()),
                |(work, spec, norm_buf), ((start, mut out_f), (_, mut out_e))| {
                    let (out_ny, out_nx) = out_f.dim();
                    let top_first = start[0].saturating_sub(lead);
                    let top_last = (start[0] + fft.n0 - lead).min(ny);
                    let top = top_first + lead - start[0];
                    let left_first = start[1].saturating_sub(lead);
                    let left_last = (start[1] + fft.n1 - lead).min(nx);
                    let left = left_first + lead - start[1];
                    let img_sub = image.slice(s![top_first..top_last, left_first..left_last]);
                    let var_sub = variance.slice(s![top_first..top_last, left_first..left_last]);
                    let interior = start[0] >= half
                        && start[0] + out_ny + half <= ny
                        && start[1] >= half
                        && start[1] + out_nx + half <= nx;
                    let all_valid = Zip::from(img_sub)
                        .and(var_sub)
                        .all(|v, n| v.value().is_finite() && n.value().is_finite());

                    fft.forward_rows(spec, work, |y, row| {
                        let Some(y) = y.checked_sub(top).filter(|y| *y < img_sub.nrows()) else {
                            return false;
                        };
                        row[..left].fill(0.0);
                        row[left + img_sub.ncols()..].fill(0.0);
                        for ((r, v), n) in row[left..left + img_sub.ncols()]
                            .iter_mut()
                            .zip(img_sub.row(y))
                            .zip(var_sub.row(y))
                        {
                            let (vv, nn) = (v.value(), n.value());
                            *r = if vv.is_finite() && nn.is_finite() {
                                vv
                            } else {
                                0.0
                            };
                        }
                        true
                    });
                    spec.iter_mut()
                        .zip(&flipped_spec)
                        .for_each(|(s, f)| *s *= *f);
                    blocks.rows(spec, work, (out_ny, out_nx), 0, |y, row| {
                        out_f
                            .row_mut(y)
                            .iter_mut()
                            .zip(row)
                            .for_each(|(o, v)| *o = P::from_value(*v));
                    });

                    fft.forward_rows(spec, work, |y, row| {
                        let Some(y) = y.checked_sub(top).filter(|y| *y < var_sub.nrows()) else {
                            return false;
                        };
                        row[..left].fill(0.0);
                        row[left + var_sub.ncols()..].fill(0.0);
                        for ((r, v), n) in row[left..left + var_sub.ncols()]
                            .iter_mut()
                            .zip(img_sub.row(y))
                            .zip(var_sub.row(y))
                        {
                            let (vv, nn) = (v.value(), n.value());
                            *r = if vv.is_finite() && nn.is_finite() {
                                nn
                            } else {
                                0.0
                            };
                        }
                        true
                    });
                    spec.iter_mut()
                        .zip(&squared_spec)
                        .for_each(|(s, f)| *s *= *f);
                    blocks.rows(spec, work, (out_ny, out_nx), 0, |y, row| {
                        out_e
                            .row_mut(y)
                            .iter_mut()
                            .zip(row)
                            .for_each(|(o, v)| *o = P::from_value(*v));
                    });

                    if interior && all_valid {
                        let inv_norm = 1.0 / total_sq;
                        Zip::from(&mut out_f).and(&mut out_e).for_each(|f, e| {
                            *f = P::from_value(f.value() * inv_norm);
                            *e = P::from_value(e.value().max(0.0).sqrt() * inv_norm);
                        });
                    } else {
                        fft.forward_rows(spec, work, |y, row| {
                            let Some(y) = y.checked_sub(top).filter(|y| *y < img_sub.nrows())
                            else {
                                return false;
                            };
                            row[..left].fill(0.0);
                            row[left + img_sub.ncols()..].fill(0.0);
                            for ((r, v), n) in row[left..left + img_sub.ncols()]
                                .iter_mut()
                                .zip(img_sub.row(y))
                                .zip(var_sub.row(y))
                            {
                                *r = if v.value().is_finite() && n.value().is_finite() {
                                    1.0
                                } else {
                                    0.0
                                };
                            }
                            true
                        });
                        spec.iter_mut()
                            .zip(&squared_spec)
                            .for_each(|(s, f)| *s *= *f);
                        norm_buf.resize(out_ny * out_nx, 0.0f64);
                        blocks.rows(spec, work, (out_ny, out_nx), 0, |y, row| {
                            norm_buf[y * out_nx..(y + 1) * out_nx].copy_from_slice(row);
                        });
                        let img_tile = image
                            .slice(s![start[0]..start[0] + out_ny, start[1]..start[1] + out_nx]);
                        let var_tile = variance
                            .slice(s![start[0]..start[0] + out_ny, start[1]..start[1] + out_nx]);
                        for y in 0..out_ny {
                            let n_row = &norm_buf[y * out_nx..(y + 1) * out_nx];
                            for x in 0..out_nx {
                                let v = img_tile[[y, x]].value();
                                let n = var_tile[[y, x]].value();
                                let norm = if v.is_finite() && n.is_finite() {
                                    n_row[x]
                                } else {
                                    f64::NAN
                                };
                                out_f[[y, x]] = P::from_value(out_f[[y, x]].value() / norm);
                                out_e[[y, x]] =
                                    P::from_value(out_e[[y, x]].value().max(0.0).sqrt() / norm);
                            }
                        }
                    }
                },
            );
    }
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
