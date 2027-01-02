//! The proper image subtraction of Zackay, Ofek & Gal-Yam (2016, ApJ 830, 27),
//! known as ZOGY. Equation numbers are those of the paper.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use ndarray::{Array2, ArrayView2, ArrayView4, ArrayViewMut1, Zip, s};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

use crate::align::{Interpolation, Mapping};
use crate::blocks::Blocks;
use crate::decorrelate::{PROBE, check_kernel, compose, stamp};
use crate::fourier::{Fft2, Spectrum, Work};
use crate::pair::{SOURCE_SHARE, check_pair, median, median_slice};
use crate::subtract::fill_in_place;
use crate::system::Factor;
use crate::{Error, Exposure, Pixel};

/// The weakest a frequency may be in both PSFs, relative to their total, before the
/// filters leave it out. They do not raise it, so that this can be close to the
/// rounding errors, and the noise of the difference stays white.
const FLOOR: f64 = 1e-12;
/// How far the filters reach beyond twice the half-width of the PSFs. They leave
/// less than 1e-4 of a steady star, whatever is cut off there.
const BEYOND: usize = 8;
/// Parts of the image share their filters when the ratios of their noise differ
/// by less than this, which costs less than 0.1% of the depth.
const ALIKE: f64 = 0.1;
/// The pixels a side that give the flux at a position between them.
const AROUND: isize = 10;
/// Every so many pixels tell the usual noise of a part.
const SPARSE: usize = 7;
/// The least of its light that a source needs on pixels with a value for its flux
/// to be measured.
const COVERED: f64 = 0.5;
/// The same for a pixel to enter the fit of the calibration.
const FITTED: f64 = 0.95;
/// The error of the PSFs that the fit allows for, relative to the light.
const PSF_ERROR: f64 = 0.01;
/// Pixels count less in the fit the farther off they are, and not at all this many
/// times the usual scatter away.
const CLIP: f64 = 3.0;
const CLIPS: usize = 25;
/// The fit is repeated until the scale changes by less than this.
const SETTLED: f64 = 1e-5;
/// The fewest pixels to fit, and about the most.
const PIXELS: [usize; 2] = [50, 1_000_000];
/// A shift is fitted to the slopes of the image, again until it changes by less
/// than this many pixels.
const STEADY: f64 = 0.02;
const ROUNDS: usize = 8;
/// The farthest that images may be apart, in pixels.
const APART: f64 = 3.0;

/// How a reference compares with a science image on the same pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Calibration {
    /// Science counts per reference count.
    pub scale: f64,
    /// The sky of the science image above that of the scaled reference.
    pub background: f64,
    /// `[y, x]` in the reference of a source, from where the science image has it.
    pub shift: [f64; 2],
}

/// How to subtract with ZOGY.
#[derive(Debug, Clone, Copy)]
pub struct Zogy<'a> {
    /// `None` fits it to the sources that both images have, without those that
    /// changed.
    pub calibration: Option<Calibration>,
    /// The error of the position of a star in each image, in pixels along each
    /// axis, for the corrected score.
    pub position_error: f64,
    /// About how many pixels a side the parts of the image have that get their own
    /// PSFs and noise.
    pub part: usize,
    /// PSFs of the science image and the reference that vary, instead of those of
    /// the exposures: `[row, column, y, x]`, with a stamp for the centre of each
    /// of rows by columns equal parts of that image.
    pub psfs: [Option<ArrayView4<'a, f64>>; 2],
}

impl Default for Zogy<'_> {
    fn default() -> Self {
        Zogy {
            calibration: None,
            position_error: 0.03,
            part: 512,
            psfs: [None; 2],
        }
    }
}

/// The proper difference of a pair, on the pixels and the flux scale of the
/// science image.
///
/// All images are NaN in a border half as wide as the PSF.
pub struct ZogyDifference<P = f64> {
    /// The paper's `D` over its zero point `F_D`, so that it is in science counts.
    /// The noise is independent from pixel to pixel, and sources have the PSF that
    /// [`psf`](Self::psf) gives. NaN where either image has no value.
    pub image: Array2<P>,
    pub variance: Array2<P>,
    /// The science image filtered as it is in the difference.
    pub science: Array2<P>,
    /// The flux of a point source at each pixel (eq. 41); NaN where most of its
    /// light would be on pixels without a value.
    pub flux: Array2<P>,
    /// Its error from the variance images, which includes the noise of the sources
    /// (eq. 43).
    pub error: Array2<P>,
    /// The paper's `S_corr` (eq. 25): the flux in units of its error with that of
    /// the stars' positions. The image in which to look for transients.
    pub corrected_score: Array2<P>,
    /// How much of the light of a source at each pixel would be on pixels with a
    /// value in both images. Its flux is low by up to the rest.
    pub covered: Array2<f32>,
    pub calibration: Calibration,
    /// The number of pixels that entered the fit of the calibration.
    pub fitted: usize,
    /// The number left out of it as they differ too much.
    pub changed: usize,
    blocks: Blocks,
    parts: Vec<Option<Part>>,
}

/// What the difference is made with in one part of the image.
struct Part {
    /// What each image is convolved with.
    kernels: [Array2<f64>; 2],
    sigmas: [f64; 2],
    /// The paper's `F_S`.
    information: f64,
}

impl<P: Pixel> ZogyDifference<P> {
    /// The paper's `S` (eq. 12), whose variance is `F_S` in blank sky.
    pub fn score(&self) -> Array2<P> {
        Zip::indexed(&self.flux).par_map_collect(|(y, x), flux| {
            let part = &self.parts[self.blocks.part_of([y, x])];
            let information = part.as_ref().map_or(f64::NAN, |part| part.information);
            P::from_value(flux.value() * information)
        })
    }

    /// The flux and its error at a position `[y, x]` between the pixels; `None`
    /// where the nearest pixel has no flux.
    pub fn flux_at(&self, position: [f64; 2]) -> Option<(f64, f64)> {
        let (ny, nx) = self.flux.dim();
        let pixel = |i: usize, n: usize| {
            let nearest = position[i].round();
            (nearest >= 0.0 && nearest < n as f64).then_some(nearest as usize)
        };
        let nearest = [pixel(0, ny)?, pixel(1, nx)?];
        let error = self.error[nearest].value();
        // The few pixels around it without a flux are filled.
        let first = position.map(|v| v.floor() as isize - (AROUND / 2 - 1));
        let mut around = Array2::from_shape_fn((AROUND as usize, AROUND as usize), |(y, x)| {
            let at = [first[0] + y as isize, first[1] + x as isize];
            let inside = [
                at[0].clamp(0, ny as isize - 1),
                at[1].clamp(0, nx as isize - 1),
            ];
            self.flux[inside.map(|v| v as usize)].value()
        });
        fill_in_place(&mut around, AROUND as usize);
        let weights = [0, 1].map(|i| peak_weights(position[i] - first[i] as f64));
        let flux = around
            .indexed_iter()
            .map(|((y, x), v)| weights[0][y] * weights[1][x] * v)
            .sum();
        error.is_finite().then_some((flux, error))
    }

    /// The PSF in the difference, near a position, of a source whose PSF in the
    /// science image is `psf`, on stamps of the same size: the paper's `P_D`
    /// (eq. 14).
    pub fn psf(&self, psf: ArrayView2<f64>, position: [f64; 2]) -> Result<Array2<f64>, Error> {
        let (ny, nx) = self.flux.dim();
        check_kernel(psf, [ny, nx])?;
        let [kernel, _] = &self.part(position)?.kernels;
        let around = kernel.nrows() / 2;
        let all = compose(kernel.view(), psf);
        let rows = around..around + psf.nrows();
        Ok(all.slice(s![rows, around..around + psf.ncols()]).to_owned())
    }

    /// How much of the variance of a flux measured in the difference near a
    /// position comes from the noise of the reference. `psf` is that of a source in
    /// the difference.
    pub fn reference_share(&self, psf: ArrayView2<f64>, position: [f64; 2]) -> Result<f64, Error> {
        let part = self.part(position)?;
        let turned = psf.slice(s![..;-1, ..;-1]);
        let [science, reference] = [0, 1].map(|i| {
            let seen = compose(part.kernels[i].view(), turned);
            part.sigmas[i].powi(2) * seen.iter().map(|v| v * v).sum::<f64>()
        });
        Ok(reference / (science + reference))
    }

    fn part(&self, position: [f64; 2]) -> Result<&Part, Error> {
        let (ny, nx) = self.flux.dim();
        let pixel = |c: f64, n: usize| (c.round().max(0.0) as usize).min(n - 1);
        let part = self
            .blocks
            .part_of([pixel(position[0], ny), pixel(position[1], nx)]);
        self.parts[part].as_ref().ok_or_else(|| {
            let [y, x] = position;
            Error::Model(format!("the images have no values around {y:.0}, {x:.0}"))
        })
    }
}

/// Subtracts a reference from a science image with ZOGY, the best way there is
/// statistically when the PSFs of both are known.
///
/// The reference is brought to the science pixels as in
/// [`subtract_pair`](crate::subtract_pair). Nothing makes up for errors of the
/// PSFs: when they are 5% too wide, bright sources keep about 5% of their light.
/// The noise is that of the variance images; `sky_sigma` is not used, and
/// `sources` only for the fit of the calibration.
pub fn subtract_zogy<P: Pixel>(
    settings: &Zogy,
    science: &Exposure<P>,
    reference: &Exposure<P>,
    to_reference: Option<&Mapping>,
    interpolation: Interpolation,
) -> Result<ZogyDifference<P>, Error> {
    check_pair(science, reference, to_reference)?;
    let error = settings.position_error;
    if !(error.is_finite() && error >= 0.0) {
        return Err(Error::Model(format!(
            "ZOGY takes a position error of zero or more, not {error}"
        )));
    }
    let shape = science.image.dim();
    let stars = Stars::new(settings, science, reference, to_reference, interpolation)?;
    let half = stars.half_width();
    let (image, variance, sources) = match to_reference {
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
    let mut pair = Registered::new(
        [science.image.to_owned(), image],
        [science.variance.to_owned(), variance],
        half,
    );
    let reach = 2 * half + BEYOND;
    let blocks = Blocks::tiles([shape.0, shape.1], reach, settings.part.max(1));
    let probe = Fft2::new([(4 * reach).next_power_of_two().max(PROBE); 2]);
    let (calibration, fitted, changed) = match settings.calibration {
        Some(calibration) => (calibration, 0, 0),
        None => {
            let sources = &sources & &science.sources;
            pair.calibrate(&stars, sources.view(), &blocks, &probe)?
        }
    };
    drop(sources);
    calibration.check()?;
    pair.fill_alike(&calibration, stars.mismatch(), half);

    // The noise in each part, and the logarithm of its ratio in steps.
    let noise = blocks.parts().into_par_iter().map(|(start, size)| {
        let sigmas = pair.noise(start, size)?;
        let ratio = (calibration.scale * sigmas[1] / sigmas[0]).ln() / ALIKE;
        Some((sigmas, ratio.round() as i32))
    });
    let noise: Vec<Option<([f64; 2], i32)>> = noise.collect();
    let filters = |ratio: i32, start, size| -> Result<Filters, Error> {
        let ratio = (f64::from(ratio) * ALIKE).exp();
        let psfs = stars.at(start, size);
        Filters::new([&probe, &blocks.fft], &psfs, ratio, &calibration, reach)
    };
    let mut shared = BTreeMap::new();
    if stars.are_uniform() {
        for (_, ratio) in noise.iter().flatten() {
            if !shared.contains_key(ratio) {
                shared.insert(*ratio, filters(*ratio, [0, 0], shape)?);
            }
        }
    }

    let mut images: [Array2<P>; 6] = [0, 1, 2, 3, 4, 5]
        .into_par_iter()
        .map(|_| Array2::from_elem(shape, P::from_value(f64::NAN)))
        .collect::<Vec<_>>()
        .try_into()
        .ok()
        .expect("six output images");
    let mut covered = Array2::<f32>::zeros(shape);
    let [image, variance, seen, flux, error, score] = images.each_mut().map(|v| blocks.cut(v));
    let tiles = (image, variance, seen, flux, error, score);
    let tiles = tiles.into_par_iter().zip(blocks.cut(&mut covered));
    let parts = tiles.zip(&noise).map_init(
        || (Bench::new(&blocks), Vec::new(), [Vec::new(), Vec::new()]),
        |(bench, noise_buf, light_buf), ((images, (start, mut covered)), noise)| {
            let ((_, mut image), (_, mut variance), (_, mut seen), flux, error, score) = images;
            let ((_, mut flux), (_, mut error), (_, mut score)) = (flux, error, score);
            let Some((sigmas, ratio)) = *noise else {
                return Ok(None);
            };
            let size = covered.dim();
            let own;
            let filters = match shared.get(&ratio) {
                Some(filters) => filters,
                None => {
                    own = filters(ratio, start, size)?;
                    &own
                }
            };
            for (slot, image) in pair.images.iter().chain(&pair.variances).enumerate() {
                bench.load(slot, image.view(), start);
            }
            let [science, reference] = &filters.difference;
            bench.rows(&[(0, science)], size, 0, |y, row| {
                write(seen.row_mut(y), row)
            });
            bench.rows(&[(0, science), (1, reference)], size, 0, |y, row| {
                write(image.row_mut(y), row);
            });
            let [science, reference] = &filters.difference_squares;
            bench.rows(&[(2, science), (3, reference)], size, 0, |y, row| {
                write(variance.row_mut(y), row);
            });
            let [science, reference] = &filters.flux_squares;
            noise_buf.resize(size.0 * size.1, 0.0);
            bench.rows(&[(2, science), (3, reference)], size, 0, |y, row| {
                noise_buf[y * size.1..(y + 1) * size.1].copy_from_slice(row);
            });
            // With a pixel more on each side, for the slopes.
            let stride = size.1 + 2;
            for (i, buf) in light_buf.iter_mut().enumerate() {
                buf.resize((size.0 + 2) * stride, 0.0);
                bench.rows(&[(i, &filters.flux[i])], size, 1, |y, row| {
                    buf[y * stride..(y + 1) * stride].copy_from_slice(row);
                });
            }
            if pair.is_whole(start, size, half) {
                covered.fill(1.0);
            } else {
                bench.load(0, pair.valid.view(), start);
                bench.rows(&[(0, &filters.cover)], size, 0, |y, row| {
                    write(covered.row_mut(y), row);
                });
            }

            let nothing = P::from_value(f64::NAN);
            let moved = settings.position_error.powi(2);
            for y in 0..size.0 {
                let place_y = start[0] + y;
                let inside_y = place_y >= half && place_y + half < shape.0;
                for x in 0..size.1 {
                    let at = [y, x];
                    let place = [place_y, start[1] + x];
                    let share = covered[at].clamp(0.0, 1.0);
                    covered[at] = share;
                    let inside = inside_y && place[1] >= half && place[1] + half < shape.1;
                    if !inside || pair.valid[place] == 0.0 {
                        image[at] = nothing;
                        seen[at] = nothing;
                    }
                    if !inside || f64::from(share) < COVERED {
                        if !inside {
                            variance[at] = nothing;
                        }
                        continue;
                    }
                    let idx = (y + 1) * stride + (x + 1);
                    let value = light_buf[0][idx] + light_buf[1][idx];
                    let s0y = (light_buf[0][idx + stride] - light_buf[0][idx - stride]) * 0.5;
                    let s0x = (light_buf[0][idx + 1] - light_buf[0][idx - 1]) * 0.5;
                    let s1y = (light_buf[1][idx + stride] - light_buf[1][idx - stride]) * 0.5;
                    let s1x = (light_buf[1][idx + 1] - light_buf[1][idx - 1]) * 0.5;
                    let slopes = s0y * s0y + s0x * s0x + s1y * s1y + s1x * s1x;
                    let noise = noise_buf[y * size.1 + x];
                    if noise > 0.0 {
                        flux[at] = P::from_value(value);
                        error[at] = P::from_value(noise.sqrt());
                        score[at] = P::from_value(value / (noise + moved * slopes).sqrt());
                    }
                }
            }
            Ok(Some(Part {
                kernels: filters.kernels.clone(),
                sigmas,
                information: filters.information / sigmas[0].powi(2),
            }))
        },
    );
    let parts = parts.collect::<Result<Vec<_>, Error>>()?;
    let [image, variance, science, flux, error, corrected_score] = images;
    Ok(ZogyDifference {
        image,
        variance,
        science,
        flux,
        error,
        corrected_score,
        covered,
        calibration,
        fitted,
        changed,
        blocks,
        parts,
    })
}

impl Calibration {
    fn check(&self) -> Result<(), Error> {
        let near = self.shift.iter().all(|v| v.abs() <= APART);
        if self.scale > 0.0 && self.scale.is_finite() && self.background.is_finite() && near {
            return Ok(());
        }
        Err(Error::Model(format!(
            "ZOGY takes a flux scale above zero and images within {APART} pixels, not {self:?}"
        )))
    }
}

fn write<P: Pixel>(mut to: ArrayViewMut1<P>, row: &[f64]) {
    for (to, v) in to.iter_mut().zip(row) {
        *to = P::from_value(*v);
    }
}

/// The weights of the pixels of a row for its value at `position`.
///
/// They follow a peak with a sigma of 1.4 pixels or more to 0.04% of its height, where
/// Lanczos's three lobes are up to 0.8% too high.
fn peak_weights(position: f64) -> [f64; AROUND as usize] {
    let weights: [f64; AROUND as usize] = std::array::from_fn(|i| {
        let past = position - i as f64;
        let turn = PI * past;
        let sinc = if turn.abs() < 1e-9 {
            1.0
        } else {
            turn.sin() / turn
        };
        let inside = 1.0 - (2.0 * past / AROUND as f64).powi(2);
        sinc * (5.0 * inside.max(0.0).sqrt()).exp()
    });
    let sum: f64 = weights.iter().sum();
    weights.map(|v| v / sum)
}

/// The transforms of one block of a few images, and room for what is made of them.
struct Bench<'a> {
    blocks: &'a Blocks,
    work: Work,
    spectra: [Spectrum; 4],
    sum: Spectrum,
}

impl<'a> Bench<'a> {
    fn new(blocks: &'a Blocks) -> Self {
        Bench {
            work: blocks.fft.work(),
            blocks,
            spectra: [const { Vec::new() }; 4],
            sum: Vec::new(),
        }
    }

    fn load<P: Pixel>(&mut self, slot: usize, image: ArrayView2<P>, start: [usize; 2]) {
        let spectrum = &mut self.spectra[slot];
        if !self.blocks.block(image, start, spectrum, &mut self.work) {
            let fft = &self.blocks.fft;
            spectrum.clear();
            spectrum.resize(fft.n0 * (fft.n1 / 2 + 1), Complex64::ZERO);
        }
    }

    /// Hands over the rows of the sum of some of the images, each convolved with
    /// the filter beside it.
    fn rows(
        &mut self,
        terms: &[(usize, &Spectrum)],
        size: (usize, usize),
        margin: usize,
        take: impl FnMut(usize, &[f64]),
    ) {
        self.sum.clear();
        for (slot, filter) in terms {
            let products = self.spectra[*slot].iter().zip(*filter).map(|(v, f)| v * f);
            if self.sum.is_empty() {
                self.sum.extend(products);
            } else {
                self.sum.iter_mut().zip(products).for_each(|(s, v)| *s += v);
            }
        }
        self.blocks
            .rows(&mut self.sum, &mut self.work, size, margin, take);
    }
}

/// The PSFs of both images on the pixels of the science image.
struct Stars<'a> {
    fixed: [ArrayView2<'a, f64>; 2],
    varying: [Option<ArrayView4<'a, f64>>; 2],
    shapes: [(usize, usize); 2],
    to_reference: Option<&'a Mapping>,
    interpolation: Interpolation,
}

impl<'a> Stars<'a> {
    fn new<P: Pixel>(
        settings: &'a Zogy,
        science: &'a Exposure<P>,
        reference: &'a Exposure<P>,
        to_reference: Option<&'a Mapping>,
        interpolation: Interpolation,
    ) -> Result<Self, Error> {
        let shapes = [science.image.dim(), reference.image.dim()];
        let varying = settings.psfs.each_ref();
        let varying = varying.map(|stamps| stamps.as_ref().map(|v| v.view()));
        let fixed = [science.psf.view(), reference.psf.view()];
        for (varying, psf) in varying.iter().zip(fixed) {
            let psf = match varying {
                Some(stamps) if stamps.is_empty() => {
                    return Err(Error::Model("PSFs that vary take at least one".into()));
                }
                Some(stamps) => stamps.slice_move(s![0, 0, .., ..]),
                None => psf,
            };
            check_kernel(psf, [shapes[0].0, shapes[0].1])?;
        }
        Ok(Stars {
            fixed,
            varying,
            shapes,
            to_reference,
            interpolation,
        })
    }

    fn are_uniform(&self) -> bool {
        self.varying.iter().all(Option::is_none)
    }

    fn half_width(&self) -> usize {
        let sides = (0..2).flat_map(|i| {
            let (ny, nx) = match &self.varying[i] {
                Some(stamps) => (stamps.dim().2, stamps.dim().3),
                None => self.fixed[i].dim(),
            };
            [ny / 2, nx / 2]
        });
        sides.max().unwrap_or(0)
    }

    /// How much a star's brightest pixel differs between images in which it has the
    /// same flux, relative to the lower one.
    fn mismatch(&self) -> f64 {
        let peak = |psf: &Array2<f64>| psf[[psf.nrows() / 2, psf.ncols() / 2]];
        let [a, b] = self.at([0, 0], self.shapes[0]).each_ref().map(peak);
        (a - b).abs() / a.min(b)
    }

    /// Those in a part of the science image, of unit sum.
    fn at(&self, start: [usize; 2], size: (usize, usize)) -> [Array2<f64>; 2] {
        [0, 1].map(|i| {
            let map = self.to_reference.filter(|_| i == 1);
            let middle = [
                start[0] as f64 + (size.0 as f64 - 1.0) / 2.0,
                start[1] as f64 + (size.1 as f64 - 1.0) / 2.0,
            ];
            let there = map.map_or(middle, |map| map.at(middle));
            let psf = match self.varying[i] {
                Some(stamps) => between_stamps(stamps, self.shapes[i], there),
                None => self.fixed[i].as_standard_layout().into_owned(),
            };
            match map {
                Some(map) => {
                    let part = [start[0]..start[0] + size.0, start[1]..start[1] + size.1];
                    map.psf_after_resampling(psf.view(), part, self.interpolation)
                }
                None => {
                    let sum = psf.sum();
                    psf / sum
                }
            }
        })
    }
}

/// The PSF at a position of an image, from those at the centres of its parts.
fn between_stamps(
    stamps: ArrayView4<f64>,
    shape: (usize, usize),
    position: [f64; 2],
) -> Array2<f64> {
    let (rows, columns, ny, nx) = stamps.dim();
    let place = |c: f64, n: usize, parts: usize| {
        let at = (c + 0.5) * parts as f64 / n as f64 - 0.5;
        let at = at.clamp(0.0, parts as f64 - 1.0);
        let first = at as usize;
        let next = (first + 1).min(parts - 1);
        let past = at - first as f64;
        [(first, 1.0 - past), (next, past)]
    };
    let mut psf = Array2::zeros((ny, nx));
    for (row, along_y) in place(position[0], shape.0, rows) {
        for (column, along_x) in place(position[1], shape.1, columns) {
            psf.scaled_add(along_y * along_x, &stamps.slice(s![row, column, .., ..]));
        }
    }
    psf
}

/// Spatial ZOGY filters computed on the probe grid before transforming to tile spectra.
pub(crate) struct SpatialFilters {
    pub(crate) kernels: [Array2<f64>; 2],
    pub(crate) flux: [Array2<f64>; 2],
    pub(crate) cover: Array2<f64>,
    pub(crate) information: f64,
}

#[cfg(feature = "cuda")]
pub(crate) struct ZogyTilePlan {
    pub(crate) start: [usize; 2],
    pub(crate) size: (usize, usize),
    pub(crate) filter_idx: Option<usize>,
    pub(crate) is_whole: bool,
}

#[cfg(feature = "cuda")]
pub(crate) struct ZogyPrepared {
    pub(crate) shape: (usize, usize),
    pub(crate) half: usize,
    pub(crate) blocks: Blocks,
    pub(crate) science: Array2<f32>,
    pub(crate) reference: Array2<f32>,
    pub(crate) science_var: Array2<f32>,
    pub(crate) reference_var: Array2<f32>,
    pub(crate) valid: Array2<f32>,
    pub(crate) position_error: f64,
    pub(crate) covered_min: f64,
    pub(crate) filters: Vec<SpatialFilters>,
    pub(crate) tiles: Vec<ZogyTilePlan>,
    parts: Vec<Option<Part>>,
    calibration: Calibration,
    fitted: usize,
    changed: usize,
}

#[cfg(feature = "cuda")]
pub(crate) fn prepare_zogy(
    settings: &Zogy,
    science: &Exposure<f32>,
    reference: &Exposure<f32>,
    to_reference: Option<&Mapping>,
    interpolation: Interpolation,
) -> Result<ZogyPrepared, Error> {
    check_pair(science, reference, to_reference)?;
    let error = settings.position_error;
    if !(error.is_finite() && error >= 0.0) {
        return Err(Error::Model(format!(
            "ZOGY takes a position error of zero or more, not {error}"
        )));
    }
    let shape = science.image.dim();
    let stars = Stars::new(settings, science, reference, to_reference, interpolation)?;
    let half = stars.half_width();
    let (image, variance, sources) = match to_reference {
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
    let mut pair = Registered::new(
        [science.image.to_owned(), image],
        [science.variance.to_owned(), variance],
        half,
    );
    let reach = 2 * half + BEYOND;
    let blocks = Blocks::tiles([shape.0, shape.1], reach, settings.part.max(1));
    let probe = Fft2::new([(4 * reach).next_power_of_two().max(PROBE); 2]);
    let (calibration, fitted, changed) = match settings.calibration {
        Some(calibration) => (calibration, 0, 0),
        None => {
            let sources = &sources & &science.sources;
            pair.calibrate(&stars, sources.view(), &blocks, &probe)?
        }
    };
    drop(sources);
    calibration.check()?;
    pair.fill_alike(&calibration, stars.mismatch(), half);

    let tile_rects = blocks.parts();
    let noise: Vec<Option<([f64; 2], i32)>> = tile_rects
        .par_iter()
        .map(|&(start, size)| {
            let sigmas = pair.noise(start, size)?;
            let ratio = (calibration.scale * sigmas[1] / sigmas[0]).ln() / ALIKE;
            Some((sigmas, ratio.round() as i32))
        })
        .collect();

    let make_spatial = |ratio: i32, start, size| -> Result<SpatialFilters, Error> {
        let ratio = (f64::from(ratio) * ALIKE).exp();
        let psfs = stars.at(start, size);
        Filters::spatial(&probe, &psfs, ratio, &calibration, reach)
    };

    let mut filters = Vec::new();
    let mut ratio_to_idx: BTreeMap<i32, usize> = BTreeMap::new();
    let mut tiles = Vec::with_capacity(tile_rects.len());
    let mut parts = Vec::with_capacity(tile_rects.len());

    if stars.are_uniform() {
        for &(start, size) in &tile_rects {
            let i = tiles.len();
            let Some((sigmas, ratio)) = noise[i] else {
                tiles.push(ZogyTilePlan {
                    start,
                    size,
                    filter_idx: None,
                    is_whole: true,
                });
                parts.push(None);
                continue;
            };
            let idx = match ratio_to_idx.get(&ratio) {
                Some(&idx) => idx,
                None => {
                    let f = make_spatial(ratio, [0, 0], shape)?;
                    let idx = filters.len();
                    filters.push(f);
                    ratio_to_idx.insert(ratio, idx);
                    idx
                }
            };
            let f = &filters[idx];
            tiles.push(ZogyTilePlan {
                start,
                size,
                filter_idx: Some(idx),
                is_whole: pair.is_whole(start, size, half),
            });
            parts.push(Some(Part {
                kernels: f.kernels.clone(),
                sigmas,
                information: f.information / sigmas[0].powi(2),
            }));
        }
    } else {
        let built: Vec<Option<SpatialFilters>> = tile_rects
            .par_iter()
            .zip(&noise)
            .map(|(&(start, size), n)| {
                let Some((_, ratio)) = *n else {
                    return Ok(None);
                };
                Ok(Some(make_spatial(ratio, start, size)?))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        for ((&(start, size), n), spatial) in tile_rects.iter().zip(&noise).zip(built) {
            match (n, spatial) {
                (Some((sigmas, _)), Some(f)) => {
                    let idx = filters.len();
                    parts.push(Some(Part {
                        kernels: f.kernels.clone(),
                        sigmas: *sigmas,
                        information: f.information / sigmas[0].powi(2),
                    }));
                    filters.push(f);
                    tiles.push(ZogyTilePlan {
                        start,
                        size,
                        filter_idx: Some(idx),
                        is_whole: pair.is_whole(start, size, half),
                    });
                }
                _ => {
                    tiles.push(ZogyTilePlan {
                        start,
                        size,
                        filter_idx: None,
                        is_whole: true,
                    });
                    parts.push(None);
                }
            }
        }
    }

    let [sci_img, ref_img] = pair.images;
    let [sci_var, ref_var] = pair.variances;
    Ok(ZogyPrepared {
        shape,
        half,
        blocks,
        science: sci_img,
        reference: ref_img,
        science_var: sci_var,
        reference_var: ref_var,
        valid: pair.valid,
        position_error: settings.position_error,
        covered_min: COVERED,
        filters,
        tiles,
        parts,
        calibration,
        fitted,
        changed,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_zogy(
    prepared: ZogyPrepared,
    image: Array2<f32>,
    variance: Array2<f32>,
    science: Array2<f32>,
    flux: Array2<f32>,
    error: Array2<f32>,
    corrected_score: Array2<f32>,
    covered: Array2<f32>,
) -> ZogyDifference<f32> {
    ZogyDifference {
        image,
        variance,
        science,
        flux,
        error,
        corrected_score,
        covered,
        calibration: prepared.calibration,
        fitted: prepared.fitted,
        changed: prepared.changed,
        blocks: prepared.blocks,
        parts: prepared.parts,
    }
}

/// What the images of a part are convolved with, as transforms. Those of the
/// reference are negative.
struct Filters {
    /// For `D` in science counts.
    difference: [Spectrum; 2],
    /// For the flux: the paper's `k_n` and `k_r` (eqs. 28 and 29) over `F_S`.
    flux: [Spectrum; 2],
    /// The squares of both, for the variances.
    difference_squares: [Spectrum; 2],
    flux_squares: [Spectrum; 2],
    /// How the light behind the flux of a source is spread over the pixels.
    cover: Spectrum,
    /// Those of `difference` as stamps.
    kernels: [Array2<f64>; 2],
    /// The paper's `F_S` (eq. 42) when the noise of the science image is one.
    information: f64,
}

impl Filters {
    /// Builds the spatial ZOGY kernels on `probe`, truncated at `reach`.
    fn spatial(
        probe: &Fft2,
        psfs: &[Array2<f64>; 2],
        ratio: f64,
        calibration: &Calibration,
        reach: usize,
    ) -> Result<SpatialFilters, Error> {
        for psf in psfs {
            check_kernel(psf.view(), [probe.n0, probe.n1])?;
        }
        let [n, r] = psfs.each_ref().map(|psf| probe.kernel(psf.view()));
        let power = |i: usize| {
            let floor = FLOOR * (1.0 + ratio);
            r[i].norm_sqr() + ratio * ratio * n[i].norm_sqr() + floor * floor
        };
        let top = power(0).sqrt();
        let scale = -calibration.scale;
        let phase = Phase::new(probe, calibration.shift);
        let taper: Vec<f64> = (0..=2 * reach)
            .map(|i| {
                let past = 2.0 * i.abs_diff(reach) as f64 - reach as f64;
                let turn = past.max(0.0) / (reach + 2) as f64;
                (FRAC_PI_2 * turn).cos().powi(2)
            })
            .collect();
        let kernel = |value: &(dyn Fn(usize, Complex64) -> Complex64 + Sync)| {
            let grid = probe.inverse(|c, out| {
                for (y, out) in out.iter_mut().enumerate() {
                    *out = value(c * probe.n0 + y, phase.at(y, c));
                }
            });
            let mut kernel = stamp(&grid, 2 * reach + 1);
            for ((y, x), v) in kernel.indexed_iter_mut() {
                *v *= taper[y] * taper[x];
            }
            kernel
        };
        let kernels = [
            kernel(&|i, _| r[i] * (top / power(i).sqrt())),
            kernel(&|i, phase| n[i] * phase * (scale * top / power(i).sqrt())),
        ];
        let mut flux = [
            kernel(&|i, _| n[i].conj() * (r[i].norm_sqr() / power(i))),
            kernel(&|i, phase| r[i].conj() * phase * (scale * n[i].norm_sqr() / power(i))),
        ];
        // From the filters as they are cut, so that fluxes are exact.
        let (up, left) = (psfs[0].nrows() / 2, psfs[0].ncols() / 2);
        let turned = psfs[0].slice(s![..;-1, ..;-1]);
        let rows = reach - up..=reach + up;
        let mut cover = &flux[0].slice(s![rows, reach - left..=reach + left]) * &turned;
        let information = cover.sum();
        cover /= information;
        flux.iter_mut().for_each(|kernel| *kernel /= information);
        Ok(SpatialFilters {
            kernels,
            flux,
            cover,
            information,
        })
    }

    /// The `ratio` is that of the noise of the scaled reference to that of the
    /// science image. The filters are made on the grid of `probe` for that of `fft`,
    /// and end `reach` pixels from their centre.
    fn new(
        [probe, fft]: [&Fft2; 2],
        psfs: &[Array2<f64>; 2],
        ratio: f64,
        calibration: &Calibration,
        reach: usize,
    ) -> Result<Self, Error> {
        let SpatialFilters {
            kernels,
            flux,
            cover,
            information,
        } = Filters::spatial(probe, psfs, ratio, calibration, reach)?;
        let spectrum = |kernel: &Array2<f64>| fft.kernel(kernel.view());
        let squares = |kernel: &Array2<f64>| spectrum(&kernel.mapv(|v| v * v));
        Ok(Filters {
            difference: kernels.each_ref().map(spectrum),
            flux: flux.each_ref().map(spectrum),
            difference_squares: kernels.each_ref().map(squares),
            flux_squares: flux.each_ref().map(squares),
            cover: spectrum(&cover),
            kernels,
            information,
        })
    }
}

/// What the transform of an image is multiplied with to read it `shift` pixels
/// further on.
struct Phase {
    rows: Vec<Complex64>,
    columns: Vec<Complex64>,
}

impl Phase {
    fn new(fft: &Fft2, shift: [f64; 2]) -> Self {
        let turns = |n: usize, shift: f64| {
            let turn = move |k: usize| {
                if 2 * k == n {
                    return (PI * shift).cos().into();
                }
                let frequency = k as f64 / n as f64;
                let frequency = frequency - frequency.round();
                Complex64::from_polar(1.0, TAU * frequency * shift)
            };
            (0..n).map(turn).collect()
        };
        Phase {
            rows: turns(fft.n0, shift[0]),
            columns: turns(fft.n1, shift[1]),
        }
    }

    fn at(&self, y: usize, x: usize) -> Complex64 {
        self.rows[y] * self.columns[x]
    }
}

/// Both images on the pixels of the science image, with values in the pixels that
/// they miss.
struct Registered<P> {
    images: [Array2<P>; 2],
    variances: [Array2<P>; 2],
    missing: [Array2<bool>; 2],
    /// One where both images have a value, zero elsewhere.
    valid: Array2<f32>,
}

impl<P: Pixel> Registered<P> {
    /// A pixel without a variance gets that of the pixels around it.
    fn new(mut images: [Array2<P>; 2], mut variances: [Array2<P>; 2], depth: usize) -> Self {
        for variance in &mut variances {
            fill_in_place(variance, depth);
        }
        let missing = images.each_mut().map(|image| fill_in_place(image, depth));
        let valid = Zip::from(&missing[0])
            .and(&missing[1])
            .par_map_collect(|a, b| f32::from(u8::from(!a && !b)));
        Registered {
            images,
            variances,
            missing,
            valid,
        }
    }

    /// Whether a part of the image and the pixels up to `margin` around it all have
    /// values.
    fn is_whole(&self, start: [usize; 2], (ny, nx): (usize, usize), margin: usize) -> bool {
        let shape = self.valid.dim();
        let [Some(top), Some(left)] = start.map(|v| v.checked_sub(margin)) else {
            return false;
        };
        let (bottom, right) = (start[0] + ny + margin, start[1] + nx + margin);
        bottom <= shape.0
            && right <= shape.1
            && self
                .valid
                .slice(s![top..bottom, left..right])
                .iter()
                .all(|v| *v > 0.0)
    }

    /// The usual noise of a pixel of each image in a part; `None` where one has no
    /// values.
    fn noise(&self, [y, x]: [usize; 2], (ny, nx): (usize, usize)) -> Option<[f64; 2]> {
        let part = s![y..y + ny, x..x + nx];
        let valid = self.valid.slice(part);
        let usual = |variance: &Array2<P>| {
            let pixels = variance.slice(part).into_iter().zip(valid);
            let used = pixels.step_by(SPARSE).filter(|(_, valid)| **valid > 0.0);
            let positive = used.map(|(v, _)| v.value()).filter(|v| *v > 0.0);
            let mut values: Vec<f64> = positive.collect();
            median(&mut values).map(f64::sqrt)
        };
        Some([usual(&self.variances[0])?, usual(&self.variances[1])?])
    }

    /// Takes the background from the science image, and gives pixels that one image
    /// misses what the other has there and what differs beside them, so that most of
    /// a steady star still cancels.
    ///
    /// The variance there counts how uncertain that is: how much the pixels beside
    /// one scatter, and the `mismatch` of the PSFs times the light.
    fn fill_alike(&mut self, calibration: &Calibration, mismatch: f64, depth: usize) {
        let Calibration {
            scale, background, ..
        } = *calibration;
        let [science, reference] = &mut self.images;
        science.par_mapv_inplace(|v| P::from_value(v.value() - background));
        if self.valid.iter().all(|v| *v > 0.0) {
            return;
        }
        let mut apart = Zip::from(&*science)
            .and(&*reference)
            .and(&self.valid)
            .par_map_collect(|a, b, valid| {
                let apart = a.value() - scale * b.value();
                P::from_value(if *valid > 0.0 { apart } else { f64::NAN })
            });
        fill_in_place(&mut apart, depth);
        let (ny, nx) = apart.dim();
        let [of_science, of_reference] = &mut self.variances;
        for ((y, x), _) in self.valid.indexed_iter().filter(|(_, v)| **v == 0.0) {
            let at = [y, x];
            let (mut sum, mut sum2, mut count) = (0.0, 0.0, 0usize);
            for yy in y.saturating_sub(1)..(y + 2).min(ny) {
                for xx in x.saturating_sub(1)..(x + 2).min(nx) {
                    let v = apart[[yy, xx]].value();
                    sum += v;
                    sum2 += v * v;
                    count += 1;
                }
            }
            let mean = sum / count as f64;
            let spread = (sum2 / count as f64 - mean * mean).max(0.0);
            let known = if self.missing[1][at] {
                let light = science[at].value();
                reference[at] = P::from_value((light - apart[at].value()) / scale);
                light
            } else {
                let light = scale * reference[at].value();
                science[at] = P::from_value(light + apart[at].value());
                light
            };
            let doubt = spread + (mismatch * known).powi(2);
            let noise = [of_science[at].value(), of_reference[at].value()];
            if self.missing[0][at] {
                let more = doubt - scale * scale * noise[1];
                of_science[at] = P::from_value(noise[0].max(more));
            } else {
                let more = (doubt - noise[0]) / (scale * scale);
                of_reference[at] = P::from_value(noise[1].max(more));
            }
        }
    }

    /// The calibration that fits the `sources` best, the number of pixels that it
    /// comes from, and the number that differ too much.
    ///
    /// Each image is convolved with the other's PSF, which leaves the scale, the
    /// background and, to first order, the shift as linear unknowns.
    fn calibrate(
        &self,
        stars: &Stars,
        sources: ArrayView2<bool>,
        blocks: &Blocks,
        probe: &Fft2,
    ) -> Result<(Calibration, usize, usize), Error> {
        let count = sources.iter().filter(|source| **source).count();
        let every = count.div_ceil(PIXELS[1]).max(1);
        let half = stars.half_width();
        let (ny, nx) = sources.dim();

        // Precompute shift-independent PSF transforms and tile spectra / science convolutions once.
        struct BaseMatch {
            n_probe: Spectrum,
            r_block: Spectrum,
            squares: [f64; 2],
        }
        let make_base = |start, size| -> Result<BaseMatch, Error> {
            let [n, r] = stars.at(start, size);
            for psf in [&n, &r] {
                check_kernel(psf.view(), [probe.n0, probe.n1])?;
            }
            let squares = [&r, &n].map(|psf| psf.iter().map(|v| v * v).sum());
            Ok(BaseMatch {
                n_probe: probe.kernel(n.view()),
                r_block: blocks.fft.kernel(r.view()),
                squares,
            })
        };
        let shared_base = stars
            .are_uniform()
            .then(|| make_base([0, 0], sources.dim()))
            .transpose()?;

        struct CachedTile {
            start: [usize; 2],
            size: (usize, usize),
            base: Option<BaseMatch>,
            light_sci: Array2<f64>,
            ref_spec: Spectrum,
            valid_spec: Option<Spectrum>,
            candidates: Vec<(usize, usize)>,
        }

        let tiles: Vec<Option<CachedTile>> = blocks
            .parts()
            .into_par_iter()
            .map_init(
                || Bench::new(blocks),
                |bench, (start, size)| -> Result<Option<CachedTile>, Error> {
                    let part = s![start[0]..start[0] + size.0, start[1]..start[1] + size.1];
                    let tile_sources = sources.slice(part);
                    let mut candidates = Vec::new();
                    for ((y, x), &src) in tile_sources.indexed_iter() {
                        if !src {
                            continue;
                        }
                        let place = [start[0] + y, start[1] + x];
                        if place[0].min(place[1]) >= half
                            && place[0] + half < ny
                            && place[1] + half < nx
                        {
                            candidates.push((y, x));
                        }
                    }
                    if candidates.is_empty() {
                        return Ok(None);
                    }
                    let own_base = match &shared_base {
                        Some(_) => None,
                        None => Some(make_base(start, size)?),
                    };
                    let base = own_base.as_ref().or(shared_base.as_ref()).unwrap();
                    bench.load(0, self.images[0].view(), start);
                    let mut light_sci = Array2::zeros((size.0 + 2, size.1 + 2));
                    bench.rows(&[(0, &base.r_block)], size, 1, |y, row| {
                        write(light_sci.row_mut(y), row);
                    });
                    bench.load(1, self.images[1].view(), start);
                    let ref_spec = bench.spectra[1].clone();
                    let valid_spec = if self.is_whole(start, size, half) {
                        None
                    } else {
                        bench.load(0, self.valid.view(), start);
                        Some(bench.spectra[0].clone())
                    };
                    Ok(Some(CachedTile {
                        start,
                        size,
                        base: own_base,
                        light_sci,
                        ref_spec,
                        valid_spec,
                        candidates,
                    }))
                },
            )
            .collect::<Result<Vec<_>, Error>>()?;
        let tiles: Vec<CachedTile> = tiles.into_iter().flatten().collect();

        let make_shifted = |base: &BaseMatch, phase: &Phase| -> (Spectrum, Spectrum) {
            let moved = probe.inverse(|c, out| {
                for (y, out) in out.iter_mut().enumerate() {
                    *out = base.n_probe[c * probe.n0 + y] * phase.at(y, c);
                }
            });
            let ref_filter = blocks
                .fft
                .kernel(stamp(&moved, 2 * (half + BEYOND) + 1).view());
            let cover = base
                .r_block
                .iter()
                .zip(&ref_filter)
                .map(|(a, b)| (a + b) * 0.5)
                .collect();
            (ref_filter, cover)
        };

        let mut shift = [0.0; 2];
        let mut step = f64::INFINITY;
        for _ in 0..ROUNDS {
            let phase = Phase::new(probe, shift);
            let shared_shifted = shared_base.as_ref().map(|b| make_shifted(b, &phase));
            let tile_samples: Vec<Vec<Sample>> = tiles
                .par_iter()
                .map_init(
                    || (blocks.fft.work(), Vec::new(), Vec::new()),
                    |(work, sum_spec, light_ref_buf), tile| {
                        let base = tile.base.as_ref().or(shared_base.as_ref()).unwrap();
                        let own_shifted;
                        let (ref_filter, cover_filter) = match &shared_shifted {
                            Some((rf, cf)) => (rf, cf),
                            None => {
                                own_shifted = make_shifted(base, &phase);
                                (&own_shifted.0, &own_shifted.1)
                            }
                        };
                        let stride = tile.size.1 + 2;
                        light_ref_buf.resize((tile.size.0 + 2) * stride, 0.0);
                        sum_spec.clear();
                        sum_spec.extend(tile.ref_spec.iter().zip(ref_filter).map(|(v, f)| v * f));
                        blocks.rows(sum_spec, work, tile.size, 1, |y, row| {
                            light_ref_buf[y * stride..(y + 1) * stride].copy_from_slice(row);
                        });
                        let covered = tile.valid_spec.as_ref().map(|v_spec| {
                            let mut cov = vec![0.0; tile.size.0 * tile.size.1];
                            sum_spec.clear();
                            sum_spec.extend(v_spec.iter().zip(cover_filter).map(|(v, f)| v * f));
                            blocks.rows(sum_spec, work, tile.size, 0, |y, row| {
                                cov[y * tile.size.1..(y + 1) * tile.size.1].copy_from_slice(row);
                            });
                            cov
                        });
                        let mut out = Vec::new();
                        let mut seen = 0usize;
                        for &(y, x) in &tile.candidates {
                            if let Some(ref cov) = covered
                                && cov[y * tile.size.1 + x] <= FITTED
                            {
                                continue;
                            }
                            if seen.is_multiple_of(every) {
                                let place = [tile.start[0] + y, tile.start[1] + x];
                                let idx = (y + 1) * stride + (x + 1);
                                let sy = (light_ref_buf[idx + stride]
                                    - light_ref_buf[idx - stride])
                                    * 0.5;
                                let sx = (light_ref_buf[idx + 1] - light_ref_buf[idx - 1]) * 0.5;
                                out.push(Sample {
                                    science: tile.light_sci[[y + 1, x + 1]],
                                    reference: light_ref_buf[idx],
                                    slope: [sy, sx],
                                    variances: [
                                        base.squares[0] * self.variances[0][place].value(),
                                        base.squares[1] * self.variances[1][place].value(),
                                    ],
                                });
                            }
                            seen += 1;
                        }
                        out
                    },
                )
                .collect();
            let total_samples: usize = tile_samples.iter().map(Vec::len).sum();
            let mut samples = Vec::with_capacity(total_samples);
            for s in tile_samples {
                samples.extend(s);
            }
            let ([scale, background, y, x], fitted) = solve(&samples)?;
            shift = [shift[0] + y / scale, shift[1] + x / scale];
            step = (y / scale).hypot(x / scale);
            if step < STEADY {
                let calibration = Calibration {
                    scale,
                    background,
                    shift,
                };
                return Ok((calibration, fitted, samples.len() - fitted));
            }
            if !shift.iter().all(|v| v.abs() <= APART) {
                break;
            }
        }
        Err(Error::NotConverged {
            iterations: ROUNDS,
            residual: step,
        })
    }
}

/// A pixel of both images with the same PSF.
struct Sample {
    science: f64,
    reference: f64,
    /// Of the reference, along each axis.
    slope: [f64; 2],
    variances: [f64; 2],
}

impl Sample {
    #[inline(always)]
    fn row(&self) -> [f64; 4] {
        [self.reference, 1.0, self.slope[0], self.slope[1]]
    }

    #[inline(always)]
    fn weight(&self, scale: f64) -> f64 {
        let noise = self.variances[0] + scale * scale * self.variances[1];
        1.0 / (noise + (PSF_ERROR * self.science).powi(2))
    }
}

/// The scale, background and slopes that fit the samples best, by Tukey's biweight,
/// and the number of samples that are not too far off.
fn solve(samples: &[Sample]) -> Result<([f64; 4], usize), Error> {
    if samples.len() < PIXELS[0] {
        return Err(Error::Singular);
    }
    // From the median, which a few bright sources that changed do not pull.
    let pair_partials: Vec<(f64, f64)> = samples
        .par_chunks(8192)
        .map(|chunk| {
            chunk
                .iter()
                .fold((0.0, 0.0), |(a, b), s| (a + s.science, b + s.reference))
        })
        .collect();
    let (sum_sci, sum_ref) = pair_partials
        .into_iter()
        .fold((0.0, 0.0), |(a0, b0), (a1, b1)| (a0 + a1, b0 + b1));
    let about = sum_sci / sum_ref;
    let mut ratios: Vec<f64> = samples
        .par_iter()
        .filter_map(|s| {
            let noise = s.variances[0] + about * about * s.variances[1];
            (s.reference > 0.0 && s.science * s.science > 100.0 * noise)
                .then_some(s.science / s.reference)
        })
        .collect();
    let scale = median(&mut ratios).unwrap_or(about);
    let diff: Vec<f64> = samples
        .par_iter()
        .map(|s| s.science - scale * s.reference)
        .collect();
    let background = median_slice(&diff).unwrap_or(0.0);
    drop(diff);
    let mut x = [scale, background, 0.0, 0.0];
    let mut kept = 0;
    let mut off = vec![0.0; samples.len()];
    let mut weights = vec![0.0; samples.len()];
    for _ in 0..CLIPS {
        let x_cur = x;
        off.par_iter_mut()
            .zip(weights.par_iter_mut())
            .zip(samples)
            .for_each(|((o, w), s)| {
                let model = s.reference * x_cur[0]
                    + x_cur[1]
                    + s.slope[0] * x_cur[2]
                    + s.slope[1] * x_cur[3];
                let wt = s.weight(x_cur[0]);
                *w = wt;
                *o = (s.science - model).abs() * wt.sqrt();
            });
        let usual = median_slice(&off).unwrap_or(0.0);
        let most = (CLIP * 1.4826 * usual).max(f64::MIN_POSITIVE);
        let inv_most = 1.0 / most;
        let partials: Vec<([f64; 16], [f64; 4], usize)> = samples
            .par_chunks(8192)
            .zip(off.par_chunks(8192))
            .zip(weights.par_chunks(8192))
            .map(|((s_chunk, o_chunk), w_chunk)| {
                let mut m = [0.0; 16];
                let mut b = [0.0; 4];
                let mut k = 0usize;
                for ((s, &ov), &base_w) in s_chunk.iter().zip(o_chunk).zip(w_chunk) {
                    if ov <= most {
                        let t = ov * inv_most;
                        let u = 1.0 - t * t;
                        let weight = u * u * base_w;
                        let row = s.row();
                        let ws = weight * s.science;
                        for i in 0..4 {
                            b[i] += ws * row[i];
                            let wr = weight * row[i];
                            for j in 0..=i {
                                m[j * 4 + i] += wr * row[j];
                            }
                        }
                        k += 1;
                    }
                }
                (m, b, k)
            })
            .collect();
        let (mut matrix, mut sums, mut kept_cur) = ([0.0; 16], [0.0; 4], 0usize);
        for (m, b, k) in partials {
            for i in 0..16 {
                matrix[i] += m[i];
            }
            for i in 0..4 {
                sums[i] += b[i];
            }
            kept_cur += k;
        }
        kept = kept_cur;
        let found = Factor::new(matrix.to_vec(), 4)?.solve(&sums);
        if !(found[0] > 0.0 && found.iter().all(|v| v.is_finite())) {
            return Err(Error::Singular);
        }
        let settled = (found[0] / x[0] - 1.0).abs() < SETTLED;
        x = [found[0], found[1], found[2], found[3]];
        if settled {
            break;
        }
    }
    Ok((x, kept))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_is_repeatable() {
        let samples: Vec<Sample> = (0..20_000usize)
            .map(|i| {
                let reference = ((i * 17) % 1000) as f64 + 50.0;
                let dy = (((i * 13) % 97) as f64 - 48.0) * 0.2;
                let dx = (((i * 29) % 89) as f64 - 44.0) * 0.2;
                let noise = (((i * 7) % 19) as f64 - 9.0) * 0.05;
                Sample {
                    science: 1.2 * reference + 3.5 + 0.15 * dy - 0.1 * dx + noise,
                    reference,
                    slope: [dy, dx],
                    variances: [100.0, 80.0],
                }
            })
            .collect();
        let first = solve(&samples).unwrap();
        for _ in 0..4 {
            assert_eq!(solve(&samples).unwrap(), first);
        }
    }

    #[test]
    fn median_slice_matches_select_nth_for_large_inputs_and_edge_values() {
        let mut vals: Vec<f64> = (0..100_000usize)
            .map(|i| {
                let u = ((i.wrapping_mul(2_654_435_761)) % 10_000) as f64;
                if i % 7 == 0 {
                    -u * 1e-3
                } else if i % 11 == 0 {
                    0.5 + (i % 1000) as f64 * 1e-6
                } else {
                    u * 0.01
                }
            })
            .collect();
        vals[0] = -0.0;
        vals[1] = 0.0;
        vals[2] = f64::NEG_INFINITY;
        vals[3] = f64::INFINITY;
        let got = median_slice(&vals).unwrap();
        let mid = vals.len() / 2;
        let expected = *vals.select_nth_unstable_by(mid, f64::total_cmp).1;
        assert_eq!(got.to_bits(), expected.to_bits());
    }
}
