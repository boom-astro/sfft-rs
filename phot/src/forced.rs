use ndarray::{Array2, ArrayView2};
use sfft::{Basis, Mapping, Model, Scaling, match_pair};

use crate::psf::{Psf, solve3};
use crate::sky::median;
use crate::{Error, Exposure, Tie, separation, unit_vector};

/// The degree of the matching kernel's change across the image.
const KERNEL_DEGREE: usize = 2;

// Lengths are in pixels, where the scale of both PSFs is 1.
/// Pixels around the source that the kernel is not fitted to, as its change
/// would pass for a mismatch.
const SOURCE: f64 = 10.0;
/// The flux is fitted in a box of this half-width, above the sky between these
/// distances from the source.
const FIT: f64 = 2.0;
const SKY: std::ops::Range<f64> = 15.0..25.0;
/// Without a missing pixel this close to it, a source can be measured.
const CLEAN: f64 = 3.0;

/// Images show the same sky when they share this many stars, and this part of
/// those they should.
const STARS: usize = 5;
const STARS_SHARE: f64 = 0.5;
/// The largest error in the flux scale of a pair, from the stars or the kernel.
const SCALE: f64 = 0.2;
/// The largest error in an exposure's zero point next to the others, in
/// magnitudes.
const ZERO_POINT: f64 = 0.1;

/// The least signal-to-noise ratio that a source is centred at.
const CENTRED: f64 = 10.0;

/// The flux of a source in one exposure less that in the templates.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub mjd: f64,
    /// Nanojanskys.
    pub flux: f64,
    pub error: f64,
    /// The error of the exposure's zero point, in magnitudes, and the stars it was
    /// measured from; none if there are too few.
    pub zero_point: Option<(f64, usize)>,
    /// The templates used, by their place in the list.
    pub templates: Vec<usize>,
}

/// Why an exposure has no flux.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LeftOut {
    #[error("no template matches it")]
    NoMatch,
    #[error("bad pixels under the source")]
    BadPixels,
    #[error("its stars disagree with the zero point")]
    ZeroPoint,
    #[error("the subtraction failed")]
    Failed,
}

/// A light curve.
#[derive(Debug, Clone)]
pub struct LightCurve {
    /// One for each exposure, in their order.
    pub points: Vec<Result<Point, LeftOut>>,
    /// The right ascension and declination that the fluxes were measured at.
    pub position: [f64; 2],
    /// How far that is from the position asked for, in arcseconds; `None` if no
    /// difference shows the source well enough to centre on it.
    pub offset: Option<f64>,
}

/// Measures a source at a position, `[right ascension, declination]` in degrees,
/// in every exposure, against templates of the same band.
///
/// The position is on the coordinates of the first template that shows the same
/// sky as the exposures; the stars tell where that is on each exposure. A source
/// that is well detected is measured where it is.
pub fn light_curve(
    exposures: &[Exposure],
    templates: &[Exposure],
    position: [f64; 2],
) -> LightCurve {
    let ties: Vec<Vec<Option<Tie>>> = exposures
        .iter()
        .map(|e| templates.iter().map(|t| compared(e, t)).collect())
        .collect();
    let trusted: Vec<usize> = (0..templates.len())
        .filter(|&j| is_trusted(ties.iter().filter_map(|t| t[j])))
        .collect();
    let Some(&frame) = trusted.first() else {
        return LightCurve {
            points: vec![Err(LeftOut::NoMatch); exposures.len()],
            position,
            offset: None,
        };
    };
    let zero_points = zero_points(ties.iter().map(|t| t[frame]));
    let measured: Vec<Placed> = exposures
        .iter()
        .zip(&ties)
        .map(|(exposure, ties)| {
            let tie = compared(&templates[frame], exposure).filter(is_same_sky);
            let mut placed = Placed {
                exposure,
                shift: tie.map_or([0.0; 2], |tie| tie.shift),
                pairs: Vec::new(),
                failed: false,
            };
            for &j in &trusted {
                if ties[j].is_none_or(|tie| is_same_sky(&tie)) {
                    placed.subtract(j, &templates[j], ties[j], position);
                }
            }
            placed
        })
        .collect();

    let found = measured
        .iter()
        .flat_map(|placed| placed.pairs.iter().map(move |pair| (placed, pair)))
        .filter_map(|(placed, pair)| {
            let (flux, error) = pair.flux(&placed.exposure.psf, placed.at(position)?)?;
            Some((placed, pair, flux / error))
        })
        .filter(|(.., snr)| *snr >= CENTRED)
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .and_then(|(placed, pair, _)| {
            let at = pair.center(placed.exposure, placed.at(position)?)?;
            Some(placed.sky(at))
        });
    let offset = found.map(|found| separation(unit_vector(found), unit_vector(position)));
    let position = found.unwrap_or(position);
    LightCurve {
        points: measured
            .iter()
            .zip(zero_points)
            .map(|(placed, zero_point)| placed.point(position, zero_point))
            .collect(),
        position,
        offset,
    }
}

/// How the stars of two images compare, if they should share enough.
fn compared(first: &Exposure, second: &Exposure) -> Option<Tie> {
    Tie::between(first, second).filter(|tie| tie.expected >= STARS)
}

fn is_same_sky(tie: &Tie) -> bool {
    tie.found >= STARS
        && tie.found as f64 >= STARS_SHARE * tie.expected as f64
        && tie
            .ratio
            .is_none_or(|(ratio, stars)| stars < STARS || (ratio - 1.0).abs() <= SCALE)
}

/// Whether a template shows the sky of at least half the images it is compared
/// with. Its own coordinates may be wrong.
fn is_trusted(ties: impl Iterator<Item = Tie>) -> bool {
    let (mut same, mut all) = (0, 0);
    for tie in ties {
        same += usize::from(is_same_sky(&tie));
        all += 1;
    }
    same > 0 && 2 * same >= all
}

/// The error of each exposure's zero point next to their median, in magnitudes,
/// and the number of stars that tell.
fn zero_points(ties: impl Iterator<Item = Option<Tie>>) -> Vec<Option<(f64, usize)>> {
    // The ratio is the template's flux over the exposure's.
    let ratios: Vec<Option<(f64, usize)>> = ties
        .map(|tie| tie.filter(is_same_sky)?.ratio.filter(|r| r.1 >= STARS))
        .collect();
    let typical = median(&mut ratios.iter().flatten().map(|r| r.0).collect::<Vec<_>>());
    ratios
        .iter()
        .map(|r| r.map(|(ratio, stars)| (2.5 * (ratio / typical).log10(), stars)))
        .collect()
}

/// An exposure whose place on the coordinates of the position is known.
struct Placed<'a> {
    exposure: &'a Exposure,
    /// Where its stars are, less where its coordinates place them.
    shift: [f64; 2],
    pairs: Vec<Pair>,
    /// Whether a subtraction failed.
    failed: bool,
}

impl Placed<'_> {
    fn at(&self, position: [f64; 2]) -> Option<[f64; 2]> {
        let at = self.exposure.wcs.pixel(position)?;
        Some([at[0] + self.shift[0], at[1] + self.shift[1]])
    }

    fn sky(&self, at: [f64; 2]) -> [f64; 2] {
        let at = [at[0] - self.shift[0], at[1] - self.shift[1]];
        self.exposure.wcs.sky(at)
    }

    fn subtract(&mut self, j: usize, template: &Exposure, tie: Option<Tie>, position: [f64; 2]) {
        let shift = tie.map_or([0.0; 2], |tie| tie.shift);
        let pair = self
            .at(position)
            .map(|at| Pair::new(self.exposure, j, template, shift, at));
        match pair {
            Some(Ok(pair)) => self.pairs.push(pair),
            _ => self.failed = true,
        }
    }

    fn point(
        &self,
        position: [f64; 2],
        zero_point: Option<(f64, usize)>,
    ) -> Result<Point, LeftOut> {
        if zero_point.is_some_and(|(offset, _)| offset.abs() > ZERO_POINT) {
            return Err(LeftOut::ZeroPoint);
        }
        let matching: Vec<&Pair> = self.pairs.iter().filter(|p| p.is_matching()).collect();
        if matching.is_empty() {
            return Err(if self.failed {
                LeftOut::Failed
            } else {
                LeftOut::NoMatch
            });
        }
        let at = self.at(position).ok_or(LeftOut::Failed)?;
        let (templates, fluxes): (Vec<usize>, Vec<(f64, f64)>) = matching
            .iter()
            .filter_map(|pair| Some((pair.template, pair.flux(&self.exposure.psf, at)?)))
            .unzip();
        if fluxes.is_empty() {
            return Err(LeftOut::BadPixels);
        }
        // The pairs share the noise of the exposure, so averaging does not reduce it.
        let n = fluxes.len() as f64;
        Ok(Point {
            mjd: self.exposure.mjd,
            flux: fluxes.iter().map(|f| f.0).sum::<f64>() / n,
            error: fluxes.iter().map(|f| f.1).sum::<f64>() / n,
            zero_point,
            templates,
        })
    }
}

/// What the subtraction of a template leaves for the photometry.
struct Pair {
    template: usize,
    /// The difference around the source and its variance, NaN outside the image.
    image: Array2<f64>,
    variance: Array2<f64>,
    /// The first pixel `[y, x]` of those on the detector.
    first: [isize; 2],
    /// The larger scale of the two PSFs.
    wide: f64,
    /// What the exposure's PSF is convolved with in the difference.
    spread: Array2<f64>,
    /// The flux scale of the exposure over that of the template.
    scale: f64,
}

impl Pair {
    /// `shift` is where the template has the exposure's stars, less where the
    /// coordinates place them; the source is at `at` on the exposure.
    fn new(
        exposure: &Exposure,
        j: usize,
        template: &Exposure,
        shift: [f64; 2],
        at: [f64; 2],
    ) -> Result<Pair, Error> {
        let shape = exposure.image.dim();
        let corner = |e: &Exposure| e.origin.map(|o| o as f64);
        let (first, target) = (corner(exposure), corner(template));
        let to_template = Mapping::new(shape, |[y, x]| {
            let direction = exposure.wcs.direction([y + first[0], x + first[1]]);
            let q = template.wcs.locate(direction)?;
            Some([0, 1].map(|i| q[i] + shift[i] - target[i]))
        });
        let wide = exposure.psf.scale().max(template.psf.scale());
        let mut sources = exposure.fit.clone();
        for ((y, x), source) in sources.indexed_iter_mut() {
            let from = [y as f64 + first[0] - at[0], x as f64 + first[1] - at[1]];
            *source &= from[0].hypot(from[1]) > SOURCE * wide;
        }
        let science = Noise::new(exposure);
        let reference = Noise::new(template);
        let model = Model {
            half_width: exposure.camera.half_width,
            kernel: Basis::Polynomial {
                degree: KERNEL_DEGREE,
            },
            scaling: Scaling::Constant,
            background: None,
            regularization: None,
        };
        let matched = match_pair(
            &model,
            &science.view(exposure, sources.view()),
            &reference.view(template, template.fit.view()),
            Some(&to_template),
            exposure.camera.interpolation,
            None,
        )?;

        // The sky around the source, wherever it is within a few pixels.
        let reach = (SKY.end * wide).ceil() as isize + 2;
        let side = 2 * reach as usize + 1;
        let first = [0, 1].map(|i| at[i].round() as isize - reach);
        // The part of the images around the source, which may lie near an edge.
        let from = [0, 1].map(|i| first[i] - exposure.origin[i] as isize);
        let range = |from: isize, n: usize| {
            let on = |p: isize| p.clamp(0, n as isize) as usize;
            on(from)..on(from + side as isize)
        };
        let (rows, columns) = (range(from[0], shape.0), range(from[1], shape.1));
        let start = [rows.start, columns.start];
        let difference = matched.decorrelate_part(rows, columns)?;
        let around = |image: &Array2<f32>| {
            Array2::from_shape_fn((side, side), |(y, x)| {
                let on = |p: usize, i: usize| {
                    usize::try_from(p as isize + from[i] - start[i] as isize).ok()
                };
                let p = on(y, 0).zip(on(x, 1));
                p.and_then(|p| image.get(p))
                    .map_or(f64::NAN, |v| f64::from(*v))
            })
        };
        let middle = exposure.psf.reach().max(template.psf.reach());
        let mut point = Array2::zeros((2 * middle + 1, 2 * middle + 1));
        point[[middle, middle]] = 1.0;
        let middle = [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0);
        Ok(Pair {
            template: j,
            image: around(&difference.image),
            variance: around(&difference.variance),
            first,
            wide,
            spread: difference.psf(point.view())?,
            scale: difference.solution.scale_at(middle),
        })
    }

    fn is_matching(&self) -> bool {
        (self.scale - 1.0).abs() <= SCALE
    }

    /// The position on the detector of a pixel of the kept part.
    fn place(&self, (y, x): (usize, usize)) -> [f64; 2] {
        [
            (y as isize + self.first[0]) as f64,
            (x as isize + self.first[1]) as f64,
        ]
    }

    /// The flux of a source at a position on the detector and its error; `None`
    /// if there are bad pixels under it.
    fn flux(&self, psf: &Psf, at: [f64; 2]) -> Option<(f64, f64)> {
        let sky = self.sky(at)?;
        let (mut top, mut bottom, mut noise) = (0.0, 0.0, 0.0);
        for (p, model) in self.model(psf, at) {
            top += model * (self.image.get(p)? - sky);
            bottom += model * model;
            noise += model * model * self.variance.get(p)?;
        }
        let (flux, error) = (top / bottom, noise.sqrt() / bottom);
        (flux.is_finite() && error > 0.0).then_some((flux, error))
    }

    /// The level around a source; `None` if there are bad pixels under it.
    fn sky(&self, at: [f64; 2]) -> Option<f64> {
        let mut around = Vec::new();
        for (p, v) in self.image.indexed_iter() {
            let place = self.place(p);
            let r = (place[0] - at[0]).hypot(place[1] - at[1]);
            if v.is_nan() {
                if r <= CLEAN * self.wide {
                    return None;
                }
            } else if SKY.contains(&(r / self.wide)) {
                around.push(*v);
            }
        }
        Some(median(&mut around))
    }

    /// The pixels that a flux is fitted in and the PSF there of a source at a
    /// position on the detector.
    fn model(&self, psf: &Psf, at: [f64; 2]) -> Vec<([usize; 2], f64)> {
        let nearest = at.map(f64::round);
        let stamp = psf.stamp([at[0] - nearest[0], at[1] - nearest[1]]);
        let middle = (self.spread.nrows() / 2) as isize;
        let reach = psf.reach() as isize;
        let value = |dy: isize, dx: isize| -> f64 {
            self.spread
                .indexed_iter()
                .filter_map(|((y, x), spread)| {
                    let from = [dy - (y as isize - middle), dx - (x as isize - middle)];
                    let p = from.map(|d| (d + reach) as usize);
                    Some(spread * stamp.get(p)?)
                })
                .sum()
        };
        let fit = (FIT * self.wide).round() as isize;
        (-fit..=fit)
            .flat_map(|dy| (-fit..=fit).map(move |dx| [dy, dx]))
            .map(|[dy, dx]| {
                let p = [nearest[0] as isize + dy, nearest[1] as isize + dx];
                let p = [0, 1].map(|i| (p[i] - self.first[i]) as usize);
                (p, value(dy, dx))
            })
            .collect()
    }

    /// Where the source nearest to a position on the detector is.
    fn center(&self, exposure: &Exposure, near: [f64; 2]) -> Option<[f64; 2]> {
        let (psf, farthest) = (&exposure.psf, exposure.camera.farthest);
        let sky = self.sky(near)?;
        let distance = |at: [f64; 2]| (at[0] - near[0]).hypot(at[1] - near[1]);
        let (peak, _) = self
            .image
            .indexed_iter()
            .filter(|(p, v)| !v.is_nan() && distance(self.place(*p)) <= farthest)
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        let mut at = self.place(peak);
        const STEP: f64 = 0.05;
        for _ in 0..20 {
            let model = self.model(psf, at);
            let nearest = at.map(f64::round);
            // Within half a pixel, so that the model stays on the same pixels.
            let moved = |i: usize, by: f64| {
                let mut to = at;
                to[i] = (at[i] + by).clamp(nearest[i] - 0.499, nearest[i] + 0.499);
                (to[i], self.model(psf, to))
            };
            let slopes = [0, 1].map(|i| {
                let ((from, low), (to, high)) = (moved(i, -STEP), moved(i, STEP));
                let change = low
                    .iter()
                    .zip(&high)
                    .map(move |(l, h)| (h.1 - l.1) / (to - from));
                change.collect::<Vec<f64>>()
            });
            let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
            for (k, (p, model)) in model.iter().enumerate() {
                let terms = [*model, slopes[0][k], slopes[1][k]];
                let v = self.image.get(*p).filter(|v| !v.is_nan())? - sky;
                for i in 0..3 {
                    b[i] += terms[i] * v;
                    (0..3).for_each(|j| a[i][j] += terms[i] * terms[j]);
                }
            }
            let [flux, y, x] = solve3(a, b)?;
            let step = [y, x].map(|s| (s / flux).clamp(-0.5, 0.5));
            at = [at[0] + step[0], at[1] + step[1]];
            if flux <= 0.0 || distance(at) > farthest {
                return None;
            }
            if step[0].hypot(step[1]) < 1e-4 {
                break;
            }
        }
        Some(at)
    }
}

/// What a subtraction takes from an exposure besides its image.
struct Noise {
    variance: Array2<f32>,
    psf: Array2<f64>,
}

impl Noise {
    fn new(exposure: &Exposure) -> Noise {
        Noise {
            variance: exposure.error.mapv(|e| e * e),
            psf: exposure.psf.stamp([0.0; 2]),
        }
    }

    fn view<'a>(
        &'a self,
        from: &'a Exposure,
        sources: ArrayView2<'a, bool>,
    ) -> sfft::Exposure<'a, f32> {
        sfft::Exposure {
            image: from.image.view(),
            variance: self.variance.view(),
            psf: self.psf.view(),
            sky_sigma: from.noise,
            sources,
        }
    }
}
