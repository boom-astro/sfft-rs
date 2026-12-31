use ndarray::{Array2, ArrayView2, s};
use skydiff::{Basis, Mapping, Model, Scaling, Solution, match_calibrated_pair, match_pair};

use crate::psf::{Psf, solve3};
use crate::sky::median;
use crate::{Error, Exposure, Tie, separation, unit_vector};

// Lengths are in pixels, where the scale of both PSFs is 1.
/// Pixels around the source that the kernel is not fitted to, as its change
/// would pass for a mismatch.
const SOURCE: f64 = 10.0;
/// Fewer pixels of sources do not tell the kernel.
const FITTED: usize = 500;
/// The light of a kernel in absolute value next to its sum, beyond which it is fitted to
/// noise.
const NOISY: f64 = 30.0;
/// The flux is fitted in a box of this half-width, above the sky between these
/// distances from the source.
const FIT: f64 = 2.0;
const SKY: std::ops::Range<f64> = 15.0..25.0;
/// Without a missing pixel this close to it, a source can be placed.
const CLEAN: f64 = 3.0;
/// A source can be measured if missing pixels hide no more than this part of what tells
/// its flux.
const HIDDEN: f64 = 0.1;
/// A missing pixel is like its neighbours if they differ by no more than this many times
/// their noise.
const SMOOTH: f64 = 3.0;

/// Images show the same sky when they share this many stars, and this part of
/// those they should.
const STARS: usize = 5;
const STARS_SHARE: f64 = 0.5;
/// The largest error in the flux scale of a pair, from the stars or the kernel.
const SCALE: f64 = 0.2;
/// The largest error in an exposure's zero point next to the others, in
/// magnitudes.
const ZERO_POINT: f64 = 0.1;

/// So many neighbours tell what a pixel would show.
const NEIGHBOURS: usize = 4;

/// The least signal-to-noise ratio that a source is centred at.
const CENTRED: f64 = 10.0;

/// The width of the light of a galaxy around its nucleus.
const HOST: f64 = 1.5;
/// How far a star may be from where it was found, or from the source to be the source.
const CLOSE: f64 = 1.0;
/// How far a nucleus may be from the position asked for, in arcseconds, where pixels are
/// smaller than that.
const NUCLEUS: f64 = 0.35;
/// The error of a flux next to the same light in another image, that of a star or a galaxy.
const INEXACT: f64 = 0.02;

/// The flux of a source in one exposure less that in the templates.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub mjd: f64,
    /// Nanojanskys.
    pub flux: f64,
    pub error: f64,
    /// The flux at the source's place in the templates used, with that of a galaxy
    /// under it, and its error; none if bad pixels hide it.
    pub reference: Option<(f64, f64)>,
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
    /// How far that is from the position asked for, in arcseconds, if it is another.
    pub offset: Option<f64>,
    /// Whether it is where a difference shows the source, and not where a star of
    /// the templates is.
    pub detected: bool,
}

/// What the position asked for is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aim {
    /// Close to the source.
    Near,
    /// The source's own, found in another filter.
    Known,
    /// That of an AGN, which is at the brightest light of the templates next to it.
    Nucleus,
}

/// Measures a source at a position, `[right ascension, declination]` in degrees,
/// in every exposure, against templates of the same band.
///
/// The position is on the coordinates of the first template that shows the same
/// sky as the exposures; the stars tell where that is on each exposure. A source
/// that is well detected is measured where it is, and another at the star of the
/// templates that is next to it, unless its position is known. A nucleus is measured
/// where the templates show it.
pub fn light_curve(
    exposures: &[Exposure],
    templates: &[Exposure],
    position: [f64; 2],
    aim: Aim,
) -> LightCurve {
    let ties: Vec<Vec<Option<Tie>>> = exposures
        .iter()
        .map(|e| templates.iter().map(|t| compared(e, t)).collect())
        .collect();
    let trusted: Vec<usize> = (0..templates.len())
        .filter(|&j| is_trusted(ties.iter().filter_map(|t| t[j])))
        .collect();
    // Where the sky of each of them is on the exposures.
    let places: Vec<Vec<Option<[f64; 2]>>> = trusted
        .iter()
        .map(|&j| exposures.iter().map(|e| shift(&templates[j], e)).collect())
        .collect();
    let tied = |k: &usize| places[*k].iter().flatten().count();
    // The first of those that most exposures can be compared with.
    let Some(best) = (0..trusted.len()).min_by_key(|k| std::cmp::Reverse(tied(k))) else {
        return LightCurve {
            points: vec![Err(LeftOut::NoMatch); exposures.len()],
            position,
            offset: None,
            detected: false,
        };
    };
    let frame = trusted[best];
    // Where the sky of that one is on each template.
    let there: Vec<Option<[f64; 2]>> = trusted
        .iter()
        .map(|&j| match j == frame {
            true => Some([0.0; 2]),
            false => shift(&templates[frame], &templates[j]),
        })
        .collect();
    let nucleus = (aim == Aim::Nucleus)
        .then(|| {
            let templates = trusted.iter().map(|&j| &templates[j]);
            let templates: Vec<_> = templates.zip(there.iter().copied()).collect();
            let exposures: Vec<_> = exposures.iter().zip(places[best].iter().copied()).collect();
            nucleus(&templates, &exposures, position)
        })
        .flatten();
    let (asked, position) = (position, nucleus.unwrap_or(position));
    // An exposure that cannot be compared with that one can be with another.
    let through = |i: usize| {
        let on = &exposures[i];
        let others = trusted.iter().zip(&there).zip(&places);
        others.into_iter().find_map(|((&j, there), places)| {
            let other = &templates[j];
            let at = other.wcs.sky(moved(other.wcs.pixel(position)?, (*there)?));
            let at = moved(on.wcs.pixel(at)?, places[i]?);
            let from = on.wcs.pixel(position)?;
            Some([at[0] - from[0], at[1] - from[1]])
        })
    };
    let zero_points = zero_points(ties.iter().map(|t| t[frame]));
    let measured: Vec<Placed> = exposures
        .iter()
        .zip(&ties)
        .enumerate()
        .map(|(i, (exposure, ties))| {
            let mut placed = Placed {
                exposure,
                shift: places[best][i].or_else(|| through(i)).unwrap_or_default(),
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

    let mut found: Vec<(&Placed, &Pair, f64)> = measured
        .iter()
        .filter(|_| nucleus.is_none())
        .flat_map(|placed| placed.pairs.iter().map(move |pair| (placed, pair)))
        .filter_map(|(placed, pair)| {
            let (flux, error) = pair.flux(placed.exposure, placed.at(position)?)?;
            Some((placed, pair, flux / error))
        })
        .filter(|(.., snr)| *snr >= CENTRED)
        .collect();
    found.sort_by(|a, b| b.2.total_cmp(&a.2));
    let found = found.into_iter().find_map(|(placed, pair, _)| {
        let Exposure { psf, camera, .. } = placed.exposure;
        let near = placed.at(position)?;
        let at = pair.around.center(psf, near, camera.farthest)?;
        // Bad pixels hide its flux, not its place.
        let flux = pair.flux(placed.exposure, at);
        let is_there = flux.is_none_or(|(flux, error)| flux >= CENTRED * error);
        is_there.then(|| placed.sky(at))
    });
    let detected = found.is_some();
    let found = found.or(nucleus).or_else(|| {
        let stars = measured.iter().filter_map(|placed| placed.star(position));
        let nearest = stars.min_by(|a, b| a.1.total_cmp(&b.1));
        nearest.filter(|_| aim != Aim::Known).map(|star| star.0)
    });
    let offset = found.map(|found| separation(unit_vector(found), unit_vector(asked)));
    let position = found.unwrap_or(position);
    LightCurve {
        points: measured
            .iter()
            .zip(zero_points)
            .map(|(placed, zero_point)| placed.point(position, zero_point))
            .collect(),
        position,
        offset,
        detected,
    }
}

/// The position of an AGN next to one: that of the brightest light in the template that most
/// other images agree with. Each image comes with the shift of its sky.
fn nucleus(
    templates: &[(&Exposure, Option<[f64; 2]>)],
    exposures: &[(&Exposure, Option<[f64; 2]>)],
    position: [f64; 2],
) -> Option<[f64; 2]> {
    let find = |&(image, there): &(&Exposure, Option<[f64; 2]>)| {
        let there = there?;
        let near = moved(image.wcs.pixel(position)?, there);
        let pixel = image.wcs.pixel_area(near).sqrt().to_degrees() * 3600.0;
        let at = Around::of(image, &image.image, near).nucleus(&image.psf, near, pixel)?;
        let sky = image.wcs.sky([at[0] - there[0], at[1] - there[1]]);
        Some((sky, CLOSE * image.psf.scale() * pixel))
    };
    let shown: Vec<_> = templates.iter().filter_map(find).collect();
    let others = exposures.iter().filter_map(find);
    let all: Vec<_> = shown.iter().copied().chain(others).collect();
    let agree = |(at, close): &([f64; 2], f64)| {
        let far = |other: [f64; 2]| separation(unit_vector(*at), unit_vector(other));
        all.iter().filter(|other| far(other.0) <= *close).count()
    };
    let best = shown.iter().min_by_key(|at| std::cmp::Reverse(agree(at)))?;
    // A cosmic ray is in one image only.
    (all.len() == 1 || agree(best) > 1).then_some(best.0)
}

/// How the stars of two images compare, if they should share enough.
fn compared(first: &Exposure, second: &Exposure) -> Option<Tie> {
    Tie::between(first, second).filter(|tie| tie.expected >= STARS)
}

/// Where the sky of the first image is on the second, less where the coordinates place it.
fn shift(first: &Exposure, second: &Exposure) -> Option<[f64; 2]> {
    let tie = compared(first, second).filter(is_same_sky);
    tie.map(|tie| tie.shift)
}

fn moved(at: [f64; 2], shift: [f64; 2]) -> [f64; 2] {
    [at[0] + shift[0], at[1] + shift[1]]
}

fn is_same_sky(tie: &Tie) -> bool {
    tie.is_same_sky(STARS, STARS_SHARE)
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
    pairs: Vec<Pair<'a>>,
    /// Whether a subtraction failed.
    failed: bool,
}

impl<'a> Placed<'a> {
    fn at(&self, position: [f64; 2]) -> Option<[f64; 2]> {
        Some(moved(self.exposure.wcs.pixel(position)?, self.shift))
    }

    fn sky(&self, at: [f64; 2]) -> [f64; 2] {
        let at = [at[0] - self.shift[0], at[1] - self.shift[1]];
        self.exposure.wcs.sky(at)
    }

    /// The star of the templates that is the source, and how far it is from a position.
    fn star(&self, position: [f64; 2]) -> Option<([f64; 2], f64)> {
        let at = self.at(position)?;
        let stars = self.pairs.iter().flat_map(|pair| &pair.stars);
        let stars = stars.map(|star| (*star, (star[0] - at[0]).hypot(star[1] - at[1])));
        let (star, distance) = stars.min_by(|a, b| a.1.total_cmp(&b.1))?;
        let close = CLOSE * self.exposure.psf.scale();
        (distance <= close).then(|| (self.sky(star), distance))
    }

    fn subtract(&mut self, j: usize, template: &'a Exposure, tie: Option<Tie>, position: [f64; 2]) {
        let pair = self
            .at(position)
            .map(|at| Pair::new(self.exposure, j, template, tie, at));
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
        let (used, fluxes): (Vec<&Pair>, Vec<(f64, f64)>) = matching
            .iter()
            .filter_map(|pair| Some((pair, pair.flux(self.exposure, at)?)))
            .unzip();
        if fluxes.is_empty() {
            return Err(LeftOut::BadPixels);
        }
        // The pairs share the noise of the exposure, so averaging does not reduce it.
        let n = fluxes.len() as f64;
        let before = used.iter().map(|pair| pair.reference(self.exposure, at));
        // Without one of them, the sum with the difference would be off.
        let before: Option<Vec<(f64, f64)>> = before.collect();
        let reference = before.map(|before| {
            let error = before.iter().map(|f| f.1 * f.1).sum::<f64>().sqrt();
            (before.iter().map(|f| f.0).sum::<f64>() / n, error / n)
        });
        Ok(Point {
            mjd: self.exposure.mjd,
            flux: fluxes.iter().map(|f| f.0).sum::<f64>() / n,
            error: fluxes.iter().map(|f| f.1).sum::<f64>() / n,
            reference,
            zero_point,
            templates: used.iter().map(|pair| pair.template).collect(),
        })
    }
}

/// What the subtraction of a template leaves for the photometry.
struct Pair<'a> {
    template: usize,
    reference: &'a Exposure,
    /// The difference around the source.
    around: Around,
    /// The light of the template's stars, which was taken out, and where they are.
    steady: Around,
    /// The template with its bad pixels filled, if it shows the source's place.
    whole: Option<Around>,
    stars: Vec<[f64; 2]>,
    /// The flux scale of the exposure over that of the template.
    scale: f64,
    /// Where the template's stars are, less where the exposure's place them.
    shift: [f64; 2],
}

/// The part of an image around a source.
struct Around {
    /// The pixels and their variance, NaN outside the image.
    image: Array2<f64>,
    variance: Array2<f64>,
    /// The first pixel `[y, x]` of those on the detector.
    first: [isize; 2],
    /// The larger scale of the PSFs.
    wide: f64,
    /// What the exposure's PSF is convolved with in the image.
    spread: Array2<f64>,
}

impl<'a> Pair<'a> {
    /// The source is at `at` on the exposure.
    fn new(
        exposure: &Exposure,
        j: usize,
        template: &'a Exposure,
        tie: Option<Tie>,
        at: [f64; 2],
    ) -> Result<Pair<'a>, Error> {
        let shape = exposure.image.dim();
        let shift = tie.map_or([0.0; 2], |tie| tie.shift);
        let ratio = tie.and_then(|tie| tie.ratio).filter(|r| r.1 >= STARS);
        let is_calibrated = ratio.is_some();
        let ratio = ratio.map_or(1.0, |r| r.0);
        // Resampling blurs a star by where it falls on the pixels, so the template's stars
        // are taken out of both images first.
        let mut rest = template.image.clone();
        let mut steady = Array2::zeros(shape);
        let mut stars = Vec::new();
        let there = template.wcs.locate(exposure.wcs.direction(at));
        let there = there.map(|q| [q[0] + shift[0], q[1] + shift[1]]);
        let sharp = there.filter(|_| template.camera.sharp);
        let taken = sharp.map_or(Vec::new(), |at| take_stars(&mut rest, template, at));
        for &(star, flux) in &taken {
            let direction = [star[0] - shift[0], star[1] - shift[1]];
            let here = exposure.wcs.locate(template.wcs.direction(direction));
            let here = here.ok_or_else(|| Error::Input("a star is not on the image".into()))?;
            add_star(&mut steady, exposure, here, flux / ratio);
            stars.push(here);
        }
        fill(&mut rest, &template.error);
        let left = &exposure.image - &steady;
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
        let mut reference = Noise::new(template);
        for (p, variance) in reference.variance.indexed_iter_mut() {
            if template.image[p].is_nan() && !rest[p].is_nan() {
                *variance = (template.noise * template.noise) as f32;
            }
        }
        let middle = [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0);
        let whole = there.map(|there| {
            let mut whole = rest.clone();
            for (star, flux) in taken {
                add_star(&mut whole, template, star, flux);
            }
            let place = Place::new(template, there, template.psf.scale());
            Around {
                variance: place.cut(&reference.variance, [0; 2]),
                ..Around::of(template, &whole, there)
            }
        });
        let model = Model {
            half_width: exposure.camera.half_width,
            kernel: Basis::Polynomial {
                degree: exposure.camera.kernel_degree,
            },
            scaling: Scaling::Constant,
            background: None,
            regularization: None,
        };
        let science = science.view(exposure, left.view(), sources.view());
        let reference = reference.view(template, rest.view(), template.fit.view());
        let (map, interpolation) = (Some(&to_template), exposure.camera.interpolation);
        let matched = match_pair(&model, &science, &reference, map, interpolation, None);
        let here = [at[0] - first[0], at[1] - first[1]];
        // Without stars that tell the flux scale, one that is off shows that the images differ.
        let is_usable = |solution: &Solution| {
            let is_off = !is_calibrated && !is_same(solution.scale_at(middle));
            is_off || !is_noise(solution, here)
        };
        let matched = match matched {
            Ok(matched) if matched.fitted >= FITTED && is_usable(&matched.solution) => matched,
            Ok(_) | Err(skydiff::Error::Weights) => {
                match_calibrated_pair(&science, &reference, map, interpolation)?
            }
            Err(e) => return Err(e.into()),
        };

        let place = Place::new(exposure, at, wide);
        let (rows, columns) = place.on(shape);
        let start = [rows.start, columns.start];
        let difference = matched.decorrelate_part(rows, columns)?;
        let reach = exposure.psf.reach().max(template.psf.reach());
        let mut point = Array2::zeros((2 * reach + 1, 2 * reach + 1));
        point[[reach, reach]] = 1.0;
        Ok(Pair {
            template: j,
            reference: template,
            around: Around {
                image: place.cut(&difference.image, start),
                variance: place.cut(&difference.variance, start),
                first: place.first,
                wide,
                spread: difference.psf(point.view())?,
            },
            steady: Around {
                variance: Array2::ones((place.side, place.side)),
                ..Around::of(exposure, &steady, at)
            },
            whole,
            stars,
            scale: difference.solution.scale_at(middle),
            shift,
        })
    }

    fn is_matching(&self) -> bool {
        is_same(self.scale)
    }

    /// The flux of a source at a position on the exposure and its error; `None`
    /// if there are bad pixels under it.
    fn flux(&self, exposure: &Exposure, at: [f64; 2]) -> Option<(f64, f64)> {
        let (flux, error) = self.around.flux(&exposure.psf, at)?;
        if !self.reference.camera.sharp {
            return Some((flux, error));
        }
        // Bad pixels can hide what the template has beside a star that was taken out.
        let star = self.steady.flux(&exposure.psf, at);
        let whole = self.reference(exposure, at);
        let steady = [star, whole].into_iter().flatten().map(|f| f.0);
        Some((flux, error.hypot(INEXACT * steady.fold(0.0, f64::max))))
    }

    /// The flux in the template at a position on the exposure, and its error. It has the
    /// template's own scale, so that the errors of the exposures' zero points stay out of it.
    fn reference(&self, exposure: &Exposure, at: [f64; 2]) -> Option<(f64, f64)> {
        let template = self.reference;
        let there = template.wcs.locate(exposure.wcs.direction(at))?;
        let there = [there[0] + self.shift[0], there[1] + self.shift[1]];
        self.whole.as_ref()?.flux(&template.psf, there)
    }
}

fn is_same(scale: f64) -> bool {
    (scale - 1.0).abs() <= SCALE
}

fn is_noise(solution: &Solution, at: [f64; 2]) -> bool {
    let kernel = solution.kernel_at(at);
    kernel.mapv(f64::abs).sum() > NOISY * kernel.sum()
}

/// Where the part of an image around a source is.
struct Place {
    first: [isize; 2],
    side: usize,
    /// The first pixel on the part of the image that is kept, and that one's.
    from: [isize; 2],
}

impl Place {
    fn new(exposure: &Exposure, at: [f64; 2], wide: f64) -> Place {
        // The sky around the source, wherever it is within a few pixels.
        let reach = (SKY.end * wide).ceil() as isize + 2;
        let first = at.map(|at| at.round() as isize - reach);
        Place {
            first,
            side: 2 * reach as usize + 1,
            from: [0, 1].map(|i| first[i] - exposure.origin[i] as isize),
        }
    }

    /// Its rows and columns on the image, whose edge may be near.
    fn on(&self, shape: (usize, usize)) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let range = |from: isize, n: usize| {
            let on = |p: isize| p.clamp(0, n as isize) as usize;
            on(from)..on(from + self.side as isize)
        };
        (range(self.from[0], shape.0), range(self.from[1], shape.1))
    }

    /// Its pixels in an image that starts with this one.
    fn cut(&self, image: &Array2<f32>, start: [usize; 2]) -> Array2<f64> {
        Array2::from_shape_fn((self.side, self.side), |(y, x)| {
            let on = |p: usize, i: usize| {
                usize::try_from(p as isize + self.from[i] - start[i] as isize).ok()
            };
            let p = on(y, 0).zip(on(x, 1));
            p.and_then(|p| image.get(p))
                .map_or(f64::NAN, |v| f64::from(*v))
        })
    }
}

/// Takes the stars near a position out of an image of an exposure, and gives their
/// positions and fluxes.
fn take_stars(
    image: &mut Array2<f32>,
    exposure: &Exposure,
    near: [f64; 2],
) -> Vec<([f64; 2], f64)> {
    let distance = |at: &[f64; 2]| (at[0] - near[0]).hypot(at[1] - near[1]);
    let light = |at: &[f64; 2]| {
        let p = [0, 1].map(|i| (at[i].round() as usize).checked_sub(exposure.origin[i]));
        let light = p[0].zip(p[1]).and_then(|p| image.get(p));
        light.copied().filter(|v| v.is_finite())
    };
    let sources = exposure.sources.iter();
    let mut sources: Vec<([f64; 2], f32)> = sources
        .filter(|at| distance(at) <= exposure.camera.farthest)
        .filter_map(|at| Some((*at, light(at)?)))
        .collect();
    sources.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut stars = Vec::new();
    for (at, _) in sources {
        let around = Around::of(exposure, image, at);
        if let Some((at, flux)) = around.star(exposure, at) {
            add_star(image, exposure, at, -flux);
            // The bad pixels that are left are not under it, so they hide little but its light.
            let radius = 2.0 * CLEAN * exposure.psf.scale();
            let radius2 = radius * radius;
            let (ny, nx) = image.dim();
            let y0 = (at[0] - radius - exposure.origin[0] as f64)
                .floor()
                .max(0.0) as usize;
            let y1 = ((at[0] + radius - exposure.origin[0] as f64).ceil() as isize + 1)
                .clamp(0, ny as isize) as usize;
            let x0 = (at[1] - radius - exposure.origin[1] as f64)
                .floor()
                .max(0.0) as usize;
            let x1 = ((at[1] + radius - exposure.origin[1] as f64).ceil() as isize + 1)
                .clamp(0, nx as isize) as usize;
            for y in y0..y1 {
                let dy = (y + exposure.origin[0]) as f64 - at[0];
                let dy2 = dy * dy;
                for x in x0..x1 {
                    let v = &mut image[[y, x]];
                    if v.is_nan() {
                        let dx = (x + exposure.origin[1]) as f64 - at[1];
                        if dy2 + dx * dx <= radius2 {
                            *v = 0.0;
                        }
                    }
                }
            }
            stars.push((at, flux));
        }
    }
    stars
}

/// Gives missing pixels the mean of their neighbours where those are alike.
fn fill(image: &mut Array2<f32>, error: &Array2<f32>) {
    let (ny, nx) = image.dim();
    let mean = |(y, x): (usize, usize)| {
        let part = s![
            y.saturating_sub(1)..(y + 2).min(ny),
            x.saturating_sub(1)..(x + 2).min(nx)
        ];
        let near = image.slice(part);
        let near = near.iter().zip(error.slice(part));
        let near: Vec<(f64, f64)> = near
            .filter(|(v, e)| !v.is_nan() && e.is_finite())
            .map(|(v, e)| (f64::from(*v), f64::from(*e)))
            .collect();
        let mean = near.iter().map(|(v, _)| v).sum::<f64>() / near.len() as f64;
        let alike = near.iter().all(|(v, e)| (v - mean).abs() <= SMOOTH * e);
        (near.len() >= NEIGHBOURS && alike).then_some(((y, x), mean as f32))
    };
    let missing = image.indexed_iter().filter(|(_, v)| v.is_nan());
    let filled: Vec<_> = missing.filter_map(|(p, _)| mean(p)).collect();
    for (p, v) in filled {
        image[p] = v;
    }
}

/// Adds a star to an image of an exposure.
fn add_star(image: &mut Array2<f32>, exposure: &Exposure, at: [f64; 2], flux: f64) {
    let near = at.map(f64::round);
    let stamp = exposure.psf.stamp([at[0] - near[0], at[1] - near[1]]);
    let reach = exposure.psf.reach() as isize;
    let first = [0, 1].map(|i| near[i] as isize - reach - exposure.origin[i] as isize);
    for ((y, x), light) in stamp.indexed_iter() {
        let p = [first[0] + y as isize, first[1] + x as isize].map(|p| usize::try_from(p).ok());
        if let Some(v) = p[0].zip(p[1]).and_then(|p| image.get_mut(p)) {
            *v += (flux * light) as f32;
        }
    }
}

impl Around {
    /// The part of an image with the pixels of an exposure.
    fn of(exposure: &Exposure, image: &Array2<f32>, at: [f64; 2]) -> Around {
        let wide = exposure.psf.scale();
        let place = Place::new(exposure, at, wide);
        Around {
            image: place.cut(image, [0; 2]),
            variance: place.cut(&exposure.error, [0; 2]).mapv(|e| e * e),
            first: place.first,
            wide,
            spread: Array2::ones((1, 1)),
        }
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
        let (mut top, mut bottom, mut noise, mut hidden) = (0.0, 0.0, 0.0, 0.0);
        for (p, model) in self.model(psf, at, &self.spread) {
            let v = self.image.get(p)? - sky;
            if v.is_nan() {
                hidden += model * model;
                continue;
            }
            top += model * v;
            bottom += model * model;
            noise += model * model * self.variance.get(p)?;
        }
        if hidden > HIDDEN * (bottom + hidden) {
            return None;
        }
        let (flux, error) = (top / bottom, noise.sqrt() / bottom);
        (flux.is_finite() && error > 0.0).then_some((flux, error))
    }

    /// Where the brightest source next to a position is, if there is one, with pixels of
    /// this many arcseconds.
    fn nucleus(&self, psf: &Psf, near: [f64; 2], pixel: f64) -> Option<[f64; 2]> {
        let farthest = (NUCLEUS / pixel).max(CLOSE * self.wide);
        let at = self.center(psf, near, farthest)?;
        let (flux, error) = self.flux(psf, at)?;
        (flux > CENTRED * error).then_some(at)
    }

    /// The position and the flux of the star or nucleus at a position, without the light
    /// of a galaxy around it.
    fn star(&self, exposure: &Exposure, near: [f64; 2]) -> Option<([f64; 2], f64)> {
        let psf = &exposure.psf;
        let at = self.center(psf, near, CLOSE * self.wide)?;
        if !self.is_clean(at) {
            return None;
        }
        let (mut flux, error) = self.flux(psf, at)?;
        let sky = self.sky(at)?;
        let reach = (3.0 * HOST * self.wide).ceil() as i32;
        let blur = Array2::from_shape_fn([2 * reach as usize + 1; 2], |(y, x)| {
            let from = [y, x].map(|v| f64::from(v as i32 - reach) / (HOST * self.wide));
            (-0.5 * (from[0] * from[0] + from[1] * from[1])).exp()
        });
        let host = self.model(psf, at, &(&blur / blur.sum()));
        let (mut a, mut b) = ([0.0; 3], [0.0; 2]);
        for ((p, star), (_, host)) in self.model(psf, at, &self.spread).into_iter().zip(host) {
            let v = self.image[p] - sky;
            a = [a[0] + star * star, a[1] + star * host, a[2] + host * host];
            b = [b[0] + star * v, b[1] + host * v];
        }
        if a[0] * b[1] > a[1] * b[0] {
            flux = (a[2] * b[0] - a[1] * b[1]) / (a[0] * a[2] - a[1] * a[1]);
        }
        (flux > CENTRED * error).then_some((at, flux))
    }

    /// The level around a source.
    fn sky(&self, at: [f64; 2]) -> Option<f64> {
        let far = |p| SKY.contains(&(self.distance(p, at) / self.wide));
        let around = self.image.indexed_iter();
        let around = around.filter(|(p, v)| !v.is_nan() && far(*p));
        let mut around: Vec<f64> = around.map(|(_, v)| *v).collect();
        (!around.is_empty()).then(|| median(&mut around))
    }

    fn distance(&self, p: (usize, usize), at: [f64; 2]) -> f64 {
        let place = self.place(p);
        (place[0] - at[0]).hypot(place[1] - at[1])
    }

    /// Whether there are no bad pixels under a source.
    fn is_clean(&self, at: [f64; 2]) -> bool {
        let mut bad = self.image.indexed_iter().filter(|(_, v)| v.is_nan());
        bad.all(|(p, _)| self.distance(p, at) > CLEAN * self.wide)
    }

    /// The pixels that a flux is fitted in and the PSF there of a source at a
    /// position on the detector.
    fn model(&self, psf: &Psf, at: [f64; 2], spread: &Array2<f64>) -> Vec<([usize; 2], f64)> {
        let nearest = at.map(f64::round);
        let stamp = psf.stamp([at[0] - nearest[0], at[1] - nearest[1]]);
        let middle = (spread.nrows() / 2) as isize;
        let reach = psf.reach() as isize;
        let value = |dy: isize, dx: isize| -> f64 {
            spread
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

    /// Where the brightest source near a position on the detector is.
    fn center(&self, psf: &Psf, near: [f64; 2], farthest: f64) -> Option<[f64; 2]> {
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
            let model = self.model(psf, at, &self.spread);
            let nearest = at.map(f64::round);
            // Within half a pixel, so that the model stays on the same pixels.
            let moved = |i: usize, by: f64| {
                let mut to = at;
                to[i] = (at[i] + by).clamp(nearest[i] - 0.499, nearest[i] + 0.499);
                (to[i], self.model(psf, to, &self.spread))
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
                let v = self.image.get(*p)? - sky;
                if v.is_nan() {
                    continue;
                }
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
        image: ArrayView2<'a, f32>,
        sources: ArrayView2<'a, bool>,
    ) -> skydiff::Exposure<'a, f32> {
        skydiff::Exposure {
            image,
            variance: self.variance.view(),
            psf: self.psf.view(),
            sky_sigma: from.noise,
            sources,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holes_are_filled_where_the_light_is_even() {
        let mut image = Array2::from_shape_fn((9, 20), |(y, x)| {
            let r2 = (y as f32 - 4.0).powi(2) + (x as f32 - 14.0).powi(2);
            2.0 + 100.0 * (-r2 / 2.0).exp()
        });
        image[[4, 3]] = f32::NAN;
        image[[4, 14]] = f32::NAN;
        fill(&mut image, &Array2::ones((9, 20)));
        assert!((image[[4, 3]] - 2.0).abs() < 1e-3);
        assert!(image[[4, 14]].is_nan());
    }
}
