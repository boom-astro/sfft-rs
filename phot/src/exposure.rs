use ndarray::{Array2, Axis, s};
use rayon::prelude::*;

use crate::psf::Psf;
use crate::sky::Sky;
use crate::{Camera, Error, Image, Noise, Wcs, fit_pixels, spikes, stars};

/// Stars so many pixels beyond the cutout are looked at for their spikes.
const BEYOND: usize = 256;
/// Pixels between the positions where the pixel area is computed.
const AREA_STEP: usize = 64;
/// How many times its error the sky may scatter before stars must be the reason.
const SCATTERED: f64 = 2.0;

/// What it takes from an image to measure the flux at one position: the part
/// around it, in nanojanskys per pixel, and the stars of the whole detector.
#[derive(Clone)]
pub struct Exposure {
    pub camera: Camera,
    pub band: String,
    pub mjd: f64,
    /// Of the whole detector.
    pub wcs: Wcs,
    pub shape: (usize, usize),
    /// The first pixel `[y, x]` of the part that is kept.
    pub origin: [usize; 2],
    /// Without sky, NaN where a pixel is bad.
    pub image: Array2<f32>,
    pub error: Array2<f32>,
    /// The pixels whose value may be wrong, if the file tells.
    pub suspect: Option<Array2<bool>>,
    /// Whether the file tells which pixels cosmic rays hit.
    pub rays_marked: bool,
    /// The pixels where their light was taken out, if what remains can be far off.
    pub rays: Option<Array2<bool>>,
    /// As [`Image::access`].
    pub access: Option<i32>,
    /// How far the stars that gave it its sky coordinates are from them, in arcseconds,
    /// if the file tells.
    pub scatter: Option<f64>,
    /// The noise of a pixel of blank sky.
    pub noise: f64,
    /// The pixels that a kernel can be fitted to.
    pub fit: Array2<bool>,
    pub psf: Psf,
    pub stars: Vec<CatalogStar>,
    /// The positions of all sources on the detector, stars or not.
    pub sources: Vec<[f64; 2]>,
    /// Those of the brightest ones.
    pub landmarks: Vec<[f64; 2]>,
    /// Whether the PSF was measured as if they were so close together that few stars
    /// stand alone.
    pub crowded: bool,
}

/// A star with its flux in nanojanskys.
#[derive(Debug, Clone, Copy)]
pub struct CatalogStar {
    /// `[y, x]` on the whole detector.
    pub at: [f64; 2],
    pub flux: f64,
}

impl Exposure {
    /// From an image, all of it.
    pub fn whole(mut image: Image) -> Result<Exposure, Error> {
        let (ny, nx) = image.data.dim();
        image.camera.cutout = ny.max(nx);
        image.camera.nearest = None;
        let middle = image.wcs.sky([ny, nx].map(|n| (n as f64 - 1.0) / 2.0));
        Exposure::new(image, middle)
    }

    /// From an image that holds a position, `[right ascension, declination]` in
    /// degrees.
    pub fn new(image: Image, position: [f64; 2]) -> Result<Exposure, Error> {
        let shape = image.data.dim();
        let at = image
            .wcs
            .pixel(position)
            .filter(|at| (0..2).all(|i| at[i] >= 0.0 && at[i] < [shape.0, shape.1][i] as f64))
            .ok_or_else(|| Error::Input("the position is not on the image".into()))?;
        let Image {
            mut data,
            noise,
            camera,
            ..
        } = image;
        let mut sky = Sky::measure(data.view(), camera.sky_cell);
        sky.subtract(&mut data);
        let error = match noise {
            Noise::Error(error) => error,
            Noise::Gain(gain) => sky.error(&data, gain),
            Noise::Counts { gain, read } => {
                sky.limit_noise(gain, read);
                sky.error(&data, gain)
            }
        };

        let whole = sky.noise([0, 0], shape);
        let width = match camera.width {
            Some(width) => width,
            None => stars::width(data.view(), whole)
                .ok_or_else(|| Error::Psf("no star shows its width".into()))?,
        };
        let mut sources = stars::sources(data.view(), whole, width);
        let typical = image.model.as_ref().map(stars::typical_share);
        let mut candidates = stars::find(data.view(), whole, &sources, width, typical);
        if let Some(n) = camera.nearest {
            let distance = |star: &stars::Star| (star.at[0] - at[0]).hypot(star.at[1] - at[1]);
            candidates.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
            candidates.truncate(n);
        }
        let (mut psf, mut stars) = match image.model {
            Some(model) => model.adjusted(data.view(), error.view(), &candidates),
            None => Psf::from_stars(data.view(), error.view(), &candidates, width, image.light)?,
        };
        let crowded = camera
            .crowded
            .unwrap_or_else(|| stars::are_crowded(&sources, data.len(), width));
        if crowded {
            let plenty = stars::find_plenty(data.view(), whole, &sources, width);
            (psf, stars) =
                psf.without_neighbours(data.view(), error.view(), &plenty, &sources, image.light);
        }
        // Unseen stars scatter a crowded sky more than its noise does.
        let least = quiet(&error);
        let noisy = |scatter: f64| {
            if scatter > SCATTERED * least {
                least
            } else {
                scatter
            }
        };
        if noisy(whole) < whole {
            sources = stars::sources(data.view(), noisy(whole), width);
        }
        let landmarks = stars::landmarks(data.view(), &sources, &psf);
        let scale = |at| match image.nominal_area {
            Some(nominal) => image.njy * image.wcs.pixel_area(at) / nominal,
            None => image.njy,
        };
        let stars = stars
            .into_iter()
            .map(|star| CatalogStar {
                at: star.at,
                flux: star.flux * scale(star.at),
            })
            .collect();

        let size = (camera.cutout.min(shape.0), camera.cutout.min(shape.1));
        let first = |at: f64, size: usize, n: usize| {
            (at.round() as usize).saturating_sub(size / 2).min(n - size)
        };
        let origin = [first(at[0], size.0, shape.0), first(at[1], size.1, shape.1)];
        let part = s![origin[0]..origin[0] + size.0, origin[1]..origin[1] + size.1];
        let noise = noisy(sky.noise(origin, size));
        let hidden = camera.spikes.filter(|_| !crowded).map(|spikes| {
            let from = origin.map(|o| o.saturating_sub(BEYOND));
            let to = [origin[0] + size.0, origin[1] + size.1].map(|o| o + BEYOND);
            let to = [to[0].min(shape.0), to[1].min(shape.1)];
            let wide = data.slice(s![from[0]..to[0], from[1]..to[1]]);
            let found = spikes::find(wide, noise, &spikes);
            let found = found.slice(s![origin[0] - from[0].., origin[1] - from[1]..]);
            found.slice(s![..size.0, ..size.1]).to_owned()
        });
        let (mut cut, mut cut_error, suspect, rays) = if size == shape {
            (data, error, image.suspect, image.rays)
        } else {
            (
                data.slice(part).to_owned(),
                error.slice(part).to_owned(),
                image.suspect.map(|suspect| suspect.slice(part).to_owned()),
                image.rays.map(|rays| rays.slice(part).to_owned()),
            )
        };
        if let Some(hidden) = hidden {
            cut.zip_mut_with(&hidden, |v, is_hidden| {
                if *is_hidden {
                    *v = f32::NAN;
                }
            });
        }
        let fit = fit_pixels(cut.view(), noise, image.linear, psf.scale());
        let scales = Scales::new(size, |[y, x]| {
            scale([y + origin[0] as f64, x + origin[1] as f64])
        });
        cut.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(cut_error.axis_iter_mut(Axis(0)).into_par_iter())
            .enumerate()
            .for_each(|(y, (mut v_row, mut e_row))| {
                for (x, (v, e)) in v_row.iter_mut().zip(e_row.iter_mut()).enumerate() {
                    let s = scales.at((y, x));
                    *v *= s;
                    *e *= s;
                }
            });
        Ok(Exposure {
            camera,
            band: image.band,
            mjd: image.mjd,
            noise: noise * scale(at),
            wcs: image.wcs,
            shape,
            origin,
            image: cut,
            error: cut_error,
            rays_marked: image.rays_marked,
            rays,
            access: image.access,
            scatter: image.scatter,
            suspect,
            fit,
            psf,
            stars,
            sources: sources.iter().map(|source| source.at).collect(),
            landmarks,
            crowded,
        })
    }
}

/// The error of the pixels with little light.
fn quiet(error: &Array2<f32>) -> f64 {
    let some = error.iter().step_by(101).filter(|e| e.is_finite());
    let mut some: Vec<f32> = some.copied().collect();
    if some.is_empty() {
        return f64::NAN;
    }
    let at = some.len() / 4;
    f64::from(*some.select_nth_unstable_by(at, f32::total_cmp).1)
}

/// A smooth function of position, linear between positions `AREA_STEP` apart.
struct Scales(Array2<f64>);

impl Scales {
    fn new(shape: (usize, usize), f: impl Fn([f64; 2]) -> f64) -> Scales {
        let nodes = |n: usize| n / AREA_STEP + 2;
        Scales(Array2::from_shape_fn(
            (nodes(shape.0), nodes(shape.1)),
            |(y, x)| f([y, x].map(|i| (i * AREA_STEP) as f64)),
        ))
    }

    fn at(&self, (y, x): (usize, usize)) -> f32 {
        let part = |i: usize| (i % AREA_STEP) as f64 / AREA_STEP as f64;
        let (i, j, v, u) = (y / AREA_STEP, x / AREA_STEP, part(y), part(x));
        let row = |i: usize| self.0[[i, j]] * (1.0 - u) + self.0[[i, j + 1]] * u;
        (row(i) * (1.0 - v) + row(i + 1) * v) as f32
    }
}
