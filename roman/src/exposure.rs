use ndarray::{Array2, s};

use crate::psf::Psf;
use crate::sky::Sky;
use crate::{Error, Image, Wcs, fit_pixels, stars};

/// Pixels on a side of the part of an image that is subtracted.
const CUTOUT: usize = 1024;
/// Pixels between the positions where the pixel area is computed.
const AREA_STEP: usize = 64;

/// What it takes from an image to measure the flux at one position: the part
/// around it, in nanojanskys per pixel, and the stars of the whole detector.
#[derive(Clone)]
pub struct Exposure {
    pub band: String,
    pub detector: usize,
    pub mjd: f64,
    /// Of the whole detector.
    pub wcs: Wcs,
    pub shape: (usize, usize),
    /// The first pixel `[y, x]` of the part that is kept.
    pub origin: [usize; 2],
    /// Without sky, NaN where a pixel is bad.
    pub image: Array2<f32>,
    pub error: Array2<f32>,
    /// The noise of a pixel of blank sky.
    pub noise: f64,
    /// The pixels that a kernel can be fitted to.
    pub fit: Array2<bool>,
    pub psf: Psf,
    pub stars: Vec<CatalogStar>,
    /// The positions of all sources on the detector, stars or not.
    pub sources: Vec<[f64; 2]>,
}

/// A star with its flux in nanojanskys.
#[derive(Debug, Clone, Copy)]
pub struct CatalogStar {
    /// `[y, x]` on the whole detector.
    pub at: [f64; 2],
    pub flux: f64,
}

impl Exposure {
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
            mut data, error, ..
        } = image;
        let sky = Sky::measure(data.view());
        sky.subtract(&mut data);

        let whole = sky.noise([0, 0], shape);
        let sources = stars::sources(data.view(), whole);
        let candidates = stars::find(data.view(), whole, &sources);
        let within = crate::light::within(&image.band)?;
        let (psf, stars) = Psf::from_stars(data.view(), error.view(), &candidates, within)?;
        let scale = |at| image.njy * image.wcs.pixel_area(at) / image.nominal_area;
        let stars = stars
            .into_iter()
            .map(|star| CatalogStar {
                at: star.at,
                flux: star.flux * scale(star.at),
            })
            .collect();

        let size = (CUTOUT.min(shape.0), CUTOUT.min(shape.1));
        let first = |at: f64, size: usize, n: usize| {
            (at.round() as usize).saturating_sub(size / 2).min(n - size)
        };
        let origin = [first(at[0], size.0, shape.0), first(at[1], size.1, shape.1)];
        let part = s![origin[0]..origin[0] + size.0, origin[1]..origin[1] + size.1];
        let noise = sky.noise(origin, size);
        let mut cut = data.slice(part).to_owned();
        let mut cut_error = error.slice(part).to_owned();
        let fit = fit_pixels(cut.view(), noise);
        let scales = Scales::new(size, |[y, x]| {
            scale([y + origin[0] as f64, x + origin[1] as f64])
        });
        for (p, v) in cut.indexed_iter_mut() {
            let scale = scales.at(p);
            *v *= scale;
            cut_error[p] *= scale;
        }
        Ok(Exposure {
            band: image.band,
            detector: image.detector,
            mjd: image.mjd,
            noise: noise * scale(at),
            wcs: image.wcs,
            shape,
            origin,
            image: cut,
            error: cut_error,
            fit,
            psf,
            stars,
            sources: sources.iter().map(|source| source.at).collect(),
        })
    }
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
