//! Images of NIRCam on the James Webb Space Telescope, from <https://mast.stsci.edu>:
//! calibrated exposures of one detector, `*_cal.fits`.

use std::io::{BufRead, Read};

use flate2::bufread::GzDecoder;
use ndarray::{Array2, Axis};
use rayon::prelude::*;
use serde::Deserialize;
use skydiff::{Fits, Interpolation};

use crate::psf::scale;
use crate::sky::median;
use crate::{Camera, Error, Image, Light, Noise, Psf, Sky, Spikes, Wcs, spikes};

/// The flag of pixels that must not be used, and those of pixels hit by a cosmic ray or
/// saturated during a part of the exposure, whose value comes from the rest.
const BAD: u32 = 1;
const SUSPECT: u32 = 1 << 1 | 1 << 2;
/// Megajanskys to nanojanskys.
const NJY_PER_MJY: f64 = 1e15;
/// A source may be this many arcseconds from the position asked for, as the coordinates
/// of a visit are only as good as its guide star.
const FARTHEST: f64 = 0.2;

/// Pixels a side of the parts of the image that the sky is measured in.
const CELL: usize = 128;
/// The four parts of a detector that are read at the same time are this wide.
const READ: usize = 512;
/// Pixels this many times their noise from the sky do not tell the level of their row.
const SOURCE: f64 = 2.5;
/// Nothing is this many times the noise darker than the sky.
const DARK: f64 = 5.0;
/// Six from the edges of the mirrors, and two from a strut of the secondary mirror.
const SPIKES: Spikes = Spikes {
    directions: &[30.0, 90.0, 150.0, 210.0, 270.0, 330.0, 0.0, 180.0],
    loose: 0.0,
    between: 20.0,
    least: 4,
    fades: false,
    halo: true,
};

/// The shapes of stars that `phot/psf/jwst.py` makes with STPSF.
static SHAPES: &[u8] = include_bytes!("../psf/jwst.gz");

pub fn holds(fits: &Fits) -> bool {
    fits.headers()[0].text("TELESCOP") == Ok("JWST")
}

/// An image in megajanskys per steradian.
pub fn open(mut fits: Fits) -> Result<Image, Error> {
    if fits.headers()[0].text("INSTRUME") != Ok("NIRCAM") {
        return Err(Error::Input("of JWST only NIRCam is read".into()));
    }
    let part = |name: &str| {
        let named = |header: &skydiff::Header| header.text("EXTNAME") == Ok(name);
        let part = fits.headers().iter().position(named);
        part.ok_or_else(|| Error::Input(format!("it has no {name}")))
    };
    let [science, error, flags] = [part("SCI")?, part("ERR")?, part("DQ")?];
    let first = &fits.headers()[0];
    // Some filters sit in the wheel of the pupils, behind a wide one.
    let band = match first.text("PUPIL") {
        Ok(pupil) if pupil.starts_with('F') => pupil,
        _ => first.text("FILTER")?,
    };
    let (band, detector) = (band.to_string(), first.text("DETECTOR")?.to_string());
    let mjd = first.number("EXPMID")?;
    let header = fits.headers()[science].clone();
    if header.text("BUNIT") != Ok("MJy/sr") {
        return Err(Error::Input("it is not calibrated (_cal.fits)".into()));
    }

    let mut data = fits.image(science)?;
    let flags = fits.image(flags)?.mapv(|flags| flags as u32);
    let error = fits.image(error)?;
    if flags.dim() != data.dim() || error.dim() != data.dim() {
        return Err(Error::Input("its images differ in shape".into()));
    }
    ndarray::Zip::from(&mut data)
        .and(&flags)
        .and(&error)
        .for_each(|v, flags, error| {
            if flags & BAD != 0 || !v.is_finite() || !(error.is_finite() && *error > 0.0) {
                *v = f32::NAN;
            }
        });
    let sky = Sky::measure(data.view(), CELL);
    let noise = sky.noise([0, 0], data.dim());
    let mut flat = data.clone();
    sky.subtract(&mut flat);
    level_rows(&mut data, &mut flat, noise);
    let spikes = spikes::find(flat.view(), noise, &SPIKES);
    let least = -(DARK * noise) as f32;
    ndarray::Zip::from(&mut data)
        .and(&flat)
        .and(&spikes)
        .for_each(|v, flat, spike| {
            if *spike || *flat < least {
                *v = f32::NAN;
            }
        });
    let area = header.number("PIXAR_SR")?;
    let pixel = area.sqrt().to_degrees() * 3600.0;
    let width = width(&band, pixel)?;
    Ok(Image {
        data,
        suspect: Some(flags.mapv(|flags| flags & SUSPECT != 0)),
        rays_marked: true,
        rays: None,
        access: None,
        scatter: None,
        noise: Noise::Error(error),
        wcs: Wcs::Fits(Box::new(skydiff::Wcs::from_header(&header)?)),
        camera: camera(width, pixel),
        model: shape(&detector, &band, width)?,
        band,
        mjd,
        njy: area * NJY_PER_MJY,
        nominal_area: Some(area),
        // Pixels that saturate have a flag, and the others are corrected.
        linear: f32::INFINITY,
        light: Light::All,
    })
}

/// NIRCam with stars of this width, through pixels of so many arcseconds.
fn camera(width: f64, pixel: f64) -> Camera {
    Camera {
        width: Some(width),
        crowded: None,
        nearest: None,
        sky_cell: CELL,
        cutout: 2048,
        half_width: 2,
        kernel_degree: 0,
        interpolation: Interpolation::Bilinear,
        sharp: true,
        dark_defects: true,
        at_edges: None,
        // They are hidden already.
        spikes: None,
        farthest: FARTHEST / pixel,
    }
}

/// Takes out the stripes that slow changes of the read-out leave: each row of a part of the
/// detector has a level of its own. `flat` is the image without its sky.
fn level_rows(data: &mut Array2<f32>, flat: &mut Array2<f32>, noise: f64) {
    // Smaller parts of a detector are read by one amplifier.
    let whole = data.ncols() == 4 * READ;
    let width = if whole { READ } else { data.ncols() };
    let rows = data.axis_iter_mut(Axis(0)).into_par_iter();
    let rows = rows.zip(flat.axis_iter_mut(Axis(0)).into_par_iter());
    rows.for_each(|(mut data, mut flat)| {
        let parts = data.axis_chunks_iter_mut(Axis(0), width);
        for (mut data, mut flat) in parts.zip(flat.axis_chunks_iter_mut(Axis(0), width)) {
            let mut level = 0.0;
            for _ in 0..3 {
                let values = flat.iter().map(|v| f64::from(*v));
                let near = values.filter(|v| (v - level).abs() < SOURCE * noise);
                let mut near: Vec<f64> = near.collect();
                if 4 * near.len() < flat.len() {
                    break;
                }
                level = median(&mut near);
            }
            data -= level as f32;
            flat -= level as f32;
        }
    });
}

/// The width of a star in a filter such as `F150W`, as the standard deviation of a Gaussian
/// in pixels of so many arcseconds.
fn width(band: &str, pixel: f64) -> Result<f64, Error> {
    let digits: String = band
        .chars()
        .skip(1)
        .take_while(char::is_ascii_digit)
        .collect();
    let microns = digits.parse::<f64>().ok().map(|wave| wave / 100.0);
    let microns = microns.ok_or_else(|| Error::Input(format!("{band:?} is not a filter")))?;
    // The diffraction of 6.5 metres.
    Ok(0.425 * (1.03 * 0.0317 * microns / pixel).hypot(0.5))
}

#[derive(Deserialize)]
struct Shape {
    detector: String,
    band: String,
    fine: usize,
    reach: usize,
    most: f64,
}

/// What a star looks like on a detector through a filter, if the file has it.
fn shape(detector: &str, band: &str, width: f64) -> Result<Option<Psf>, Error> {
    let mut file = std::io::BufReader::new(GzDecoder::new(SHAPES));
    let mut before = 0;
    let mut found = None;
    loop {
        let mut line = String::new();
        file.read_line(&mut line)?;
        if line.trim().is_empty() {
            break;
        }
        let shape: Shape = serde_json::from_str(&line).map_err(std::io::Error::from)?;
        if found.is_none() {
            let side = Psf::nodes_along(shape.reach, shape.fine);
            if shape.detector == detector && shape.band == band {
                found = Some((shape, side));
            } else {
                before += 2 * side * side;
            }
        }
    }
    let Some((shape, side)) = found else {
        return Ok(None);
    };
    std::io::copy(&mut file.by_ref().take(before as u64), &mut std::io::sink())?;
    let mut bytes = vec![0; 2 * side * side];
    file.read_exact(&mut bytes)?;
    let node = |b: &[u8; 2]| {
        let root = f64::from(i16::from_le_bytes(*b)) / f64::from(i16::MAX);
        root * root.abs() * shape.most
    };
    let nodes = bytes.as_chunks().0.iter().map(node).collect();
    let nodes = Array2::from_shape_vec((side, side), nodes).expect("the size is right");
    Psf::from_nodes(scale(width), nodes).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::Random;
    use crate::{Aim, Exposure, LeftOut, light_curve};

    #[test]
    fn stripes_go_and_sources_stay() {
        let (noise, side) = (1.0, 4 * READ);
        let clean = Array2::from_shape_fn((40, side), |(y, x)| {
            let speckle = ((7 * y + 13 * x) % 11) as f32 / 5.0 - 1.0;
            speckle
                + if (10..14).contains(&y) && (700..800).contains(&x) {
                    30.0
                } else {
                    0.0
                }
        });
        let stripe = |y: usize, x: usize| ((y + 3 * (x / READ)) % 5) as f32 * 0.4;
        let striped = Array2::from_shape_fn(clean.dim(), |(y, x)| clean[[y, x]] + stripe(y, x));
        let (mut data, mut flat) = (striped.clone(), striped);
        level_rows(&mut data, &mut flat, noise);
        assert_eq!(data, flat);
        let worst = (&data - &clean).iter().fold(0.0_f32, |a, v| a.max(v.abs()));
        assert!(worst < 0.25, "{worst}");
    }

    /// A field with galaxies and two stars, through F150W.
    fn field(transient: Option<([f64; 2], f64)>, shift: [f64; 2], seed: u64) -> Image {
        const SIDE: usize = 500;
        let mut random = Random(seed);
        let psf = shape("NRCB1", "F150W", width("F150W", 0.031).unwrap());
        let psf = psf.unwrap().unwrap();
        let mut light = Array2::<f64>::zeros((SIDE, SIDE));
        let moved = |at: [f64; 2]| [at[0] + shift[0], at[1] + shift[1]];
        let mut same = Random(3);
        for i in 0..49 {
            let mut place = |k: usize| 45.0 + (k * 65) as f64 + 20.0 * same.uniform();
            let at = moved([place(i / 7), place(i % 7)]);
            let size = 2.0 + 2.0 * same.uniform();
            for ((y, x), v) in light.indexed_iter_mut() {
                let r2 = (y as f64 - at[0]).powi(2) + (x as f64 - at[1]).powi(2);
                *v += 300.0 / (size * size) * (-r2 / (2.0 * size * size)).exp();
            }
        }
        let stars = [([30.3, 260.6], 9e3), ([471.8, 220.2], 6e3)];
        for (at, flux) in stars.into_iter().chain(transient) {
            let at = moved(at);
            let near = at.map(f64::round);
            let stamp = psf.stamp([at[0] - near[0], at[1] - near[1]]);
            for ((y, x), share) in stamp.indexed_iter() {
                let p = [near[0] as usize + y, near[1] as usize + x];
                if let Some(v) = light.get_mut(p.map(|p| p.wrapping_sub(psf.reach()))) {
                    *v += flux * share;
                }
            }
        }
        // The coordinates do not tell that the image is shifted.
        let header = "CTYPE1  = 'RA---TAN'\nCTYPE2  = 'DEC--TAN'\nCRVAL1  = 150.0\n\
             CRVAL2  = 2.0\nCRPIX1  = 250.0\nCRPIX2  = 250.0\nCD1_1   = -8.6E-6\n\
             CD2_2   = 8.6E-6\n";
        let wcs = skydiff::Wcs::from_header(&skydiff::Header::new(header)).unwrap();
        Image {
            data: light.mapv(|v| (v + random.normal()) as f32),
            suspect: None,
            rays_marked: true,
            rays: None,
            access: None,
            scatter: None,
            noise: Noise::Error(Array2::ones((SIDE, SIDE))),
            wcs: Wcs::Fits(Box::new(wcs)),
            camera: camera(width("F150W", 0.031).unwrap(), 0.031),
            band: "F150W".into(),
            mjd: 60_000.0,
            njy: 2.0,
            nominal_area: None,
            linear: f32::INFINITY,
            light: Light::All,
            model: Some(psf),
        }
    }

    #[test]
    fn a_transient_among_galaxies_is_measured() {
        let at = [262.2, 247.6];
        let new = field(Some((at, 100.0)), [2.4, -1.7], 11);
        let asked = new.wcs.sky(at);
        let old = [([0.0, 0.0], 12), ([-1.3, 0.6], 13)];
        let old = old.map(|(shift, seed)| Exposure::new(field(None, shift, seed), asked));
        let new = Exposure::new(new, asked).unwrap();
        assert!(new.stars.len() < 5, "{} stars", new.stars.len());
        let curve = light_curve(&[new], &old.map(Result::unwrap), asked, Aim::Near);
        let point = curve.points[0].as_ref().unwrap();
        assert!(curve.detected && curve.offset.unwrap() < 0.01, "{curve:?}");
        assert!((point.flux - 200.0).abs() < 3.0 * point.error, "{point:?}");
        assert!(point.error < 14.0 && point.templates == [0, 1], "{point:?}");
    }

    #[test]
    fn an_image_without_the_light_of_the_template_does_not_match() {
        let old = field(None, [0.0; 2], 21);
        let asked = old.wcs.sky([262.2, 247.6]);
        let old = Exposure::new(old, asked).unwrap();
        for (seed, left) in (22..).zip([0.0, -0.1, 0.5]) {
            let mut new = field(None, [0.0; 2], seed);
            let noise = field(None, [0.0; 2], seed + 10).data;
            // What is left of the sources, and the noise of one image.
            new.data = &new.data * left + (&noise - &field(None, [0.0; 2], 31).data);
            let new = Exposure::new(new, asked).unwrap();
            let curve = light_curve(&[new], std::slice::from_ref(&old), asked, Aim::Near);
            assert_eq!(curve.points[0], Err(LeftOut::NoMatch), "{left}");
        }
    }

    #[test]
    fn filters_have_shapes_of_about_their_width() {
        for (detector, band, pixel) in [
            ("NRCA1", "F115W", 0.031),
            ("NRCB4", "F200W", 0.031),
            ("NRCALONG", "F277W", 0.063),
            ("NRCBLONG", "F444W", 0.063),
        ] {
            let width = width(band, pixel).unwrap();
            let psf = shape(detector, band, width).unwrap().unwrap();
            let stamp = psf.stamp([0.0; 2]);
            let light = stamp.sum();
            assert!((0.85..1.0).contains(&light), "{detector} {band}: {light}");
            let peak = stamp[[psf.reach(), psf.reach()]] / light;
            // Of a Gaussian over a pixel; a real star has more light in its wings.
            let gaussian = 0.159 / (width * width + 1.0 / 12.0);
            let ratio = peak / gaussian;
            assert!((0.6..1.1).contains(&ratio), "{detector} {band}: {ratio}");
        }
        assert!(shape("NRCA1", "F999W", 1.0).unwrap().is_none());
    }
}
