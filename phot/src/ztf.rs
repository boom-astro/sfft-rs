//! Images of the Zwicky Transient Facility, from
//! <https://irsa.ipac.caltech.edu/ibe/docs/ztf>: single exposures (`sciimg`), each
//! with its mask (`mskimg`) beside it, and reference images (`refimg`).

use std::path::Path;

use skydiff::{Fits, Header, Interpolation};

use crate::image::{beside, njy};
use crate::{Camera, Error, Image, Light, Noise, Wcs};

const CAMERA: Camera = Camera {
    width: None,
    crowded: None,
    nearest: Some(100),
    sky_cell: 128,
    cutout: 1024,
    half_width: 2,
    kernel_degree: 2,
    interpolation: Interpolation::Lanczos3,
    sharp: false,
    dark_defects: false,
    at_edges: None,
    spikes: None,
    farthest: 1.5,
};
/// Bits of the mask that make a pixel useless: a satellite's track, an odd
/// response, noise, a cosmic ray, saturation, a dead pixel and no value.
const BAD: u32 = 1 << 0 | 1 << 2 | 1 << 3 | 1 << 4 | 1 << 7 | 1 << 8 | 1 << 9 | 1 << 10;
/// Electrons per data number.
const GAIN: f64 = 6.2;
/// Electrons of noise from reading a pixel once.
const READ: f64 = 10.0;
/// The share of the saturation level up to which pixels respond linearly.
const LINEAR: f64 = 0.8;
/// From Julian dates to modified ones.
const MJD: f64 = 2_400_000.5;

pub fn holds(fits: &Fits) -> bool {
    fits.headers().iter().any(|header| header.has("DBRCID"))
}

pub fn open(path: &Path, mut fits: Fits) -> Result<Image, Error> {
    let (part, header) = image(&fits)?;
    let band = match header.number("DBFID")? {
        1.0 => "ZTF_g",
        2.0 => "ZTF_r",
        3.0 => "ZTF_i",
        other => return Err(Error::Input(format!("ZTF has no filter {other}"))),
    };
    let is_stack = header.has("NFRAMES") && !header.has("OBSMJD");
    let (mjd, gain, read, light) = if is_stack {
        let frames = header.number("NFRAMES")?;
        let gain = GAIN * frames / header.number_or("MEDSCL", 1.0)?;
        if !(frames > 0.0 && gain > 0.0 && gain.is_finite()) {
            return Err(Error::Input(
                "its header does not tell its electrons".into(),
            ));
        }
        let last = header.number("JDEND").map_or(f64::NAN, |day| day - MJD);
        (last, gain, READ * frames.sqrt(), Light::All)
    } else {
        let middle = header.number("OBSMJD")? + header.number("EXPTIME")? / 86_400.0 / 2.0;
        (middle, GAIN, READ, light(&header)?)
    };
    let mut data = fits.image(part)?;
    if is_stack {
        // Where no exposure reaches.
        data.mapv_inplace(|v| if v == 0.0 { f32::NAN } else { v });
    } else {
        let mut mask = Fits::open(&beside(path, "sciimg", "mskimg")?)?;
        let part = image(&mask)?.0;
        let mask = mask.image(part)?;
        if mask.dim() != data.dim() {
            return Err(Error::Input("its mask has another shape".into()));
        }
        data.zip_mut_with(&mask, |v, mask| {
            if *mask as u32 & BAD != 0 {
                *v = f32::NAN;
            }
        });
    }
    Ok(Image {
        data,
        suspect: None,
        rays_marked: true,
        rays: None,
        access: header.number("PROGRMID").ok().map(|id| id as i32),
        scatter: None,
        noise: Noise::Counts { gain, read },
        wcs: Wcs::Fits(Box::new(skydiff::Wcs::from_header(&header)?)),
        camera: CAMERA,
        band: band.into(),
        mjd,
        njy: njy(header.number("MAGZP")?),
        nominal_area: None,
        linear: (LINEAR * header.number("SATURATE")?) as f32,
        light,
        model: None,
    })
}

fn image(fits: &Fits) -> Result<(usize, Header), Error> {
    fits.headers()
        .iter()
        .enumerate()
        .find(|(_, header)| header.shape().is_some())
        .map(|(part, header)| (part, header.clone()))
        .ok_or_else(|| Error::Input("it holds no image".into()))
}

/// The zero point is for the fluxes of the pipeline's PSF fits. The header has their
/// ratio to the light in apertures of several sizes.
fn light(header: &Header) -> Result<Light, Error> {
    let diameters = header.text("FIXAPERS")?;
    let widest = diameters.split(',').enumerate().last();
    let (i, diameter) = widest
        .and_then(|(i, d)| Some((i, d.trim().parse::<f64>().ok()?)))
        .ok_or_else(|| Error::Input(format!("its apertures are {diameters:?}")))?;
    let larger = header.number(&format!("APCOR{}", i + 1))?;
    Ok(Light::Within {
        radius: diameter / 2.0,
        share: 10_f64.powf(larger / 2.5),
    })
}
