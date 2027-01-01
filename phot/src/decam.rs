//! Images of the Dark Energy Camera, as NOIRLab's Community Pipeline calibrates
//! them (InstCal), from <https://astroarchive.noirlab.edu>: the image (`ooi`) with
//! its mask (`ood`) beside it.

use std::path::Path;

use skydiff::{Fits, Header, Interpolation};

use crate::image::{beside, njy};
use crate::{Camera, Error, Image, Light, Noise, Wcs, separation, unit_vector};

const CAMERA: Camera = Camera {
    width: None,
    crowded: None,
    nearest: Some(100),
    sky_cell: 128,
    cutout: 2048,
    half_width: 1,
    kernel_degree: 2,
    interpolation: Interpolation::Lanczos3,
    sharp: false,
    dark_defects: false,
    spikes: None,
    farthest: 3.0,
};
/// The share of the saturation level up to which pixels respond linearly.
const LINEAR: f64 = 0.8;

pub fn holds(fits: &Fits) -> bool {
    let instrument = fits.headers()[0].text("INSTRUME");
    instrument.is_ok_and(|name| name.eq_ignore_ascii_case("decam"))
}

pub fn open(path: &Path, mut fits: Fits, position: [f64; 2]) -> Result<Image, Error> {
    let first = &fits.headers()[0];
    let band = first.text("FILTER")?.split(' ').next().unwrap_or("").into();
    let mjd = first.number("MJD-OBS")? + first.number("EXPTIME")? / 86_400.0 / 2.0;
    let zero_point = first.number("MAGZERO").map_err(|_| {
        let why = "it has no zero point (MAGZERO), as files for the Legacy Surveys (_ls9, _ls10); \
                   take the _v1, _v2 or _vx version";
        Error::Input(why.into())
    })?;
    let njy = njy(zero_point);
    let (part, header, wcs) = detector(&fits, position)?;
    let mut data = fits.image(part)?;

    let mut mask = Fits::open(&beside(path, "_ooi_", "_ood_")?)?;
    let is_bad = bad_values(mask.headers()[0].text("PLVER")?);
    let name = header.text("EXTNAME")?;
    let same = |other: &Header| other.text("EXTNAME") == Ok(name) && other.shape().is_some();
    let part = mask.headers().iter().position(same);
    let part = part.ok_or_else(|| Error::Input(format!("its mask has no {name}")))?;
    let mask = mask.image(part)?;
    if mask.dim() != data.dim() {
        return Err(Error::Input("its mask has another shape".into()));
    }
    data.zip_mut_with(&mask, |v, mask| {
        if is_bad(*mask as u32) {
            *v = f32::NAN;
        }
    });
    let gain = header
        .number("ARAWGAIN")
        .or_else(|_| header.number("GAINA"));
    Ok(Image {
        data,
        suspect: None,
        rays_marked: true,
        rays: None,
        access: None,
        scatter: None,
        noise: Noise::Gain(gain?),
        wcs: Wcs::Fits(Box::new(wcs)),
        camera: CAMERA,
        band,
        mjd,
        njy,
        nominal_area: None,
        linear: (LINEAR * header.number("SATURATE")?) as f32,
        light: Light::All,
        model: None,
    })
}

/// The part of the file whose detector holds a position.
fn detector(fits: &Fits, position: [f64; 2]) -> Result<(usize, Header, skydiff::Wcs), Error> {
    for (part, header) in fits.headers().iter().enumerate() {
        let Some((ny, nx)) = header.shape() else {
            continue;
        };
        let wcs = skydiff::Wcs::from_header(header)?;
        let on = |at: &[f64; 2]| {
            let inside = at[0] >= 0.0 && at[1] >= 0.0 && at[0] < ny as f64 && at[1] < nx as f64;
            // The distortion is only right on the detector.
            inside && separation(unit_vector(wcs.sky(*at)), unit_vector(position)) < 0.1
        };
        if wcs.pixel(position).filter(on).is_some() {
            return Ok((part, header.clone(), wcs));
        }
    }
    Err(Error::Input("the position is not on the image".into()))
}

/// What the values of a mask mean, which depends on the pipeline's version. A pixel
/// that differs between exposures is not bad, as a transient does so too.
fn bad_values(version: &str) -> fn(u32) -> bool {
    let mut numbers = version.trim_start_matches(['V', 'v']).split('.');
    let mut next = || -> u32 { numbers.next().and_then(|n| n.parse().ok()).unwrap_or(0) };
    match (next(), next()) {
        // Bits: seen in several exposures.
        version if version < (3, 5) => |bits| bits & !(1 << 7) != 0,
        // Codes: 5 is a cosmic ray and 8 a satellite, mixed up in these versions.
        version if version < (4, 8) => |code| matches!(code, 1..=4 | 6),
        _ => |code| matches!(code, 1..=6 | 8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transients_are_not_masked() {
        assert!(!bad_values("V2.1")(128) && bad_values("V2.1")(16) && bad_values("V3.4.9")(130));
        assert!(!bad_values("V5.5")(7) && !bad_values("V4.8.2a")(0) && bad_values("V4.8.2a")(5));
        assert!(!bad_values("V4.1")(5) && bad_values("V4.1")(3));
    }
}
