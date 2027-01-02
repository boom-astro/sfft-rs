//! Images of ATLAS, the Asteroid Terrestrial-impact Last Alert System, from the
//! archive of NASA's Planetary Data System, which finds them by position and cuts out
//! the part around it: <https://catch.astro.umd.edu>.

use skydiff::{Fits, Interpolation};

use crate::image::njy;
use crate::{Camera, Error, Image, Light, Noise, Wcs};

const CAMERA: Camera = Camera {
    width: None,
    crowded: None,
    nearest: Some(100),
    sky_cell: 128,
    cutout: 1024,
    half_width: 2,
    kernel_degree: 0,
    interpolation: Interpolation::Lanczos3,
    sharp: false,
    dark_defects: false,
    at_edges: None,
    spikes: None,
    farthest: 1.0,
};
/// The share of the saturation level up to which pixels respond linearly.
const LINEAR: f64 = 0.8;

pub fn holds(fits: &Fits) -> bool {
    fits.headers()
        .iter()
        .any(|header| header.has("OBSNAME") && header.has("MAGZPT"))
}

pub fn open(mut fits: Fits) -> Result<Image, Error> {
    let part = fits.headers().iter().position(|h| h.shape().is_some());
    let part = part.ok_or_else(|| Error::Input("it holds no image".into()))?;
    let header = fits.headers()[part].clone();
    let exposure = header.number("EXPTIME")?;
    let data = fits.image(part)?;
    Ok(Image {
        data: data.mapv(|v| if v > 0.0 { v } else { f32::NAN }),
        suspect: None,
        rays_marked: false,
        rays: None,
        access: None,
        scatter: None,
        noise: Noise::Gain(header.number("GAIN")?),
        wcs: Wcs::Fits(Box::new(skydiff::Wcs::from_header(&header)?)),
        camera: CAMERA,
        band: format!("ATLAS_{}", header.text("FILTER")?),
        mjd: header.number("MJD-OBS")? + exposure / 86_400.0 / 2.0,
        // The zero point is for units per second.
        njy: njy(header.number("MAGZPT")?) / exposure,
        nominal_area: None,
        linear: (LINEAR * header.number("SATURATE")?) as f32,
        light: Light::All,
        model: None,
    })
}
