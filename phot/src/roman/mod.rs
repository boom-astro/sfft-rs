//! Images of the Roman Space Telescope's Wide Field Instrument.

mod asdf;
mod gwcs;
mod light;

use std::path::Path;

use ndarray::Array2;
use skydiff::Interpolation;

pub use asdf::{Element, File, Node};
pub use gwcs::Gwcs;

use crate::{Camera, Error, Image, Noise, Spikes, Wcs};

/// Flags that leave a pixel usable: persistence, a detected jump, a warm pixel,
/// low quantum efficiency and an unreliable slope.
const HARMLESS: u32 = 1 << 5 | JUMP | 1 << 12 | 1 << 13 | 1 << 24;
const JUMP: u32 = 1 << 2;
/// Janskys per steradian to nanojanskys per steradian, from megajanskys.
const NJY_PER_MJY: f64 = 1e15;

/// Two from each of the six struts of the secondary mirror, the same on all detectors.
const SPIKES: Spikes = Spikes {
    directions: &[
        13.3, 47.5, 71.3, 107.4, 131.7, 166.7, 192.9, 227.6, 252.1, 289.0, 313.1, 347.4,
    ],
    loose: 3.0,
    between: 12.0,
    least: 6,
    fades: true,
    halo: false,
};

const CAMERA: Camera = Camera {
    // Good enough in every filter.
    width: Some(0.64),
    crowded: None,
    nearest: None,
    sky_cell: 64,
    cutout: 1024,
    half_width: 2,
    // Too few stars to fit a change to.
    kernel_degree: 0,
    interpolation: Interpolation::Bilinear,
    sharp: true,
    dark_defects: false,
    at_edges: None,
    spikes: Some(SPIKES),
    // 0.6 arcseconds.
    farthest: 5.5,
};
/// Pixels brighter than this, in DN/s, may not respond linearly.
const LINEAR: f32 = 1000.0;

/// A calibrated (L2) exposure of one detector, in DN/s per pixel.
pub fn open(path: &Path) -> Result<Image, Error> {
    let file = File::open(path)?;
    let roman = file.tree().at("roman")?;
    let meta = roman.at("meta")?;
    let mut data: Array2<f32> = file.image(roman.at("data")?)?;
    let differ = || Error::Asdf("its images differ in shape".into());
    let flags: Array2<u32> = file.image(roman.at("dq")?)?;
    if flags.dim() != data.dim() {
        return Err(differ());
    }
    data.zip_mut_with(&flags, |v, flags| {
        if flags & !HARMLESS != 0 {
            *v = f32::NAN;
        }
    });
    let suspect = flags.mapv(|flags| flags & HARMLESS != 0);
    // Short series of reads come without a search for jumps.
    let rays = flags.mapv(|flags| flags & JUMP != 0);
    let rays_marked = rays.iter().any(|ray| *ray);
    drop(flags);
    let error: Array2<f32> = file.image(roman.at("err")?)?;
    if error.dim() != data.dim() {
        return Err(differ());
    }
    data.zip_mut_with(&error, |v, error| {
        if !(v.is_finite() && error.is_finite() && *error > 0.0) {
            *v = f32::NAN;
        }
    });
    let number = |path: &str| meta.at(path)?.number();
    let nominal_area = number("photometry.pixel_area")?;
    let time = |path: &str| mjd(meta.at(path)?);
    let scatter = number("wcs_fit_results.rmse").ok();
    let band = meta.at("instrument.optical_element")?.text();
    Ok(Image {
        wcs: Wcs::Roman(Gwcs::from_node(meta.at("wcs")?, data.dim())?),
        data,
        suspect: Some(suspect),
        rays_marked,
        rays: Some(rays),
        access: None,
        // Without a fit to stars, the coordinates are those of the pointing.
        scatter: Some(scatter.filter(|v| v.is_finite()).unwrap_or(f64::MAX)),
        noise: Noise::Error(error),
        camera: CAMERA,
        light: light::of(band)?,
        band: band.to_string(),
        mjd: (time("exposure.start_time")? + time("exposure.end_time")?) / 2.0,
        njy: number("photometry.conversion_megajanskys")? * nominal_area * NJY_PER_MJY,
        nominal_area: Some(nominal_area),
        linear: LINEAR,
        model: None,
    })
}

/// The modified Julian date of a time such as `2026-12-01T07:11:31.851`.
fn mjd(node: &Node) -> Result<f64, Error> {
    let text = node.get("value").unwrap_or(node).text();
    parse_mjd(text).ok_or_else(|| Error::Asdf(format!("{text:?} is not a time")))
}

/// The modified Julian date of a time such as `2026-12-28T04:14:26.18`.
pub fn parse_mjd(text: &str) -> Option<f64> {
    let (date, clock) = text.split_once(['T', ' '])?;
    let date: Vec<i64> = date
        .split('-')
        .map(|n| n.parse().ok())
        .collect::<Option<_>>()?;
    let clock: Vec<f64> = clock
        .trim_end_matches('Z')
        .split(':')
        .map(|n| n.parse().ok())
        .collect::<Option<_>>()?;
    let (&[year, month, day], &[hour, minute, second]) = (&date[..], &clock[..]) else {
        return None;
    };
    // Days since the civil epoch, with years that start in March.
    let (y, m) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    let days = 365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + day - 1 - 678_881;
    Some(days as f64 + (hour + (minute + second / 60.0) / 60.0) / 24.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_become_modified_julian_dates() {
        assert_eq!(parse_mjd("2000-01-01T00:00:00.000"), Some(51544.0));
        assert_eq!(parse_mjd("2024-02-29 12:00:00"), Some(60369.5));
        let t = parse_mjd("2026-12-01T07:11:31.851").unwrap();
        assert!((t - 61375.299674201).abs() < 1e-8, "{t}");
        assert_eq!(parse_mjd("yesterday"), None);
    }
}
