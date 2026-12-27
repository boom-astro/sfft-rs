use std::path::Path;

use ndarray::Array2;

use crate::asdf::{File, Node};
use crate::{Error, Wcs};

/// Flags that leave a pixel usable: persistence, a detected jump, a warm pixel,
/// low quantum efficiency and an unreliable slope.
const HARMLESS: u32 = 1 << 5 | 1 << 2 | 1 << 12 | 1 << 13 | 1 << 24;
/// Janskys per steradian to nanojanskys per steradian, from megajanskys.
const NJY_PER_MJY: f64 = 1e15;

/// A calibrated (L2) exposure of one Roman detector, in DN/s per pixel.
pub struct Image {
    /// NaN where a pixel is bad.
    pub data: Array2<f32>,
    /// One standard deviation of each pixel's noise.
    pub error: Array2<f32>,
    pub wcs: Wcs,
    /// The filter, such as `F158`.
    pub band: String,
    /// The detector's number, from 1 to 18.
    pub detector: usize,
    /// The middle of the exposure, UTC.
    pub mjd: f64,
    /// Nanojanskys per DN/s for a point source, once each pixel is multiplied by
    /// its area over `nominal_area`.
    pub njy: f64,
    /// Steradians.
    pub nominal_area: f64,
}

impl Image {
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
        let detector = meta.at("instrument.detector")?.text();
        let number = |path: &str| meta.at(path)?.number();
        let nominal_area = number("photometry.pixel_area")?;
        let time = |path: &str| mjd(meta.at(path)?);
        Ok(Image {
            wcs: Wcs::from_node(meta.at("wcs")?, data.dim())?,
            data,
            error,
            band: meta.at("instrument.optical_element")?.text().to_string(),
            detector: detector
                .strip_prefix("WFI")
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| Error::Asdf(format!("detector {detector:?} is not Roman's")))?,
            mjd: (time("exposure.start_time")? + time("exposure.end_time")?) / 2.0,
            njy: number("photometry.conversion_megajanskys")? * nominal_area * NJY_PER_MJY,
            nominal_area,
        })
    }
}

/// The modified Julian date of a time such as `2026-12-01T07:11:31.851`.
fn mjd(node: &Node) -> Result<f64, Error> {
    let text = node.get("value").unwrap_or(node).text();
    parse_mjd(text).ok_or_else(|| Error::Asdf(format!("{text:?} is not a time")))
}

fn parse_mjd(text: &str) -> Option<f64> {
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
