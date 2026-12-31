//! The program: it measures the light curve of a source in images of one filter:
//!
//! ```text
//! forced-phot RIGHT_ASCENSION DECLINATION [known | nucleus]
//! ```
//!
//! With `known`, the position is the source's own, found in another filter, and a
//! star next to it is not taken for it. With `nucleus`, the source is an AGN and is
//! measured at the brightest light of the templates within 0.35 arcseconds.
//!
//! It takes one command per line and answers each with a line of JSON. An image
//! is not needed any more once its command is answered.
//!
//! ```text
//! exposure FILE   an image to measure the source in
//! template FILE   an image without the source's light, in the same filter
//! measure         the light curve, against the templates since the last one
//! ```
//!
//! If it measures no points, another `measure` can follow with other templates.

use std::io::{BufRead, Write};
use std::path::Path;

use serde::Serialize;

use crate::{Aim, Error, Exposure, Image, light_curve};

#[derive(Serialize)]
struct Read<'a> {
    image: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stars: Option<usize>,
}

#[derive(Serialize)]
struct Measured<'a> {
    points: Vec<PointOf<'a>>,
    left_out: Vec<Without<'a>>,
    /// Right ascension and declination, in degrees.
    position: [f64; 2],
    /// Arcseconds from the position asked for, if it is another.
    offset: Option<f64>,
    /// Whether the source itself was centred on.
    detected: bool,
}

#[derive(Serialize)]
struct PointOf<'a> {
    image: &'a str,
    band: &'a str,
    mjd: f64,
    /// Nanojanskys.
    flux: f64,
    error: f64,
    /// The flux at the same place in the templates and its error, if they show it.
    reference: Option<f64>,
    reference_error: Option<f64>,
    /// The zero point's error in magnitudes, and the stars that tell.
    zero_point: Option<f64>,
    stars: usize,
    templates: Vec<&'a str>,
}

#[derive(Serialize)]
struct Without<'a> {
    image: &'a str,
    why: String,
}

#[derive(Default)]
struct Images {
    names: Vec<String>,
    read: Vec<Exposure>,
}

impl Images {
    fn add(&mut self, name: &str, exposure: Exposure) {
        self.names.push(name.to_string());
        self.read.push(exposure);
    }
}

/// Runs the program with its arguments, on the standard input and output.
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args();
    let program = args.next().unwrap_or_default();
    let args: Vec<String> = args.collect();
    let position: Vec<f64> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let aim = match args.get(2).map(String::as_str) {
        None => Some(Aim::Near),
        Some("known") => Some(Aim::Known),
        Some("nucleus") => Some(Aim::Nucleus),
        Some(_) => None,
    };
    let (&[ra, dec], Some(aim), ..=3) = (position.as_slice(), aim, args.len()) else {
        return Err(
            format!("usage: {program} RIGHT_ASCENSION DECLINATION [known | nucleus]").into(),
        );
    };
    let mut out = std::io::stdout().lock();
    let mut exposures = Images::default();
    let mut templates = Images::default();
    let mut unread: Vec<(String, String)> = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let (command, path) = line.trim().split_once(' ').unwrap_or((line.trim(), ""));
        let answer = match command {
            "exposure" | "template" => {
                let name = Path::new(path)
                    .file_name()
                    .map_or(path.into(), |n| n.to_string_lossy());
                let read = open(path.as_ref(), [ra, dec], exposures.read.first());
                let answer = Read {
                    image: &name,
                    error: read.as_ref().err().map(ToString::to_string),
                    stars: read.as_ref().ok().map(|e| e.stars.len()),
                };
                let answer = serde_json::to_string(&answer)?;
                match (read, command) {
                    (Ok(exposure), "exposure") => exposures.add(&name, exposure),
                    (Ok(template), _) => templates.add(&name, template),
                    (Err(e), "exposure") => unread.push((name.into_owned(), e.to_string())),
                    (Err(_), _) => {}
                }
                answer
            }
            "measure" => {
                let answer = measure(&exposures, &templates, &unread, [ra, dec], aim)?;
                templates = Images::default();
                answer
            }
            "" => continue,
            other => return Err(format!("{other:?} is not a command").into()),
        };
        writeln!(out, "{answer}")?;
        out.flush()?;
    }
    Ok(())
}

/// All images are taken to be as crowded as the first.
fn open(path: &Path, position: [f64; 2], first: Option<&Exposure>) -> Result<Exposure, Error> {
    let mut image = Image::open(path, position)?;
    if let Some(first) = first {
        if first.band != image.band {
            return Err(Error::Input(format!(
                "it is in {}, and the others in {}",
                image.band, first.band
            )));
        }
        image.camera.crowded = Some(first.crowded);
    }
    Exposure::new(image, position)
}

fn measure(
    exposures: &Images,
    templates: &Images,
    unread: &[(String, String)],
    position: [f64; 2],
    aim: Aim,
) -> Result<String, serde_json::Error> {
    let curve = light_curve(&exposures.read, &templates.read, position, aim);
    let mut points = Vec::new();
    let mut left_out: Vec<Without> = unread
        .iter()
        .map(|(image, why)| Without {
            image,
            why: why.clone(),
        })
        .collect();
    let named = curve.points.iter().zip(&exposures.names);
    for ((point, image), exposure) in named.zip(&exposures.read) {
        match point {
            Ok(point) => points.push(PointOf {
                image,
                band: &exposure.band,
                mjd: point.mjd,
                flux: point.flux,
                error: point.error,
                reference: point.reference.map(|r| r.0),
                reference_error: point.reference.map(|r| r.1),
                zero_point: point.zero_point.map(|z| z.0),
                stars: point.zero_point.map_or(0, |z| z.1),
                templates: point
                    .templates
                    .iter()
                    .map(|&t| templates.names[t].as_str())
                    .collect(),
            }),
            Err(why) => left_out.push(Without {
                image,
                why: why.to_string(),
            }),
        }
    }
    serde_json::to_string(&Measured {
        points,
        left_out,
        position: curve.position,
        offset: curve.offset,
        detected: curve.detected,
    })
}
