use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use ndarray::{Array2, Axis};
use phot::Exposure;
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sfft::Stack;

use crate::subtract::Quality;
use crate::{Candidate, Error, Plate, Shape};

const MAGIC: &[u8; 8] = b"SFFTALR1";
/// Signal-to-noise ratios are stored in steps up to a limit, and by their logarithm
/// beyond.
const STEP: f32 = 0.2;
const LIMIT: f32 = 10.0;
const FAR_STEP: f32 = 0.005;
/// What stands for no value.
const NONE: i16 = i16::MIN;
/// The step of the logarithm of the stored errors.
const LOG_STEP: f32 = 0.02;
/// Bright pixels are stored by the logarithm of their light, from this many times the
/// noise.
const BRIGHT: f32 = 20.0;
/// The steps of a cutout's pixels near zero, for each unit of the noise.
const FINE: f32 = 50.0;
/// The offsets within a pixel that the response is stored at.
const PHASES: usize = 11;

/// What is kept of a new image less its references: enough to measure any place in it
/// again, in a tenth of the size of the image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    pub name: String,
    pub band: String,
    /// The detector's number.
    pub detector: i32,
    /// The middle of the exposure (UTC).
    pub mjd: f64,
    /// Seconds.
    pub exposure_time: Option<f64>,
    pub plate: Plate,
    /// The median error of a flux, and the noise of a pixel of blank sky, in
    /// nanojanskys.
    pub depth: f64,
    pub noise: f64,
    /// The names of the references with how well they matched and when they were taken.
    pub references: Vec<(String, f64, Quality)>,
    /// The part of the detector with a difference.
    pub covered: f64,
    /// The flux that a source of flux 1 has at the nearest pixel, by where it is
    /// within the pixel.
    pub(crate) response: Vec<f64>,
    pub candidates: Vec<Candidate>,
}

/// A [`Header`] with its images, which are those of the detector.
pub struct Pack {
    pub header: Header,
    /// The flux of a source at every pixel over its error, in steps.
    ratio: Array2<i16>,
    /// The error, in steps of its logarithm.
    error: Array2<u8>,
    /// How bright the new image is.
    bright: Array2<u8>,
    /// Around each candidate.
    pub cutouts: Vec<Cutouts>,
}

/// The new image, the reference and the difference around a candidate, in
/// nanojanskys, square and with the candidate's pixel in the middle. Empty if it is
/// unlikely to be real.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Cutouts {
    pub side: usize,
    /// Rows of the three images one after another; missing pixels are NaN.
    pub values: Vec<f32>,
}

/// A flux measured where a source is known to be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Forced {
    pub flux: f64,
    pub error: f64,
}

impl std::fmt::Display for Header {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "{}: {} candidates, {} references, {:.0} nJy deep, {:.0}% covered",
            self.name,
            self.candidates.len(),
            self.references.len(),
            self.depth,
            100.0 * self.covered
        )
    }
}

impl Pack {
    pub fn new(
        mut header: Header,
        shape: &Shape,
        stack: &Stack,
        science: &Exposure,
        cutouts: Vec<Cutouts>,
    ) -> Pack {
        let phase = |i: usize| i as f64 / (PHASES - 1) as f64 - 0.5;
        header.response = (0..PHASES * PHASES)
            .map(|i| shape.response([phase(i / PHASES), phase(i % PHASES)]))
            .collect();
        let least = smallest(&stack.error);
        header.depth = f64::from(median(&stack.error));
        let ratio = ndarray::Zip::from(&stack.flux)
            .and(&stack.error)
            .par_map_collect(|flux, error| {
                let ratio = flux / error;
                if !ratio.is_finite() {
                    return NONE;
                }
                let size = ratio.abs();
                let code = if size > LIMIT {
                    LIMIT / STEP + (size / LIMIT).ln() / FAR_STEP
                } else {
                    size / STEP
                };
                code.round().copysign(ratio) as i16
            });
        let error = stack.error.mapv(|error| {
            if error.is_finite() && error > 0.0 {
                (1.0 + (error / least).ln() / LOG_STEP)
                    .round()
                    .clamp(1.0, 255.0) as u8
            } else {
                0
            }
        });
        let noise = science.noise as f32;
        let bright = science.image.mapv(|v| {
            let over = v / noise / BRIGHT;
            if over > 1.0 {
                (1.0 + 4.0 * over.log2()).min(255.0) as u8
            } else {
                0
            }
        });
        header.noise = science.noise;
        header.response.push(f64::from(least));
        Pack {
            header,
            ratio,
            error,
            bright,
            cutouts,
        }
    }

    fn least(&self) -> f32 {
        self.header.response[PHASES * PHASES] as f32
    }

    /// The signal-to-noise ratio of the difference at a pixel; `None` where there is
    /// none.
    pub fn ratio(&self, p: [usize; 2]) -> Option<f32> {
        let code = *self.ratio.get(p)?;
        if code == NONE {
            return None;
        }
        let over = f32::from(code.abs()) - LIMIT / STEP;
        let size = if over > 0.0 {
            LIMIT * (over * FAR_STEP).exp()
        } else {
            f32::from(code.abs()) * STEP
        };
        Some(size.copysign(f32::from(code)))
    }

    fn error(&self, p: [usize; 2]) -> Option<f32> {
        let error = *self.error.get(p)?;
        (error > 0).then(|| self.least() * (f32::from(error - 1) * LOG_STEP).exp())
    }

    /// The light of a bright pixel of the new image over its noise, or 0.
    pub fn bright(&self, p: [usize; 2]) -> f32 {
        match self.bright.get(p) {
            Some(&v) if v > 0 => BRIGHT * (f32::from(v - 1) / 4.0).exp2(),
            _ => 0.0,
        }
    }

    /// The flux of a source on the sky, right ascension and declination in degrees;
    /// `None` where this image has none.
    pub fn flux(&self, sky: [f64; 2]) -> Option<Forced> {
        let at = self.header.plate.pixel(sky)?;
        let p = at.map(|v| v.round().max(0.0) as usize);
        let (ratio, error) = (f64::from(self.ratio(p)?), f64::from(self.error(p)?));
        let response = self.response([at[0] - p[0] as f64, at[1] - p[1] as f64]);
        Some(Forced {
            flux: ratio * error / response,
            error: error / response,
        })
    }

    fn response(&self, offset: [f64; 2]) -> f64 {
        let part = |v: f64| {
            let v = ((v + 0.5) * (PHASES - 1) as f64).clamp(0.0, (PHASES - 1) as f64);
            let first = (v as usize).min(PHASES - 2);
            (first, v - first as f64)
        };
        let ((i, v), (j, u)) = (part(offset[0]), part(offset[1]));
        let at = |i: usize, j: usize| self.header.response[i * PHASES + j];
        let row = |i: usize| at(i, j) * (1.0 - u) + at(i, j + 1) * u;
        row(i) * (1.0 - v) + row(i + 1) * v
    }

    pub fn write(&self, path: &Path) -> Result<(), Error> {
        // Neighbours are alike, so their differences take less space.
        let low = |v: i16| v.to_le_bytes()[0];
        let high = |v: i16| v.to_le_bytes()[1];
        let planes = [
            deflated_rows(&self.ratio.mapv(low)),
            deflated_rows(&self.ratio.mapv(high)),
            deflated_rows(&self.error),
            deflated_rows(&self.bright),
        ];
        let part = path.with_extension("part");
        let mut out = BufWriter::new(File::create(&part)?);
        out.write_all(MAGIC)?;
        write_json(&mut out, &self.header)?;
        for plane in planes {
            out.write_all(&(plane.len() as u64).to_le_bytes())?;
            out.write_all(&plane)?;
        }
        let mut cutouts = Vec::new();
        let noise = self.header.noise as f32;
        for c in &self.cutouts {
            cutouts.extend((c.side as u32).to_le_bytes());
            // Steps grow with the light, as its noise does.
            let steps = c.values.iter().map(|v| match (v / noise).asinh() * FINE {
                v if v.is_finite() => v.round() as i16,
                _ => i16::MIN,
            });
            cutouts.extend(steps.flat_map(i16::to_le_bytes));
        }
        let cutouts = deflated(&cutouts)?;
        out.write_all(&(cutouts.len() as u64).to_le_bytes())?;
        out.write_all(&cutouts)?;
        out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(part, path)?;
        Ok(())
    }

    /// Only what a file says about its image, without the images.
    pub fn header(path: &Path) -> Result<Header, Error> {
        read_json(&mut opened(path)?)
    }

    /// What a file says about its image, with the cutouts of some candidates. Those of
    /// others are empty.
    pub fn shown(path: &Path, some: &[usize]) -> Result<(Header, Vec<Cutouts>), Error> {
        let mut from = opened(path)?;
        let header: Header = read_json(&mut from)?;
        for _ in 0..4 {
            let mut length = [0; 8];
            from.read_exact(&mut length)?;
            from.seek_relative(u64::from_le_bytes(length) as i64)?;
        }
        let cutouts = cutouts(&block(&mut from)?, header.noise, |i| some.contains(&i))?;
        Ok((header, cutouts))
    }

    pub fn read(path: &Path) -> Result<Pack, Error> {
        let mut from = opened(path)?;
        let header: Header = read_json(&mut from)?;
        let shape = (header.plate.shape[0], header.plate.shape[1]);
        let mut plane = || block(&mut from);
        let planes = [plane()?, plane()?, plane()?, plane()?];
        let planes: Vec<Array2<u8>> = planes
            .par_iter()
            .map(|plane| inflated_rows(plane, shape))
            .collect::<Result<_, Error>>()?;
        let Ok([low, high, error, bright]) = <[Array2<u8>; 4]>::try_from(planes) else {
            return Err(Error::Input("an image is missing".into()));
        };
        let ratio = ndarray::Zip::from(&low)
            .and(&high)
            .par_map_collect(|low, high| i16::from_le_bytes([*low, *high]));
        let cutouts = cutouts(&block(&mut from)?, header.noise, |_| true)?;
        Ok(Pack {
            header,
            ratio,
            error,
            bright,
            cutouts,
        })
    }
}

fn cutouts(
    block: &[u8],
    noise: f64,
    wanted: impl Fn(usize) -> bool,
) -> Result<Vec<Cutouts>, Error> {
    let bytes = inflated(block)?;
    let mut rest = &bytes[..];
    let mut cutouts = Vec::new();
    while let Some((side, after)) = rest.split_first_chunk::<4>() {
        let side = u32::from_le_bytes(*side) as usize;
        let short = || Error::Input("a cutout is cut short".into());
        let (values, after) = after.split_at_checked(6 * side * side).ok_or_else(short)?;
        rest = after;
        if !wanted(cutouts.len()) {
            cutouts.push(Cutouts::default());
            continue;
        }
        let steps = values.as_chunks::<2>().0.iter();
        let values = steps.map(|b| match i16::from_le_bytes(*b) {
            i16::MIN => f32::NAN,
            v => (f32::from(v) / FINE).sinh() * noise as f32,
        });
        cutouts.push(Cutouts {
            side,
            values: values.collect(),
        });
    }
    Ok(cutouts)
}

fn opened(path: &Path) -> Result<BufReader<File>, Error> {
    let mut from = BufReader::new(File::open(path)?);
    let mut magic = [0; 8];
    from.read_exact(&mut magic)?;
    if &magic == MAGIC {
        Ok(from)
    } else {
        Err(Error::Input(format!(
            "{} is no measured image",
            path.display()
        )))
    }
}

fn write_json(out: &mut impl Write, value: &impl Serialize) -> Result<(), Error> {
    let bytes = deflated(&serde_json::to_vec(value)?)?;
    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
    out.write_all(&bytes)?;
    Ok(())
}

fn read_json<T: DeserializeOwned>(from: &mut impl Read) -> Result<T, Error> {
    Ok(serde_json::from_slice(&inflated(&block(from)?)?)?)
}

/// The next block of bytes, after its length.
fn block(from: &mut impl Read) -> Result<Vec<u8>, Error> {
    let mut length = [0; 8];
    from.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let mut bytes = Vec::new();
    if from.take(length).read_to_end(&mut bytes)? as u64 == length {
        Ok(bytes)
    } else {
        Err(Error::Input("the file is cut short".into()))
    }
}

fn deflated(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = DeflateEncoder::new(Vec::new(), Compression::new(4));
    out.write_all(bytes)?;
    Ok(out.finish()?)
}

fn inflated(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    DeflateDecoder::new(bytes).read_to_end(&mut out)?;
    Ok(out)
}

/// The differences between neighbours along each row.
fn deflated_rows(plane: &Array2<u8>) -> Vec<u8> {
    let mut out = plane.as_standard_layout().into_owned();
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .for_each(|mut row| {
            let mut last = 0_u8;
            for v in &mut row {
                (last, *v) = (*v, v.wrapping_sub(last));
            }
        });
    let bytes: Vec<u8> = out.into_iter().collect();
    deflated(&bytes).expect("a vector can be written to")
}

fn inflated_rows(bytes: &[u8], shape: (usize, usize)) -> Result<Array2<u8>, Error> {
    let plane = Array2::from_shape_vec(shape, inflated(bytes)?);
    let mut plane = plane.map_err(|_| Error::Input("an image has another shape".into()))?;
    plane
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .for_each(|mut row| {
            let mut last = 0_u8;
            for v in &mut row {
                last = last.wrapping_add(*v);
                *v = last;
            }
        });
    Ok(plane)
}

fn smallest(values: &Array2<f32>) -> f32 {
    let values = values.iter().copied().filter(|v| v.is_finite() && *v > 0.0);
    let least = values.fold(f32::INFINITY, f32::min);
    if least.is_finite() { least } else { 1.0 }
}

fn median(values: &Array2<f32>) -> f32 {
    let mut values: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let k = values.len() / 2;
    if values.is_empty() {
        return f32::NAN;
    }
    *values.select_nth_unstable_by(k, f32::total_cmp).1
}
