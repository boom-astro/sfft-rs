use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use ndarray::{Array2, Axis, s};
use phot::Exposure;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use skydiff::Stack;

use crate::subtract::{Quality, Subtracted};
use crate::{Candidate, Error, Plate, Shape, Stacked};

const MAGIC: &[u8; 8] = b"SFFTALR2";
const OLD_MAGIC: &[u8; 8] = b"SFFTALR1";
/// Signal-to-noise ratios are stored in steps up to a limit, and by their logarithm
/// beyond.
const STEP: f32 = 0.2;
const LIMIT: f32 = 10.0;
const FAR_STEP: f32 = 0.005;
/// What stands for no value.
const NONE: i16 = i16::MIN;
/// The step of the logarithm of the stored errors.
const LOG_STEP: f32 = 0.02;
/// The images are stored in squares with this side, so that a flux at one place takes
/// only a small part of the file.
pub(crate) const TILE: usize = 128;
/// The steps of a cutout's pixels near zero, for each unit of the noise.
const FINE: f32 = 50.0;
/// The offsets within a pixel that the response is stored at.
const PHASES: usize = 11;
/// What a source weighs in the pixels up to this far from its own, for as many offsets
/// within that pixel along both axes, tells how much each reference counts for it.
const HALF: usize = 2;
const ACROSS: usize = 2 * HALF + 1;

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
    /// Whether the image told which pixels cosmic rays hit.
    #[serde(default = "marked")]
    pub rays_marked: bool,
    /// The flux that a source of flux 1 has at the nearest pixel, by where it is
    /// within the pixel.
    pub(crate) response: Vec<f64>,
    pub candidates: Vec<Candidate>,
    /// If it is not one image but many together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stacked: Option<Stacked>,
}

fn marked() -> bool {
    true
}

/// A [`Header`] with its images, which are those of the detector.
pub struct Pack {
    pub header: Header,
    /// The flux of a source at every pixel over its error, in steps.
    ratio: Array2<i16>,
    /// The error, in steps of its logarithm.
    error: Array2<u8>,
    /// Around each candidate.
    pub cutouts: Vec<Cutouts>,
    /// Which references have no part in each pixel, a bit for each, and how much a pixel
    /// of each counts.
    holes: Array2<u32>,
    weights: Vec<f32>,
    core: Vec<f32>,
}

/// A reference as its pack has it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reference {
    pub name: String,
    pub mjd: f64,
    /// The flux scale of the new image over its own.
    pub scale: f64,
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

/// The flux of a source in the middle of each pixel, and its error, in nanojanskys; NaN
/// where there is none.
#[derive(Debug, Clone, PartialEq)]
pub struct Maps {
    pub flux: Array2<f32>,
    pub error: Array2<f32>,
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
        subtracted: &Subtracted,
    ) -> Pack {
        header.noise = science.noise;
        let part = |i: usize| i as f64 / (ACROSS - 1) as f64 - 0.5;
        let step = |i: usize| i as isize - HALF as isize;
        let core = (0..ACROSS.pow(4)).map(|i| {
            let [v, u, y, x] = [3, 2, 1, 0].map(|k| i / ACROSS.pow(k) % ACROSS);
            let light = shape.light([step(y), step(x)], [part(v), part(u)]);
            light.powi(2) as f32
        });
        let response = |offset| shape.response(offset);
        Pack {
            holes: subtracted.holes.clone(),
            weights: subtracted.weights.clone(),
            core: core.collect(),
            ..Pack::of(header, response, &stack.flux, &stack.error, cutouts)
        }
    }

    /// From the flux that a source would have at each pixel, and its error. `response` is
    /// the part of it that is left this far from the middle of the pixel.
    pub(crate) fn of(
        mut header: Header,
        response: impl Fn([f64; 2]) -> f64,
        flux: &Array2<f32>,
        error: &Array2<f32>,
        cutouts: Vec<Cutouts>,
    ) -> Pack {
        let phase = |i: usize| i as f64 / (PHASES - 1) as f64 - 0.5;
        let least = smallest(error);
        header.response = (0..PHASES * PHASES)
            .map(|i| response([phase(i / PHASES), phase(i % PHASES)]))
            .chain([f64::from(least)])
            .collect();
        header.depth = f64::from(median(error));
        let ratio = ndarray::Zip::from(flux)
            .and(error)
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
        let error = error.mapv(|error| {
            if error.is_finite() && error > 0.0 {
                (1.0 + (error / least).ln() / LOG_STEP)
                    .round()
                    .clamp(1.0, 255.0) as u8
            } else {
                0
            }
        });
        Pack {
            header,
            ratio,
            error,
            cutouts,
            holes: Array2::zeros((0, 0)),
            weights: Vec::new(),
            core: Vec::new(),
        }
    }

    /// Only what a file says about its image, without the images.
    pub fn header(path: &Path) -> Result<Header, Error> {
        Packed::open(path)?.header()
    }

    /// What a file says about its image, with the cutouts of some candidates. Those of
    /// others are empty.
    pub fn shown(path: &Path, some: &[usize]) -> Result<(Header, Vec<Cutouts>), Error> {
        let pack = Packed::open(path)?;
        let header = pack.header()?;
        let mut cutouts = vec![Cutouts::default(); header.candidates.len()];
        for &i in some {
            cutouts[i] = pack.cutouts(i)?;
        }
        Ok((header, cutouts))
    }

    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let (ny, nx) = self.ratio.dim();
        let corners =
            (0..ny.div_ceil(TILE)).flat_map(|y| (0..nx.div_ceil(TILE)).map(move |x| (y, x)));
        let corners: Vec<(usize, usize)> = corners.collect();
        let tiles: Vec<Vec<u8>> = corners.par_iter().map(|at| self.tile(*at)).collect();
        let holes = match self.weights.is_empty() {
            true => Vec::new(),
            false => corners.par_iter().map(|at| self.missing(*at)).collect(),
        };
        let noise = self.header.noise as f32;
        let cutouts = self.cutouts.par_iter().map(|c| {
            // Steps grow with the light, as its noise does.
            let steps = c.values.iter().map(|v| match (v / noise).asinh() * FINE {
                v if v.is_finite() => v.round() as i16,
                _ => i16::MIN,
            });
            let bytes: Vec<u8> = steps.flat_map(i16::to_le_bytes).collect();
            if bytes.is_empty() {
                bytes
            } else {
                deflated(&bytes)
            }
        });
        let cutouts: Vec<Vec<u8>> = cutouts.collect();
        let header = deflated(&serde_json::to_vec(&self.header)?);
        let sizes = |blocks: &[Vec<u8>]| blocks.iter().map(Vec::len).collect();
        let past = self.header.references.iter();
        let past = past.map(|(name, mjd, quality)| Reference {
            name: name.clone(),
            mjd: *mjd,
            scale: quality.scale,
        });
        let front = Front {
            plate: self.header.plate.clone(),
            response: self.header.response.clone(),
            noise: self.header.noise,
            header: header.len(),
            tiles: sizes(&tiles),
            cutouts: sizes(&cutouts),
            holes: sizes(&holes),
            weights: self.weights.clone(),
            core: self.core.clone(),
            references: past.collect(),
        };
        let blocks = [vec![header], tiles, cutouts, holes].concat();
        write_blocks(path, &front, &blocks)
    }

    /// Writes a file of the old format again in this one, with the same values. `false` if
    /// it is not of the old format.
    pub fn repack(path: &Path) -> Result<bool, Error> {
        let mut from = BufReader::new(File::open(path)?);
        let mut magic = [0; 8];
        from.read_exact(&mut magic)?;
        if &magic != OLD_MAGIC {
            return Ok(false);
        }
        let mut block = || {
            let mut length = [0; 8];
            from.read_exact(&mut length)?;
            let mut bytes = vec![0; u64::from_le_bytes(length) as usize];
            from.read_exact(&mut bytes)?;
            inflated(&bytes)
        };
        let header: Header = serde_json::from_slice(&block()?)?;
        let [ny, nx] = header.plate.shape;
        let blocks = [block()?, block()?, block()?, block()?, block()?];
        let [low, high, error, _, stamps] = blocks;
        let plane = |mut bytes: Vec<u8>| {
            for row in bytes.chunks_exact_mut(nx) {
                let mut last = 0_u8;
                for v in row {
                    last = last.wrapping_add(*v);
                    *v = last;
                }
            }
            let plane = Array2::from_shape_vec((ny, nx), bytes);
            plane.map_err(|_| Error::Input("an image has another shape".into()))
        };
        let (low, high, error) = (plane(low)?, plane(high)?, plane(error)?);
        let ratio = ndarray::Zip::from(&low)
            .and(&high)
            .map_collect(|low, high| i16::from_le_bytes([*low, *high]));
        let mut cutouts = Vec::new();
        let mut rest = &stamps[..];
        while let Some((side, after)) = rest.split_first_chunk::<4>() {
            let side = u32::from_le_bytes(*side) as usize;
            let short = || Error::Input("a cutout is cut short".into());
            let (steps, after) = after.split_at_checked(6 * side * side).ok_or_else(short)?;
            let values = light(steps, header.noise);
            cutouts.push(Cutouts { side, values });
            rest = after;
        }
        let pack = Pack {
            header,
            ratio,
            error,
            cutouts,
            holes: Array2::zeros((0, 0)),
            weights: Vec::new(),
            core: Vec::new(),
        };
        pack.write(path)?;
        Ok(true)
    }

    /// The differences between neighbours, which are alike, take less space.
    fn tile(&self, (y, x): (usize, usize)) -> Vec<u8> {
        let (ny, nx) = self.ratio.dim();
        let ends = |i: usize, n: usize| i * TILE..((i + 1) * TILE).min(n);
        let part = s![ends(y, ny), ends(x, nx)];
        let mut bytes = Vec::with_capacity(3 * TILE * TILE);
        let mut put = |values: &mut dyn Iterator<Item = u8>| {
            let mut last = 0_u8;
            bytes.extend(values.map(|v| v.wrapping_sub(std::mem::replace(&mut last, v))));
        };
        let ratio = self.ratio.slice(part);
        put(&mut ratio.iter().map(|v| v.to_le_bytes()[0]));
        put(&mut ratio.iter().map(|v| v.to_le_bytes()[1]));
        put(&mut self.error.slice(part).iter().copied());
        deflated(&bytes)
    }

    /// The holes of a square, with some pixels around it.
    fn missing(&self, (y, x): (usize, usize)) -> Vec<u8> {
        let (ny, nx) = self.holes.dim();
        let part = self.holes.slice(s![wide(y, ny), wide(x, nx)]);
        let planes = (0..self.weights.len().div_ceil(8)).flat_map(|k| {
            let bytes = part.iter().map(move |v| v.to_le_bytes()[k]);
            bytes.collect::<Vec<u8>>()
        });
        deflated(&planes.collect::<Vec<u8>>())
    }
}

/// The rows or columns of a square with those that the sources in it reach.
fn wide(i: usize, n: usize) -> std::ops::Range<usize> {
    (i * TILE).saturating_sub(HALF)..((i + 1) * TILE + HALF).min(n)
}

/// What is needed to find and read the parts of a file.
#[derive(Serialize, Deserialize)]
struct Front {
    plate: Plate,
    response: Vec<f64>,
    noise: f64,
    /// The bytes that each part takes, one after another.
    header: usize,
    tiles: Vec<usize>,
    cutouts: Vec<usize>,
    /// Files of before have none of these.
    #[serde(default)]
    holes: Vec<usize>,
    #[serde(default)]
    weights: Vec<f32>,
    #[serde(default)]
    core: Vec<f32>,
    #[serde(default)]
    references: Vec<Reference>,
}

/// A [`Pack`] in a file, of which only what is asked for is read.
pub struct Packed {
    file: File,
    front: Front,
    /// Where the header starts.
    start: usize,
}

impl Packed {
    pub fn open(path: &Path) -> Result<Packed, Error> {
        let mut file = File::open(path)?;
        let (mut magic, mut length) = ([0; 8], [0; 8]);
        file.read_exact(&mut magic)?;
        if &magic != MAGIC {
            let path = path.display();
            return Err(Error::Input(if &magic == OLD_MAGIC {
                format!("{path} is of the old format, which `repack` changes")
            } else {
                format!("{path} is no measured image")
            }));
        }
        file.read_exact(&mut length)?;
        let length = u64::from_le_bytes(length) as usize;
        let front = inflated(&bytes(&file, 16, length)?)?;
        Ok(Packed {
            file,
            front: serde_json::from_slice(&front)?,
            start: 16 + length,
        })
    }

    pub fn header(&self) -> Result<Header, Error> {
        let bytes = bytes(&self.file, self.start, self.front.header)?;
        Ok(serde_json::from_slice(&inflated(&bytes)?)?)
    }

    /// What is around a candidate.
    pub fn cutouts(&self, i: usize) -> Result<Cutouts, Error> {
        let sizes = &self.front.cutouts;
        let Some(&size) = sizes.get(i).filter(|size| **size > 0) else {
            return Ok(Cutouts::default());
        };
        let tiles: usize = self.front.tiles.iter().sum();
        let before: usize = sizes[..i].iter().sum();
        let start = self.start + self.front.header + tiles + before;
        let bytes = inflated(&bytes(&self.file, start, size)?)?;
        Ok(Cutouts {
            side: (bytes.len() / 6).isqrt(),
            values: light(&bytes, self.front.noise),
        })
    }

    /// The fluxes of sources on the sky, right ascension and declination in degrees;
    /// `None` where this image has none.
    pub fn fluxes(&self, places: &[[f64; 2]]) -> Result<Vec<Option<Forced>>, Error> {
        let [_, nx] = self.front.plate.shape;
        let mut fluxes = vec![None; places.len()];
        for (tile, places) in self.by_tile(places) {
            let bytes = self.tile(tile)?;
            let size = bytes.len() / 3;
            let width = TILE.min(nx - tile % nx.div_ceil(TILE) * TILE);
            for (i, at) in places {
                let p = at.map(|v| v.round().max(0.0) as usize);
                let k = p[0] % TILE * width + p[1] % TILE;
                let values = [0, 1, 2].map(|plane| bytes.get(plane * size + k).copied());
                if let [Some(low), Some(high), Some(error)] = values {
                    let offset = [at[0] - p[0] as f64, at[1] - p[1] as f64];
                    fluxes[i] = self.flux(i16::from_le_bytes([low, high]), error, offset);
                }
            }
        }
        Ok(fluxes)
    }

    /// The references from before a time (MJD), and how much of all together each counts.
    /// Files of before do not tell that, as if all counted the same.
    pub(crate) fn older(&self, header: &Header, time: f64) -> Vec<(String, f64)> {
        let weights = &self.front.weights;
        let known = weights.len() == header.references.len();
        let weight = |i: usize| if known { f64::from(weights[i]) } else { 1.0 };
        let sum: f64 = (0..header.references.len()).map(weight).sum();
        let references = header.references.iter().enumerate();
        let older = references.filter(|(_, (_, mjd, _))| *mjd <= time);
        older
            .map(|(i, (name, ..))| (name.clone(), weight(i) / sum))
            .collect()
    }

    /// The references that it was compared with; none in files of before.
    pub fn references(&self) -> &[Reference] {
        &self.front.references
    }

    /// How much of the light of a source at each place comes from each of the references;
    /// `None` where that is not known.
    pub fn shares(&self, places: &[[f64; 2]]) -> Result<Vec<Option<Vec<f64>>>, Error> {
        let mut shares = vec![None; places.len()];
        let front = &self.front;
        if front.holes.is_empty() {
            return Ok(shares);
        }
        let [ny, nx] = front.plate.shape;
        let across = nx.div_ceil(TILE);
        for (tile, places) in self.by_tile(places) {
            let bytes = self.missing(tile)?;
            let (rows, columns) = (wide(tile / across, ny), wide(tile % across, nx));
            let size = rows.len() * columns.len();
            for (i, at) in places {
                let near = at.map(f64::round);
                let part = |k: usize| ((at[k] - near[k] + 0.5) * (ACROSS - 1) as f64).round();
                let first = (part(0) as usize * ACROSS + part(1) as usize) * ACROSS.pow(2);
                let core = &front.core[first..first + ACROSS.pow(2)];
                let mut sums = vec![0.0; front.weights.len()];
                let mut all = 0.0;
                for (k, light) in core.iter().enumerate() {
                    let step = |i: usize, k: usize| near[i] as isize + k as isize - HALF as isize;
                    let on = |v: isize, range: &std::ops::Range<usize>| {
                        let v = usize::try_from(v).ok().filter(|v| range.contains(v));
                        v.map(|v| v - range.start)
                    };
                    let y = on(step(0, k / ACROSS), &rows);
                    let Some((y, x)) = y.zip(on(step(1, k % ACROSS), &columns)) else {
                        continue;
                    };
                    let p = y * columns.len() + x;
                    let there = |r: usize| bytes[r / 8 * size + p] >> (r % 8) & 1 == 0;
                    let counts = front.weights.iter().enumerate().filter(|(r, _)| there(*r));
                    let sum: f32 = counts.clone().map(|(_, weight)| weight).sum();
                    if sum > 0.0 {
                        all += f64::from(*light);
                        counts.for_each(|(r, weight)| sums[r] += f64::from(light * weight / sum));
                    }
                }
                if all > 0.0 {
                    shares[i] = Some(sums.into_iter().map(|sum| sum / all).collect());
                }
            }
        }
        Ok(shares)
    }

    /// The numbers and pixels of places on the sky that are on the image, by its squares.
    fn by_tile(&self, places: &[[f64; 2]]) -> BTreeMap<usize, Vec<(usize, [f64; 2])>> {
        let [ny, nx] = self.front.plate.shape;
        let mut tiles: BTreeMap<usize, Vec<(usize, [f64; 2])>> = BTreeMap::new();
        for (i, sky) in places.iter().enumerate() {
            let on = |at: &[f64; 2]| {
                let on = |v: f64, n: usize| v > -0.5 && v.round() < n as f64;
                on(at[0], ny) && on(at[1], nx)
            };
            if let Some(at) = self.front.plate.pixel(*sky).filter(on) {
                let [y, x] = at.map(|v| v.round().max(0.0) as usize / TILE);
                tiles
                    .entry(y * nx.div_ceil(TILE) + x)
                    .or_default()
                    .push((i, at));
            }
        }
        tiles
    }

    /// The whole image. A source that is not in the middle of a pixel shows
    /// [`Packed::response`] of its flux on the nearest one.
    pub fn maps(&self) -> Result<Maps, Error> {
        let [ny, nx] = self.front.plate.shape;
        let empty = || Array2::from_elem((ny, nx), f32::NAN);
        let (mut flux, mut error) = (empty(), empty());
        let across = nx.div_ceil(TILE);
        let tiles = flux.axis_chunks_iter_mut(Axis(0), TILE).into_par_iter();
        tiles
            .zip(error.axis_chunks_iter_mut(Axis(0), TILE))
            .enumerate()
            .try_for_each(|(y, (mut flux, mut error))| {
                let flux = flux.axis_chunks_iter_mut(Axis(1), TILE);
                let error = error.axis_chunks_iter_mut(Axis(1), TILE);
                for (x, (mut flux, mut error)) in flux.zip(error).enumerate() {
                    let bytes = self.tile(y * across + x)?;
                    let size = flux.len();
                    if bytes.len() != 3 * size {
                        return Err(Error::Input("an image is cut short".into()));
                    }
                    for (k, (flux, error)) in flux.iter_mut().zip(&mut error).enumerate() {
                        let ratio = i16::from_le_bytes([bytes[k], bytes[size + k]]);
                        if let Some(one) = self.flux(ratio, bytes[2 * size + k], [0.0; 2]) {
                            (*flux, *error) = (one.flux as f32, one.error as f32);
                        }
                    }
                }
                Ok(())
            })?;
        Ok(Maps { flux, error })
    }

    /// The low and high bytes of the ratios and the errors of a square, one after another.
    pub(crate) fn tile(&self, tile: usize) -> Result<Vec<u8>, Error> {
        let short = || Error::Input("an image is cut short".into());
        let length = *self.front.tiles.get(tile).ok_or_else(short)?;
        let before: usize = self.front.tiles[..tile].iter().sum();
        let start = self.start + self.front.header + before;
        let mut bytes = inflated(&bytes(&self.file, start, length)?)?;
        let size = bytes.len() / 3;
        for plane in bytes.chunks_exact_mut(size.max(1)) {
            let mut last = 0_u8;
            for v in plane {
                last = last.wrapping_add(*v);
                *v = last;
            }
        }
        Ok(bytes)
    }

    /// The holes of a square, as many bytes for each eight references as it has pixels.
    fn missing(&self, tile: usize) -> Result<Vec<u8>, Error> {
        let front = &self.front;
        let before = front.tiles.iter().chain(&front.cutouts);
        let before: usize = before.chain(&front.holes[..tile]).sum();
        let start = self.start + front.header + before;
        inflated(&bytes(&self.file, start, front.holes[tile])?)
    }

    /// The flux from its stored steps, for a source this far from the middle of the pixel.
    fn flux(&self, ratio: i16, error: u8, offset: [f64; 2]) -> Option<Forced> {
        if ratio == NONE || error == 0 {
            return None;
        }
        let size = Packed::ratio(ratio.unsigned_abs());
        let ratio = f64::from(size.copysign(f32::from(ratio)));
        let error = f64::from(self.error(error));
        let response = self.response(offset);
        Some(Forced {
            flux: ratio * error / response,
            error: error / response,
        })
    }

    /// The signal-to-noise ratio of its stored steps.
    pub(crate) fn ratio(steps: u16) -> f32 {
        let over = f32::from(steps) - LIMIT / STEP;
        if over > 0.0 {
            LIMIT * (over * FAR_STEP).exp()
        } else {
            f32::from(steps) * STEP
        }
    }

    /// The error of its stored steps, if they are not 0.
    pub(crate) fn error(&self, steps: u8) -> f32 {
        let least = self.front.response[PHASES * PHASES] as f32;
        least * ((f32::from(steps) - 1.0) * LOG_STEP).exp()
    }

    pub(crate) fn plate(&self) -> &Plate {
        &self.front.plate
    }

    /// The flux on the nearest pixel of a source of flux 1 this far from its middle.
    pub fn response(&self, offset: [f64; 2]) -> f64 {
        let part = |v: f64| {
            let v = ((v + 0.5) * (PHASES - 1) as f64).clamp(0.0, (PHASES - 1) as f64);
            let first = (v as usize).min(PHASES - 2);
            (first, v - first as f64)
        };
        let ((i, v), (j, u)) = (part(offset[0]), part(offset[1]));
        let at = |i: usize, j: usize| self.front.response[i * PHASES + j];
        let row = |i: usize| at(i, j) * (1.0 - u) + at(i, j + 1) * u;
        row(i) * (1.0 - v) + row(i + 1) * v
    }

    /// Writes the file again with another header.
    pub fn rewrite(self, path: &Path, header: &Header) -> Result<(), Error> {
        let rest = self.start + self.front.header;
        let length = self.file.metadata()?.len() as usize - rest;
        let rest = bytes(&self.file, rest, length)?;
        let header = deflated(&serde_json::to_vec(header)?);
        let front = Front {
            header: header.len(),
            ..self.front
        };
        write_blocks(path, &front, &[header, rest])
    }
}

fn write_blocks(path: &Path, front: &Front, blocks: &[Vec<u8>]) -> Result<(), Error> {
    let front = deflated(&serde_json::to_vec(front)?);
    let part = path.with_extension("part");
    let mut out = BufWriter::new(File::create(&part)?);
    out.write_all(MAGIC)?;
    out.write_all(&(front.len() as u64).to_le_bytes())?;
    out.write_all(&front)?;
    for block in blocks {
        out.write_all(block)?;
    }
    out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(std::fs::rename(part, path)?)
}

/// The pixels of cutouts from their steps.
fn light(steps: &[u8], noise: f64) -> Vec<f32> {
    let steps = steps.as_chunks::<2>().0.iter();
    let values = steps.map(|b| match i16::from_le_bytes(*b) {
        i16::MIN => f32::NAN,
        v => (f32::from(v) / FINE).sinh() * noise as f32,
    });
    values.collect()
}

fn bytes(file: &File, start: usize, length: usize) -> Result<Vec<u8>, Error> {
    let mut bytes = vec![0; length];
    file.read_exact_at(&mut bytes, start as u64)?;
    Ok(bytes)
}

fn deflated(bytes: &[u8]) -> Vec<u8> {
    let mut out = DeflateEncoder::new(Vec::new(), Compression::new(4));
    out.write_all(bytes)
        .and_then(|()| out.finish())
        .expect("a vector can be written to")
}

fn inflated(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    DeflateDecoder::new(bytes).read_to_end(&mut out)?;
    Ok(out)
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
