use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::LazyLock;

use ndarray::{Array2, s};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use skydiff::Mapping;

use crate::name::is_long;
use crate::pack::{Packed, TILE};
use crate::store::{Stored, moved, separation};
use crate::{Candidate, Cutouts, Error, Header, Pack, Plate, Telescope};

/// The pixels along a side: those of a cell, and more than a cutout around them.
const SIDE: usize = 52 * TILE;
/// The least part of a source that an image must have left.
const LEFT: f64 = 0.3;
/// Fluxes further from the median of an image's place than this many errors are left out,
/// unless a source that changes by this part could have them.
const CLIP: f32 = 4.0;
const VARIES: f32 = 0.5;
/// The fewest images that can tell which of them is off.
const FEW: usize = 3;
/// The part of the errors in a square that are smaller than what stands for blank sky.
const BLANK: f64 = 0.25;
/// A candidate is the highest up to this many pixels away.
const PEAK: usize = 3;
/// Closer than this many pixels of a detector is the same place.
const SAME: f64 = 3.0;
/// Steps of the places within a pixel.
const PHASES: usize = 16;
/// Added to the variance of neighbors, whose noise is nearly the same.
const APART: f64 = 0.01;
/// What a likely candidate has: its least significance without one place of a detector, and
/// the most of others.
const REST: f64 = 3.5;
const STRONGEST: f64 = 0.6;
const CHI2: f64 = 3.0;
const MISFIT: f64 = 2.0;
const WIDEST: f64 = 1.25;
/// The least part of its flux that is left without a flaw of the references.
const KEPT: f64 = 0.7;
/// The largest part of the variance from known sources where the sky is blank.
const DARK: f64 = 0.3;
/// The scores of likely candidates on blank sky and on known sources, and of others.
const SCORES: [f64; 2] = [0.9, 0.5];
const UNLIKELY: f64 = 0.05;
/// Degrees north and east from a candidate to a place that tells how much fluxes scatter, in
/// images of Roman.
const BESIDE: [f64; 2] = [2.0 / 3600.0, 3.0 / 3600.0];
/// Pixels keep their mean time in this many steps, of at least this many days: more take
/// much more space, and a stack does not tell a time that well.
const STEPS: f64 = 64.0;
const STEP: f64 = 0.05;
/// Half the side of a cutout.
const HALF: usize = 31;

/// How the sky is cut into cells, by the size of the pixels of a detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Grid {
    Roman,
    /// The detectors of NIRCam for short waves, and those for long ones.
    Short,
    Long,
    Ztf,
    Decam,
}

impl Grid {
    pub(crate) const ALL: [Grid; 5] =
        [Grid::Roman, Grid::Short, Grid::Long, Grid::Ztf, Grid::Decam];

    pub fn of(telescope: Telescope, detector: i32) -> Grid {
        match telescope {
            Telescope::Roman => Grid::Roman,
            Telescope::Jwst if is_long(detector) => Grid::Long,
            Telescope::Jwst => Grid::Short,
            Telescope::Ztf => Grid::Ztf,
            Telescope::Decam => Grid::Decam,
        }
    }

    /// The cells from pole to pole.
    fn rows(self) -> i32 {
        match self {
            Grid::Roman => 1800,
            Grid::Short => 7200,
            Grid::Long => 3600,
            Grid::Ztf => 200,
            Grid::Decam => 750,
        }
    }

    /// The side of a cell in degrees.
    pub(crate) fn side(self) -> f64 {
        180.0 / f64::from(self.rows())
    }

    /// A pixel of a stack in degrees, half of a detector's, as each image lies on the sky
    /// in its own way.
    pub(crate) fn pixel(self) -> f64 {
        let seconds = match self {
            Grid::Roman => 0.055,
            Grid::Short => 0.0155,
            Grid::Long => 0.0315,
            Grid::Ztf => 0.5,
            Grid::Decam => 0.1315,
        };
        seconds / 3600.0
    }

    /// A detector reaches at most this far from its middle, in degrees.
    pub(crate) fn reach(self) -> f64 {
        match self {
            Grid::Roman => Telescope::Roman.reach(),
            Grid::Short => 0.015,
            Grid::Long => 0.03,
            Grid::Ztf => Telescope::Ztf.reach(),
            Grid::Decam => Telescope::Decam.reach(),
        }
    }

    /// The cell that holds a place.
    pub fn cell(self, [ra, dec]: [f64; 2]) -> Cell {
        let row = ((dec + 90.0) / self.side()).floor() as i32;
        let column = (ra.rem_euclid(360.0) / self.width(row)).floor() as i32;
        Cell {
            grid: self,
            row,
            column,
        }
    }

    /// The cells that a detector with its middle at a place can reach into.
    pub fn around(self, place: [f64; 2]) -> Vec<Cell> {
        let far = self.reach() + self.side() / 2_f64.sqrt();
        let [ra, dec] = place;
        let [low, high] = [dec - far, dec + far].map(|dec| self.cell([ra, dec]).row);
        let widest = far / (dec.abs() + far).min(90.0).to_radians().cos().max(1e-6);
        let cells = (low.max(0)..=high.min(self.rows() - 1)).flat_map(|row| {
            let all = (360.0 / self.width(row)).round() as i32;
            let own = (ra.rem_euclid(360.0) / self.width(row)).floor() as i32;
            let most = (widest / self.width(row)).ceil().min(f64::from(all)) as i32;
            // Near a pole they go all the way around.
            let columns = if 2 * most + 1 < all {
                own - most..own + most + 1
            } else {
                0..all
            };
            columns.map(move |column| Cell {
                grid: self,
                row,
                column: column.rem_euclid(all),
            })
        });
        cells.filter(|cell| cell.is_near(place)).collect()
    }

    /// The degrees of right ascension that each cell of a row takes.
    fn width(self, row: i32) -> f64 {
        let edges = [row, row + 1].map(|row| f64::from(row) * self.side() - 90.0);
        let widest = edges.map(|dec| dec.to_radians().cos());
        360.0
            / (360.0 * widest[0].max(widest[1]) / self.side())
                .ceil()
                .max(1.0)
    }
}

/// A square of the sky, by its place among those of the same declination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Cell {
    pub grid: Grid,
    pub row: i32,
    pub column: i32,
}

impl Cell {
    /// Whether a detector with its middle at a place can reach into it.
    pub fn is_near(self, place: [f64; 2]) -> bool {
        separation(self.middle(), place) < self.reach()
    }

    /// Whether an image can reach into it, which may have other pixels than its own.
    pub fn meets(self, image: &Stored) -> bool {
        let far = image.grid().reach() + self.grid.side() / 2_f64.sqrt();
        separation(self.middle(), image.middle) < far
    }

    /// How far the middles of detectors that can reach into it are from its own, in degrees.
    pub(crate) fn reach(self) -> f64 {
        self.grid.reach() + self.grid.side() / 2_f64.sqrt()
    }

    pub fn middle(self) -> [f64; 2] {
        [
            (f64::from(self.column) + 0.5) * self.grid.width(self.row),
            (f64::from(self.row) + 0.5) * self.grid.side() - 90.0,
        ]
    }

    fn plate(self) -> Plate {
        Plate::flat(self.middle(), self.grid.pixel(), [SIDE; 2])
    }
}

/// What a stack is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stacked {
    /// The length that it stands for, in days.
    pub days: f64,
    pub images: Vec<String>,
}

/// The images that a candidate of a stack is measured in, and how well they agree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub images: usize,
    /// When the first one starts and the last one ends, and their mean time by how much
    /// each counts (MJD, UTC).
    pub start: f64,
    pub end: f64,
    pub middle: f64,
    /// All together, in seconds.
    pub exposure_time: f64,
    /// Of their fluxes about the mean, for each of them but one.
    pub chi2: f64,
    /// The largest part of the flux that comes from one image.
    pub strongest: f64,
    /// The most significant flux in one image.
    pub single: f64,
    /// The places on detectors that it is at, which have the same flaws in all images.
    pub places: usize,
    /// The least significance that is left without the images at one of those places.
    pub rest: f64,
    /// How far the light around it is from that of a source, over the noise.
    pub misfit: f64,
    /// Its width along the wide axis and the narrow one, over that of a source.
    pub widths: [f64; 2],
    /// The part of the variance that comes from known sources.
    pub doubt: f64,
    /// The scatter of blank sky around it over the errors of the images.
    pub scatter: f64,
    /// The flux there in the differences of the references themselves, and its error. A
    /// flaw of theirs is in it with the other sign. `None` if few of them have one. For
    /// ZTF, whose references have none, it is from images taken long before.
    #[serde(default)]
    pub theirs: Option<[f64; 2]>,
    /// The best total score of a detection there in one of the images.
    #[serde(default)]
    pub known: f64,
}

impl Span {
    /// How likely a candidate with this flux and error is to be real, by a rule that stands
    /// in for a model: no image alone shows it better, it stays without the images at any
    /// one place of a detector, looks like a source, does not change more than its errors
    /// tell, and is not a flaw of the references. What gets fainter most often is one, so
    /// that it needs the references' own differences, and a known source.
    pub fn score(&self, flux: f64, error: f64) -> f64 {
        let kind = usize::from(self.doubt > DARK);
        let steady = self.rest > REST && self.strongest < STRONGEST && self.chi2 < CHI2;
        let sharp = self.misfit < MISFIT && self.widths[0] < WIDEST;
        let together = self.single < (flux / error).abs();
        let kept = match self.theirs {
            Some([theirs, _]) => 1.0 + theirs / flux > KEPT,
            None => flux > 0.0,
        };
        if steady && sharp && together && kept && (kind == 1 || flux > 0.0) {
            SCORES[kind]
        } else {
            UNLIKELY
        }
    }
}

/// The values of a square of an image, with the error of blank sky in it.
struct Square {
    bytes: Vec<u8>,
    width: usize,
    blank: f32,
}

/// An image to stack.
pub(crate) struct Layer {
    pub(crate) packed: Packed,
    offset: [f64; 2],
    /// From the pixels of the stack to its own.
    pub(crate) places: Mapping,
    /// Those that lie in the cell.
    squares: Vec<Option<Square>>,
    errors: Vec<f32>,
    /// The width of a source on its map in degrees, as that of a Gaussian.
    pub(crate) width: f64,
    /// What three pixels next to each other count for a source this far from the middle
    /// one, in steps, and the error of their sum.
    parts: Vec<([f32; 3], f32)>,
    /// The part of a source that its references do not have, if they were taken later than
    /// it appeared.
    left: f32,
    /// The others, and how much of all together each counts.
    references: Vec<(String, f64)>,
    name: String,
    detector: i32,
    pub(crate) mjd: f64,
    pub(crate) exposure_time: f64,
}

/// The ratios of fluxes to their errors from their stored steps.
static RATIOS: LazyLock<Vec<f32>> = LazyLock::new(|| (0..=1 << 15).map(Packed::ratio).collect());

impl Layer {
    /// `None` if the image has nothing in the cell, or little of a source that is there
    /// since `start`.
    pub(crate) fn open(image: &Stored, plate: &Plate, start: f64) -> Result<Option<Layer>, Error> {
        let packed = Packed::open(&image.pack)?;
        let header = packed.header()?;
        let references = packed.older(&header, start);
        let left = match header.references.is_empty() {
            true => 1.0,
            false => references.iter().map(|(_, share)| share).sum::<f64>(),
        };
        if left < LEFT {
            return Ok(None);
        }
        let own = packed.plate();
        let back = image.offset.map(|v| -v);
        let [ny, nx] = own.shape;
        let across = nx.div_ceil(TILE);
        let side = plate.shape[0].max(plate.shape[1]) as f64;
        let reach = (side * plate.scale() + TILE as f64 * own.scale()) / 2_f64.sqrt();
        let square = |i: usize| {
            let middle = |i: usize| ((i * TILE) as f64) + (TILE - 1) as f64 / 2.0;
            let sky = moved(
                own.sky([middle(i / across), middle(i % across)]),
                image.offset,
            );
            if separation(sky, plate.middle_sky()) > reach {
                return Ok(None);
            }
            let bytes = packed.tile(i)?;
            Ok(Square::new(bytes, TILE.min(nx - i % across * TILE)))
        };
        let squares = (0..across * ny.div_ceil(TILE)).into_par_iter().map(square);
        let mut squares = squares.collect::<Result<Vec<_>, Error>>()?;
        if squares.iter().all(Option::is_none) {
            return Ok(None);
        }
        let errors: Vec<f32> = (0..=u8::MAX).map(|step| packed.error(step)).collect();
        for square in squares.iter_mut().flatten() {
            square.blank = errors[square.blank as usize];
        }
        let half = [[0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]];
        let light = half
            .map(|offset| packed.response(offset))
            .iter()
            .sum::<f64>()
            / 4.0;
        let width = 0.5 / (-2.0 * light.clamp(0.01, 0.99).ln()).sqrt();
        let phase = |i: usize| i as f64 / PHASES as f64 - 0.5;
        Ok(Some(Layer {
            places: Mapping::new(plate.shape.into(), |at| {
                own.around(moved(plate.sky(at), back))
            }),
            width: width * own.scale(),
            parts: (0..=PHASES).map(|i| parts(phase(i), width)).collect(),
            offset: image.offset,
            squares,
            errors,
            left: left as f32,
            references,
            name: header.name,
            detector: image.detector,
            mjd: header.mjd,
            exposure_time: header.exposure_time.unwrap_or(0.0),
            packed,
        }))
    }

    /// The flux of a source at a place of the image, its error, and that on blank sky.
    pub(crate) fn at(&self, at: [f64; 2]) -> Option<[f32; 3]> {
        // Far from the image it has no place there.
        if at.iter().any(|v| v.is_nan()) {
            return None;
        }
        let near = at.map(|v| v.round() as isize);
        let off = [0, 1].map(|i| at[i] - near[i] as f64);
        let [_, _, blank] = self.pixel(near)?;
        let [rows, columns] =
            off.map(|v| &self.parts[((v + 0.5) * PHASES as f64).round() as usize]);
        let (mut flux, mut error, mut all) = (0.0, 0.0, 0.0);
        for (i, row) in rows.0.iter().enumerate() {
            for (j, column) in columns.0.iter().enumerate() {
                let next = [near[0] + i as isize - 1, near[1] + j as isize - 1];
                let Some([value, own, _]) = self.pixel(next) else {
                    // Next to a hole only the nearest counts.
                    let left = self.packed.response(off) as f32 * self.left;
                    return self.pixel(near).map(|v| v.map(|v| v / left));
                };
                let part = row * column;
                flux += part * value;
                error += (part * own).powi(2);
                all += part * part;
            }
        }
        let more = rows.1 * columns.1 / self.left;
        Some([flux / self.left, (error / all).sqrt() * more, blank * more])
    }

    /// The same for a source in the middle of a pixel.
    fn pixel(&self, [y, x]: [isize; 2]) -> Option<[f32; 3]> {
        let [ny, nx] = self.packed.plate().shape;
        let (y, x) = (usize::try_from(y).ok()?, usize::try_from(x).ok()?);
        if y >= ny || x >= nx {
            return None;
        }
        let square = self.squares[y / TILE * nx.div_ceil(TILE) + x / TILE].as_ref()?;
        let (ratio, error) = square.at(y % TILE * square.width + x % TILE)?;
        let error = self.errors[usize::from(error)];
        let flux = RATIOS[usize::from(ratio.unsigned_abs())].copysign(f32::from(ratio)) * error;
        Some([flux, error, square.blank.min(error)])
    }

    /// Where a place on the sky is, and what the image has there.
    pub(crate) fn on_sky(&self, sky: [f64; 2]) -> Option<([f64; 2], [f64; 3])> {
        let back = self.offset.map(|v| -v);
        let at = self.packed.plate().around(moved(sky, back))?;
        Some((at, self.at(at)?.map(f64::from)))
    }
}

impl Square {
    /// `None` if it has no values. `blank` is the step of the error at first.
    fn new(bytes: Vec<u8>, width: usize) -> Option<Square> {
        let mut counts = [0_usize; 256];
        for step in &bytes[2 * (bytes.len() / 3)..] {
            counts[usize::from(*step)] += 1;
        }
        counts[0] = 0;
        let enough = (BLANK * counts.iter().sum::<usize>() as f64).max(1.0) as usize;
        let mut sum = 0;
        let blank = counts.iter().position(|count| {
            sum += count;
            sum >= enough
        })?;
        Some(Square {
            bytes,
            width,
            blank: blank as f32,
        })
    }

    fn at(&self, k: usize) -> Option<(i16, u8)> {
        let size = self.bytes.len() / 3;
        let step = self.bytes[2 * size + k];
        let ratio = i16::from_le_bytes([self.bytes[k], self.bytes[size + k]]);
        (step > 0 && ratio != i16::MIN).then_some((ratio, step))
    }
}

/// What the fluxes at three pixels count for that of a source this far from the middle one,
/// so that their sum has the least noise, and the error of that. The noise of a map is as
/// wide as its sources.
fn parts(off: f64, width: f64) -> ([f32; 3], f32) {
    let light = |d: f64| (-0.5 * (d / width).powi(2)).exp();
    let source = [-1.0, 0.0, 1.0].map(|d| light(d - off));
    let (own, one, two) = (1.0 + APART, light(1.0), light(2.0));
    // The sum and the difference of the outer two are independent of each other.
    let [even, odd] = [source[0] + source[2], source[2] - source[0]].map(|v| v / 2.0);
    let odd = odd / (own - two);
    let area = own * (own + two) - 2.0 * one * one;
    let middle = (source[1] * (own + two) - 2.0 * one * even) / area;
    let even = (own * even - one * source[1]) / area;
    let parts = [even - odd, middle, even + odd];
    let sum: f64 = parts.iter().zip(source).map(|(a, b)| a * b).sum();
    // With these parts the variance is the inverse of that sum.
    (parts.map(|v| (v / sum) as f32), sum.powf(-0.5) as f32)
}

/// The mean of fluxes, its error on blank sky, and what known sources there add to it.
/// Those errors are alike in all images, so that they do not get smaller together.
fn mean(values: &mut Vec<[f32; 3]>) -> Option<[f32; 3]> {
    if values.len() >= FEW {
        let k = values.len() / 2;
        let middle = values
            .select_nth_unstable_by(k, |a, b| a[0].total_cmp(&b[0]))
            .1[0];
        let fits = |v: &[f32; 3]| {
            let most = (CLIP * v[1]).powi(2) + (VARIES * middle).powi(2);
            (v[0] - middle).powi(2) <= most
        };
        if values.iter().filter(|v| fits(v)).count() > 1 {
            values.retain(fits);
        }
    }
    let (mut sum, mut flux, mut own, mut shared) = (0.0, 0.0, 0.0, 0.0);
    for [value, error, blank] in values.iter() {
        let weight = 1.0 / (error * error);
        sum += weight;
        flux += weight * value;
        own += (weight * blank).powi(2);
        shared += weight * (error * error - blank * blank).max(0.0).sqrt();
    }
    (sum > 0.0).then(|| [flux / sum, own.sqrt() / sum, shared / sum])
}

/// Images added up on a [`Cell`].
struct Sum {
    layers: Vec<Layer>,
    plate: Plate,
    flux: Array2<f32>,
    error: Array2<f32>,
    /// Of each block: the scatter of its fluxes over their errors, and what was taken
    /// from them.
    scatter: Array2<f32>,
    level: Array2<f32>,
    /// The mean time of the images at each pixel, by how much they count, in steps.
    dates: Array2<u8>,
    /// The width of a source in pixels, as that of a Gaussian.
    width: f64,
}

/// Adds up images of the same place and band from some days after `start` (MJD), and finds
/// what stands out by `threshold` times its noise. `None` if fewer than `least` of them
/// have something there.
///
/// Fluxes are those of a source that appeared before the images, but after any reference
/// from before `start`. `earlier` gives the references by their names, to look for their
/// flaws, if they were measured themselves. Images from long `before` show those of
/// references that were not.
pub fn stack(
    images: &[Stored],
    earlier: &dyn Fn(&str) -> Result<Option<Stored>, Error>,
    before: &[Stored],
    cell: Cell,
    [start, days]: [f64; 2],
    (least, threshold): (usize, f64),
) -> Result<Option<Pack>, Error> {
    let plate = cell.plate();
    let layers = images.par_iter();
    let layers = layers.map(|image| Layer::open(image, &plate, start));
    let layers: Vec<Option<Layer>> = layers.collect::<Result<_, _>>()?;
    let layers: Vec<Layer> = layers.into_iter().flatten().collect();
    if layers.len() < least.max(1) {
        return Ok(None);
    }
    let times: Vec<f64> = layers.iter().map(|layer| layer.mjd).collect();
    let [first, last] = [f64::INFINITY, f64::NEG_INFINITY].map(|from| {
        let pick = if from > 0.0 { f64::min } else { f64::max };
        times.iter().copied().fold(from, pick)
    });
    let when = [first, ((last - first) / STEPS).max(STEP)];
    let sum = Sum::new(layers, plate, when);
    // The corner of an image may reach into the cell without a pixel that has a value.
    let Some(noise) = middle(sum.error.iter().copied()) else {
        return Ok(None);
    };
    let peaks = sum.peaks(threshold as f32);
    let found = peaks.par_iter().filter_map(|&at| sum.measure(at, least));
    let mut candidates: Vec<Candidate> = found
        .filter(|one| cell.grid.cell(one.sky) == cell && (one.flux / one.error).abs() > threshold)
        .collect();
    candidates.sort_by(|a, b| a.at[0].total_cmp(&b.at[0]));
    sum.compare(&mut candidates, earlier, before)?;
    for one in &mut candidates {
        one.score = one
            .span
            .as_ref()
            .map(|span| span.score(one.flux, one.error));
    }
    let cutouts = candidates.iter().map(|one| sum.cutouts(one.at)).collect();
    let thousandth = |mjd: f64| (1000.0 * mjd).round() as i64;
    let (band, Cell { row, column, .. }) = (&images[0].band, cell);
    let telescope = match cell.grid {
        Grid::Decam => "c4d_",
        _ => "",
    };
    let header = Header {
        name: format!(
            "stack_{telescope}{}_{row}_{column}_{days}d_{}_{}",
            band.to_lowercase(),
            thousandth(first),
            thousandth(last)
        ),
        band: band.clone(),
        detector: 0,
        mjd: times.iter().sum::<f64>() / times.len() as f64,
        exposure_time: None,
        program: None,
        plate: sum.plate.clone(),
        scatter: None,
        depth: 0.0,
        noise: f64::from(noise),
        references: Vec::new(),
        covered: sum.flux.iter().filter(|v| v.is_finite()).count() as f64 / sum.flux.len() as f64,
        rays_marked: true,
        access: images
            .iter()
            .max_by_key(|image| image.closed())
            .and_then(|image| image.access),
        response: Vec::new(),
        candidates,
        stacked: Some(Stacked {
            days,
            images: sum.layers.iter().map(|layer| layer.name.clone()).collect(),
        }),
    };
    let response = |offset: [f64; 2]| sum.light(offset);
    let mut pack = Pack::of(header, response, &sum.flux, &sum.error, cutouts);
    (pack.dates, pack.when) = (sum.dates, when);
    Ok(Some(pack))
}

impl Sum {
    fn new(layers: Vec<Layer>, plate: Plate, when: [f64; 2]) -> Sum {
        let across = SIDE / TILE;
        let blocks = (0..across * across).into_par_iter().map(|i| {
            let corner = [i / across * TILE, i % across * TILE];
            block(&layers, corner, when)
        });
        let blocks: Vec<Block> = blocks.collect();
        let empty = || Array2::from_elem((SIDE, SIDE), f32::NAN);
        let (mut flux, mut error) = (empty(), empty());
        let mut scatter = Array2::ones((across, across));
        let mut level = Array2::zeros((across, across));
        let mut dates = Array2::zeros((SIDE, SIDE));
        for (i, block) in blocks.into_iter().enumerate() {
            let (y, x) = (i / across, i % across);
            let part = s![y * TILE..(y + 1) * TILE, x * TILE..(x + 1) * TILE];
            flux.slice_mut(part).assign(&block.flux);
            error.slice_mut(part).assign(&block.error);
            dates.slice_mut(part).assign(&block.dates);
            scatter[[y, x]] = block.scatter;
            level[[y, x]] = block.level;
        }
        let width = layers.iter().map(|layer| layer.width).sum::<f64>() / layers.len() as f64;
        Sum {
            width: width / plate.scale(),
            layers,
            plate,
            flux,
            error,
            scatter,
            level,
            dates,
        }
    }

    /// The part of the flux of a source that shows this far from it, in pixels.
    fn light(&self, [y, x]: [f64; 2]) -> f64 {
        (-0.5 * (y * y + x * x) / self.width.powi(2)).exp()
    }

    /// The pixels that stand out more than any around them.
    fn peaks(&self, threshold: f32) -> Vec<[usize; 2]> {
        let ratio = |y: usize, x: usize| (self.flux[[y, x]] / self.error[[y, x]]).abs();
        let rows = (PEAK..SIDE - PEAK).into_par_iter();
        rows.flat_map_iter(|y| {
            let peak = move |x: &usize| {
                let own = ratio(y, *x);
                let around =
                    (y - PEAK..=y + PEAK).flat_map(|v| (x - PEAK..=x + PEAK).map(move |u| (v, u)));
                own > threshold
                    && around
                        .filter(|at| *at != (y, *x))
                        .all(|(v, u)| match ratio(v, u) {
                            other if other == own => (v, u) > (y, *x),
                            other => other.is_nan() || other < own,
                        })
            };
            let peaks = (PEAK..SIDE - PEAK).filter(peak);
            peaks.map(move |x| [y, x]).collect::<Vec<_>>()
        })
        .collect()
    }

    /// The highest pixel within one of another. The errors of a galaxy move what stands
    /// out most away from its middle.
    fn top(&self, [y, x]: [usize; 2]) -> [usize; 2] {
        let near = (y - 1..=y + 1).flat_map(|v| (x - 1..=x + 1).map(move |u| [v, u]));
        let sign = self.flux[[y, x]].signum();
        let there = near.filter(|at| self.flux[*at].is_finite());
        let top = there.max_by(|a, b| (sign * self.flux[*a]).total_cmp(&(sign * self.flux[*b])));
        top.unwrap_or([y, x])
    }

    /// Measures what the references of the images show at each candidate in their own
    /// differences.
    fn compare(
        &self,
        candidates: &mut [Candidate],
        earlier: &dyn Fn(&str) -> Result<Option<Stored>, Error>,
        before: &[Stored],
    ) -> Result<(), Error> {
        if candidates.is_empty() {
            return Ok(());
        }
        let used = self.layers.iter().flat_map(|layer| &layer.references);
        let used: BTreeSet<&str> = used.map(|(name, _)| name.as_str()).collect();
        let used = used
            .into_iter()
            .filter_map(|name| earlier(name).transpose());
        let mut used: Vec<Stored> = used.collect::<Result<_, _>>()?;
        used.extend_from_slice(before);
        let skies: Vec<[f64; 2]> = candidates.iter().map(|one| one.sky).collect();
        let count = skies.len();
        let coarse = Telescope::of(&self.layers[0].name).coarse();
        let beside = BESIDE.map(|v| coarse * v);
        let beside = skies.iter().map(|sky| moved(*sky, beside));
        let places: Vec<[f64; 2]> = skies.iter().copied().chain(beside).collect();
        let fluxes = used.par_iter().map(|image| {
            let back = image.offset.map(|v| -v);
            let places: Vec<[f64; 2]> = places.iter().map(|sky| moved(*sky, back)).collect();
            let fluxes = Packed::open(&image.pack)?.fluxes(&places)?;
            Ok((image.name.as_str(), fluxes))
        });
        let fluxes: HashMap<&str, _> = fluxes.collect::<Result<_, Error>>()?;
        let theirs = (0..2 * count).into_par_iter().map(|i| {
            if !before.is_empty() {
                let there = before.iter().filter_map(|one| fluxes[one.name.as_str()][i]);
                return steady(there.map(|one| [one.flux, one.error]));
            }
            let mut weights: BTreeMap<&str, f64> = BTreeMap::new();
            for layer in &self.layers {
                if let Some((_, [_, error, _])) = layer.on_sky(places[i]) {
                    for (name, share) in &layer.references {
                        let part = share / f64::from(layer.left);
                        *weights.entry(name).or_default() += part / error.powi(2);
                    }
                }
            }
            let all: f64 = weights.values().sum();
            let (mut sum, mut flux, mut variance) = (0.0, 0.0, 0.0);
            for (name, weight) in weights {
                if let Some(Some(there)) = fluxes.get(name).map(|fluxes| &fluxes[i]) {
                    sum += weight;
                    flux += weight * there.flux;
                    variance += (weight * there.error).powi(2);
                }
            }
            (sum > 0.5 * all).then(|| [flux / sum, variance.sqrt() / sum])
        });
        let theirs: Vec<Option<[f64; 2]>> = theirs.collect();
        // They have references in common too.
        let ratios = theirs[count..].iter().flatten();
        let ratios = ratios.map(|[flux, error]| (flux / error).abs() as f32);
        let scatter = 1.4826 * f64::from(middle(ratios).unwrap_or(0.0));
        for (one, theirs) in candidates.iter_mut().zip(theirs) {
            if let Some(span) = &mut one.span {
                span.theirs = theirs.map(|[flux, error]| [flux, scatter.max(1.0) * error]);
            }
        }
        Ok(())
    }

    /// `None` where fewer than `least` images have a value.
    fn measure(&self, at: [usize; 2], least: usize) -> Option<Candidate> {
        let [y, x] = self.top(at);
        let (own, error) = (self.flux[[y, x]], f64::from(self.error[[y, x]]));
        let light = |dy: isize, dx: isize| {
            let (v, u) = (y.checked_add_signed(dy)?, x.checked_add_signed(dx)?);
            let light = f64::from(*self.flux.get((v, u))? / own);
            light.is_finite().then_some(light)
        };
        let along = |step: [isize; 2]| {
            let [before, after] = [-2, 2].map(|k| light(k * step[0], k * step[1]));
            // Beside a hole, both sides are taken to be alike.
            peak([before.or(after)?, after.or(before)?])
        };
        let (rows, columns) = (along([1, 0]), along([0, 1]));
        let off = [rows, columns].map(|a| a.map_or(0.0, |a| a[0]));
        let at = [y as f64 + off[0], x as f64 + off[1]];
        let left = self.light(off);
        let (flux, error) = (f64::from(own) / left, error / left);
        let sky = self.plate.sky(at);

        let block = [y / TILE, x / TILE];
        let (scatter, level) = (self.scatter[block], self.level[block]);
        let (scatter, level) = (f64::from(scatter), f64::from(level));
        // Images that the sum leaves out stay: a flux that changes so much is seldom real.
        let there = self.layers.iter().filter_map(|layer| {
            let (at, [flux, error, blank]) = layer.on_sky(sky)?;
            Some((layer, at, [flux - level, error, blank]))
        });
        let there: Vec<_> = there.collect();
        if there.len() < least {
            return None;
        }
        let mut places: Vec<Place> = Vec::new();
        for (layer, at, value) in &there {
            let same = |place: &&mut Place| {
                let far = (at[0] - place.at[0]).hypot(at[1] - place.at[1]);
                place.detector == layer.detector && far < SAME
            };
            match places.iter_mut().find(same) {
                Some(place) => place.values.push(*value),
                None => places.push(Place {
                    detector: layer.detector,
                    at: *at,
                    values: vec![*value],
                }),
            }
        }
        let values: Vec<_> = there.iter().map(|(layer, _, v)| (*layer, *v)).collect();
        let weight = |error: f64| error.powi(-2);
        let sum: f64 = values.iter().map(|(_, [_, error, _])| weight(*error)).sum();
        let mean = |of: &dyn Fn(&Layer, f64) -> f64| {
            let parts = values
                .iter()
                .map(|(layer, [flux, error, _])| weight(*error) * of(layer, *flux));
            parts.sum::<f64>() / sum
        };
        let middle = mean(&|_, flux| flux);
        let chi2 = values
            .iter()
            .map(|(_, [flux, error, _])| ((flux - middle) / error).powi(2));
        let chi2 = chi2.sum::<f64>() / (values.len() - 1).max(1) as f64;
        let parts = values
            .iter()
            .map(|(_, [flux, error, _])| (weight(*error) * flux).abs());
        let (most, all) = parts.fold((0.0, 0.0), |(most, all), v| (v.max(most), all + v));
        let blank: f64 = values
            .iter()
            .map(|(_, [_, error, blank])| (weight(*error) * blank).powi(2))
            .sum();
        let rest = places.iter().map(|one| {
            let others = places.iter().filter(|place| !std::ptr::eq(*place, one));
            flux.signum() * significance(others.flat_map(|place| &place.values), scatter)
        });
        let rest = if places.len() > 1 {
            rest.fold(f64::MAX, f64::min)
        } else {
            0.0
        };
        let days = |layer: &Layer| layer.exposure_time / 2.0 / 86_400.0;
        let ends = values
            .iter()
            .map(|(layer, _)| [layer.mjd - days(layer), layer.mjd + days(layer)]);
        let [start, end] = ends.fold([f64::MAX, f64::MIN], |a, b| {
            [a[0].min(b[0]), a[1].max(b[1])]
        });

        let reach = PEAK as isize;
        let around = (-reach..=reach).flat_map(|dy| (-reach..=reach).map(move |dx| (dy, dx)));
        let off_by = around.filter_map(|(dy, dx)| {
            let model = self.light([dy as f64 - off[0], dx as f64 - off[1]]) / left;
            Some((light(dy, dx)? - model).powi(2))
        });
        let (count, squares) = off_by.fold((0, 0.0), |(n, sum), v| (n + 1, sum + v));
        let misfit = f64::from(own.abs()) * (squares / f64::from(count)).sqrt();
        let width = |a: Option<[f64; 2]>| a.map_or(9.0, |a| a[1] / self.width);
        let widths = [width(rows), width(columns)];
        let position = self.width * error / flux.abs();
        let span = Span {
            images: values.len(),
            start,
            end,
            middle: mean(&|layer, _| layer.mjd),
            exposure_time: values.iter().map(|(layer, _)| layer.exposure_time).sum(),
            chi2,
            strongest: most / all.max(f64::MIN_POSITIVE),
            single: values
                .iter()
                .fold(0.0, |a: f64, (_, v)| a.max((v[0] / v[1]).abs())),
            places: places.len(),
            rest,
            misfit: misfit / f64::from(self.error[[y, x]]),
            widths: [widths[0].max(widths[1]), widths[0].min(widths[1])],
            doubt: 1.0
                - (blank.sqrt() / sum * scatter / left / error)
                    .powi(2)
                    .min(1.0),
            scatter,
            theirs: None,
            known: 0.0,
        };
        Some(Candidate {
            at,
            at_error: [position; 2],
            sky,
            flux,
            error,
            chi2,
            pixels: 0,
            science: None,
            reference: None,
            features: Vec::new(),
            score: None,
            look: None,
            near: None,
            span: Some(span),
        })
    }

    /// Only the difference; what the sky looks like there is not known.
    fn cutouts(&self, at: [f64; 2]) -> Cutouts {
        let side = 2 * HALF + 1;
        let corner = at.map(|v| v.round() as isize - HALF as isize);
        let values = (0..side * side).map(|i| {
            let y = corner[0]
                .checked_add_unsigned(i / side)
                .and_then(|v| usize::try_from(v).ok());
            let x = corner[1]
                .checked_add_unsigned(i % side)
                .and_then(|v| usize::try_from(v).ok());
            let value = y.zip(x).and_then(|at| self.flux.get(at));
            value.copied().unwrap_or(f32::NAN)
        });
        let none = std::iter::repeat_n(f32::NAN, 2 * side * side);
        Cutouts {
            side,
            values: none.chain(values).collect(),
        }
    }
}

/// Pixels of a detector that a source is at in some of the images, with its flux there, the
/// error, and that on blank sky.
struct Place {
    detector: i32,
    at: [f64; 2],
    values: Vec<[f64; 3]>,
}

/// The mean of what images from before show, and its error, with the sign that a flaw of
/// their reference has in itself. `None` if they are too few.
fn steady(there: impl Iterator<Item = [f64; 2]>) -> Option<[f64; 2]> {
    let (mut count, mut sum, mut all) = (0, 0.0, 0.0);
    for [flux, error] in there {
        let weight = error.powi(-2);
        (count, sum, all) = (count + 1, sum + weight * flux, all + weight);
    }
    (count >= FEW).then(|| [-sum / all, all.powf(-0.5)])
}

/// Of the mean of fluxes with their errors and those on blank sky. What known sources add to
/// the errors does not get smaller together.
fn significance<'a>(values: impl Iterator<Item = &'a [f64; 3]>, scatter: f64) -> f64 {
    let (mut sum, mut own, mut shared) = (0.0, 0.0, 0.0);
    for [flux, error, blank] in values {
        let weight = error.powi(-2);
        sum += weight * flux;
        own += (weight * blank).powi(2);
        shared += weight * (error * error - blank * blank).max(0.0).sqrt();
    }
    sum / (scatter * own.sqrt()).hypot(shared)
}

/// Where a source peaks between the pixels, from the highest of them, and its width as that
/// of a Gaussian, from its light two pixels before and after that one over the light there.
/// `None` if it has no end.
fn peak(sides: [f64; 2]) -> Option<[f64; 2]> {
    // The logarithm of a Gaussian is a parabola.
    let [before, after] = sides.map(|v| v.max(0.05).ln());
    let bend = -(before + after) / 8.0;
    let at = ((after - before) / 8.0 / bend).clamp(-0.5, 0.5);
    (bend > 0.005).then(|| [at, (0.5 / bend).sqrt()])
}

/// A square part of a stack.
struct Block {
    flux: Array2<f32>,
    error: Array2<f32>,
    scatter: f32,
    level: f32,
    dates: Array2<u8>,
}

/// `when` is the first time and the length of a step (MJD, days).
fn block(layers: &[Layer], corner: [usize; 2], when: [f64; 2]) -> Block {
    let mut values = Vec::with_capacity(layers.len());
    let mut dates = Array2::zeros((TILE, TILE));
    let sums = Array2::from_shape_fn((TILE, TILE), |(y, x)| {
        let at = [(corner[0] + y) as f64, (corner[1] + x) as f64];
        values.clear();
        let (mut weights, mut sum) = (0.0, 0.0);
        values.extend(layers.iter().filter_map(|layer| {
            let value = layer.at(layer.places.at(at))?;
            let weight = f64::from(value[1]).powi(-2);
            weights += weight;
            sum += weight * (layer.mjd - when[0]);
            Some(value)
        }));
        // It is 0 where there are none.
        dates[[y, x]] = (sum / weights / when[1]).round() as u8;
        mean(&mut values).unwrap_or([f32::NAN; 3])
    });
    // What the images have in common, such as the noise of their references, does not get
    // smaller together either.
    let blank = |[flux, own, _]: &[f32; 3]| flux.abs() < 5.0 * own;
    let level = middle(sums.iter().filter(|v| blank(v)).map(|v| v[0])).unwrap_or(0.0);
    let ratios = sums.iter().map(|v| ((v[0] - level) / v[1]).abs());
    let scatter = (1.4826 * middle(ratios).unwrap_or(0.0)).max(1.0);
    Block {
        flux: sums.mapv(|v| v[0] - level),
        error: sums.mapv(|v| (scatter * v[1]).hypot(v[2])),
        scatter,
        level,
        dates,
    }
}

/// The median of those that are numbers.
pub(crate) fn middle(values: impl Iterator<Item = f32>) -> Option<f32> {
    let mut values: Vec<f32> = values.filter(|v| v.is_finite()).collect();
    let k = values.len() / 2;
    (!values.is_empty()).then(|| *values.select_nth_unstable_by(k, f32::total_cmp).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_is_in_the_cell_that_it_is_nearest_to() {
        for grid in Grid::ALL {
            for sky in [
                [0.0, -89.99],
                [359.999, 0.0],
                [150.03, 2.21],
                [264.7, 73.26],
            ] {
                let cell = grid.cell(sky);
                assert_eq!(grid.cell(cell.middle()), cell);
                assert!(separation(cell.middle(), sky) < grid.side(), "{sky:?}");
                assert!(grid.around(sky).contains(&cell));
                // A cutout of a source at a corner fits too.
                let at = cell.plate().around(sky).unwrap();
                let inside = HALF as f64..(SIDE - HALF) as f64;
                assert!(at.iter().all(|v| inside.contains(v)), "{at:?}");
            }
        }
    }

    #[test]
    fn three_pixels_give_the_flux_of_a_source_between_them() {
        let width = 0.9;
        for off in [-0.5, -0.2, 0.0, 0.5] {
            let (parts, error) = parts(off, width);
            let light = [-1.0, 0.0, 1.0].map(|d: f64| (-0.5 * ((d - off) / width).powi(2)).exp());
            let flux: f64 = parts
                .iter()
                .zip(light)
                .map(|(a, b)| f64::from(*a) * b)
                .sum();
            assert!((flux - 1.0).abs() < 1e-5, "{off}: {flux}");
            // The nearest alone would have more noise.
            assert!(f64::from(error) <= 1.01 / light[1], "{off}: {error}");
        }
    }

    #[test]
    fn only_the_noise_of_blank_sky_gets_smaller_together() {
        let mut values = vec![[10.0, 5.0, 3.0]; 4];
        let [flux, blank, shared] = mean(&mut values).unwrap();
        assert!((flux - 10.0).abs() < 1e-5);
        assert!((blank - 1.5).abs() < 1e-5 && (shared - 4.0).abs() < 1e-5);
        values.push([500.0, 5.0, 3.0]);
        assert!((mean(&mut values).unwrap()[0] - 10.0).abs() < 1e-5);
        assert_eq!(values.len(), 4);
        assert!(mean(&mut Vec::new()).is_none());
    }

    #[test]
    fn a_source_peaks_between_the_pixels() {
        for (at, width) in [(0.4, 1.3), (-0.3, 1.8), (0.0, 1.0)] {
            let light = |x: f64| (-0.5 * ((x - at) / width).powi(2)).exp();
            let [found, wide] = peak([-2.0, 2.0].map(|x| light(x) / light(0.0))).unwrap();
            assert!((found - at).abs() < 1e-9 && (wide - width).abs() < 1e-9);
        }
        assert!(peak([1.0, 1.0]).is_none());
    }

    #[test]
    fn flaws_of_the_references_and_what_one_image_shows_are_not_likely() {
        let span = Span {
            images: 12,
            start: 61_375.0,
            end: 61_382.0,
            middle: 61_378.0,
            exposure_time: 1_000.0,
            chi2: 1.0,
            strongest: 0.1,
            single: 3.0,
            places: 3,
            rest: 6.0,
            misfit: 1.0,
            widths: [1.0, 0.9],
            doubt: 0.1,
            scatter: 1.2,
            theirs: Some([-10.0, 10.0]),
            known: 0.0,
        };
        let score = |span: &Span, flux: f64| span.score(flux, 10.0);
        assert_eq!(score(&span, 100.0), SCORES[0]);
        let flaw = Span {
            theirs: Some([-50.0, 10.0]),
            ..span
        };
        assert_eq!(score(&flaw, 100.0), UNLIKELY);
        let alone = Span {
            single: 11.0,
            ..span
        };
        assert_eq!(score(&alone, 100.0), UNLIKELY);
        let broad = Span {
            widths: [1.4, 1.1],
            ..span
        };
        assert_eq!(score(&broad, 100.0), UNLIKELY);
        // A source that is gone, not a flaw.
        let galaxy = Span { doubt: 0.9, ..flaw };
        assert_eq!(score(&galaxy, -100.0), SCORES[1]);
        let unknown = Span {
            theirs: None,
            ..galaxy
        };
        assert_eq!(score(&unknown, -100.0), UNLIKELY);
        assert_eq!(score(&unknown, 100.0), SCORES[1]);
    }
}
