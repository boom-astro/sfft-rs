use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;

use ndarray::Array2;
use rayon::prelude::*;
use serde::Serialize;

use crate::coadd::{Layer, middle as median};
use crate::store::separation;
use crate::{Cell, Error, Plate, Stored, Telescope};

/// Distances from the Earth that speeds are those of, in au.
const FAR: [f64; 2] = [28.0, 150.0];
const DISTANCES: usize = 60;
/// The fastest objects over the speed of a circular orbit.
const FASTEST: f64 = 1.2;
/// Speeds are this many pixels apart at the first and the last exposure.
const STEP: f64 = 1.1;
/// Trails are taken in parts of this many pixels.
const PART: f64 = 1.5;
/// Halves of a pixel along each axis that images are kept at.
const PHASES: usize = 2;
/// Errors are kept for squares with this side in pixels.
const COARSE: usize = 8;
/// Parts of the image that are searched at a time, to stay in the cache.
const BLOCK: usize = 128;
/// A candidate is the highest up to this many pixels away.
const PEAK: usize = 2;
/// The most speeds along each axis that images close in time are added up for at once.
const MANY: f64 = 12.0;
/// The scatter is that of this many speeds, in squares with this side.
const TRIED: usize = 12;
const SQUARE: usize = 256;
/// The least part of the usual weight that a place has.
const COVERED: f64 = 0.2;
/// The most peaks of a speed, and of all.
const MOST: [usize; 2] = [400, 60_000];
/// Peaks are looked at from this much less than what is asked for, as they get higher
/// between the steps.
const BELOW: f64 = 0.8;
/// The best speed of a detection can be this many steps away from the ones that are searched.
const BEYOND: f64 = 1.5;
/// Detections closer than this many pixels are of the same object. So are those with less
/// than this part of its significance that come this close to it at any time.
const SAME: f64 = 8.0;
const GHOST: (f64, f64) = (0.7, 2.0);
/// A source has its light in every part of the time: the least of each half and without the
/// best exposure, over what a steady one has.
const HALF: f64 = 0.5;
const REST: f64 = 0.6;
/// The most that is left of it when it is not followed.
const STILL: f64 = 0.6;
/// The most that the best exposure has of a steady source, in parts of what it has in the mean
/// and in errors. What does not move is only there in one.
const SINGLE: [f64; 2] = [1.3, 3.0];
/// Places around a detection that show how much the sky scatters there: so many on each ring
/// with these radii in pixels.
const AROUND: usize = 24;
const RINGS: [f64; 4] = [7.0, 11.0, 15.0, 19.0];
/// Radians in an arcsecond, and hours in a day.
const ARCSECOND: f64 = std::f64::consts::PI / 648_000.0;
const DAY: f64 = 24.0;
/// The Sun's gravity in au and days.
const SUN: f64 = 2.959_122_082_86e-4;
/// The tilt of the Earth's axis.
const TILT: f64 = 23.439_3;

/// The sunlight that reddish ice sends back, over that near 1.5 micrometres, by wavelength.
const LIGHT: [(f64, f64); 14] = [
    (0.62, 0.55),
    (0.87, 0.78),
    (1.06, 0.92),
    (1.29, 0.98),
    (1.46, 1.00),
    (1.84, 1.02),
    (2.13, 0.95),
    (2.50, 0.66),
    (2.77, 0.57),
    (3.00, 0.45),
    (3.56, 0.38),
    (4.10, 0.28),
    (4.44, 0.24),
    (4.80, 0.20),
];

/// How objects are looked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drift {
    /// The least significance.
    pub threshold: f64,
    /// The fewest exposures.
    pub least: usize,
    /// The slowest objects, in arcseconds per hour.
    pub slowest: f64,
    /// Takes all speeds the other way around, at which no object moves but where distant ones
    /// turn around, about 90 degrees from the Sun. What is found elsewhere is false.
    pub backward: bool,
}

/// What moves over the sky in images taken together.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Drifter {
    /// The mean time of the exposures that it is in, by how much each counts (MJD, UTC), where
    /// it was then, in degrees, and the errors along both axes in arcseconds.
    pub mjd: f64,
    pub ra: f64,
    pub dec: f64,
    pub error: f64,
    /// Arcseconds per hour east and north, and their error.
    pub east: f64,
    pub north: f64,
    pub speed_error: f64,
    /// Over the scatter of the sky around it, with all bands.
    pub significance: f64,
    /// That of the exposures before and after the middle, without the best one, of the best
    /// one, and of all without following it.
    pub halves: [f64; 2],
    pub rest: f64,
    pub single: f64,
    pub still: f64,
    pub exposures: usize,
    pub hours: f64,
    /// The flux in nanojanskys in each band, its error, and the number of images.
    pub bands: BTreeMap<String, (f64, f64, usize)>,
}

/// A detection with the fields that BOOM's `link_tracks` reads.
#[derive(Serialize)]
struct Line<'a> {
    id: String,
    jd: f64,
    mpc_code: &'static str,
    position_sigma: f64,
    /// Degrees per day.
    ra_rate: f64,
    dec_rate: f64,
    rate_sigma: f64,
    #[serde(flatten)]
    one: &'a Drifter,
}

impl Drifter {
    /// As a line of JSON.
    pub fn line(&self, telescope: Telescope) -> Result<String, Error> {
        let mut id = DefaultHasher::new();
        [self.mjd, self.ra, self.dec]
            .map(f64::to_bits)
            .hash(&mut id);
        let daily = |speed: f64| DAY * speed / 3600.0;
        Ok(serde_json::to_string(&Line {
            id: (id.finish() >> 1).to_string(),
            jd: self.mjd + 2_400_000.5,
            mpc_code: telescope.observatory(),
            position_sigma: self.error,
            ra_rate: daily(self.east),
            dec_rate: daily(self.north),
            rate_sigma: daily(self.speed_error),
            one: self,
        })?)
    }
}

/// An image on the pixels of the search.
struct Map {
    /// Flux over the square of its error, at each half of a pixel.
    light: [Vec<f32>; PHASES * PHASES],
    /// The inverse of the square of the error.
    weight: Array2<f32>,
    /// Hours from the middle of all, and those of the exposure.
    time: f64,
    length: f64,
    /// The width of a source in pixels, as that of a Gaussian.
    width: f64,
}

/// An image with its band, the light there, and the number of its exposure.
struct Shot {
    layer: Layer,
    /// The width of a source in degrees.
    width: f64,
    band: String,
    light: f64,
    exposure: usize,
}

/// Images taken together, with an exposure for each time.
struct Sky {
    plate: Plate,
    maps: Vec<Map>,
    shots: Vec<Shot>,
    /// The scatter of blank sky over the errors, in squares.
    scatter: Array2<f32>,
    /// The median weight of a place.
    usual: f64,
    middle: f64,
}

/// Looks for objects beyond Neptune that are too faint for one exposure, in images of any
/// bands that were taken within some hours: adds them up along each path that such an object
/// can have. They are those with their place at the mean time in the cell.
pub fn drift(images: &[Stored], cell: Cell, how: &Drift) -> Result<Vec<Drifter>, Error> {
    let times = exposures(images);
    if times.len() < how.least.max(2) {
        return Ok(Vec::new());
    }
    let middle = times.iter().sum::<f64>() / times.len() as f64;
    let hours = DAY * (times[times.len() - 1] - times[0]);
    let sky = cell.middle();
    let sun = Path::new(middle, sky);
    let scale = 2.0 * cell.grid.pixel();
    let step = STEP * 3600.0 * scale / (hours / 2.0).max(0.05);
    let speeds = sun.speeds(step, how.slowest);
    let fastest = speeds.iter().map(|v| v[0].hypot(v[1])).fold(0.0, f64::max);
    // Objects in the cell at the middle stay on the pixels at all times.
    let more = (fastest * hours / 2.0 / 3600.0 / scale).ceil() as usize + 8;
    let side = ((cell.grid.side() / scale) as usize + 2 * more).next_multiple_of(BLOCK);
    let plate = Plate::flat(sky, scale, [side; 2]);
    let Some(images) = Sky::new(images, &times, plate, how)? else {
        return Ok(Vec::new());
    };
    let sign = if how.backward { -1.0 } else { 1.0 };
    let speeds: Vec<[f64; 2]> = speeds.iter().map(|v| v.map(|v| sign * v)).collect();
    let images = images.with_scatter(&speeds);
    let peaks = images.search(&speeds, step, BELOW * how.threshold);
    let found = images.measure(peaks, &speeds, step, how);
    let here = |track: &Track| cell.grid.cell(images.plate.sky(track.at)) == cell;
    let found = found.into_iter().filter(|(track, _)| here(track));
    Ok(found.map(|(_, one)| one).collect())
}

/// The times of images, with those of one exposure together.
fn exposures(images: &[Stored]) -> Vec<f64> {
    let mut times: Vec<f64> = images.iter().map(|image| image.mjd).collect();
    times.sort_by(f64::total_cmp);
    let mut groups: Vec<Vec<f64>> = Vec::new();
    for time in times {
        match groups.last_mut() {
            // Detectors that end an exposure apart are a few seconds from each other.
            Some(group) if time - group[0] < 30.0 / 86_400.0 => group.push(time),
            _ => groups.push(vec![time]),
        }
    }
    let mean = |group: &Vec<f64>| group.iter().sum::<f64>() / group.len() as f64;
    groups.iter().map(mean).collect()
}

/// The size of a pixel in the middle of an image, in degrees. [`Plate::scale`] is that only
/// for an image along north or east, and larger for one that is turned.
fn pixel(plate: &Plate) -> f64 {
    let [y, x] = plate.shape.map(|n| (n as f64 - 1.0) / 2.0);
    separation(plate.sky([y, x - 0.5]), plate.sky([y, x + 0.5]))
}

/// The width of a source in degrees, as that of a Gaussian.
fn wide(layer: &Layer) -> f64 {
    let plate = layer.packed.plate();
    layer.width / plate.scale() * pixel(plate)
}

/// The light in a band, named by its wavelength in hundredths of a micrometre.
fn light(band: &str) -> f64 {
    let digits = band.chars().skip_while(|c| !c.is_ascii_digit());
    let digits: String = digits.take_while(char::is_ascii_digit).collect();
    let Ok(at) = digits.parse::<f64>().map(|v| v / 100.0) else {
        return 1.0;
    };
    let next = LIGHT.partition_point(|(wave, _)| *wave < at);
    let next = next.clamp(1, LIGHT.len() - 1);
    let ((a, low), (b, high)) = (LIGHT[next - 1], LIGHT[next]);
    low + (high - low) * ((at - a) / (b - a)).clamp(0.0, 1.0)
}

type Vector = [f64; 3];

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The Earth's place and speed as seen from the Sun, in au and days along the equator's axes.
/// Telescopes near the Sun-Earth L2 point move with it, within a part in fifty.
fn earth(mjd: f64) -> [Vector; 2] {
    let place = |mjd: f64| {
        let days = mjd - 51_544.5;
        let anomaly = (357.528 + 0.985_600_3 * days).to_radians();
        let center = 1.915 * anomaly.sin() + 0.02 * (2.0 * anomaly).sin();
        let longitude = (280.46 + 0.985_647_4 * days + center + 180.0).to_radians();
        let far = 1.000_14 - 0.016_71 * anomaly.cos() - 0.000_14 * (2.0 * anomaly).cos();
        let (sin, cos) = TILT.to_radians().sin_cos();
        [
            far * longitude.cos(),
            far * longitude.sin() * cos,
            far * longitude.sin() * sin,
        ]
    };
    let [before, after] = [-0.5, 0.5].map(|half| place(mjd + half));
    let speed = std::array::from_fn(|i| after[i] - before[i]);
    [place(mjd), speed]
}

/// The sight line to a place, with the Earth's place and speed.
struct Path {
    /// Towards the place, and east and north of it.
    axes: [Vector; 3],
    earth: [Vector; 2],
    /// Along the ecliptic, east and north.
    along: [f64; 2],
}

impl Path {
    fn new(mjd: f64, [ra, dec]: [f64; 2]) -> Path {
        let ([sin_ra, cos_ra], [sin_dec, cos_dec]) = (
            <[f64; 2]>::from(ra.to_radians().sin_cos()),
            <[f64; 2]>::from(dec.to_radians().sin_cos()),
        );
        let sight = [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec];
        let east = [-sin_ra, cos_ra, 0.0];
        let north = [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec];
        let (sin, cos) = TILT.to_radians().sin_cos();
        let pole = [0.0, -sin, cos];
        let forward = [
            pole[1] * sight[2] - pole[2] * sight[1],
            pole[2] * sight[0] - pole[0] * sight[2],
            pole[0] * sight[1] - pole[1] * sight[0],
        ];
        Path {
            axes: [sight, east, north],
            earth: earth(mjd),
            along: [dot(forward, east), dot(forward, north)],
        }
    }

    /// The speed over the sky, east and north in arcseconds per hour, of what moves by these
    /// au per day at this distance from the Earth.
    fn seen(&self, far: f64, own: [f64; 2]) -> [f64; 2] {
        let [_, east, north] = self.axes;
        let of = |own: f64, axis| (own - dot(self.earth[1], axis)) / far / ARCSECOND / DAY;
        [of(own[0], east), of(own[1], north)]
    }

    /// The speeds of objects that go around the Sun the way the planets do, on a grid.
    fn speeds(&self, step: f64, slowest: f64) -> Vec<[f64; 2]> {
        let [sight, east, north] = self.axes;
        let reflex = [east, north].map(|axis| dot(self.earth[1], axis));
        let can = |[v, u]: [f64; 2]| {
            (0..DISTANCES).any(|i| {
                let part = i as f64 / (DISTANCES - 1) as f64;
                let far = FAR[0] * (FAR[1] / FAR[0]).powf(part);
                let place: Vector = std::array::from_fn(|i| self.earth[0][i] + far * sight[i]);
                let round = (SUN / dot(place, place).sqrt()).sqrt();
                let own = [
                    v * ARCSECOND * DAY * far + reflex[0],
                    u * ARCSECOND * DAY * far + reflex[1],
                ];
                own[0].hypot(own[1]) < FASTEST * round
                    && own[0] * self.along[0] + own[1] * self.along[1] > 0.0
            })
        };
        // The fastest are the nearest, seen with the Earth's whole speed against their own.
        let most = self.seen(FAR[0], [0.0; 2]).map(f64::abs);
        let most =
            most[0].hypot(most[1]) + FASTEST * (SUN / FAR[0]).sqrt() / FAR[0] / ARCSECOND / DAY;
        let count = (most / step).ceil() as isize;
        let grid = (-count..=count).flat_map(|i| (-count..=count).map(move |j| [i, j]));
        let grid = grid.map(|at| at.map(|i| i as f64 * step));
        grid.filter(|v| v[0].hypot(v[1]) >= slowest && can(*v))
            .collect()
    }
}

/// A place and a speed, in pixels and pixels per hour along the rows and columns.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Track {
    at: [f64; 2],
    speed: [f64; 2],
}

impl Track {
    fn after(&self, hours: f64) -> [f64; 2] {
        [0, 1].map(|i| self.at[i] + hours * self.speed[i])
    }

    /// The pixels between two tracks where they are closest, up to some hours from the middle.
    fn apart(&self, other: &Track, hours: f64) -> f64 {
        let at = [0, 1].map(|i| self.at[i] - other.at[i]);
        let speed = [0, 1].map(|i| self.speed[i] - other.speed[i]);
        let square = speed[0].powi(2) + speed[1].powi(2);
        let closest = -(at[0] * speed[0] + at[1] * speed[1]) / square.max(1e-12);
        let closest = closest.clamp(-hours, hours);
        (at[0] + closest * speed[0]).hypot(at[1] + closest * speed[1])
    }
}

/// A map with its moves along a path, in halves of a pixel, for the moments of its trail.
struct Shift<'a> {
    map: &'a Map,
    halves: Vec<[isize; 2]>,
    left: f32,
}

struct Peak {
    height: f32,
    track: Track,
}

/// What an exposure has along a track: the sum of its light by its weights, and the weight.
type Part = [f64; 2];

/// The mean time of exposures by their weights, in hours from the middle of all.
fn center(parts: &[(f64, Part)]) -> f64 {
    let (sum, weight) = parts.iter().fold((0.0, 0.0), |(sum, all), (time, part)| {
        (sum + part[1] * time, all + part[1])
    });
    if weight > 0.0 { sum / weight } else { 0.0 }
}

/// The times within an exposure, in parts of it, that a trail of this many pixels is taken
/// at.
fn moments(pixels: f64) -> impl Iterator<Item = f64> {
    let count = (pixels / PART).ceil().max(1.0) as usize;
    (0..count).map(move |i| (i as f64 + 0.5) / count as f64 - 0.5)
}

/// What is left at the peak of a source with this width, all in pixels, when its light and
/// the filter are both spread along a trail at the same moments.
fn kept(pixels: f64, width: f64) -> f64 {
    let fine = 16;
    let fine = (0..fine).map(|i| (f64::from(i) + 0.5) / f64::from(fine) - 0.5);
    let moments: Vec<f64> = moments(pixels).collect();
    let light = |off: f64| (-0.5 * (off * pixels / width).powi(2)).exp();
    let count = (moments.len() * 16) as f64;
    fine.flat_map(|a| moments.iter().map(move |b| light(a - b)))
        .sum::<f64>()
        / count
}

/// In halves of a pixel.
fn halves(pixels: f64) -> isize {
    (PHASES as f64 * pixels).round() as isize
}

/// Those of so many pixels from this one on that are on an image with this side.
fn inside(from: isize, size: usize, side: usize) -> Range<usize> {
    let first = (-from).clamp(0, size as isize);
    let last = (side as isize - from).clamp(first, size as isize);
    first as usize..last as usize
}

/// Divides the sums of a block with its margin by their errors, and gives the highest places
/// above a limit. The weights are those of the block's coarse pixels.
fn peaks_of(
    sum: &mut [f32],
    weights: &[f32],
    [least, limit]: [f32; 2],
    mut take: impl FnMut([usize; 2], f32),
) {
    let (size, count) = (BLOCK + 2 * PEAK, BLOCK / COARSE);
    // Pixels of the margin have the weight of those beside them.
    let near = |v: usize| (v.saturating_sub(PEAK) / COARSE).min(count - 1);
    let mut any = false;
    for (y, row) in sum.chunks_exact_mut(size).enumerate() {
        let weights = &weights[near(y) * count..][..count];
        for (x, sum) in row.iter_mut().enumerate() {
            let weight = weights[near(x)];
            *sum = if weight > least {
                *sum / weight.sqrt()
            } else {
                0.0
            };
            any |= *sum > limit;
        }
    }
    if !any {
        return;
    }
    for y in PEAK..size - PEAK {
        for x in PEAK..size - PEAK {
            let own = sum[y * size + x];
            let around = |row: usize| &sum[row * size + x - PEAK..=row * size + x + PEAK];
            let highest = own > limit
                && (y - PEAK..=y + PEAK).all(|row| around(row).iter().all(|other| *other <= own));
            if highest {
                take([y - PEAK, x - PEAK], own);
            }
        }
    }
}

impl Sky {
    fn new(
        images: &[Stored],
        times: &[f64],
        plate: Plate,
        how: &Drift,
    ) -> Result<Option<Sky>, Error> {
        let side = plate.shape[0];
        let (middle, scale) = (
            times.iter().sum::<f64>() / times.len() as f64,
            plate.scale(),
        );
        // No reference has the object at the same place.
        let shots = images.iter().map(|image| {
            let layer = Layer::open(image, &plate, f64::INFINITY)?;
            let far = |i: &usize| (times[*i] - image.mjd).abs();
            let exposure = (0..times.len()).min_by(|a, b| far(a).total_cmp(&far(b)));
            Ok(layer.zip(exposure).map(|(layer, exposure)| Shot {
                width: wide(&layer),
                layer,
                band: image.band.clone(),
                light: light(&image.band),
                exposure,
            }))
        });
        let shots: Vec<Option<Shot>> = shots.collect::<Result<_, Error>>()?;
        let shots: Vec<Shot> = shots.into_iter().flatten().collect();
        // Detectors of an exposure do not overlap, but those for short and long waves do, and
        // their sources have other widths.
        let mut groups: BTreeMap<(usize, i64), Vec<&Shot>> = BTreeMap::new();
        for shot in &shots {
            let width = (20.0 * shot.width / scale).round() as i64;
            groups.entry((shot.exposure, width)).or_default().push(shot);
        }
        let seen: BTreeSet<usize> = shots.iter().map(|shot| shot.exposure).collect();
        if seen.len() < how.least.max(2) {
            return Ok(None);
        }
        let maps = groups.iter().map(|((exposure, _), members)| {
            let of = |f: fn(&Shot) -> f64| {
                members.iter().map(|shot| f(shot)).sum::<f64>() / members.len() as f64
            };
            let value = |at: [f64; 2]| {
                members.iter().fold([0.0_f32; 2], |sum, shot| {
                    let layer = &shot.layer;
                    let Some([flux, error, _]) = layer.at(layer.places.at(at)) else {
                        return sum;
                    };
                    let (light, weight) = (shot.light as f32, error.powi(-2));
                    [
                        sum[0] + light * weight * flux,
                        sum[1] + light * light * weight,
                    ]
                })
            };
            let rows = (0..side * PHASES).into_par_iter().map(|row| {
                let y = row as f64 / PHASES as f64;
                let at = |column: usize| value([y, column as f64 / PHASES as f64]);
                (0..side * PHASES).map(at).collect::<Vec<[f32; 2]>>()
            });
            let rows: Vec<Vec<[f32; 2]>> = rows.collect();
            let light = std::array::from_fn(|phase| {
                let (y0, x0) = (phase / PHASES, phase % PHASES);
                let rows = rows.iter().skip(y0).step_by(PHASES);
                rows.flat_map(|row| row.iter().skip(x0).step_by(PHASES).map(|v| v[0]))
                    .collect()
            });
            let fine = COARSE * PHASES;
            let weight = Array2::from_shape_fn((side / COARSE, side / COARSE), |(y, x)| {
                let rows = rows[y * fine..(y + 1) * fine].iter();
                let sum = rows.flat_map(|row| &row[x * fine..(x + 1) * fine]);
                sum.map(|v| v[1]).sum::<f32>() / (fine * fine) as f32
            });
            Map {
                light,
                weight,
                time: DAY * (times[*exposure] - middle),
                length: of(|shot| shot.layer.exposure_time) / 3600.0,
                width: of(|shot| shot.width) / scale,
            }
        });
        let maps: Vec<Map> = maps.collect();
        let sums = (0..maps[0].weight.len()).map(|i| {
            let at = (i / (side / COARSE), i % (side / COARSE));
            maps.iter().map(|map| map.weight[at]).sum::<f32>()
        });
        let usual = median(sums.filter(|v| *v > 0.0)).map_or(0.0, f64::from);
        let count = side.div_ceil(SQUARE);
        Ok(Some(Sky {
            plate,
            maps,
            shots,
            scatter: Array2::ones((count, count)),
            usual,
            middle,
        }))
    }

    /// From arcseconds per hour east and north. Right ascension grows with the columns.
    fn pixels(&self, [east, north]: [f64; 2]) -> [f64; 2] {
        [north, east].map(|v| v / 3600.0 / self.plate.scale())
    }

    /// Where images are shifted to along a path from some time on, and how much of its light
    /// a source keeps.
    fn shifts<'a>(
        &self,
        maps: impl IntoIterator<Item = &'a Map>,
        speed: [f64; 2],
        start: f64,
    ) -> Vec<Shift<'a>> {
        let shifts = maps.into_iter().map(|map| {
            let trail = map.length * speed[0].hypot(speed[1]);
            let halves = |moment: f64| {
                let hours = map.time - start + moment * map.length;
                speed.map(|v| halves(v * hours))
            };
            Shift {
                map,
                halves: moments(trail).map(halves).collect(),
                left: kept(trail, map.width) as f32,
            }
        });
        shifts.collect()
    }

    /// The weight of each coarse pixel of a square with its margin, from this corner.
    fn weigh(&self, shifts: &[Shift], corner: [usize; 2], count: usize) -> Vec<f32> {
        let coarse = COARSE as isize;
        let mut weights = vec![0.0; count * count];
        for Shift { map, halves, left } in shifts {
            let middle = halves[halves.len() / 2].map(|v| v.div_euclid(PHASES as isize));
            let all = map.weight.dim().0 as isize;
            let at = |i: usize, k: usize| {
                let own = corner[i] as isize + k as isize * coarse + coarse / 2 + middle[i];
                usize::try_from(own.div_euclid(coarse))
                    .ok()
                    .filter(|v| (*v as isize) < all)
            };
            for (y, row) in weights.chunks_exact_mut(count).enumerate() {
                let Some(y) = at(0, y) else { continue };
                for (x, to) in row.iter_mut().enumerate() {
                    *to += at(1, x).map_or(0.0, |x| left * map.weight[[y, x]]);
                }
            }
        }
        weights
    }

    /// Adds up a square of the images along a path, from this corner in halves of a pixel.
    fn add(&self, shifts: &[Shift], corner: [isize; 2], size: usize, sum: &mut Vec<f32>) {
        let side = self.plate.shape[0];
        let phases = PHASES as isize;
        sum.clear();
        sum.resize(size * size, 0.0);
        for Shift { map, halves, .. } in shifts {
            let part = 1.0 / halves.len() as f32;
            for halves in halves {
                let at = [0, 1].map(|i| corner[i] + halves[i]);
                let [y0, x0] = at.map(|v| v.rem_euclid(phases));
                let light = &map.light[(y0 * phases + x0) as usize];
                let from = at.map(|v| v.div_euclid(phases));
                let [rows, columns] = from.map(|from| inside(from, size, side));
                if columns.is_empty() {
                    continue;
                }
                for y in rows {
                    let at = |x: usize| ((from[0] + y as isize) as usize * side) + x;
                    let first = (from[1] + columns.start as isize) as usize;
                    let source = &light[at(first)..at(first + columns.len())];
                    let to = &mut sum[y * size..][columns.clone()];
                    to.iter_mut()
                        .zip(source)
                        .for_each(|(to, v)| *to += part * v);
                }
            }
        }
    }

    /// Measures how much blank sky scatters along some of the paths.
    fn with_scatter(mut self, speeds: &[[f64; 2]]) -> Sky {
        let every = (speeds.len() / TRIED).max(1);
        let tried = speeds.iter().step_by(every);
        let tried = tried.map(|v| self.shifts(&self.maps, self.pixels(*v), 0.0));
        let tried: Vec<Vec<Shift>> = tried.collect();
        let (rows, columns) = self.scatter.dim();
        let least = (COVERED * self.usual) as f32;
        let squares = (0..rows * columns).into_par_iter().map(|i| {
            let corner = [i / columns * SQUARE, i % columns * SQUARE];
            let (mut sum, mut ratios) = (Vec::new(), Vec::new());
            for shifts in &tried {
                let weights = self.weigh(shifts, corner, SQUARE / COARSE);
                if weights.iter().all(|weight| *weight <= least) {
                    continue;
                }
                let from = corner.map(|v| PHASES as isize * (v as isize - PEAK as isize));
                self.add(shifts, from, SQUARE + 2 * PEAK, &mut sum);
                for (i, weight) in weights.iter().enumerate().filter(|(_, v)| **v > least) {
                    let count = SQUARE / COARSE;
                    let corner = [i / count, i % count].map(|v| v * COARSE + PEAK);
                    for k in (0..COARSE * COARSE).step_by(5) {
                        let (y, x) = (corner[0] + k / COARSE, corner[1] + k % COARSE);
                        ratios.push((sum[y * (SQUARE + 2 * PEAK) + x] / weight.sqrt()).abs());
                    }
                }
            }
            1.4826 * median(ratios.into_iter()).unwrap_or(0.0)
        });
        let squares: Vec<f32> = squares.collect();
        drop(tried);
        // Errors that are too large stay, where there is little to measure them with.
        self.scatter =
            Array2::from_shape_fn((rows, columns), |(y, x)| squares[y * columns + x].max(0.5));
        self
    }

    fn scatter(&self, at: [f64; 2]) -> f64 {
        let (rows, columns) = self.scatter.dim();
        let square = |v: f64, count: usize| (v.max(0.0) as usize / SQUARE).min(count - 1);
        f64::from(self.scatter[[square(at[0], rows), square(at[1], columns)]])
    }

    /// Images close in time, with their mean time. Those of a group are added up once for
    /// speeds that are much the same in so short a time.
    fn groups(&self) -> Vec<(f64, Vec<&Map>)> {
        let times = self.maps.iter().map(|map| map.time);
        let [first, last] = times.fold([f64::MAX, f64::MIN], |[a, b], v| [a.min(v), b.max(v)]);
        // With this many, adding up the images and then the groups takes the least time.
        let images = (PHASES * PHASES * self.maps.len()) as f64;
        let count = (2.0 * images).cbrt().ceil();
        let length = ((last - first) / count).max(1e-6);
        let mut groups: BTreeMap<i64, Vec<&Map>> = BTreeMap::new();
        for map in &self.maps {
            let group = ((map.time - first) / length).min(count - 1.0) as i64;
            groups.entry(group).or_default().push(map);
        }
        let mean = |maps: &[&Map]| maps.iter().map(|map| map.time).sum::<f64>() / maps.len() as f64;
        let groups = groups.into_values();
        groups.map(|maps| (mean(&maps), maps)).collect()
    }

    /// The highest places for all speeds, which are on a grid with this step.
    fn search(&self, speeds: &[[f64; 2]], step: f64, threshold: f64) -> Vec<Peak> {
        let groups = self.groups();
        let step = step / 3600.0 / self.plate.scale();
        // Speeds are taken together that differ by less than the step of a whole group at its
        // first and last moment, and by less than half a pixel within an exposure.
        let far = groups
            .iter()
            .flat_map(|(time, maps)| maps.iter().map(move |map| (map.time - time).abs()));
        let far = far.fold(0.0, f64::max);
        let length = self.maps.iter().map(|map| map.length).fold(0.0, f64::max);
        let many = (STEP / step / far.max(1e-6)).min(1.0 / step / length.max(1e-6));
        let many = many.floor().clamp(1.0, MANY);
        let mut families: BTreeMap<[i64; 2], Vec<[f64; 2]>> = BTreeMap::new();
        for speed in speeds {
            let speed = self.pixels(*speed);
            let family = speed.map(|v| (v / step / many).round() as i64);
            families.entry(family).or_default().push(speed);
        }
        let families: Vec<_> = families.into_iter().collect();
        let peaks = families.par_iter().map(|(family, speeds)| {
            let middle = family.map(|v| v as f64 * many * step);
            self.search_near(&groups, middle, speeds, threshold)
        });
        let mut peaks: Vec<Peak> = peaks.collect::<Vec<_>>().into_iter().flatten().collect();
        peaks.par_sort_unstable_by(|a, b| b.height.total_cmp(&a.height));
        // The same object is at many speeds: only the best ones near a place are needed.
        let mut near: HashMap<[i64; 2], usize> = HashMap::new();
        peaks.retain(|peak| {
            let count = near.entry(peak.track.at.map(|v| v as i64 / 4)).or_default();
            *count += 1;
            *count <= 3
        });
        peaks.truncate(MOST[1]);
        peaks
    }

    /// The highest places for some speeds that are close to this one.
    fn search_near(
        &self,
        groups: &[(f64, Vec<&Map>)],
        middle: [f64; 2],
        speeds: &[[f64; 2]],
        threshold: f64,
    ) -> Vec<Peak> {
        const PLANES: usize = PHASES * PHASES;
        let phases = PHASES as isize;
        let least = (COVERED * self.usual) as f32;
        let (count, size) = (self.plate.shape[0] / BLOCK, BLOCK + 2 * PEAK);
        let whole = self.shifts(&self.maps, middle, 0.0);
        let shifts = groups.iter().map(|(time, maps)| {
            let shifts = self.shifts(maps.iter().copied(), middle, *time);
            (middle.map(|v| halves(v * time)), shifts)
        });
        let shifts: Vec<([isize; 2], Vec<Shift>)> = shifts.collect();
        // How much further each speed has each group, in halves of a pixel.
        let further = |speed: &[f64; 2]| -> Vec<[isize; 2]> {
            let each = groups.iter().zip(&shifts);
            each.map(|((time, _), (at, _))| [0, 1].map(|i| halves(speed[i] * time) - at[i]))
                .collect()
        };
        let further: Vec<Vec<[isize; 2]>> = speeds.iter().map(further).collect();
        let most = further.iter().flatten().flatten().map(|v| v.abs()).max();
        let margin = most.unwrap_or(0).div_euclid(phases) + 1;
        let wide = size + 2 * margin as usize;
        let mut planes: Vec<[Vec<f32>; PLANES]> = vec![Default::default(); groups.len()];
        let (mut sum, mut peaks) = (Vec::new(), Vec::<Peak>::new());
        for i in 0..count * count {
            let corner = [i / count * BLOCK, i % count * BLOCK];
            let weights = self.weigh(&whole, corner, BLOCK / COARSE);
            if weights.iter().all(|weight| *weight <= least) {
                continue;
            }
            for (planes, (at, shifts)) in planes.iter_mut().zip(&shifts) {
                for (phase, plane) in planes.iter_mut().enumerate() {
                    let phase = [phase / PHASES, phase % PHASES];
                    let from = [0, 1].map(|i| {
                        let corner = corner[i] as isize - PEAK as isize - margin;
                        phases * corner + at[i] + phase[i] as isize
                    });
                    self.add(shifts, from, wide, plane);
                }
            }
            let scatter = self.scatter([corner[0] as f64, corner[1] as f64]);
            let limit = (threshold * scatter) as f32;
            for (speed, further) in speeds.iter().zip(&further) {
                sum.clear();
                sum.resize(size * size, 0.0);
                for (planes, further) in planes.iter().zip(further) {
                    let at = further.map(|v| (v + phases * margin) as usize);
                    let plane = &planes[at[0] % PHASES * PHASES + at[1] % PHASES];
                    let [y0, x0] = at.map(|v| v / PHASES);
                    let rows = plane.chunks_exact(wide).skip(y0);
                    for (to, from) in sum.chunks_exact_mut(size).zip(rows) {
                        let from = &from[x0..x0 + size];
                        to.iter_mut().zip(from).for_each(|(to, v)| *to += v);
                    }
                }
                peaks_of(&mut sum, &weights, [least, limit], |[y, x], height| {
                    let at = [corner[0] + y, corner[1] + x].map(|v| v as f64);
                    let (height, track) = (height / scatter as f32, Track { at, speed: *speed });
                    peaks.push(Peak { height, track });
                });
            }
        }
        let most = MOST[0] * speeds.len();
        if peaks.len() > most {
            peaks.select_nth_unstable_by(most, |a, b| b.height.total_cmp(&a.height));
            peaks.truncate(most);
        }
        peaks
    }

    /// What each image has along a track, on its own pixels: flux by weight, with the light
    /// of its band taken out, and the weight.
    fn parts(&self, track: &Track) -> Vec<(usize, Part)> {
        let scale = self.plate.scale();
        let parts = self.shots.iter().enumerate().filter_map(|(i, shot)| {
            let layer = &shot.layer;
            let length = layer.exposure_time / 3600.0;
            let trail = length * track.speed[0].hypot(track.speed[1]);
            let (mut sum, mut variance, mut count) = (0.0, 0.0, 0.0);
            for moment in moments(trail) {
                let hours = DAY * (layer.mjd - self.middle) + moment * length;
                let (_, [flux, error, _]) = layer.on_sky(self.plate.sky(track.after(hours)))?;
                (sum, variance, count) = (sum + flux, variance + error.powi(2), count + 1.0);
            }
            // The mean of the fluxes at these moments is that of the whole trail, less what
            // is not there at the same time.
            let left = kept(trail, shot.width / scale);
            let (flux, error) = (sum / count / left, (variance / count / left).sqrt());
            Some((i, [flux / error.powi(2), error.powi(-2)]))
        });
        parts.collect()
    }

    /// The same for each exposure, with the bands by their light.
    fn exposures(&self, track: &Track) -> Vec<(f64, Part)> {
        let mut exposures: BTreeMap<usize, (f64, Part)> = BTreeMap::new();
        for (i, [sum, weight]) in self.parts(track) {
            let shot = &self.shots[i];
            let time = DAY * (shot.layer.mjd - self.middle);
            let one = exposures.entry(shot.exposure).or_insert((time, [0.0; 2]));
            one.1[0] += shot.light * sum;
            one.1[1] += shot.light.powi(2) * weight;
        }
        exposures.into_values().collect()
    }

    fn significance(&self, parts: &[(f64, Part)], scatter: f64) -> f64 {
        let (sum, weight) = parts.iter().fold((0.0, 0.0), |(sum, weight), (_, part)| {
            (sum + part[0], weight + part[1])
        });
        if weight > 0.0 {
            sum / weight.sqrt() / scatter
        } else {
            0.0
        }
    }

    /// The best place and speed near a peak.
    fn climb(&self, track: Track, step: f64) -> (f64, Track) {
        let scatter = self.scatter(track.at);
        let height = |track: &Track| self.significance(&self.exposures(track), scatter);
        // At another speed it is still at the same place in the middle of its own exposures.
        let own = center(&self.exposures(&track));
        let mut best = (height(&track), track);
        let mut size = [0.5, step / 2.0];
        for _ in 0..6 {
            loop {
                let before = best.0;
                for axis in 0..4 {
                    for sign in [-1.0, 1.0] {
                        let mut next = best.1;
                        match axis {
                            0 | 1 => next.at[axis] += sign * size[0],
                            _ => {
                                next.speed[axis - 2] += sign * size[1];
                                next.at[axis - 2] -= sign * size[1] * own;
                            }
                        }
                        let there = height(&next);
                        if there > best.0 {
                            best = (there, next);
                        }
                    }
                }
                if best.0 <= before + 1e-3 {
                    break;
                }
            }
            size = size.map(|v| v / 2.0);
        }
        best
    }

    /// Follows the peaks to the best places and speeds, and keeps what looks like an object and
    /// still has one of the speeds.
    fn measure(
        &self,
        peaks: Vec<Peak>,
        speeds: &[[f64; 2]],
        step: f64,
        how: &Drift,
    ) -> Vec<(Track, Drifter)> {
        let step = step / 3600.0 / self.plate.scale();
        let speeds: Vec<[f64; 2]> = speeds.iter().map(|v| self.pixels(*v)).collect();
        let can = |track: &Track| {
            let off = |v: &[f64; 2]| (track.speed[0] - v[0]).hypot(track.speed[1] - v[1]);
            speeds.iter().any(|v| off(v) < BEYOND * step)
        };
        let climbed = peaks.par_iter().map(|peak| self.climb(peak.track, step));
        let climbed = climbed.filter(|(height, track)| *height > how.threshold && can(track));
        let mut climbed: Vec<(f64, Track)> = climbed.collect();
        climbed.sort_by(|a, b| b.0.total_cmp(&a.0));
        let hours = self.maps.iter().map(|map| map.time.abs());
        let hours = hours.fold(0.0, f64::max);
        let mut found: Vec<(f64, Track, Drifter)> = Vec::new();
        for (height, track) in climbed {
            let near = |(other, one, _): &(f64, Track, Drifter)| {
                track.apart(one, 0.0) < SAME
                    || height < GHOST.0 * other && track.apart(one, hours) < GHOST.1
            };
            if !found.iter().any(near)
                && let Some(one) = self.look(height, &track, how)
            {
                found.push((height, track, one));
            }
        }
        found
            .into_iter()
            .map(|(_, track, one)| (track, one))
            .collect()
    }

    /// How much the sky beside a track scatters over that of the square it is in. It is more
    /// next to bright sources, which leave something behind in the images.
    fn around(&self, track: &Track, scatter: f64) -> f64 {
        let places = RINGS.iter().enumerate().flat_map(|(ring, radius)| {
            (0..AROUND).map(move |i| {
                let turn = (i as f64 + 0.25 * ring as f64) / AROUND as f64;
                let (sin, cos) = (std::f64::consts::TAU * turn).sin_cos();
                [radius * sin, radius * cos]
            })
        });
        let heights = places.filter_map(|[y, x]| {
            let at = [track.at[0] + y, track.at[1] + x];
            let parts = self.exposures(&Track { at, ..*track });
            (!parts.is_empty()).then(|| self.significance(&parts, scatter).abs() as f32)
        });
        1.4826 * f64::from(median(heights).unwrap_or(0.0))
    }

    /// `None` if it does not look like an object that moves and keeps its light.
    fn look(&self, height: f64, track: &Track, how: &Drift) -> Option<Drifter> {
        let scatter = self.scatter(track.at);
        let parts = self.exposures(track);
        if parts.len() < how.least.max(2) {
            return None;
        }
        let of = |parts: &[(f64, Part)]| self.significance(parts, scatter);
        // A steady source has the same flux in all exposures, whatever their errors.
        let all: f64 = parts.iter().map(|(_, part)| part[1]).sum();
        let expected = |parts: &[(f64, Part)]| {
            height * (parts.iter().map(|(_, part)| part[1]).sum::<f64>() / all).sqrt()
        };
        // Images next to each other on the sky can be from other times.
        let own = center(&parts);
        let (early, late): (Vec<_>, Vec<_>) = parts.iter().partition(|(time, _)| *time < own);
        let halves = [of(&early), of(&late)];
        let best = parts
            .iter()
            .max_by(|a, b| of(&[**a]).total_cmp(&of(&[**b])))?;
        let others: Vec<_> = parts.iter().filter(|part| *part != best).copied().collect();
        let (rest, single) = (of(&others), of(&[*best]));
        let at = track.after(own);
        let still = of(&self.exposures(&Track {
            at,
            speed: [0.0; 2],
        }));
        let steady = halves[0] > HALF * expected(&early)
            && halves[1] > HALF * expected(&late)
            && rest > REST * expected(&others)
            && single < SINGLE[0] * expected(&[*best]) + SINGLE[1];
        if !steady || still > STILL * height {
            return None;
        }
        let rough = self.around(track, scatter).max(1.0);
        if height < how.threshold * rough {
            return None;
        }
        let mut bands: BTreeMap<String, (f64, f64, usize)> = BTreeMap::new();
        let (mut width, mut weights) = (0.0, 0.0);
        for (i, [sum, weight]) in self.parts(track) {
            let shot = &self.shots[i];
            let band = bands.entry(shot.band.clone()).or_default();
            *band = (band.0 + sum, band.1 + weight, band.2 + 1);
            let weight = shot.light.powi(2) * weight;
            (width, weights) = (width + weight * shot.width, weights + weight);
        }
        for band in bands.values_mut() {
            (band.0, band.1) = (band.0 / band.1, rough * scatter / band.1.sqrt());
        }
        let spread = parts
            .iter()
            .map(|(time, part)| part[1] * (time - own).powi(2));
        let spread = (spread.sum::<f64>() / all).sqrt();
        let error = 3600.0 * width / weights / height * rough;
        let [ra, dec] = self.plate.sky(at);
        let [north, east] = track.speed.map(|v| 3600.0 * self.plate.scale() * v);
        let times = parts.iter().map(|(time, _)| *time);
        let [first, last] = times.fold([f64::MAX, f64::MIN], |[a, b], v| [a.min(v), b.max(v)]);
        Some(Drifter {
            mjd: self.middle + own / DAY,
            ra,
            dec,
            error,
            east,
            north,
            speed_error: error / spread.max(1e-6),
            significance: height / rough,
            halves: halves.map(|v| v / rough),
            rest: rest / rough,
            single: single / rough,
            still: still / rough,
            exposures: parts.len(),
            hours: last - first,
            bands,
        })
    }
}

/// The cells to look in for what images have. They are those of the finest pixels, as
/// detectors for long waves see the same sky as others.
pub fn cells(images: &[Stored]) -> BTreeSet<Cell> {
    let side = |image: &&Stored| image.grid().side();
    let Some(finest) = images.iter().min_by(|a, b| side(a).total_cmp(&side(b))) else {
        return BTreeSet::new();
    };
    let grid = finest.grid();
    let images = images.iter().filter(|image| image.grid() == grid);
    images.flat_map(|image| grid.around(image.middle)).collect()
}

/// Images that were taken together: none is later than some hours after the first one of
/// its group.
pub fn together(images: &[Stored], hours: f64) -> Vec<Vec<Stored>> {
    let mut images = images.to_vec();
    images.sort_by(|a, b| a.mjd.total_cmp(&b.mjd));
    let mut groups: Vec<Vec<Stored>> = Vec::new();
    for image in images {
        match groups.last_mut() {
            Some(group) if DAY * (image.mjd - group[0].mjd) <= hours => group.push(image),
            _ => groups.push(vec![image]),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Header, Pack};

    const SKY: [f64; 2] = [150.13, 2.23];
    const START: f64 = 61_400.0;

    /// Noise as wide as a source, with an error of 1.
    fn noise(side: usize, width: f64, seed: u64) -> Array2<f32> {
        let mut state = seed;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        let white = Array2::from_shape_fn((side, side), |_| {
            (0..12).map(|_| uniform()).sum::<f64>() - 6.0
        });
        // Smoothed with the PSF, sources and noise are as wide as each other.
        let psf: Vec<f64> = (-4..=4)
            .map(|i| (-(f64::from(i) / width).powi(2)).exp())
            .collect();
        let smooth = |from: &Array2<f64>, along: [usize; 2]| {
            Array2::from_shape_fn((side, side), |(y, x)| {
                let at = |k: usize| {
                    [
                        (y + side + along[0] * k - 4 * along[0]) % side,
                        (x + side + along[1] * k - 4 * along[1]) % side,
                    ]
                };
                psf.iter()
                    .enumerate()
                    .map(|(k, v)| v * from[at(k)])
                    .sum::<f64>()
            })
        };
        let smooth = smooth(&smooth(&white, [1, 0]), [0, 1]);
        let power = psf.iter().map(|v| v * v).sum::<f64>();
        smooth.mapv(|v| (v / power) as f32)
    }

    /// Images in two bands, whose sources have other widths, of an object that moves.
    fn images(folder: &std::path::Path, flux: f64, speed: [f64; 2], length: f64) -> Vec<Stored> {
        let scale = 0.11 / 3600.0;
        let bands = [("F106", 0.9), ("F184", 1.6)];
        let images = (0..12).map(|i| {
            let (band, width) = bands[i % 2];
            let mjd = START + i as f64 * 0.01;
            let plate = Plate::flat(SKY, scale, [600; 2]);
            let time = DAY * (mjd - START - 0.055);
            let mut map = noise(600, width, 10 + i as u64);
            let middle = plate.pixel(SKY).unwrap();
            for k in 0..40 {
                let time = time + ((k as f64 + 0.5) / 40.0 - 0.5) * length;
                let at = [0, 1].map(|i| middle[i] + speed[1 - i] * time / 0.11);
                for ((y, x), v) in map.indexed_iter_mut() {
                    let off = (y as f64 - at[0]).powi(2) + (x as f64 - at[1]).powi(2);
                    if off < 100.0 {
                        *v +=
                            (flux * light(band) / 40.0 * (-0.5 * off / width.powi(2)).exp()) as f32;
                    }
                }
            }
            let name = format!("r000000100100100100{i}_0001_wfi01_{}", band.to_lowercase());
            let header = Header {
                name: name.clone(),
                band: band.into(),
                detector: 1,
                mjd,
                exposure_time: Some(3600.0 * length),
                program: None,
                plate,
                scatter: None,
                depth: 1.0,
                noise: 1.0,
                references: Vec::new(),
                covered: 1.0,
                rays_marked: true,
                access: None,
                response: Vec::new(),
                candidates: Vec::new(),
                stacked: None,
            };
            let response =
                |off: [f64; 2]| (-0.5 * (off[0].powi(2) + off[1].powi(2)) / width.powi(2)).exp();
            let pack = folder.join(format!("{name}.pack"));
            Pack::of(
                header,
                response,
                &map,
                &Array2::ones((600, 600)),
                Vec::new(),
            )
            .write(&pack)
            .unwrap();
            Stored {
                id: i as i64,
                name,
                band: band.into(),
                detector: 1,
                mjd,
                middle: SKY,
                offset: [0.0; 2],
                depth: 1.0,
                pack,
                access: None,
            }
        });
        images.collect()
    }

    /// Objects at some distance opposite the Sun, a fifth slower than one that stands still there.
    fn speed(far: f64) -> [f64; 2] {
        Path::new(START, SKY).seen(far, [0.0; 2]).map(|v| 0.8 * v)
    }

    fn found(name: &str, far: f64, flux: f64, length: f64, backward: bool) -> Vec<Drifter> {
        let folder = std::env::temp_dir().join(format!("drift-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let images = images(&folder, flux, speed(far), length);
        let how = Drift {
            threshold: 7.5,
            least: 3,
            slowest: 0.1,
            backward,
        };
        let found = drift(&images, images[0].grid().cell(SKY), &how).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        found
    }

    #[test]
    fn what_is_too_faint_for_an_exposure_is_found_with_its_speed() {
        let found = found("faint", 40.0, 4.0, 0.1, false);
        assert_eq!(found.len(), 1);
        let (one, [east, north]) = (&found[0], speed(40.0));
        assert!(3600.0 * separation([one.ra, one.dec], SKY) < 0.05);
        assert!((one.east - east).hypot(one.north - north) < 0.05);
        assert!(one.single < 7.0 && one.still < 4.0);
        assert_eq!(one.exposures, 12);
    }

    #[test]
    fn a_trail_keeps_its_flux_in_bands_of_other_widths() {
        for (name, length) in [("short", 0.0), ("long", 0.2)] {
            let found = found(name, 40.0, 300.0, length, false);
            assert_eq!(found.len(), 1);
            for (band, (flux, ..)) in &found[0].bands {
                let part = flux / 300.0 / light(band);
                assert!((part - 1.0).abs() < 0.04, "{band} {length} {part}");
            }
        }
    }

    #[test]
    fn nothing_moves_backward() {
        assert!(found("backward", 40.0, 4.0, 0.0, true).is_empty());
        // A slow object is bright at other speeds too, but those lead back to its own.
        assert!(found("slow", 140.0, 30.0, 0.2, true).is_empty());
    }

    #[test]
    fn distant_objects_move_backward_opposite_the_sun() {
        // In January the Sun is in Sagittarius, and the ecliptic near 8 hours is opposite.
        let path = Path::new(61_406.0, [115.0, 21.3]);
        let speeds = path.speeds(0.05, 0.0);
        assert!(speeds.iter().all(|speed| speed[0] < 0.0));
        let fastest = speeds.iter().map(|v| v[0].hypot(v[1])).fold(0.0, f64::max);
        // That of something at 28 au that stands still, seen from the Earth.
        assert!((5.0..5.6).contains(&fastest), "{fastest}");
    }

    #[test]
    fn pixels_have_their_size_however_an_image_is_turned() {
        for turn in [0.0_f64, 30.0, 45.0] {
            let (sin, cos) = turn.to_radians().sin_cos();
            let sky = |at: [f64; 2]| {
                let [y, x] = at.map(|v| (v - 511.5) * 1e-5);
                Some([150.0 + x * cos - y * sin, x * sin + y * cos])
            };
            let plate = Plate::through(sky, (1024, 1024)).unwrap();
            assert!((pixel(&plate) / 1e-5 - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn paths_can_leave_the_images() {
        assert_eq!(inside(-3, 10, 100), 3..10);
        assert_eq!(inside(95, 10, 100), 0..5);
        assert!(inside(103, 10, 100).is_empty());
        assert!(inside(-12, 10, 100).is_empty());
    }

    #[test]
    fn tracks_are_closest_where_they_cross() {
        let [still, other] = [([0.0; 2], [0.0; 2]), ([6.0, 0.0], [-2.0, 0.0])]
            .map(|(at, speed)| Track { at, speed });
        assert_eq!(still.apart(&other, 0.0), 6.0);
        assert_eq!(still.apart(&other, 2.0), 2.0);
        assert_eq!(still.apart(&other, 5.0), 0.0);
    }

    #[test]
    fn bands_are_told_by_their_wavelength() {
        assert!((light("F146") - 1.0).abs() < 1e-9);
        assert!((light("F356W") - 0.38).abs() < 1e-9);
        assert!((light("F322W2") - 0.4225).abs() < 1e-3);
    }
}
