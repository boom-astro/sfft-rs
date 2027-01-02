use phot::unit_vector;
use serde::{Deserialize, Serialize};

use crate::measure::Job;
use crate::{Error, Telescope, ztf};

/// Positions along each axis of a detector where its references are counted.
const POINTS: usize = 12;
/// The least part of them that a reference must hold.
const SHARED: f64 = 0.1;
/// A reference this many days old counts half as much as one of long ago.
const OLD: f64 = 30.0;

/// An image that the archive has.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Known {
    pub name: String,
    pub program: i32,
    pub detector: i32,
    pub band: String,
    /// When the exposure started, and when the archive had it (MJD, UTC).
    pub start: f64,
    pub filed: f64,
    /// Seconds.
    pub exposure_time: Option<f64>,
    /// Right ascension and declination, in degrees, of each corner.
    pub corners: Vec<[f64; 2]>,
}

/// Which other images to compare a new one with.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    /// The least days between a reference and the new image.
    pub gap: f64,
    /// Take later images too. What moves is then seen on the first visit of a place.
    pub later: bool,
    /// References for each place, and files at the most.
    pub deep: usize,
    pub files: usize,
    /// More files, for those that turn out not to match.
    pub spare: usize,
    /// The least part of the new image that references must cover.
    pub covered: f64,
    /// Images that the detector took before and after the new one, within some days.
    pub beside: [usize; 2],
    pub soon: f64,
}

impl Default for Rules {
    fn default() -> Self {
        Rules {
            gap: 0.5,
            later: false,
            deep: 8,
            files: 16,
            spare: 8,
            covered: 0.05,
            beside: [2, 1],
            soon: 0.1,
        }
    }
}

/// The corners of an image on the plane that touches the sky at a point.
struct Outline(Vec<[f64; 2]>);

struct Plane([[f64; 3]; 3]);

impl Plane {
    fn at(middle: [f64; 3]) -> Plane {
        let [x, y, z] = middle;
        let r = x.hypot(y).max(1e-12);
        Plane([middle, [-z * x / r, -z * y / r, r], [-y / r, x / r, 0.0]])
    }

    fn place(&self, sky: [f64; 2]) -> [f64; 2] {
        let v = unit_vector(sky);
        let along = |a: [f64; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
        let depth = along(self.0[0]).max(1e-6);
        [along(self.0[1]) / depth, along(self.0[2]) / depth]
    }

    fn outline(&self, image: &Known) -> Outline {
        Outline(image.corners.iter().map(|c| self.place(*c)).collect())
    }
}

impl Outline {
    fn holds(&self, [y, x]: [f64; 2]) -> bool {
        let n = self.0.len();
        let sides = (0..n).map(|i| {
            let (a, b) = (self.0[i], self.0[(i + 1) % n]);
            (b[1] - a[1]) * (y - a[0]) - (b[0] - a[0]) * (x - a[1])
        });
        let (mut left, mut right) = (false, false);
        for side in sides {
            left |= side > 0.0;
            right |= side < 0.0;
        }
        n > 2 && !(left && right)
    }
}

impl Known {
    pub fn middle(&self) -> [f64; 3] {
        let mut sum = [0.0; 3];
        for corner in &self.corners {
            let v = unit_vector(*corner);
            (0..3).for_each(|i| sum[i] += v[i]);
        }
        let norm = sum.iter().map(|v| v * v).sum::<f64>().sqrt();
        sum.map(|v| v / norm)
    }
}

/// The references that make each place of the new image deepest with the fewest files,
/// best first. Those of long ago count more, as what changes slowly is still in recent
/// ones. `None` if they cover too little. ZTF has one deep reference for each place.
pub fn plan(new: &Known, known: &[Known], rules: &Rules) -> Option<Job> {
    if let Some(reference) = ztf::reference(&new.name) {
        return Some(Job {
            science: new.name.clone(),
            references: vec![reference],
            beside: Vec::new(),
            exposure_time: new.exposure_time,
            program: Some(new.program),
            most: 1,
            threshold: 5.0,
            fakes: Vec::new(),
        });
    }
    let middle = new.middle();
    let plane = Plane::at(middle);
    let here = plane.outline(new);
    let [a, b, c, d] = here.0[..] else {
        return None;
    };
    let points: Vec<[f64; 2]> = (0..POINTS * POINTS)
        .map(|i| {
            let part = |i: usize| (i as f64 + 0.5) / POINTS as f64;
            let (v, u) = (part(i / POINTS), part(i % POINTS));
            [0, 1].map(|k| {
                (a[k] * (1.0 - u) + b[k] * u) * (1.0 - v) + (d[k] * (1.0 - u) + c[k] * u) * v
            })
        })
        .collect();
    let near = Telescope::of(&new.name).near();
    let least = near.to_radians().cos();
    let gap = |old: &Known| match new.start - old.start {
        gap if rules.later => gap.abs(),
        gap => gap,
    };
    let mut choices: Vec<(&Known, f64, Vec<usize>)> = known
        .iter()
        .filter(|old| old.band == new.band && gap(old) >= rules.gap)
        .filter(|old| {
            // Most are elsewhere, and this is quick to see.
            (old.corners[0][1] - new.corners[0][1]).abs() < 2.0 * near
        })
        .filter(|old| {
            let v = old.middle();
            v[0] * middle[0] + v[1] * middle[1] + v[2] * middle[2] > least
        })
        .map(|old| {
            let outline = plane.outline(old);
            let on = points.iter().enumerate();
            let on = on.filter(|(_, p)| outline.holds(**p)).map(|(i, _)| i);
            let gap = gap(old);
            (old, gap / (gap + OLD), on.collect())
        })
        .filter(|(_, _, on): &(_, _, Vec<usize>)| on.len() as f64 > SHARED * points.len() as f64)
        .collect();
    let mut depth = vec![0; points.len()];
    let mut references = Vec::new();
    let (mut most, mut deep) = (None, rules.deep);
    loop {
        if references.len() == most.map_or(rules.files, |most: usize| most + rules.spare) {
            if most.is_some() {
                break;
            }
            (most, deep) = (Some(references.len()), rules.deep + rules.spare);
        }
        // The next reference helps a place less the more it has.
        let gain = |on: &[usize]| {
            let gains = on.iter().map(|&i| match depth[i] {
                n if n >= deep => 0.0,
                n => 1.0 / (n * n + n + 1) as f64,
            });
            gains.sum::<f64>()
        };
        // Less is not worth reading a file for.
        let least = 0.01 * points.len() as f64 / (rules.deep * rules.deep) as f64;
        let gains = choices.iter().map(|(_, weight, on)| (weight, gain(on)));
        let gains = gains.enumerate().filter(|(_, (_, gain))| *gain >= least);
        let gains = gains.map(|(i, (weight, gain))| (i, weight * gain));
        let Some((best, _)) = gains.max_by(|a, b| a.1.total_cmp(&b.1)) else {
            if most.is_some() {
                break;
            }
            (most, deep) = (Some(references.len()), rules.deep + rules.spare);
            continue;
        };
        let (old, _, on) = choices.swap_remove(best);
        on.iter().for_each(|&i| depth[i] += 1);
        references.push(old.name.clone());
    }
    let covered = depth.iter().filter(|n| **n > 0).count() as f64 / points.len() as f64;
    (covered >= rules.covered).then(|| Job {
        science: new.name.clone(),
        most: most.unwrap_or(references.len()),
        references,
        // The masks of DECam tell what these would.
        beside: match Telescope::of(&new.name) {
            Telescope::Decam => Vec::new(),
            _ => beside(new, known, rules),
        },
        exposure_time: new.exposure_time,
        program: Some(new.program),
        threshold: 5.0,
        fakes: Vec::new(),
    })
}

/// The images that the same detector took next to the new one in time.
fn beside(new: &Known, known: &[Known], rules: &Rules) -> Vec<String> {
    let same = known.iter().filter(|old| {
        old.detector == new.detector
            && old.name != new.name
            && (old.start - new.start).abs() < rules.soon
    });
    let (mut before, mut after): (Vec<&Known>, Vec<&Known>) =
        same.partition(|old| old.start < new.start);
    before.sort_by(|a, b| b.start.total_cmp(&a.start));
    after.sort_by(|a, b| a.start.total_cmp(&b.start));
    let before = before.into_iter().take(rules.beside[0]);
    let after = after.into_iter().take(rules.beside[1]);
    before.chain(after).map(|old| old.name.clone()).collect()
}

/// The corners in a region such as `POLYGON ICRS 10.0 1.0 10.1 1.0 ...`.
pub fn corners(region: &str) -> Result<Vec<[f64; 2]>, Error> {
    let numbers: Vec<f64> = region
        .split_whitespace()
        .filter_map(|word| word.parse().ok())
        .collect();
    let corners = numbers.as_chunks::<2>().0.to_vec();
    if corners.len() >= 3 && region.starts_with("POLYGON") {
        Ok(corners)
    } else {
        Err(Error::Input(format!("{region:?} is no outline")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(name: &str, start: f64, east: f64) -> Known {
        let corner = |x: f64, y: f64| [40.0 + east + x * 0.125, y * 0.125];
        Known {
            name: name.into(),
            program: 1,
            detector: 1,
            band: "F158".into(),
            start,
            filed: start,
            exposure_time: None,
            corners: vec![
                corner(0., 0.),
                corner(1., 0.),
                corner(1., 1.),
                corner(0., 1.),
            ],
        }
    }

    #[test]
    fn earlier_images_of_the_same_sky_are_chosen_by_what_they_add() {
        let new = image("new", 100.0, 0.0);
        let mut other_band = image("band", 50.0, 0.0);
        other_band.band = "F062".into();
        let known = [
            image("half", 50.0, 0.0625),
            image("all", 50.0, 0.001),
            image("late", 99.95, 0.0),
            image("elsewhere", 50.0, 1.0),
            image("later", 120.0, 0.0),
            other_band,
        ];
        let job = plan(&new, &known, &Rules::default()).unwrap();
        assert_eq!(job.references, ["all", "half"]);
        assert_eq!(job.beside, ["late"]);
        let strict = Rules {
            files: 1,
            ..Rules::default()
        };
        let job = plan(&new, &known, &strict).unwrap();
        assert_eq!(
            (job.most, job.references),
            (1, vec!["all".into(), "half".into()])
        );
        assert!(plan(&new, &known[2..], &Rules::default()).is_none());
        let both = Rules {
            later: true,
            ..Rules::default()
        };
        let job = plan(&new, &known[2..], &both).unwrap();
        assert_eq!(job.references, ["later"]);
    }

    #[test]
    fn a_region_gives_its_corners() {
        let region = "POLYGON ICRS  149.9 2.3 150.0 2.4 149.9 2.5 149.8 2.4";
        assert_eq!(corners(region).unwrap()[1], [150.0, 2.4]);
        assert!(corners("CIRCLE ICRS 1 2 3").is_err());
    }
}
