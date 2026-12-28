use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

use phot::{Exposure, Image};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sfft::Stack;

use crate::fakes::{Fake, add_fakes};
use crate::pack::{Cutouts, Header, Pack};
use crate::subtract::{Subtracted, Subtraction};
use crate::{Beside, Error, Model, Name, Plate, Shape, find};

/// Half the side of a cutout.
const CUTOUT: isize = 31;
/// Candidates with a smaller score get no cutouts.
const UNLIKELY: f64 = 0.02;

/// One new image with the earlier ones to compare it with, best first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    /// Files or, in the archive, names of files.
    pub science: String,
    pub references: Vec<String>,
    /// What the same detector took just before and after, of other parts of the sky.
    #[serde(default)]
    pub beside: Vec<String>,
    /// Seconds.
    #[serde(default)]
    pub exposure_time: Option<f64>,
    /// Stop after this many references that match.
    #[serde(default = "most_references")]
    pub most: usize,
    /// How many times its error a flux is at least.
    #[serde(default = "threshold")]
    pub threshold: f64,
    /// Sources to add to the new image, for a test.
    #[serde(default)]
    pub fakes: Vec<Fake>,
}

fn most_references() -> usize {
    8
}

fn threshold() -> f64 {
    5.0
}

/// Opens an image of a whole detector.
pub fn open(path: &Path) -> Result<Exposure, Error> {
    // Only the files of cameras with several detectors need a position.
    let image = Image::open(path, [0.0; 2])?;
    Ok(Exposure::whole(image)?)
}

/// Subtracts the references from the new image and measures what stands out. `get`
/// makes a file of a name; `say` is told about each reference. Without a model there are
/// no scores.
pub fn measure(
    job: &Job,
    model: Option<&Model>,
    get: &(dyn Fn(&str) -> Result<PathBuf, Error> + Sync),
    say: &(dyn Fn(String) + Sync),
) -> Result<Pack, Error> {
    let base = |file: &str| {
        let name = Path::new(file).file_name().unwrap_or_default();
        name.to_string_lossy()
            .trim_end_matches("_cal.asdf")
            .to_string()
    };
    let name = base(&job.science);
    let mut science = open(&get(&job.science)?)?;
    add_fakes(&mut science, &job.fakes, &name, true);
    let science = science;
    let mut subtraction = Subtraction::new(&science);
    let mut used = Vec::new();
    std::thread::scope(|scope| {
        // The next reference is read while one is subtracted.
        let (send, receive) = sync_channel(1);
        scope.spawn(move || {
            for file in &job.references {
                let exposure = get(file).and_then(|path| open(&path)).map(|mut exposure| {
                    add_fakes(&mut exposure, &job.fakes, file, false);
                    exposure
                });
                if send.send((file, exposure)).is_err() {
                    break;
                }
            }
        });
        for (file, reference) in receive {
            let file = base(file);
            match reference.map(|r| (r.mjd, subtraction.add(r))) {
                Ok((mjd, Ok(quality))) => {
                    say(format!("{file}: {quality:?}"));
                    used.push((file, mjd, quality));
                }
                Ok((_, Err(why))) => say(format!("{file} is not used: {why}")),
                Err(why) => say(format!("{file} is not used: {why}")),
            }
            if used.len() >= job.most {
                break;
            }
        }
    });
    let subtracted = subtraction.finish()?;

    say(format!(
        "{name}: bright sources are {:.1}% inexact",
        100.0 * subtracted.inexact
    ));
    let beside = job.beside.iter().filter_map(|file| {
        let beside = get(file).and_then(|path| Beside::open(&path, science.mjd));
        beside
            .inspect_err(|why| say(format!("{file} is not used: {why}")))
            .ok()
    });
    let beside: Vec<Beside> = beside.collect();
    let mut pack = examine(&name, &science, &subtracted, &beside, job.threshold, model)?;
    pack.header.exposure_time = job.exposure_time;
    pack.header.references = used;
    Ok(pack)
}

/// Finds and measures what stands out in a difference by `threshold` times its error.
pub fn examine(
    name: &str,
    science: &Exposure,
    subtracted: &Subtracted,
    beside: &[Beside],
    threshold: f64,
    model: Option<&Model>,
) -> Result<Pack, Error> {
    // A source looks the same as in the new image, which nothing was done to.
    let shape = Shape::new(&science.psf);
    let layer = sfft::Layer {
        image: subtracted.image.view(),
        variance: subtracted.variance.view(),
        psf: shape.centered(),
        scale: 1.0,
        from_stack: None,
        shared: 0.0,
    };
    let stack = Stack::new(subtracted.image.dim(), &[layer], None)?;
    let mut candidates = find(science, subtracted, beside, &shape, &stack, threshold)?;
    for candidate in &mut candidates {
        candidate.score = model.map(|model| model.score(&candidate.features));
    }
    let cutouts = candidates
        .par_iter()
        .map(|c| {
            if c.score.is_some_and(|score| score < UNLIKELY) {
                return Cutouts::default();
            }
            cutouts(science, subtracted, c.at.map(|v| v.round() as isize))
        })
        .collect();
    let finite = subtracted.image.iter().filter(|v| v.is_finite()).count();
    let header = Header {
        name: name.into(),
        band: science.band.clone(),
        detector: Name::parse(name).map_or(0, |name| name.detector),
        mjd: science.mjd,
        exposure_time: None,
        plate: Plate::new(&science.wcs, science.shape)?,
        depth: 0.0,
        noise: science.noise,
        references: Vec::new(),
        covered: finite as f64 / subtracted.image.len() as f64,
        response: Vec::new(),
        candidates,
    };
    Ok(Pack::new(header, &shape, &stack, science, cutouts))
}

fn cutouts(science: &Exposure, subtracted: &Subtracted, near: [isize; 2]) -> Cutouts {
    let images = [&science.image, &subtracted.reference, &subtracted.image];
    let side = 2 * CUTOUT as usize + 1;
    let mut values = Vec::with_capacity(3 * side * side);
    for image in images {
        for y in near[0] - CUTOUT..=near[0] + CUTOUT {
            for x in near[1] - CUTOUT..=near[1] + CUTOUT {
                let p = usize::try_from(y).ok().zip(usize::try_from(x).ok());
                values.push(p.and_then(|p| image.get(p)).copied().unwrap_or(f32::NAN));
            }
        }
    }
    Cutouts { side, values }
}
