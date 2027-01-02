use std::path::Path;
use std::sync::Arc;

use phot::{Exposure, Image};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use skydiff::Stack;

use crate::fakes::{Fake, add_fakes};
use crate::neighbors::Neighbors;
use crate::pack::{Cutouts, Header, Pack};
use crate::scene::MOST_IMAGES;
use crate::subtract::{Subtracted, Subtraction};
use crate::{Beside, Candidate, Error, Model, Name, Plate, Shape, find, noirlab};

/// References that are read at the same time.
const AT_ONCE: usize = 8;
/// Half the side of a cutout.
const CUTOUT: isize = 31;
/// Candidates with a smaller score get no cutouts and no neighbors.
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
    #[serde(default)]
    pub program: Option<i32>,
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

/// Opens an image of a whole detector. It tells by itself whether it is crowded if this
/// is not given.
pub fn open(path: &Path, crowded: Option<bool>) -> Result<Exposure, Error> {
    let mut image = match noirlab::split(path) {
        Some((file, detector)) => Image::of_decam(&file, detector, None)?,
        // Only the files of cameras with several detectors need a position.
        None => Image::open(path, [0.0; 2])?,
    };
    image.camera.crowded = crowded;
    // Not hidden, as many are gone in the difference.
    let spikes = image.camera.spikes.take();
    let mut exposure = Exposure::whole(image)?;
    exposure.camera.spikes = spikes;
    Ok(exposure)
}

/// Gives an image by its name, as crowded as told.
type Get<'a> = dyn Fn(&str, Option<bool>) -> Result<Arc<Exposure>, Error> + Sync + 'a;

/// Opens images at the same time. Not on the threads of rayon: one that waits for an
/// image could be needed to read it.
fn read(files: &[String], crowded: Option<bool>, get: &Get) -> Vec<Result<Arc<Exposure>, Error>> {
    let get = |file: &str| {
        let image = get(file, None)?;
        match crowded {
            Some(crowded) if crowded != image.crowded => get(file, Some(crowded)),
            _ => Ok(image),
        }
    };
    std::thread::scope(|scope| {
        let open = files.iter().map(|file| scope.spawn(|| get(file)));
        let open: Vec<_> = open.collect();
        let images = open.into_iter().map(|image| image.join());
        images
            .map(|image| image.expect("reading does not panic"))
            .collect()
    })
}

/// Subtracts the references from the new image and measures what stands out. `get`
/// opens an image; `say` is told about each reference. Without a model there are
/// no scores.
pub fn measure(
    job: &Job,
    model: Option<&Model>,
    get: &Get,
    say: &(dyn Fn(String) + Sync),
) -> Result<Pack, Error> {
    let base = |file: &str| {
        let name = Path::new(file).file_name().unwrap_or_default();
        let name = name.to_string_lossy();
        let name = name.trim_end_matches(".fz");
        let name = name.trim_end_matches(".asdf").trim_end_matches(".fits");
        let name = name.trim_end_matches("_cal");
        name.trim_end_matches("_sciimg").to_string()
    };
    let name = base(&job.science);
    let with_fakes = |image: Arc<Exposure>, name: &str, new: bool| {
        if job.fakes.is_empty() {
            return image;
        }
        let mut image = Arc::unwrap_or_clone(image);
        add_fakes(&mut image, &job.fakes, name, new);
        Arc::new(image)
    };
    let science = with_fakes(get(&job.science, None)?, &name, true);
    let mut subtraction = Subtraction::new(&science);
    let mut used = Vec::new();
    let mut left = job.references.as_slice();
    let most = job.most.min(MOST_IMAGES);
    while !left.is_empty() && used.len() < most {
        let some = AT_ONCE.min(most - used.len()).min(left.len());
        let files;
        (files, left) = left.split_at(some);
        for (file, reference) in files.iter().zip(read(files, Some(science.crowded), get)) {
            let reference = reference.map(|image| with_fakes(image, file, false));
            let file = base(file);
            match reference.map(|r| (r.mjd, subtraction.add(&r))) {
                Ok((mjd, Ok(quality))) => {
                    say(format!("{file}: {quality:?}"));
                    used.push((file, mjd, quality));
                }
                Ok((_, Err(why))) => say(format!("{file} is not used: {why}")),
                Err(why) => say(format!("{file} is not used: {why}")),
            }
        }
    }
    let subtracted = subtraction.finish()?;

    say(format!(
        "{name}: bright sources are {:.1}% inexact",
        100.0 * subtracted.inexact
    ));
    let beside = job.beside.iter().zip(read(&job.beside, None, get));
    let beside = beside.filter_map(|(file, image)| {
        let image = image.inspect_err(|why| say(format!("{file} is not used: {why}")));
        Some(Beside::new(&*image.ok()?, science.mjd))
    });
    let beside: Vec<Beside> = beside.collect();
    if let Some(placed) = &subtracted.placed {
        say(format!("{name}: its coordinates are those of a reference"));
        for (.., quality) in &mut used {
            (0..2).for_each(|i| quality.offset[i] -= placed.offset[i]);
        }
    }
    let mut pack = examine(&name, &science, &subtracted, &beside, job.threshold, model)?;
    pack.header.exposure_time = job.exposure_time;
    pack.header.program = job.program;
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
    let own;
    let shape = match &subtracted.shape {
        Some(shape) => shape,
        None => {
            own = Shape::new(&science.psf);
            &own
        }
    };
    let layer = skydiff::Layer {
        image: subtracted.image.view(),
        variance: subtracted.variance.view(),
        psf: shape.centered(),
        scale: 1.0,
        from_stack: None,
        shared: 0.0,
    };
    let stack = Stack::new(subtracted.image.dim(), &[layer], None)?;
    let mut candidates = find(science, subtracted, beside, shape, &stack, threshold)?;
    for candidate in &mut candidates {
        candidate.score = model.map(|m| score(m, science, candidate, &Cutouts::default()));
    }
    let (plate, scatter) = match &subtracted.placed {
        Some(placed) => (placed.plate.clone(), placed.scatter),
        None => (Plate::new(&science.wcs, science.shape)?, science.scatter),
    };
    if subtracted.placed.is_some() {
        (candidates.iter_mut()).for_each(|c| c.sky = plate.sky(c.at));
    }
    let mut likely: Vec<&mut Candidate> = candidates
        .iter_mut()
        .filter(|c| c.score.is_some_and(|score| score >= UNLIKELY))
        .collect();
    if !likely.is_empty() {
        let neighbors = Neighbors::new(subtracted.reference.view(), shape, &science.stars);
        likely
            .par_iter_mut()
            .for_each(|c| c.near = Some(neighbors.around(c.at, &plate)));
    }
    let cutouts = candidates
        .par_iter_mut()
        .map(|c| {
            if c.score.is_some_and(|score| score < UNLIKELY) {
                return Cutouts::default();
            }
            let cutouts = cutouts(science, subtracted, c.at.map(|v| v.round() as isize));
            c.score = model.map(|m| score(m, science, c, &cutouts));
            cutouts
        })
        .collect();
    let finite = subtracted.image.iter().filter(|v| v.is_finite()).count();
    let header = Header {
        name: name.into(),
        band: science.band.clone(),
        detector: Name::parse(name).map_or(0, |name| name.detector),
        mjd: science.mjd,
        exposure_time: None,
        program: None,
        plate,
        depth: 0.0,
        noise: science.noise,
        references: Vec::new(),
        covered: finite as f64 / subtracted.image.len() as f64,
        rays_marked: science.rays_marked,
        access: science.access,
        scatter,
        response: Vec::new(),
        candidates,
        stacked: None,
    };
    Ok(Pack::new(
        header, shape, &stack, science, cutouts, subtracted,
    ))
}

fn score(model: &Model, science: &Exposure, one: &Candidate, cutouts: &Cutouts) -> f64 {
    model.score(one, cutouts, science.noise, science.rays_marked)
}

fn cutouts(science: &Exposure, subtracted: &Subtracted, near: [isize; 2]) -> Cutouts {
    let reference = subtracted.plain.as_ref().unwrap_or(&subtracted.reference);
    let images = [&science.image, reference, &subtracted.image];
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
