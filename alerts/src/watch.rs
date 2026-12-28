use std::collections::{HashMap, HashSet};
use std::fs::{File, create_dir_all, read_dir};
use std::io::{BufRead, BufReader, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc::channel;
use std::time::{SystemTime, UNIX_EPOCH};

use phot::{separation, unit_vector};

use crate::{Archive, Error, Job, Known, Model, Pack, Packets, Rules, Store, measure, plan};

/// Unix time in days, as MJD.
pub fn now() -> f64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    40587.0 + since.map_or(0.0, |t| t.as_secs_f64()) / 86400.0
}

/// A folder that holds a survey: what the archive has, what was measured, and the
/// alerts.
pub struct Survey {
    pub folder: PathBuf,
    pub archive: Archive,
    pub model: Model,
    pub rules: Rules,
    /// Only these, to share a survey between computers.
    pub detectors: Option<Vec<i32>>,
    /// Only images with their middle this close to a place, all in degrees.
    pub near: Option<([f64; 2], f64)>,
    /// Images measured at the same time.
    pub together: usize,
    /// Detections with a smaller score are not linked. A low score can still turn into
    /// an alert when other exposures have the source too.
    pub least: f64,
}

/// What a round of work did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Round {
    pub measured: usize,
    pub failed: usize,
    pub alerts: usize,
}

type Say<'a> = &'a (dyn Fn(String) + Sync);

impl Survey {
    pub fn new(folder: impl Into<PathBuf>) -> Result<Survey, Error> {
        let folder = folder.into();
        for part in ["images", "packs", "alerts"] {
            create_dir_all(folder.join(part))?;
        }
        Ok(Survey {
            archive: Archive::new(folder.join("images")),
            folder,
            model: Model::roman()?,
            rules: Rules::default(),
            detectors: None,
            near: None,
            together: 2,
            least: 0.02,
        })
    }

    pub fn catalog(&self) -> PathBuf {
        self.folder.join("catalog.jsonl")
    }

    fn pack(&self, name: &str) -> PathBuf {
        self.folder.join("packs").join(format!("{name}.pack"))
    }

    /// Why an image could not be measured, so that it is not tried again.
    fn failure(&self, name: &str) -> PathBuf {
        self.pack(name).with_extension("failed")
    }

    fn done(&self, name: &str) -> bool {
        self.pack(name).exists() || self.failure(name).exists()
    }

    /// Asks the archive for what it got after the last image of the catalog, or after
    /// a date. Gives how many are new.
    pub fn search(&self, program: i32, since: &str) -> Result<usize, Error> {
        append(&self.catalog(), self.archive.search(program, since)?)
    }

    /// The images filed since a date (MJD) that have earlier ones and are not measured,
    /// in the order that they were taken.
    pub fn waiting(&self, program: i32, since: f64) -> Result<Vec<(String, Job)>, Error> {
        let known: Vec<Known> = read(&self.catalog())?;
        let new = known.iter().filter(|image| {
            image.program == program
                && image.filed >= since
                && self
                    .detectors
                    .as_ref()
                    .is_none_or(|own| own.contains(&image.detector))
                && self.near.is_none_or(|(place, radius)| {
                    separation(unit_vector(place), image.middle()) <= 3600.0 * radius
                })
                && !self.done(&image.name)
        });
        let mut jobs: Vec<(f64, String, Job)> = new
            .filter_map(|image| {
                Some((
                    image.start,
                    image.name.clone(),
                    plan(image, &known, &self.rules)?,
                ))
            })
            .collect();
        jobs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Ok(jobs.into_iter().map(|(_, name, job)| (name, job)).collect())
    }

    /// Measures images. When all of a detector's exposures of a visit are done, links
    /// what they show and writes the alerts.
    pub fn round(&self, jobs: &[(String, Job)], say: Say) -> Result<Round, Error> {
        let mut store = Store::open(&self.folder.join("store.sqlite"))?;
        let packets = Packets::new(self.model.threshold, &self.model.name)?;
        let mut visits: HashMap<(&str, &str), usize> = HashMap::new();
        for (name, _) in jobs {
            *visits.entry(visit(name)).or_insert(0) += 1;
        }
        let mut round = Round::default();
        let queue = Mutex::new(jobs.iter());
        let (send_done, done) = channel();
        std::thread::scope(|scope| {
            for _ in 0..self.together.max(1) {
                let send_done = send_done.clone();
                let queue = &queue;
                scope.spawn(move || {
                    loop {
                        let next = queue.lock().ok().and_then(|mut queue| queue.next());
                        let Some((name, job)) = next else { break };
                        if send_done.send((name, self.one(name, job, say))).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(send_done);
            for (name, good) in done {
                if good {
                    round.measured += 1;
                } else {
                    round.failed += 1;
                }
                let left = visits.entry(visit(name)).or_default();
                *left -= 1;
                if *left == 0 {
                    store.add(&ready(self.packs()?, &visits), self.least)?;
                    let folder = self.folder.join("alerts");
                    round.alerts += send(&mut store, &packets, &folder, self.model.threshold)?;
                }
            }
            Ok(round)
        })
    }

    /// Measures an image and says whether that worked.
    fn one(&self, name: &str, job: &Job, say: Say) -> bool {
        let get = |file: &str| self.archive.get(file);
        let work = || {
            let pack = measure(job, Some(&self.model), &get, &|_| {})?;
            pack.write(&self.pack(name)).map(|()| pack.header)
        };
        // A panic in one image must not stop the survey.
        let done = catch_unwind(AssertUnwindSafe(work))
            .unwrap_or_else(|_| Err(Error::Input("the program panicked".into())));
        match &done {
            Ok(header) => say(header.to_string()),
            Err(why) => {
                say(format!("{name} failed: {why}"));
                // The archive may answer later.
                if !matches!(why, Error::Archive(_) | Error::Io(_)) {
                    std::fs::write(self.failure(name), why.to_string()).ok();
                }
            }
        }
        done.is_ok()
    }

    /// All that was measured, by this run or one that was stopped before it linked them.
    fn packs(&self) -> Result<Vec<PathBuf>, Error> {
        let files = read_dir(self.folder.join("packs"))?;
        let mut packs = files
            .map(|file| Ok(file?.path()))
            .collect::<Result<Vec<PathBuf>, Error>>()?;
        packs.retain(|path| path.extension().is_some_and(|end| end == "pack"));
        Ok(packs)
    }

    /// Removes the images used longest ago until the others take up at most this many
    /// bytes. The archive still has them.
    pub fn tidy(&self, most: u64) -> Result<(), Error> {
        let mut files = Vec::new();
        for file in read_dir(&self.archive.images)? {
            let file = file?;
            let about = file.metadata()?;
            if file.file_name().to_string_lossy().ends_with("_cal.asdf") {
                files.push((about.modified()?, about.len(), file.path()));
            }
        }
        files.sort_by_key(|f| std::cmp::Reverse(f.0));
        let mut sum = 0;
        for (_, size, path) in files {
            sum += size;
            if sum > most {
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}

/// The part of an image's name that its visit, detector and filter share with it.
fn visit(name: &str) -> (&str, &str) {
    let (visit, rest) = name.split_once('_').unwrap_or((name, ""));
    (visit, rest.split_once('_').map_or("", |(_, rest)| rest))
}

/// Those of visits that no exposure is still to come of.
fn ready(mut packs: Vec<PathBuf>, left: &HashMap<(&str, &str), usize>) -> Vec<PathBuf> {
    packs.retain(|path| {
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        left.get(&visit(&name)).is_none_or(|left| *left == 0)
    });
    packs
}

/// Writes a file of alerts for each image with detections that none was written for.
/// Gives their number.
pub fn send(
    store: &mut Store,
    packets: &Packets,
    folder: &Path,
    threshold: f64,
) -> Result<usize, Error> {
    let when = now();
    let waiting = store.unsent(threshold)?;
    for of_image in waiting.chunk_by(|a, b| a.image.id == b.image.id) {
        let image = &of_image[0].image;
        let pack = Pack::read(&image.pack)?;
        let alerts = of_image
            .iter()
            .map(|s| packets.alert(store, s, &pack, when));
        let alerts = alerts.collect::<Result<Vec<_>, _>>()?;
        // More may follow when later exposures confirm others of its detections.
        let mut path = folder.join(format!("{}.avro", image.name));
        let mut more = 1;
        while path.exists() {
            more += 1;
            path = folder.join(format!("{}.{more}.avro", image.name));
        }
        packets.write(&path, alerts)?;
        let ids: Vec<i64> = of_image.iter().map(|s| s.id).collect();
        store.sent(&ids, when)?;
    }
    Ok(waiting.len())
}

/// A catalog has one image in each line.
pub fn read(path: &Path) -> Result<Vec<Known>, Error> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let lines = BufReader::new(File::open(path)?).lines();
    lines
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}

/// Adds images to a catalog and gives how many it did not have.
pub fn append(path: &Path, found: Vec<Known>) -> Result<usize, Error> {
    let mut names: HashSet<String> = read(path)?.into_iter().map(|image| image.name).collect();
    let mut file = File::options().create(true).append(true).open(path)?;
    let mut new = 0;
    for image in found {
        if names.insert(image.name.clone()) {
            file.write_all(format!("{}\n", serde_json::to_string(&image)?).as_bytes())?;
            new += 1;
        }
    }
    Ok(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_visit_waits_for_its_exposures() {
        let pack = |name: &str| PathBuf::from(format!("packs/{name}.pack"));
        let first = pack("r0140001063001001014_0001_wfi07_f146");
        let other = pack("r0140001063001001014_0001_wfi08_f146");
        let packs = vec![first.clone(), other.clone()];
        let second = "r0140001063001001014_0002_wfi07_f146";
        let mut left = HashMap::from([(visit(second), 1)]);
        assert_eq!(ready(packs.clone(), &left), [other]);
        left.insert(visit(second), 0);
        assert_eq!(ready(packs.clone(), &left), packs);
    }
}
