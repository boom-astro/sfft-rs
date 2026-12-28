//! `sfft-alerts`: see the README.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use alerts::{
    Archive, Error, Job, Known, Model, Pack, Packets, Rules, Store, Survey, append, choose,
    measure, open, plan, read, send,
};
use phot::parse_mjd;

const USAGE: &str = "usage:
  sfft-alerts watch PROGRAM FOLDER [--since DATE] [--detectors 1,2,...]
              [--near RA,DEC,RADIUS] [--together N] [--keep GB] [--once]
                                              makes alerts for the images that the archive
                                              gets, from a date on
or, one step at a time:
  sfft-alerts search PROGRAM SINCE CATALOG    adds the images that the archive got
                                              since a date to a catalog
  sfft-alerts plan CATALOG SINCE JOBS         writes a job for each image filed since a
                                              date (MJD) that has earlier ones
  sfft-alerts measure JOB PACK [--images DIR] [--model FILE]
                                              subtracts, and measures what changed
  sfft-alerts score [--model FILE] PACK...    scores the candidates again
  sfft-alerts link STORE PACK...              links what changed to objects
  sfft-alerts alerts STORE FOLDER             writes alerts for what is likely to be real
and to look at the results:
  sfft-alerts show PACK                       prints what was measured as JSON
  sfft-alerts flux PACK [RA DEC]              the flux and its error in nJy at a place, or
                                              at those on the lines of the input
  sfft-alerts moving STORE                    detections that move slowly, such as objects
                                              beyond Neptune, as CSV
  sfft-alerts model                           the name of the model that gives the scores
  sfft-alerts features                        what the model gives the scores from
  sfft-alerts fakes IMAGE COUNT FAINT BRIGHT  prints sources to add to jobs for a test,
                                              with fluxes between two values in nJy";

/// Candidates with a smaller score are not linked.
const LEAST: f64 = 0.02;
/// Seconds between looks at the archive when it has nothing new.
const PAUSE: u64 = 300;
/// Images can enter the archive's list up to this many days late.
const OVERLAP: f64 = 0.5;
/// Before Roman's first image.
const BEGINNING: &str = "2026-01-01T00:00:00";
/// Images measured before those that take too much space are removed.
const AT_ONCE: usize = 54;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("sfft-alerts: {why}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[&str]) -> Result<(), Error> {
    let start = Instant::now();
    let say = |line: String| eprintln!("{:6.1} s  {line}", start.elapsed().as_secs_f64());
    match arguments {
        ["search", program, since, catalog] => {
            let program = number(program)? as i32;
            let found = Archive::new(".").search(program, since)?;
            let new = append(Path::new(catalog), found)?;
            say(format!("{new} new images"));
        }
        ["plan", catalog, since, jobs] => {
            let known = read(Path::new(catalog))?;
            let since = number(since)?;
            std::fs::create_dir_all(jobs)?;
            let new: Vec<&Known> = known.iter().filter(|image| image.filed >= since).collect();
            let mut written = 0;
            for image in &new {
                if let Some(job) = plan(image, &known, &Rules::default()) {
                    let path = Path::new(jobs).join(format!("{}.json", image.name));
                    std::fs::write(path, serde_json::to_vec(&job)?)?;
                    written += 1;
                }
            }
            say(format!(
                "{written} of {} images have earlier ones",
                new.len()
            ));
        }
        ["watch", program, folder, options @ ..] => {
            let options = Options::read(
                options,
                &["--since", "--detectors", "--near", "--together", "--keep"],
                &["--once"],
            )?;
            watch(number(program)? as i32, folder, &options, &say)?;
        }
        ["score", packs @ ..] => {
            let (model, packs) = match packs {
                ["--model", path, packs @ ..] => (Model::open(Path::new(path))?, packs),
                _ => (Model::roman()?, packs),
            };
            for path in packs.iter().map(Path::new) {
                let mut pack = Pack::read(path)?;
                for candidate in &mut pack.header.candidates {
                    candidate.score = Some(model.score(&candidate.features));
                }
                pack.write(path)?;
            }
        }
        ["link", store, packs @ ..] => {
            let packs: Vec<PathBuf> = packs.iter().map(PathBuf::from).collect();
            let new = Store::open(Path::new(store))?.add(&packs, LEAST)?;
            say(format!("{} detections", new.len()));
        }
        ["alerts", store, folder] => {
            let model = Model::roman()?;
            let packets = Packets::new(model.threshold, &model.name)?;
            std::fs::create_dir_all(folder)?;
            let mut store = Store::open(Path::new(store))?;
            let sent = send(&mut store, &packets, Path::new(folder), model.threshold)?;
            say(format!("{sent} alerts"));
        }
        ["measure", job, pack, options @ ..] => {
            let job: Job = serde_json::from_slice(&std::fs::read(job)?)?;
            let options = Options::read(options, &["--images", "--model"], &[])?;
            let archive = Archive::new(options.get("--images").unwrap_or("images"));
            let model = match options.get("--model") {
                Some("none") => None,
                Some(path) => Some(Model::open(Path::new(path))?),
                None => Some(Model::roman()?),
            };
            let get = |file: &str| {
                let path = PathBuf::from(file);
                if path.exists() {
                    Ok(path)
                } else {
                    archive.get(file)
                }
            };
            let result = measure(&job, model.as_ref(), &get, &say)?;
            result.write(Path::new(pack))?;
            say(result.header.to_string());
        }
        ["moving", store] => {
            let store = Store::open(Path::new(store))?;
            println!("mjd,ra,dec,band,flux,error,score,arcsec_per_hour,angle,image");
            for s in store.moving(Model::roman()?.threshold)? {
                // From degrees per day; the angle is from north through east.
                let [north, east] = s.motion.unwrap_or_default().map(|v| v * 150.0);
                let angle = east.atan2(north).to_degrees().rem_euclid(360.0);
                let ([ra, dec], rate) = (s.sky, north.hypot(east));
                println!(
                    "{:.5},{ra:.6},{dec:.6},{},{:.0},{:.0},{:.2},{rate:.2},{angle:.0},{}",
                    s.image.mjd, s.image.band, s.flux, s.error, s.total, s.image.name
                );
            }
        }
        ["model"] => {
            let model = Model::roman()?;
            println!("{}, alerts from {}", model.name, model.threshold);
        }
        ["features"] => println!("{}", alerts::FEATURES.join("\n")),
        ["show", pack] => println!(
            "{}",
            serde_json::to_string(&Pack::header(Path::new(pack))?)?
        ),
        ["flux", pack, position @ ..] => {
            let pack = Pack::read(Path::new(pack))?;
            let print = |position: &[&str]| {
                let [ra, dec] = position else {
                    return Err(Error::Input(format!("{position:?} is not a position")));
                };
                match pack.flux([number(ra)?, number(dec)?]) {
                    Some(forced) => println!("{:.1} {:.1}", forced.flux, forced.error),
                    None => println!("nan nan"),
                }
                Ok(())
            };
            if position.is_empty() {
                for line in std::io::stdin().lines() {
                    print(&line?.split_whitespace().collect::<Vec<_>>())?;
                }
            } else {
                print(position)?;
            }
        }
        ["fakes", image, count, faint, bright] => {
            let flux = [number(faint)?, number(bright)?];
            let fakes = choose(
                &open(Path::new(image))?,
                number(count)? as usize,
                flux,
                image,
            );
            println!("{}", serde_json::to_string(&fakes)?);
        }
        _ => return Err(Error::Input(USAGE.into())),
    }
    Ok(())
}

fn number(text: &str) -> Result<f64, Error> {
    let number = text.parse();
    number.map_err(|_| Error::Input(format!("{text:?} is not a number")))
}

/// Options with a value, and switches.
struct Options(Vec<(String, String)>);

impl Options {
    fn read(arguments: &[&str], with_value: &[&str], switches: &[&str]) -> Result<Options, Error> {
        let mut options = Vec::new();
        let mut rest = arguments.iter();
        while let Some(name) = rest.next() {
            let value = if switches.contains(name) {
                ""
            } else if with_value.contains(name) {
                let missing = || Error::Input(format!("{name} needs a value"));
                rest.next().ok_or_else(missing)?
            } else {
                return Err(Error::Input(USAGE.into()));
            };
            options.push((name.to_string(), value.to_string()));
        }
        Ok(Options(options))
    }

    fn get(&self, name: &str) -> Option<&str> {
        let found = self.0.iter().find(|(own, _)| own == name);
        found.map(|(_, value)| value.as_str())
    }
}

fn watch(
    program: i32,
    folder: &str,
    options: &Options,
    say: &(dyn Fn(String) + Sync),
) -> Result<(), Error> {
    let mut survey = Survey::new(folder)?;
    if let Some(together) = options.get("--together") {
        survey.together = number(together)? as usize;
    }
    if let Some(detectors) = options.get("--detectors") {
        let detectors = detectors.split(',').map(|d| Ok(number(d)? as i32));
        survey.detectors = Some(detectors.collect::<Result<_, Error>>()?);
    }
    if let Some(near) = options.get("--near") {
        let values = near.split(',').map(number).collect::<Result<Vec<_>, _>>()?;
        let [ra, dec, radius] = values[..] else {
            return Err(Error::Input(format!("{near:?} is not RA,DEC,RADIUS")));
        };
        survey.near = Some(([ra, dec], radius));
    }
    let keep = options.get("--keep").map_or(Ok(500.0), number)?;
    let since = match options.get("--since") {
        Some(date) => parse_mjd(date).ok_or_else(|| {
            Error::Input(format!(
                "{date:?} is not a date such as 2026-12-28T03:00:00"
            ))
        })?,
        None => alerts::now(),
    };
    loop {
        // References can be older than the images to look at.
        let last = read(&survey.catalog())?
            .iter()
            .map(|image| image.filed)
            .fold(0.0, f64::max);
        let from = if last > 0.0 {
            date(last - OVERLAP)
        } else {
            BEGINNING.into()
        };
        match survey.search(program, &from) {
            Ok(new) => say(format!("{new} new images")),
            Err(why) => say(format!("no answer from the archive: {why}")),
        }
        let jobs = survey.waiting(program, since)?;
        for some in jobs.chunks(AT_ONCE) {
            let round = survey.round(some, say)?;
            say(format!("{round:?}"));
            survey.tidy((keep * 1e9) as u64)?;
        }
        if options.get("--once").is_some() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_secs(PAUSE));
    }
}

/// A date (MJD) as the archive writes it.
fn date(mjd: f64) -> String {
    let seconds = (mjd * 86400.0).floor() as i64;
    let (days, left) = (seconds.div_euclid(86400), seconds.rem_euclid(86400));
    // Days from 1 March of the year 0, so that leap days end a year.
    let days = days + 678_881;
    let era = days.div_euclid(146_097);
    let day = days.rem_euclid(146_097);
    let year = (day - day / 1460 + day / 36524 - day / 146_096) / 365;
    let of_year = day - (365 * year + year / 4 - year / 100);
    let month = (5 * of_year + 2) / 153;
    let of_month = of_year - (153 * month + 2) / 5 + 1;
    let (month, next) = if month < 10 {
        (month + 3, 0)
    } else {
        (month - 9, 1)
    };
    let year = year + era * 400 + next;
    let [h, m, s] = [left / 3600, left / 60 % 60, left % 60];
    format!("{year:04}-{month:02}-{of_month:02}T{h:02}:{m:02}:{s:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_date_is_written_as_it_is_read() {
        for text in [
            "2026-12-28T03:04:05",
            "2028-02-29T23:59:59",
            "2027-01-01T00:00:00",
        ] {
            let mjd = parse_mjd(text).unwrap();
            assert_eq!(date(mjd + 1e-6), text);
        }
    }
}
