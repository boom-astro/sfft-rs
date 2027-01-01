use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Write, copy};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use phot::{parse_mjd, zero_file};
use serde::Deserialize;
use serde_json::json;

use crate::name::{NIRCAM, nircam};
use crate::plan::corners;
use crate::{Boom, Error, Known, Telescope, noirlab, now, zero, ztf};

const ROMAN: &str = "https://mast.stsci.edu/search/roman/api/v0.1";
const JWST: &str = "https://mast.stsci.edu/search/jwst/api/v0.1";
/// The search for JWST above knows exposures. This one knows each detector's images.
const IMAGES: &str = "https://mast.stsci.edu/api/v0/invoke";
/// Images asked for at a time.
const PAGE: usize = 5000;
const MANY: usize = 50_000;
/// A search for JWST that goes back further than this many days is split, as it takes the
/// archive too long.
const RECENT: f64 = 30.0;
const TRIES: u32 = 5;

/// The public images of a telescope at MAST or NOIRLab, or those of ZTF in a folder.
pub struct Archive {
    agent: ureq::Agent,
    /// Where images are kept.
    pub images: PathBuf,
    /// Tells where stars are, to calibrate images of DECam. Without it, public servers do.
    pub boom: Option<Boom>,
    /// The images that are being copied, each by one thread.
    copying: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    /// The images of the folder that a search gave.
    seen: Mutex<HashSet<String>>,
}

#[derive(Deserialize)]
struct Answer {
    results: Vec<Row>,
}

#[derive(Deserialize)]
struct Row {
    #[serde(rename = "fileSetName")]
    name: String,
    detector: String,
    optical_element: String,
    exposure_start_time: String,
    filedate: String,
    exposure_time: Option<f64>,
    s_region: String,
    access: Option<String>,
}

#[derive(Deserialize)]
struct Images {
    status: String,
    #[serde(default)]
    data: Vec<Image>,
}

/// An image of NIRCam.
#[derive(Deserialize)]
struct Image {
    filename: String,
    program: i32,
    detector: String,
    filter: String,
    pupil: String,
    subarray: String,
    targtype: String,
    date_obs_mjd: f64,
    #[serde(rename = "publicReleaseDate_mjd")]
    public: f64,
    effexptm: Option<f64>,
    s_region: Option<String>,
}

impl Archive {
    pub fn new(images: impl Into<PathBuf>) -> Archive {
        let config = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(180)))
            .timeout_global(Some(Duration::from_secs(1200)))
            .build();
        Archive {
            agent: config.into(),
            images: images.into(),
            boom: None,
            copying: Mutex::default(),
            seen: Mutex::default(),
        }
    }

    /// The calibrated images, of a program or of all, that became public after a date
    /// (UTC), such as `2026-12-28T03:00:00`.
    pub fn search(
        &self,
        telescope: Telescope,
        program: Option<i32>,
        since: &str,
    ) -> Result<Vec<Known>, Error> {
        match telescope {
            Telescope::Roman => self.roman(program, since),
            Telescope::Jwst => self.jwst(program, since),
            Telescope::Decam => noirlab::search(&self.agent, program, since),
            Telescope::Ztf => {
                let since = parse_mjd(since).ok_or_else(|| no_date(since))?;
                let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
                let mut found = ztf::search(&self.images, since, &mut seen)?;
                found.retain(|image| program.is_none_or(|program| image.program == program));
                Ok(found)
            }
        }
    }

    fn jwst(&self, program: Option<i32>, since: &str) -> Result<Vec<Known>, Error> {
        let (since, now) = (parse_mjd(since).ok_or_else(|| no_date(since))?, now());
        let together = if now - since < RECENT {
            NIRCAM.len()
        } else {
            1
        };
        let mut found = Vec::new();
        for detectors in NIRCAM.chunks(together) {
            let is = |name: &str, values: serde_json::Value| json!({"paramName": name, "values": values});
            let mut filters = vec![
                is("productLevel", json!(["2b"])),
                is("exp_type", json!(["NRC_IMAGE"])),
                is("detector", json!(detectors)),
                is("publicReleaseDate_mjd", json!([{"min": since, "max": now}])),
                json!({"paramName": "filename", "values": [], "freeText": "%_cal.fits"}),
            ];
            filters.extend(program.map(|program| is("program", json!([program.to_string()]))));
            for page in 1.. {
                let question = json!({
                    "service": "Mast.Jwst.Filtered.Nircam",
                    "params": {
                        "columns": "filename,program,detector,filter,pupil,subarray,targtype,\
                            date_obs_mjd,publicReleaseDate_mjd,effexptm,s_region",
                        "filters": filters,
                    },
                    "format": "json",
                    "pagesize": MANY,
                    "page": page,
                });
                let images = retry(|| self.images(&question.to_string()))?;
                let rows = images.len();
                found.extend(images.into_iter().filter_map(known_nircam));
                if rows < MANY {
                    break;
                }
            }
        }
        Ok(found)
    }

    fn images(&self, question: &str) -> Result<Vec<Image>, Error> {
        let ask = self.agent.post(IMAGES);
        let mut answer = ask.send_form([("request", question)]).map_err(plain)?;
        let body = answer.body_mut().with_config().limit(1 << 28);
        let answer: Images = serde_json::from_str(&body.read_to_string().map_err(plain)?)?;
        match answer.status.as_str() {
            "COMPLETE" => Ok(answer.data),
            status => Err(Error::Archive(format!(
                "the archive answered with {status}"
            ))),
        }
    }

    fn roman(&self, program: Option<i32>, since: &str) -> Result<Vec<Known>, Error> {
        let mut conditions = vec![
            json!({"product_type": "l2"}),
            json!({"exposure_type": "WFI_IMAGE"}),
            json!({"filedate": format!(">{since}")}),
        ];
        conditions.extend(program.map(|program| json!({"program": program.to_string()})));
        let mut found = Vec::new();
        loop {
            let question = json!({
                "conditions": conditions,
                "select_cols": [
                    "fileSetName", "detector", "optical_element", "exposure_start_time",
                    "filedate", "exposure_time", "s_region", "access",
                ],
                "limit": PAGE,
                "offset": found.len(),
                "skip_count": true,
            });
            let answer: Answer = retry(|| {
                let mut answer = self.agent.post(format!("{ROMAN}/search"));
                answer = answer.header("Content-Type", "application/json");
                let mut answer = answer.send(question.to_string()).map_err(plain)?;
                let body = answer.body_mut().with_config().limit(1 << 28);
                Ok(serde_json::from_str(
                    &body.read_to_string().map_err(plain)?,
                )?)
            })?;
            let rows = answer.results.len();
            found.extend(answer.results.into_iter().map(known));
            if rows < PAGE {
                break;
            }
        }
        Ok(found.into_iter().flatten().collect())
    }

    /// The file of an image, copied from the archive unless it is here.
    pub fn get(&self, name: &str) -> Result<PathBuf, Error> {
        let telescope = Telescope::of(name);
        let ending = telescope.ending();
        if telescope == Telescope::Ztf {
            let file = |name: String| Some(self.images.join(name)).filter(|path| path.exists());
            return file(name.into())
                .or_else(|| file(format!("{name}{ending}")))
                .ok_or_else(|| Error::Input(format!("no {name} in {}", self.images.display())));
        }
        let name = name.trim_end_matches(ending);
        let (file, archive) = match telescope {
            Telescope::Decam => {
                let parts = noirlab::detector(name);
                let parts = parts.ok_or_else(|| Error::Input(format!("{name} has no _ccd")))?;
                (parts.0, None)
            }
            Telescope::Jwst => (name, Some(JWST)),
            _ => (name, Some(ROMAN)),
        };
        let path = self.images.join(format!("{file}{ending}"));
        let own = {
            let mut copying = self.copying.lock().unwrap_or_else(PoisonError::into_inner);
            copying.entry(file.to_string()).or_default().clone()
        };
        let _own = own.lock().unwrap_or_else(PoisonError::into_inner);
        std::fs::create_dir_all(&self.images)?;
        let Some(archive) = archive else {
            self.exposure(file, &path)?;
            return Ok(self.images.join(format!("{name}{ending}")));
        };
        if path.exists() {
            touch(&path)?;
        } else {
            let product = format!("{name}{ending}");
            let address = format!("{archive}/retrieve_product");
            retry(|| self.copy(&address, Some(&product), &path))?;
        }
        Ok(path)
    }

    /// Copies an exposure of DECam with its mask, and calibrates it.
    fn exposure(&self, file: &str, path: &Path) -> Result<(), Error> {
        let mask = path.with_file_name(format!("{}.fits.fz", noirlab::mask(file)));
        let files = [&mask, path];
        if files.iter().all(|file| file.exists()) {
            touch(path)?;
        } else {
            let [image, flags] = noirlab::addresses(&self.agent, file)?;
            for (address, path) in [flags, image].iter().zip(files) {
                if !path.exists() {
                    retry(|| self.copy(address, None, path))?;
                }
            }
        }
        let zero = zero_file(path);
        if zero.exists() {
            return Ok(());
        }
        // Why there is none is kept too, so that the other detectors do not try again.
        let text = match zero::measure(&self.agent, self.boom.as_ref(), path) {
            Ok(zero_point) => format!("{zero_point:.4}"),
            Err(Error::Input(why)) => why,
            Err(why) => return Err(why),
        };
        Ok(std::fs::write(zero, text + "\n")?)
    }

    fn copy(&self, address: &str, product: Option<&str>, path: &Path) -> Result<(), Error> {
        let mut ask = self.agent.get(address);
        if let Some(product) = product {
            ask = ask.query("product_name", product);
        }
        let mut answer = ask.call().map_err(plain)?;
        let length = answer.headers().get("content-length");
        let length: Option<u64> = length.and_then(|v| v.to_str().ok()?.parse().ok());
        let part = path.with_extension(format!("{}.part", std::process::id()));
        let mut file = File::create(&part)?;
        let copied = copy(&mut answer.body_mut().as_reader(), &mut file);
        let done = copied.map_err(Error::from).and_then(|copied| {
            file.flush()?;
            if length.is_none_or(|length| length == copied) {
                Ok(std::fs::rename(&part, path)?)
            } else {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                Err(Error::Archive(format!("{name} came cut short")))
            }
        });
        if done.is_err() {
            std::fs::remove_file(&part).ok();
        }
        done
    }
}

/// Images used longest ago are the first to go.
fn touch(path: &Path) -> Result<(), Error> {
    if let Ok(file) = File::options().append(true).open(path) {
        file.set_modified(SystemTime::now())?;
    }
    Ok(())
}

pub(crate) fn no_date(text: &str) -> Error {
    Error::Input(format!(
        "{text:?} is not a date such as 2026-12-28T03:00:00"
    ))
}

fn known(row: Row) -> Option<Known> {
    if row.access.is_some_and(|access| access != "PUBLIC") {
        return None;
    }
    Some(Known {
        program: row.name.get(1..6)?.parse().ok()?,
        detector: row.detector.trim_start_matches("WFI").parse().ok()?,
        band: row.optical_element,
        start: parse_mjd(&row.exposure_start_time)?,
        filed: parse_mjd(&row.filedate)?,
        exposure_time: row.exposure_time,
        corners: corners(&row.s_region).ok()?,
        name: row.name,
    })
}

/// `None` for an image that cannot be subtracted: of a part of a detector, of something
/// that the telescope followed, so that stars left trails, or out of focus.
fn known_nircam(image: Image) -> Option<Known> {
    if image.subarray != "FULL" || image.targtype != "FIXED" {
        return None;
    }
    let is_filter = |name: &str| {
        let mut letters = name.chars();
        letters.next() == Some('F') && letters.next().is_some_and(|c| c.is_ascii_digit())
    };
    // Some filters sit in the wheel of the pupils, behind a wide one.
    let band = if image.pupil == "CLEAR" {
        image.filter
    } else {
        image.pupil
    };
    if !is_filter(&band) {
        return None;
    }
    Some(Known {
        name: image.filename.strip_suffix("_cal.fits")?.into(),
        program: image.program,
        detector: nircam(&image.detector)?,
        band,
        start: image.date_obs_mjd,
        filed: image.public,
        exposure_time: image.effexptm,
        corners: corners(&image.s_region?).ok()?,
    })
}

/// Without the address, as those of files hold keys.
pub(crate) fn plain(why: ureq::Error) -> Error {
    Error::Archive(match why {
        ureq::Error::StatusCode(code) => format!("the archive answered with status {code}"),
        ureq::Error::Timeout(_) => "the archive took too long".into(),
        ureq::Error::Io(why) => format!("the connection to the archive failed: {}", why.kind()),
        _ => "the archive could not be reached".into(),
    })
}

pub(crate) fn retry<T>(mut attempt: impl FnMut() -> Result<T, Error>) -> Result<T, Error> {
    let mut wait = Duration::from_secs(3);
    for _ in 1..TRIES {
        match attempt() {
            Err(Error::Archive(_)) => std::thread::sleep(wait),
            done => return done,
        }
        wait *= 2;
    }
    attempt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_of_nircam_is_known_by_its_filter() {
        let image = |filter: &str, pupil: &str, subarray: &str, target: &str| {
            let row = json!({
                "filename": "jw01727053001_02101_00001_nrcb4_cal.fits",
                "program": 1727,
                "detector": "NRCB4",
                "filter": filter,
                "pupil": pupil,
                "subarray": subarray,
                "targtype": target,
                "date_obs_mjd": 60307.46,
                "publicReleaseDate_mjd": 60820.0,
                "effexptm": 257.682,
                "s_region": "POLYGON ICRS  150.11 2.35 150.09 2.36 150.08 2.34 150.10 2.33",
            });
            known_nircam(serde_json::from_value(row).unwrap())
        };
        let known = image("F115W", "CLEAR", "FULL", "FIXED").unwrap();
        assert_eq!(known.name, "jw01727053001_02101_00001_nrcb4");
        assert_eq!((known.detector, &*known.band), (9, "F115W"));
        assert_eq!((known.filed, known.corners.len()), (60820.0, 4));
        let narrow = image("F150W2", "F162M", "FULL", "FIXED").unwrap();
        assert_eq!(narrow.band, "F162M");
        for (filter, pupil, subarray, target) in [
            ("WLP4", "CLEAR", "FULL", "FIXED"),
            ("F115W", "WLP8", "FULL", "FIXED"),
            ("F115W", "FLAT", "FULL", "FIXED"),
            ("F115W", "CLEAR", "SUB160", "FIXED"),
            ("F115W", "CLEAR", "FULL", "MOVING"),
        ] {
            assert!(image(filter, pupil, subarray, target).is_none());
        }
    }
}
