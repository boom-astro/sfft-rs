use std::collections::HashMap;
use std::fs::File;
use std::io::{Write, copy};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use phot::parse_mjd;
use serde::Deserialize;
use serde_json::json;

use crate::plan::corners;
use crate::{Error, Known};

const ARCHIVE: &str = "https://mast.stsci.edu/search/roman/api/v0.1";
/// Images asked for at a time.
const PAGE: usize = 5000;
const TRIES: u32 = 5;

/// The public Roman images at MAST.
pub struct Archive {
    agent: ureq::Agent,
    /// Where images are kept.
    pub images: PathBuf,
    /// The images that are being copied, each by one thread.
    copying: Mutex<HashMap<String, Arc<Mutex<()>>>>,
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
            copying: Mutex::default(),
        }
    }

    /// The calibrated images, of a program or of all, that the archive got after a date
    /// (UTC), such as `2026-12-28T03:00:00`.
    pub fn search(&self, program: Option<i32>, since: &str) -> Result<Vec<Known>, Error> {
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
                let mut answer = self.agent.post(format!("{ARCHIVE}/search"));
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
        let name = name.trim_end_matches("_cal.asdf");
        let path = self.images.join(format!("{name}_cal.asdf"));
        let own = {
            let mut copying = self.copying.lock().unwrap_or_else(PoisonError::into_inner);
            copying.entry(name.to_string()).or_default().clone()
        };
        let _own = own.lock().unwrap_or_else(PoisonError::into_inner);
        if path.exists() {
            // The images used longest ago are the first to go.
            if let Ok(file) = File::options().append(true).open(&path) {
                file.set_modified(SystemTime::now())?;
            }
        } else {
            std::fs::create_dir_all(&self.images)?;
            retry(|| self.copy(name, &path))?;
        }
        Ok(path)
    }

    fn copy(&self, name: &str, path: &Path) -> Result<(), Error> {
        let from = format!("{ARCHIVE}/retrieve_product");
        let ask = self.agent.get(from);
        let ask = ask.query("product_name", format!("{name}_cal.asdf"));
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
                Err(Error::Archive(format!("{name} came cut short")))
            }
        });
        if done.is_err() {
            std::fs::remove_file(&part).ok();
        }
        done
    }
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

/// Without the address, as those of files hold keys.
fn plain(why: ureq::Error) -> Error {
    Error::Archive(match why {
        ureq::Error::StatusCode(code) => format!("the archive answered with status {code}"),
        ureq::Error::Timeout(_) => "the archive took too long".into(),
        ureq::Error::Io(why) => format!("the connection to the archive failed: {}", why.kind()),
        _ => "the archive could not be reached".into(),
    })
}

fn retry<T>(mut attempt: impl FnMut() -> Result<T, Error>) -> Result<T, Error> {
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
