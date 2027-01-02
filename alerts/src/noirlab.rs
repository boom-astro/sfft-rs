//! Images of DECam at NOIRLab: one file for each exposure, with all its detectors, and one
//! with their masks. The name of a detector's image is that of the exposure's file, such as
//! `c4d_261227_044809_ooi_r_dsl`, and `_ccd28`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use phot::parse_mjd;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::archive::{no_date, plain, retry};
use crate::{Error, Known, Telescope, date, now};

const FIND: &str = "https://astroarchive.noirlab.edu/api/adv_search/find/";
pub(crate) const RETRIEVE: &str = "https://astroarchive.noirlab.edu/api/retrieve";
/// The rows of one page of an answer.
const PAGE: usize = 20_000;
/// The year of the camera's first images.
const FIRST: i32 = 2012;
/// The detectors in each row of the camera, from the north. In a row, they go from west to
/// east.
const ROWS: [i32; 12] = [3, 4, 5, 6, 6, 7, 7, 6, 6, 5, 4, 3];
/// The detector that broke in 2012.
const BROKEN: i32 = 61;
/// From one detector to the next, north and east, and half of their sides, in degrees.
const STEP: [f64; 2] = [0.1645, 0.3108];
const HALF: [f64; 2] = [0.0745, 0.1496];
const SHORTEST: f64 = 10.0;

/// A file of the archive.
#[derive(Debug, Deserialize)]
struct Row {
    archive_filename: String,
    md5sum: String,
    #[serde(default)]
    proposal: String,
    #[serde(default)]
    ifilter: Option<String>,
    exposure: Option<f64>,
    dateobs_min: Option<String>,
    updated: Option<String>,
    release_date: Option<String>,
    ra_center: Option<f64>,
    dec_center: Option<f64>,
}

impl Row {
    fn name(&self) -> &str {
        let name = self.archive_filename.rsplit('/').next().unwrap_or("");
        name.strip_suffix(Telescope::Decam.ending()).unwrap_or(name)
    }
}

/// The file's name and the detector's number in the name of an image, which can have the
/// ending of the file.
pub(crate) fn detector(name: &str) -> Option<(&str, i32)> {
    let name = name.strip_suffix(Telescope::Decam.ending()).unwrap_or(name);
    let (file, number) = name.rsplit_once("_ccd")?;
    let number = number.parse().ok().filter(|n| (1..=62).contains(n))?;
    Some((file, number))
}

/// The name of an image without its version, as an exposure is often calibrated again.
pub(crate) fn unversioned(name: &str) -> String {
    let parts = detector(name).filter(|_| Telescope::of(name) == Telescope::Decam);
    let parts = parts.and_then(|(file, number)| Some((file.rsplit_once('_')?.0, number)));
    parts.map_or(name.into(), |(exposure, number)| {
        format!("{exposure}_ccd{number:02}")
    })
}

/// The file that holds the image of a detector, and its number, for the path that
/// [`Archive::get`](crate::Archive::get) gives.
pub(crate) fn split(path: &Path) -> Option<(PathBuf, i32)> {
    let name = path.file_name()?.to_str()?;
    let (file, number) = detector(name).filter(|_| Telescope::of(name) == Telescope::Decam)?;
    let file = format!("{file}{}", Telescope::Decam.ending());
    Some((path.with_file_name(file), number))
}

pub(crate) fn mask(file: &str) -> String {
    file.replacen("_ooi_", "_ood_", 1)
}

/// The number of a proposal, such as 589422 for `2025B-589422`. Those of four digits are
/// counted anew each semester, which goes in front: 201320613 for `2013B-0613`.
pub fn proposal(text: &str) -> Option<i32> {
    let Some((semester, number)) = text.split_once('-') else {
        return text.parse().ok();
    };
    let digits = number.len();
    let number: i32 = number.parse().ok()?;
    if digits > 4 {
        return Some(number);
    }
    let (year, half) = semester.split_at_checked(4)?;
    let half = match half {
        "A" => 1,
        "B" => 2,
        _ => return None,
    };
    Some((year.parse::<i32>().ok()? * 10 + half) * 10_000 + number)
}

/// What the archive can call the proposal of a number, which has no semester if it is longer
/// than four digits.
fn names(number: i32, year: i32) -> Vec<String> {
    let halves = ["A", "B"];
    let (semester, digits) = (number / 10_000, number % 10_000);
    if semester / 10 >= FIRST {
        let half = halves[usize::from(semester % 10 != 1)];
        return vec![format!("{}{half}-{digits:04}", semester / 10)];
    }
    let years = FIRST..=year;
    let names = years.flat_map(|year| halves.map(|half| format!("{year}{half}-{number}")));
    names.collect()
}

fn ask(agent: &ureq::Agent, search: &Value, fields: &[&str]) -> Result<Vec<Row>, Error> {
    let question = json!({"outfields": fields, "search": search}).to_string();
    let mut found = Vec::new();
    for page in 0.. {
        let start = page * PAGE;
        let rows: Vec<Value> = retry(|| {
            let ask = agent.post(format!("{FIND}?limit={PAGE}&offset={start}&sort=md5sum"));
            let ask = ask.header("Content-Type", "application/json");
            let mut answer = ask.send(&question).map_err(plain)?;
            let body = answer.body_mut().with_config().limit(1 << 28);
            Ok(serde_json::from_str(
                &body.read_to_string().map_err(plain)?,
            )?)
        })?;
        // The first tells about the search.
        let is_last = rows.len() <= PAGE;
        let rows = rows.into_iter().skip(1);
        found.extend(rows.filter_map(|row| serde_json::from_value(row).ok()));
        if is_last {
            break;
        }
    }
    Ok(found)
}

/// The images of each detector in the exposures, of a proposal or of all, that became public
/// after a date.
pub(crate) fn search(
    agent: &ureq::Agent,
    program: Option<i32>,
    since: &str,
) -> Result<Vec<Known>, Error> {
    let (since, now) = (parse_mjd(since).ok_or_else(|| no_date(since))?, now());
    let day = |mjd: f64| date(mjd)[..10].to_string();
    let today = day(now);
    let fields = [
        "archive_filename",
        "md5sum",
        "proposal",
        "ifilter",
        "exposure",
        "dateobs_min",
        "updated",
        "release_date",
        "ra_center",
        "dec_center",
    ];
    let mut wanted = vec![
        json!(["instrument", "decam"]),
        json!(["proc_type", "instcal"]),
        json!(["prod_type", "image"]),
        json!(["obs_type", "object"]),
    ];
    if let Some(number) = program {
        let year = today[..4].parse().unwrap_or(FIRST);
        let names = names(number, year).into_iter();
        wanted.push(["proposal".into()].into_iter().chain(names).collect());
    }
    // Of an exposure that was calibrated more than once, the one that came last.
    let mut found: HashMap<String, Row> = HashMap::new();
    for public in [
        vec![
            json!(["updated", date(since), date(now + 1.0)]),
            json!(["release_date", "2012-01-01", today]),
        ],
        vec![json!(["release_date", day(since), today])],
    ] {
        let search = [&wanted[..], &public].concat();
        for row in ask(agent, &json!(search), &fields)? {
            if !is_subtracted(&row) {
                continue;
            }
            let exposure = row.name().rsplit_once('_').map_or("", |(name, _)| name);
            let newer = |old: &Row| old.updated < row.updated;
            if found.get(exposure).is_none_or(newer) {
                found.insert(exposure.into(), row);
            }
        }
    }
    let images = found.values().filter_map(known).flatten();
    let mut images: Vec<Known> = images.filter(|image| image.filed >= since).collect();
    images.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then(a.detector.cmp(&b.detector))
    });
    Ok(images)
}

/// Whether it is an image, without the sky of the Legacy Surveys, and long enough.
fn is_subtracted(row: &Row) -> bool {
    let name = row.name();
    let version = name.rsplit('_').next().unwrap_or("");
    name.contains("_ooi_")
        && !version.starts_with("ls")
        && row.exposure.is_some_and(|seconds| seconds >= SHORTEST)
}

/// The images of the detectors of an exposure.
fn known(row: &Row) -> Option<Vec<Known>> {
    let middle = [row.ra_center?, row.dec_center?];
    let start = parse_mjd(row.dateobs_min.as_ref()?)?;
    let updated = parse_mjd(row.updated.as_ref()?)?;
    // A day, which for images that are public at once is that of their night.
    let released = parse_mjd(&format!(
        "{}T00:00:00",
        row.release_date.as_ref()?.get(..10)?
    ))?;
    let program = proposal(&row.proposal).unwrap_or(0);
    let band = row.ifilter.as_ref()?.split(' ').next()?;
    let images = (1..=62).filter(|n| *n != BROKEN).map(|detector| Known {
        name: format!("{}_ccd{detector:02}", row.name()),
        program,
        detector,
        band: band.into(),
        start,
        filed: updated.max(released),
        exposure_time: row.exposure,
        corners: corners(middle, detector),
    });
    Some(images.collect())
}

/// The corners of a detector on the sky, to a few arcseconds, when the camera points to a
/// place.
fn corners(middle: [f64; 2], detector: i32) -> Vec<[f64; 2]> {
    let mut column = detector - 1;
    let mut row = 0;
    while column >= ROWS[row] {
        column -= ROWS[row];
        row += 1;
    }
    let north = (5.5 - row as f64) * STEP[0];
    let east = (f64::from(column) - f64::from(ROWS[row] - 1) / 2.0) * STEP[1];
    let sides = [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
    let corner = |[y, x]: [f64; 2]| on_sky(middle, [north + y * HALF[0], east + x * HALF[1]]);
    sides.map(corner).to_vec()
}

/// A place on the plane that touches the sky at a point, in degrees north and east of it.
fn on_sky([ra, dec]: [f64; 2], place: [f64; 2]) -> [f64; 2] {
    let [north, east] = place.map(f64::to_radians);
    let (sin, cos) = dec.to_radians().sin_cos();
    let (forward, up) = (cos - north * sin, sin + north * cos);
    let ra = ra + east.atan2(forward).to_degrees();
    [
        ra.rem_euclid(360.0),
        up.atan2(east.hypot(forward)).to_degrees(),
    ]
}

/// The addresses of an exposure's file and its mask. The archive gives files by their
/// checksums alone.
pub(crate) fn addresses(agent: &ureq::Agent, file: &str) -> Result<[String; 2], Error> {
    let unknown = || Error::Input(format!("the archive has no {file}"));
    let day = file.split('_').nth(1).ok_or_else(unknown)?;
    let part = |i: usize| day.get(2 * i..2 * i + 2).ok_or_else(unknown);
    let day = format!("20{}-{}-{}T00:00:00", part(0)?, part(1)?, part(2)?);
    let day = parse_mjd(&day).ok_or_else(unknown)?;
    // The archive counts nights by the day on which they begin.
    let search = json!([
        ["instrument", "decam"],
        ["proc_type", "instcal"],
        ["caldat", &date(day - 1.0)[..10], &date(day)[..10]],
    ]);
    let rows = ask(agent, &search, &["archive_filename", "md5sum"])?;
    let address = |name: &str| {
        let row = rows.iter().find(|row| row.name() == name);
        row.map(|row| format!("{RETRIEVE}/{}/", row.md5sum))
    };
    address(file)
        .zip(address(&mask(file)))
        .map(|(image, mask)| [image, mask])
        .ok_or_else(unknown)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(name: &str) -> Row {
        let row = json!({
            "archive_filename": format!("/net/archive/pipe/20261230/ct4m/2025B-589422/{name}.fits.fz"),
            "md5sum": "56acc56f234dcb1796fb4ef9e96bbfd1",
            "proposal": "2025B-589422",
            "ifilter": "g DECam SDSS c0001 4720.0 1520.0",
            "exposure": 90.0,
            "dateobs_min": "2026-12-31T06:47:03.388003Z",
            "updated": "2026-12-31T07:41:37.405824Z",
            "release_date": "2026-12-30",
            "ra_center": 53.3709,
            "dec_center": -35.9717,
        });
        serde_json::from_value(row).unwrap()
    }

    #[test]
    fn an_exposure_gives_an_image_for_each_detector() {
        let images = known(&row("c4d_261231_064703_ooi_g_dsl")).unwrap();
        assert_eq!(images.len(), 61);
        let image = &images[27];
        assert_eq!(image.name, "c4d_261231_064703_ooi_g_dsl_ccd28");
        assert_eq!((image.program, image.detector), (589_422, 28));
        assert_eq!((&*image.band, image.exposure_time), ("g", Some(90.0)));
        assert!(image.filed > image.start && image.filed < image.start + 0.05);
        assert!(images.iter().all(|image| image.detector != BROKEN));
    }

    #[test]
    fn detectors_are_where_the_camera_has_them() {
        // North and east of the middle, as the headers of exposures have them.
        for (detector, at) in [
            (1, [0.9040, -0.3107]),
            (28, [0.0823, 0.0]),
            (31, [0.0823, 0.9318]),
            (44, [-0.2470, 0.7770]),
            (62, [-0.9042, 0.3104]),
        ] {
            let corners = corners([0.0, 0.0], detector);
            let mean = |k: usize| {
                let values = corners
                    .iter()
                    .map(|c| (c[k] + 180.0).rem_euclid(360.0) - 180.0);
                values.sum::<f64>() / 4.0
            };
            let off = (mean(1) - at[0]).hypot(mean(0) - at[1]);
            assert!(off < 2e-3, "{detector} is off by {off}");
        }
    }

    #[test]
    fn a_proposal_has_a_number() {
        assert_eq!(proposal("2025B-589422"), Some(589_422));
        assert_eq!(proposal("589422"), Some(589_422));
        assert_eq!(proposal("2013B-0613"), Some(201_320_613));
        assert_eq!(proposal("2013A-0613"), Some(201_310_613));
        assert_eq!(proposal("Commissioning"), None);
    }

    #[test]
    fn a_number_leads_to_the_names_of_its_proposal() {
        for name in ["2012B-0001", "2013A-0613", "2016A-0327"] {
            assert_eq!(names(proposal(name).unwrap(), 2026), [name]);
        }
        let names = names(589_422, 2026);
        assert_eq!(names.len(), 30);
        assert!(names.contains(&"2025B-589422".to_string()));
    }

    #[test]
    fn some_versions_are_left_out() {
        assert!(is_subtracted(&row("c4d_261231_064703_ooi_g_dsl")));
        assert!(!is_subtracted(&row("c4d_261231_064703_ooi_g_ls11")));
        assert!(!is_subtracted(&row("c4d_261231_064703_oow_g_v1")));
        let short = Row {
            exposure: Some(5.0),
            ..row("c4d_261231_064703_ooi_g_v1")
        };
        assert!(!is_subtracted(&short));
    }

    #[test]
    fn a_path_leads_to_the_file_of_the_exposure() {
        let path = Path::new("images/c4d_261231_064703_ooi_g_dsl_ccd07.fits.fz");
        let file = PathBuf::from("images/c4d_261231_064703_ooi_g_dsl.fits.fz");
        assert_eq!(split(path), Some((file.clone(), 7)));
        assert_eq!(split(&file), None);
    }
}
