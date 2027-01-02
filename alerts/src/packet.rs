use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use apache_avro::types::Value;
use apache_avro::{Codec, DeflateSettings, Schema, Writer, to_avro_datum};
use serde_json::{Map, json};

use crate::fits::part;
use crate::healpix::cell;
use crate::pack::Cutouts;
use crate::store::{FIRST, History, Object, Point, Source, Stored};
use crate::{Error, Header, Name, Neighbor, Pack, Span, Stacked, Telescope};

/// The version of RAPID's packets that these are.
const VERSION: &str = "00.10";
/// Its number in RAPID's stream.
const SCHEMA: u32 = 10;
/// Alerts of stacks have more fields, and so a number that RAPID does not use.
const STACK_SCHEMA: u32 = 1_000_010;
const BANDS: [&str; 8] = [
    "F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213",
];
/// Zero point of nanojanskys (AB).
const ZERO_POINT: f64 = 31.4;
/// An alert has at least this many earlier detections and points of its object, if there
/// are, and all since the alert before it, up to a number that fits in a message.
const HISTORY: usize = 200;
const MOST: usize = 4000;
/// The most headers of images in memory, of a few megabytes each.
const HEADERS: usize = 1000;

/// Writes alerts in the format of RAPID, so that brokers read both.
pub struct Packets {
    schemas: Vec<Schema>,
    number: u32,
    /// The least score of a real detection.
    pub threshold: f64,
    model: String,
    /// Of images with earlier detections, as many alerts have the same.
    headers: Mutex<HashMap<i64, Arc<Header>>>,
}

impl Packets {
    /// `model` names what gave the scores.
    pub fn new(threshold: f64, model: &str) -> Result<Packets, Error> {
        Packets::with(threshold, model, false)
    }

    /// For detections in [`stack`](crate::stack)s, with what they were stacked from.
    pub fn stacked(threshold: f64, model: &str) -> Result<Packets, Error> {
        Packets::with(threshold, model, true)
    }

    fn with(threshold: f64, model: &str, stacked: bool) -> Result<Packets, Error> {
        let parts = [
            include_str!("../schema/diaSource.avsc"),
            include_str!("../schema/diaObject.avsc"),
            include_str!("../schema/diaForcedSource.avsc"),
            include_str!("../schema/ssMatch.avsc"),
            include_str!("../schema/refMatch.avsc"),
            include_str!("../schema/nedMatch.avsc"),
            include_str!("../schema/lvsMatch.avsc"),
            include_str!("../schema/gaiaMatch.avsc"),
        ];
        // One schema that holds the others where they are first used.
        let mut parts: HashMap<String, serde_json::Value> = parts
            .iter()
            .map(|part| {
                let part: serde_json::Value = serde_json::from_str(part)?;
                let name = |key: &str| part[key].as_str().unwrap_or_default().to_string();
                Ok((format!("{}.{}", name("namespace"), name("name")), part))
            })
            .collect::<Result<_, Error>>()?;
        let mut whole: serde_json::Value =
            serde_json::from_str(include_str!("../schema/alert.avsc"))?;
        fill(&mut whole, &mut parts);
        if let Some(fields) = whole["fields"].as_array_mut().filter(|_| stacked) {
            let stack: serde_json::Value =
                serde_json::from_str(include_str!("../schema/stack.avsc"))?;
            fields.push(json!({"name": "stack", "type": stack}));
        }
        Ok(Packets {
            schemas: vec![Schema::parse(&whole)?],
            number: if stacked { STACK_SCHEMA } else { SCHEMA },
            threshold,
            model: model.into(),
            headers: Mutex::default(),
        })
    }

    pub fn schema(&self) -> &Schema {
        &self.schemas[0]
    }

    /// The alert for a detection, with the history of its object and what [`Pack::shown`]
    /// gives for its image. `now` is the time (MJD).
    pub fn alert(
        &self,
        source: &Source,
        history: &History,
        (header, cutouts): &(Header, Vec<Cutouts>),
        now: f64,
    ) -> Result<Value, Error> {
        let History {
            object,
            sources: detections,
            points,
        } = history;
        // Who may see an alert may not see everything that ZTF has of its object.
        let past =
            |image: &Stored, mjd: f64| mjd <= source.mjd && image.closed() <= source.image.closed();
        let seen: Vec<&Source> = (detections.iter())
            .filter(|s| past(&s.image, s.mjd))
            .collect();
        let mut before: Vec<&Source> = (seen.iter().copied())
            .filter(|s| s.id != source.id)
            .collect();
        let same = |s: &&Source| s.sent && s.image.closed() == source.image.closed();
        let last = before.iter().rposition(same);
        let told = last.map(|k| before[k].mjd);
        before.drain(..known(before.len(), last.map_or(0, |k| k + 1)));
        let dates = seen.iter().map(|s| s.mjd);
        let first = dates.fold(f64::MAX, f64::min);
        let history = before
            .iter()
            .map(|s| Ok(self.detection(s, &*self.header(&s.image)?, first, now)))
            .collect::<Result<Vec<serde_json::Value>, Error>>()?;
        let points: Vec<&Point> = (points.iter()).filter(|p| past(&p.image, p.mjd)).collect();
        let old = points.partition_point(|p| told.is_some_and(|told| p.mjd <= told));
        let recent = &points[known(points.len(), old)..];
        let mut alert = json!({
            "schemaVersion": VERSION,
            "pipelineVersion": concat!("skydiff-alerts ", env!("CARGO_PKG_VERSION")),
            "timeProcessedMjd": now,
            "diaSourceId": source.id,
            "diaSource": self.detection(source, header, first, now),
            "prvDiaSources": history,
            "diaObject": statistics(object, &seen, points.len()),
            "refStarMatches": matches(source, header, true),
            "refGalaxyMatches": matches(source, header, false),
            "prvDiaForcedSources": recent.iter().map(|p| forced(p, object, now)).collect::<Vec<_>>(),
        });
        let stack = header.stacked.as_ref();
        if stack.is_some() != (self.number == STACK_SCHEMA) {
            return Err(Error::Input(
                "alerts of stacks, and only those, need --stacks".into(),
            ));
        }
        let stack = stack.zip(header.candidates[source.candidate].span.as_ref());
        if let Some((stack, span)) = stack {
            alert["stack"] = stack_record(stack, span);
        }
        let Value::Map(mut alert) = Value::from(alert) else {
            return Err(Error::Input("an alert is no record".into()));
        };
        let cutouts = cutouts.get(source.candidate);
        if let Some(cutouts) = cutouts.filter(|cutouts| cutouts.side > 0) {
            let [science, reference, difference] = fits(cutouts, source, header);
            let files = [
                ("cutoutDifference", difference),
                ("cutoutScience", science),
                ("cutoutReference", reference),
            ];
            // A stack only has the difference.
            let some = if stack.is_some() { 1 } else { files.len() };
            for (key, file) in files.into_iter().take(some) {
                alert.insert(key.into(), Value::Bytes(file));
            }
        }
        Ok(Value::Map(alert).resolve(self.schema())?)
    }

    fn header(&self, image: &Stored) -> Result<Arc<Header>, Error> {
        let headers = || self.headers.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(header) = headers().get(&image.id) {
            return Ok(header.clone());
        }
        let header = Arc::new(Pack::header(&image.pack)?);
        let mut headers = headers();
        if headers.len() >= HEADERS {
            headers.clear();
        }
        headers.insert(image.id, header.clone());
        Ok(header)
    }

    /// An alert as RAPID's stream sends it: the number of the schema, then the values.
    pub fn message(&self, alert: Value) -> Result<Vec<u8>, Error> {
        let mut message = vec![0];
        message.extend(self.number.to_be_bytes());
        message.extend(to_avro_datum(self.schema(), alert)?);
        Ok(message)
    }

    /// A file of alerts.
    pub fn write(&self, path: &Path, alerts: Vec<Value>) -> Result<(), Error> {
        let codec = Codec::Deflate(DeflateSettings::default());
        let mut writer = Writer::with_codec(self.schema(), Vec::new(), codec);
        for alert in &alerts {
            writer.append_value_ref(alert)?;
        }
        let part = path.with_extension("part");
        std::fs::write(&part, writer.into_inner()?)?;
        Ok(std::fs::rename(part, path)?)
    }

    fn detection(&self, s: &Source, header: &Header, first: f64, now: f64) -> serde_json::Value {
        let c = &header.candidates[s.candidate];
        let scale = header.plate.scale();
        let name = Name::parse(&s.image.name).ok();
        let part = |f: fn(&Name) -> Option<i32>| name.as_ref().and_then(f);
        // The list of programs is Roman's.
        let about = name.as_ref().filter(|name| name.plan.is_some());
        let about = about.and_then(|name| program(name.program?));
        let dates = header.references.iter().map(|(_, mjd, _)| *mjd);
        // That of a reference of ZTF is when its last exposure was taken.
        let first_date = finite(dates.clone().fold(f64::INFINITY, f64::min))
            .filter(|_| Telescope::of(&s.image.name) != Telescope::Ztf);
        let depth = -2.5 * (5.0 * header.depth).log10() + ZERO_POINT;
        let [flux, error] = whole(s);
        let held = flux - s.flux;
        json!({
            "diaSourceId": s.id,
            "expId": s.image.id,
            "detector": s.image.detector,
            "midpointMjd": s.mjd,
            "timeProcessedMjd": now,
            "exposureTime": c.span.as_ref().map(|s| s.exposure_time).or(header.exposure_time),
            "ra": s.sky[0],
            "dec": s.sky[1],
            "x": c.at[1],
            "y": c.at[0],
            "xErr": finite(c.at_error[1]),
            "yErr": finite(c.at_error[0]),
            "raErr": finite(c.at_error[1] * scale),
            "decErr": finite(c.at_error[0] * scale),
            "band": s.image.band,
            "psfFlux": flux,
            "psfFluxErr": error,
            "snr": flux / error,
            "isNegative": flux < 0.0,
            "zeroPoint": ZERO_POINT,
            "scienceFlux": c.science.map(|f| f[0]),
            "scienceFluxErr": c.science.map(|f| f[1]),
            "refFlux": c.reference.map(|f| f[0] - held),
            "refFluxErr": c.reference.map(|f| f[1]),
            "diffimglimmag": finite(depth),
            "psfRChi2": finite(c.chi2),
            "psfNdata": c.pixels as i32,
            "sharpness": c.look.map(|l| l.sharpness),
            "roundness1": c.look.map(|l| l.roundness[0]),
            "roundness2": c.look.map(|l| l.roundness[1]),
            "ixx": c.look.map(|l| l.moments[0]),
            "iyy": c.look.map(|l| l.moments[1]),
            "ixy": c.look.map(|l| l.moments[2]),
            "apFlux": c.look.map(|l| l.aperture[0] * s.flux.signum() + held),
            "apFluxErr": c.look.map(|l| l.aperture[1]),
            "elongation": c.feature("elongation"),
            "reliability": s.total,
            "reliabilityThreshold": self.threshold,
            "reliabilityVersion": self.model,
            "psfFitFlags": 0,
            "isSSCandidate": s.motion.map(|_| true),
            "firstRefMjd": first_date,
            "lastRefMjd": finite(dates.clone().fold(f64::NEG_INFINITY, f64::max)),
            "refMayContainObject": s.whole.is_none() && dates.clone().any(|mjd| mjd >= first),
            "field": 0,
            "hp6": cell(6, s.sky),
            "hp9": cell(9, s.sky),
            "diffImageId": s.image.id,
            "observationId": s.image.name,
            "program": part(|n| n.program).or(header.program),
            "plan": part(|n| n.plan),
            "pass": part(|n| n.pass),
            "segment": part(|n| n.segment),
            "observation": part(|n| Some(n.observation)),
            "visit": part(|n| Some(n.visit)),
            "exposure": part(|n| Some(n.exposure)),
            "survey": about.map(|a| a[2]),
            "programCategory": (about.map(|a| a[1].to_string()))
                .or(header.access.map(|access| access.to_string())),
        })
    }
}

fn stack_record(stack: &Stacked, span: &Span) -> serde_json::Value {
    json!({
        "alertCadence": (stack.days * 86_400.0).round() as i64,
        "obsStartMjd": span.start,
        "obsEndMjd": span.end,
        "obsWeightedMidpointMjd": span.middle,
        "integrationTime": span.exposure_time,
        "nImages": span.images,
        "images": stack.images,
        "chi2": span.chi2,
        "strongestShare": span.strongest,
        "strongestSnr": span.single,
        "nPlaces": span.places,
        "restSnr": span.rest,
        "misfit": span.misfit,
        "major": span.widths[0],
        "minor": span.widths[1],
        "sourceNoiseShare": span.doubt,
        "skyScatter": span.scatter,
        "refDiffFlux": span.theirs.map(|v| v[0]),
        "refDiffFluxErr": span.theirs.map(|v| v[1]),
    })
}

/// The flux of a detection and its error, with what the references have of the object if
/// that is known.
fn whole(s: &Source) -> [f64; 2] {
    s.whole.map_or([s.flux, s.error], |f| [f.flux, f.error])
}

/// The stars or the galaxies in the references near a detection.
fn matches(s: &Source, header: &Header, stars: bool) -> Option<Vec<serde_json::Value>> {
    let c = &header.candidates[s.candidate];
    let scale = 3600.0 * header.plate.scale();
    let shrink = c.sky[1].to_radians().cos();
    let of_kind = |n: &&Neighbor| (n.point >= 0.5) == stars;
    let near = c.near.as_ref()?.iter().filter(of_kind);
    let matches = near.map(|n| {
        let east = (n.sky[0] - c.sky[0] + 540.0).rem_euclid(360.0) - 180.0;
        let north = n.sky[1] - c.sky[1];
        let [ra, dec] = [(s.sky[0] + east).rem_euclid(360.0), s.sky[1] + north];
        let east = east * shrink;
        json!({
            "sourceId": format!("{ra:.5}{dec:+.5}"),
            "ra": ra,
            "dec": dec,
            "sep": 3600.0 * east.hypot(north),
            "pa": east.atan2(north).to_degrees().rem_euclid(360.0),
            "classStar": n.point,
            "flags": n.flags,
            "magAuto": -2.5 * n.flux.log10() + ZERO_POINT,
            "magErrAuto": 2.5 / 10_f64.ln() * n.error / n.flux,
            "elongation": n.elongation,
            "fwhm": n.fwhm.map(|v| v * scale),
            "halfLightRadius": n.half_light * scale,
            "kronRadius": n.kron,
        })
    });
    Some(matches.collect())
}

/// The number, category and title of a program.
fn program(number: i32) -> Option<[&'static str; 3]> {
    let lines = include_str!("../schema/programs.tsv").lines();
    let mut programs = lines.map(|line| {
        let mut parts = line.splitn(3, '\t');
        std::array::from_fn(|_| parts.next().unwrap_or_default())
    });
    programs.find(|p: &[&str; 3]| p[0].parse() == Ok(number))
}

/// Puts named schemas where a schema first names them.
fn fill(schema: &mut serde_json::Value, parts: &mut HashMap<String, serde_json::Value>) {
    match schema {
        serde_json::Value::String(name) => {
            if let Some(mut part) = parts.remove(name.as_str()) {
                fill(&mut part, parts);
                *schema = part;
            }
        }
        serde_json::Value::Array(all) => all.iter_mut().for_each(|part| fill(part, parts)),
        serde_json::Value::Object(record) => {
            for key in ["type", "items", "fields"] {
                if let Some(part) = record.get_mut(key) {
                    fill(part, parts);
                }
            }
        }
        _ => {}
    }
}

/// How many of the oldest entries of a history to leave out, if earlier alerts had `told`.
fn known(all: usize, told: usize) -> usize {
    told.min(all.saturating_sub(HISTORY))
        .max(all.saturating_sub(MOST))
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// The standard deviation of values, 0 of one.
fn scatter(values: &[f64], mean: f64) -> f64 {
    let sum: f64 = values.iter().map(|v| (v - mean).powi(2)).sum();
    (sum / (values.len().max(2) - 1) as f64).sqrt()
}

/// An object as its detections up to now show it.
fn statistics(object: &Object, seen: &[&Source], images: usize) -> serde_json::Value {
    let [ra, dec] = object.sky;
    let east: Vec<f64> = seen
        .iter()
        .map(|s| ((s.sky[0] - ra + 540.0).rem_euclid(360.0) - 180.0) * dec.to_radians().cos())
        .collect();
    let north: Vec<f64> = seen.iter().map(|s| s.sky[1] - dec).collect();
    let mut out = Map::new();
    let mut put = |key: String, v: serde_json::Value| {
        out.insert(key, v);
    };
    put("diaObjectId".into(), json!(object.id));
    put("ra0".into(), json!(object.first[0]));
    put("dec0".into(), json!(object.first[1]));
    put("ra".into(), json!(ra));
    put("dec".into(), json!(dec));
    put("raSigma".into(), json!(scatter(&east, 0.0)));
    put("decSigma".into(), json!(scatter(&north, 0.0)));
    put("nDiaSources".into(), json!(seen.len()));
    put("nCoverage".into(), json!(images));
    put(
        "firstDiaSourceMjd".into(),
        json!(seen.first().map(|s| s.mjd)),
    );
    put("lastDiaSourceMjd".into(), json!(seen.last().map(|s| s.mjd)));
    for band in BANDS {
        let of: Vec<&&Source> = seen.iter().filter(|s| s.image.band == band).collect();
        if of.is_empty() {
            continue;
        }
        let (fluxes, errors): (Vec<f64>, Vec<f64>) = of.iter().map(|s| whole(s).into()).unzip();
        let weights: Vec<f64> = errors.iter().map(|error| error.powi(-2)).collect();
        let sum: f64 = weights.iter().sum();
        let mean = fluxes.iter().zip(&weights).map(|(f, w)| f * w).sum::<f64>() / sum;
        let slopes = of.iter().enumerate().flat_map(|(i, a)| {
            of[i + 1..].iter().filter_map(move |b| {
                let days = b.mjd - a.mjd;
                (days > 0.0).then_some((whole(b)[0] - whole(a)[0]) / days)
            })
        });
        let slope = slopes.max_by(|a, b| a.abs().total_cmp(&b.abs()));
        let mut put = |key: &str, v: serde_json::Value| put(format!("{band}PsfFlux{key}"), v);
        put("Mean", json!(mean));
        put("MeanErr", json!(sum.powf(-0.5)));
        put("Sigma", json!(scatter(&fluxes, mean)));
        put("Ndata", json!(of.len()));
        put(
            "Min",
            json!(fluxes.iter().copied().fold(f64::INFINITY, f64::min)),
        );
        put(
            "Max",
            json!(fluxes.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        );
        put("MaxSlope", json!(slope));
        put(
            "ErrMean",
            json!(errors.iter().sum::<f64>() / of.len() as f64),
        );
    }
    out.into()
}

fn forced(point: &Point, object: &Object, now: f64) -> serde_json::Value {
    let raw = [point.flux, point.error];
    let [flux, error] = point.whole.map_or(raw, |f| [f.flux, f.error]);
    json!({
        // One object has at most one in each image, of up to four million in a store.
        "diaForcedSourceId": ((object.id - FIRST) << 22) | ((point.image.id - FIRST) % (1 << 22)),
        "expId": point.image.id,
        "detector": point.image.detector,
        "ra": object.sky[0],
        "dec": object.sky[1],
        "band": point.image.band,
        "psfFlux": flux,
        "psfFluxErr": error,
        "zeroPoint": ZERO_POINT,
        "psfFitFlags": 0,
        "midpointMjd": point.mjd,
        "timeProcessedMjd": now,
    })
}

/// FITS files of the new image, the reference and the difference around a detection.
fn fits(cutouts: &Cutouts, source: &Source, header: &Header) -> [Vec<u8>; 3] {
    let side = cutouts.side;
    let at = header.candidates[source.candidate].at;
    let corner = at.map(|v| v.round() - (side / 2) as f64);
    // Degrees north and east per pixel along both axes.
    let step = |d: [f64; 2]| {
        let p = header.plate.sky([at[0] + d[0], at[1] + d[1]]);
        let own = header.plate.sky(at);
        let east = (p[0] - own[0] + 540.0).rem_euclid(360.0) - 180.0;
        [east * own[1].to_radians().cos(), p[1] - own[1]]
    };
    let (along_x, along_y) = (step([0.0, 1.0]), step([1.0, 0.0]));
    let cards = [
        ("BUNIT", "'nJy     '".to_string()),
        ("MAGZERO", format!("{ZERO_POINT:.1}")),
        ("CTYPE1", "'RA---TAN'".into()),
        ("CTYPE2", "'DEC--TAN'".into()),
        ("CRPIX1", format!("{:.4}", at[1] - corner[1] + 1.0)),
        ("CRPIX2", format!("{:.4}", at[0] - corner[0] + 1.0)),
        ("CRVAL1", format!("{:.9}", source.sky[0])),
        ("CRVAL2", format!("{:.9}", source.sky[1])),
        ("CD1_1", format!("{:.9E}", along_x[0])),
        ("CD1_2", format!("{:.9E}", along_y[0])),
        ("CD2_1", format!("{:.9E}", along_x[1])),
        ("CD2_2", format!("{:.9E}", along_y[1])),
    ];
    let mut images = cutouts.values.chunks_exact(side * side);
    std::array::from_fn(|_| {
        let image = images.next().unwrap_or_default();
        part(None, &cards, (side, side), image)
    })
}
