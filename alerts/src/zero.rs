//! The zero points of images of DECam from the stars of Gaia on them. Images that the archive
//! has within hours come without one, and those that it gives can be off by up to a magnitude.

use std::path::Path;
use std::time::Duration;

use phot::{Exposure, Image, separation, unit_vector};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use skydiff::Fits;

use crate::Error;
use crate::archive::{plain, retry};

/// Detectors around the middle of the camera, and how far they reach from it, in degrees.
const DETECTORS: [i32; 6] = [27, 28, 29, 34, 35, 36];
const RADIUS: f64 = 0.5;
/// Stars that are bright but not too bright, in the G band of Gaia.
const BRIGHT: [f64; 2] = [15.5, 18.5];
/// Stars with such colors (BP - RP) are alike enough to tell one band from another.
const COLORS: [f64; 2] = [0.6, 1.6];
const BANDS: [&str; 4] = ["g", "r", "i", "z"];
const MOST: usize = 5000;
/// An image and Gaia have the same star when it is this close, in arcseconds.
const SAME: f64 = 0.7;
const LEAST: usize = 20;
/// The largest error of a zero point, in magnitudes.
const SURE: f64 = 0.02;
/// The zero point that fluxes are in counts for, as they are in nanojanskys.
const COUNTS: f64 = 31.4;
/// Public servers, with the table that has the columns of Gaia.
const SERVERS: [(&str, &str); 2] = [
    ("https://dc.g-vo.org/tap/sync", "gaia.dr3lite"),
    (
        "https://gea.esac.esa.int/tap-server/tap/sync",
        "gaiadr3.gaia_source_lite",
    ),
];
/// The collections that a BOOM can have.
const COLLECTIONS: [&str; 2] = ["Gaia_DR4", "Gaia_DR3"];

/// A BOOM whose API gives the stars of Gaia.
#[derive(Clone)]
pub struct Boom {
    /// Such as `http://localhost:4000`.
    pub address: String,
    pub user: String,
    pub password: String,
}

impl Boom {
    /// The one at an address, if it takes the user and the password that the environment has
    /// in `SKYDIFF_BOOM_USER` and `SKYDIFF_BOOM_PASSWORD`.
    pub fn at(address: &str) -> Result<Boom, Error> {
        let read = |name: &str| {
            std::env::var(name).map_err(|_| Error::Input(format!("BOOM needs {name}")))
        };
        let boom = Boom {
            address: address.trim_end_matches('/').into(),
            user: read("SKYDIFF_BOOM_USER")?,
            password: read("SKYDIFF_BOOM_PASSWORD")?,
        };
        let config = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(30)));
        match boom.token(&config.build().into()) {
            Ok(_) => Ok(boom),
            Err(why) => Err(Error::Input(format!(
                "no login to BOOM at {address}: {why}"
            ))),
        }
    }

    fn token(&self, agent: &ureq::Agent) -> Result<String, Error> {
        #[derive(Deserialize)]
        struct Login {
            access_token: String,
        }
        let login = [("username", &self.user), ("password", &self.password)];
        let login = agent
            .post(format!("{}/auth", self.address))
            .send_form(login);
        let login = login.map_err(plain)?.body_mut().read_to_string();
        let login: Login = serde_json::from_str(&login.map_err(plain)?)?;
        Ok(login.access_token)
    }
}

/// A star of Gaia.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
struct Star {
    ra: f64,
    dec: f64,
    #[serde(rename = "phot_g_mean_mag")]
    g: f64,
    #[serde(rename = "phot_bp_mean_mag")]
    blue: f64,
    #[serde(rename = "phot_rp_mean_mag")]
    red: f64,
}

impl Star {
    /// Its magnitude in a band of DECam.
    fn magnitude(&self, band: &str) -> Option<f64> {
        // From stars of DES DR2, which are in its AB system.
        let [a, b, c, d] = match band {
            "g" => [0.5190, 0.8408, 0.3289, -0.1316],
            "r" => [-0.0697, -0.1585, 0.1484, 0.1225],
            "i" => [-0.2435, -0.4993, 0.0563, -0.0184],
            "z" => [-0.3276, -0.7387, 0.0370, 0.0453],
            _ => return None,
        };
        let color = self.blue - self.red;
        let is_known = (COLORS[0]..=COLORS[1]).contains(&color);
        let past = color - 1.0;
        is_known.then_some(self.g + a + past * (b + past * (c + past * d)))
    }
}

/// The AB magnitude of a count in an exposure, from the file with all its detectors.
pub(crate) fn measure(agent: &ureq::Agent, boom: Option<&Boom>, file: &Path) -> Result<f64, Error> {
    let band = Fits::open(file)?.headers()[0].text("FILTER").map(|name| {
        let band = name.split(' ').next().unwrap_or("");
        band.to_string()
    })?;
    if !BANDS.contains(&&*band) {
        return Err(Error::Input(format!(
            "Gaia tells nothing of the band {band}"
        )));
    }
    let images = DETECTORS.par_iter().map(|n| {
        let image = Image::of_decam(file, *n, Some(COUNTS))?;
        Ok(Exposure::whole(image)?)
    });
    let images: Vec<Result<Exposure, Error>> = images.collect();
    let images: Vec<Exposure> = images.into_iter().flatten().collect();
    if images.is_empty() {
        return Err(Error::Input("none of its detectors can be read".into()));
    }
    let middles = images.iter().map(|image| {
        let middle = [image.shape.0, image.shape.1].map(|n| n as f64 / 2.0);
        image.wcs.direction(middle)
    });
    let sum = middles.fold([0.0; 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    let middle = [
        sum[1].atan2(sum[0]).to_degrees().rem_euclid(360.0),
        sum[2].atan2(sum[0].hypot(sum[1])).to_degrees(),
    ];
    let known = stars(agent, boom, middle)?;
    let all = images
        .iter()
        .flat_map(|image| differences(image, &known, &band));
    zero_point(all.collect())
}

/// The magnitudes of the stars of Gaia on a detector, less those of their counts.
fn differences(image: &Exposure, known: &[Star], band: &str) -> Vec<f64> {
    let places: Vec<[f64; 3]> = image
        .stars
        .iter()
        .map(|s| image.wcs.direction(s.at))
        .collect();
    let of_star = |star: &Star| {
        let place = unit_vector([star.ra, star.dec]);
        let near = places.iter().zip(&image.stars);
        let mut near = near.filter(|(at, _)| separation(**at, place) < SAME);
        // Two that close to each other cannot be told apart.
        let (Some((_, own)), None) = (near.next(), near.next()) else {
            return None;
        };
        (own.flux > 0.0).then_some(star.magnitude(band)? + 2.5 * own.flux.log10())
    };
    known.iter().filter_map(of_star).collect()
}

/// The median, if enough stars agree on it.
fn zero_point(mut values: Vec<f64>) -> Result<f64, Error> {
    let found = values.len();
    if found < LEAST {
        return Err(Error::Input(format!("{found} stars of Gaia are on it")));
    }
    values.sort_by(f64::total_cmp);
    let middle = values[found / 2];
    let mut off: Vec<f64> = values.iter().map(|v| (v - middle).abs()).collect();
    off.sort_by(f64::total_cmp);
    let error = 1.25 * 1.4826 * off[found / 2] / (found as f64).sqrt();
    if error > SURE {
        return Err(Error::Input(format!(
            "the stars of Gaia give {middle:.3} with an error of {error:.3}"
        )));
    }
    Ok(middle)
}

/// The stars of Gaia around a place. Public servers are asked if there is no BOOM, or if it
/// does not answer.
fn stars(agent: &ureq::Agent, boom: Option<&Boom>, place: [f64; 2]) -> Result<Vec<Star>, Error> {
    if let Some(stars) = boom.and_then(|boom| boom.stars(agent, place).ok()) {
        return Ok(stars);
    }
    retry(|| {
        let mut answers = SERVERS
            .iter()
            .map(|(server, table)| public(agent, server, table, place));
        let first = answers.find_map(Result::ok);
        first.ok_or_else(|| Error::Archive("no server gives the stars of Gaia".into()))
    })
}

fn public(
    agent: &ureq::Agent,
    server: &str,
    table: &str,
    [ra, dec]: [f64; 2],
) -> Result<Vec<Star>, Error> {
    let [low, high] = BRIGHT;
    let question = format!(
        "SELECT TOP {MOST} ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag \
         FROM {table} WHERE phot_g_mean_mag BETWEEN {low} AND {high} AND \
         1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.5}, {dec:.5}, {RADIUS}))"
    );
    let ask = agent.get(server).query("REQUEST", "doQuery");
    let ask = ask.query("LANG", "ADQL").query("FORMAT", "csv");
    let mut answer = ask.query("QUERY", question).call().map_err(plain)?;
    table_of_stars(&answer.body_mut().read_to_string().map_err(plain)?)
}

/// From lines of values with commas between them, after one with the names of the columns.
fn table_of_stars(text: &str) -> Result<Vec<Star>, Error> {
    let mut lines = text.lines();
    if !lines
        .next()
        .is_some_and(|names| names.starts_with("ra,dec,"))
    {
        return Err(Error::Archive("the server gave no table".into()));
    }
    let star = |line: &str| {
        let mut values = line.split(',').map(|value| value.trim().parse().ok());
        let mut next = || values.next().flatten();
        Some(Star {
            ra: next()?,
            dec: next()?,
            g: next()?,
            blue: next()?,
            red: next()?,
        })
    };
    Ok(lines.filter_map(star).collect())
}

impl Boom {
    fn stars(&self, agent: &ureq::Agent, place: [f64; 2]) -> Result<Vec<Star>, Error> {
        let token = self.token(agent)?;
        let ask = |collection: &str| {
            let ask = agent.post(format!("{}/queries/cone_search", self.address));
            let ask = ask.header("Authorization", format!("Bearer {token}"));
            let ask = ask.header("Content-Type", "application/json");
            let mut answer = ask
                .send(question(collection, place).to_string())
                .map_err(plain)?;
            let body = answer.body_mut().with_config().limit(1 << 28);
            stars_of_boom(&body.read_to_string().map_err(plain)?)
        };
        let mut answers = COLLECTIONS.iter().map(|collection| ask(collection));
        let found = answers.find_map(|stars| stars.ok().filter(|stars| !stars.is_empty()));
        found.ok_or_else(|| Error::Archive("BOOM has no stars of Gaia there".into()))
    }
}

fn question(collection: &str, place: [f64; 2]) -> Value {
    let [low, high] = BRIGHT;
    json!({
        "catalog_name": collection,
        "filter": {"phot_g_mean_mag": {"$gte": low, "$lte": high}},
        "projection": {
            "_id": 0, "ra": 1, "dec": 1,
            "phot_g_mean_mag": 1, "phot_bp_mean_mag": 1, "phot_rp_mean_mag": 1,
        },
        "radius": RADIUS,
        "unit": "Degrees",
        "object_coordinates": {"place": place},
        "limit": MOST,
    })
}

fn stars_of_boom(answer: &str) -> Result<Vec<Star>, Error> {
    #[derive(Deserialize)]
    struct Answer {
        data: Places,
    }
    #[derive(Deserialize)]
    struct Places {
        place: Vec<Value>,
    }
    let answer: Answer = serde_json::from_str(answer)?;
    let stars = answer.data.place.into_iter();
    // Some have no color.
    Ok(stars
        .filter_map(|star| serde_json::from_value(star).ok())
        .collect())
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    use super::*;

    const STAR: Star = Star {
        ra: 54.1,
        dec: -35.2,
        g: 17.5,
        blue: 18.0,
        red: 16.9,
    };

    #[test]
    fn servers_and_boom_give_the_same_stars() {
        let text = "ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag\n\
                    54.1,-35.2,17.5,18.0,16.9\n54.2,-35.2,18.1,,\n";
        assert_eq!(table_of_stars(text).unwrap(), [STAR]);
        assert!(table_of_stars("<VOTABLE>").is_err());
        let answer = json!({
            "message": "Cone Search on Gaia_DR3 completed",
            "data": {"place": [
                {"ra": 54.1, "dec": -35.2, "phot_g_mean_mag": 17.5,
                 "phot_bp_mean_mag": 18.0, "phot_rp_mean_mag": 16.9},
                {"ra": 54.2, "dec": -35.2, "phot_g_mean_mag": 18.1},
            ]},
        });
        assert_eq!(stars_of_boom(&answer.to_string()).unwrap(), [STAR]);
    }

    /// Answers requests one after the other, and gives what was asked.
    fn server(answers: Vec<String>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let serve = move || {
            let answer = |answer: String| {
                let (mut stream, _) = listener.accept().unwrap();
                let mut asked = String::new();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0;
                while !asked.ends_with("\r\n\r\n") {
                    let start = asked.len();
                    reader.read_line(&mut asked).unwrap();
                    let line = asked[start..].to_lowercase();
                    if let Some(value) = line.strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let head = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length:";
                write!(stream, "{head} {}\r\n\r\n{answer}", answer.len()).unwrap();
                asked + &String::from_utf8(body).unwrap()
            };
            answers.into_iter().map(answer).collect()
        };
        (address, std::thread::spawn(serve))
    }

    #[test]
    fn a_boom_is_asked_with_its_login() {
        let login = json!({"access_token": "abc", "token_type": "Bearer", "expires_in": 9});
        let none = json!({"message": "", "data": {"place": []}});
        let some = json!({"message": "", "data": {"place": [
            {"ra": 54.1, "dec": -35.2, "phot_g_mean_mag": 17.5,
             "phot_bp_mean_mag": 18.0, "phot_rp_mean_mag": 16.9},
        ]}});
        let (address, asked) = server([login, none, some].map(|v| v.to_string()).to_vec());
        let boom = Boom {
            address,
            user: "me".into(),
            password: "a&b".into(),
        };
        let agent = ureq::Agent::new_with_defaults();
        assert_eq!(stars(&agent, Some(&boom), [54.0, -35.0]).unwrap(), [STAR]);
        let asked = asked.join().unwrap();
        assert!(asked[0].starts_with("POST /auth "));
        assert!(asked[0].ends_with("username=me&password=a%26b"));
        for (asked, collection) in asked[1..].iter().zip(COLLECTIONS) {
            assert!(asked.starts_with("POST /queries/cone_search "));
            assert!(asked.to_lowercase().contains("authorization: bearer abc"));
            assert!(asked.contains(&format!("\"catalog_name\":\"{collection}\"")));
        }
    }

    #[test]
    fn a_zero_point_needs_stars_that_agree() {
        let values = |n: usize, width: f64| -> Vec<f64> {
            let part = |i: usize| (i as f64 + 0.5) / n as f64 - 0.5;
            (0..n).map(|i| 30.0 + width * part(i)).collect()
        };
        assert!((zero_point(values(101, 0.1)).unwrap() - 30.0).abs() < 1e-9);
        assert!(zero_point(values(10, 0.1)).is_err());
        assert!(zero_point(values(30, 1.0)).is_err());
    }

    #[test]
    fn other_bands_and_colors_are_not_known() {
        assert!(STAR.magnitude("r").is_some());
        assert!(STAR.magnitude("Y").is_none());
        let red = Star { red: 15.0, ..STAR };
        assert!(red.magnitude("r").is_none());
    }
}
