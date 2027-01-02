use serde::{Deserialize, Serialize};

use crate::{Error, Telescope, noirlab};

/// The detectors of NIRCam, numbered from 1.
pub(crate) const NIRCAM: [&str; 10] = [
    "NRCA1", "NRCA2", "NRCA3", "NRCA4", "NRCALONG", "NRCB1", "NRCB2", "NRCB3", "NRCB4", "NRCBLONG",
];

/// What the name of an exposure says, such as `r0104903003001002001_0001_wfi07_f158` of
/// Roman, `jw01727053001_02101_00001_nrcb4` of JWST or
/// `ztf_20180727289039_000679_zr_c04_o_q3` of ZTF. For DECam, the number of the detector
/// follows the name of the exposure's file: `c4d_261227_044809_ooi_r_dsl_ccd28`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Name {
    /// The field of ZTF. The names of DECam do not tell.
    pub program: Option<i32>,
    /// Only Roman has these three.
    pub plan: Option<i32>,
    pub pass: Option<i32>,
    pub segment: Option<i32>,
    /// The night of ZTF, and the millionths of a day since its start. The day (UTC) and the
    /// time of DECam.
    pub observation: i32,
    pub visit: i32,
    /// JWST counts them anew for each filter. ZTF and DECam have one.
    pub exposure: i32,
    /// For ZTF, the quadrants of the first CCD come first.
    pub detector: i32,
    /// The names of JWST do not tell.
    pub band: Option<String>,
}

impl Name {
    pub fn parse(name: &str) -> Result<Name, Error> {
        let telescope = Telescope::of(name);
        let short = name.strip_suffix(telescope.ending()).unwrap_or(name);
        let parts = match telescope {
            Telescope::Roman => Self::roman(short),
            Telescope::Jwst => Self::jwst(short),
            Telescope::Ztf => Self::ztf(short),
            Telescope::Decam => Self::decam(short),
        };
        parts.ok_or_else(|| Error::Input(format!("{name:?} names no exposure")))
    }

    fn roman(name: &str) -> Option<Name> {
        let mut parts = name.split('_');
        let visit = numbers(parts.next()?.strip_prefix('r')?, [5, 2, 3, 3, 3, 3])?;
        let [program, plan, pass, segment, observation, visit] = visit;
        let out = Name {
            program: Some(program),
            plan: Some(plan),
            pass: Some(pass),
            segment: Some(segment),
            observation,
            visit,
            exposure: parts.next()?.parse().ok()?,
            detector: parts.next()?.strip_prefix("wfi")?.parse().ok()?,
            band: Some(parts.next()?.to_uppercase()),
        };
        parts.next().is_none().then_some(out)
    }

    fn jwst(name: &str) -> Option<Name> {
        let mut parts = name.split('_');
        let visit = numbers(parts.next()?.strip_prefix("jw")?, [5, 3, 3])?;
        let [program, observation, visit] = visit;
        let _activity = parts.next().filter(|activity| activity.len() == 5)?;
        let exposure = parts.next()?.parse().ok()?;
        let detector = nircam(parts.next()?)?;
        let out = Name {
            program: Some(program),
            plan: None,
            pass: None,
            segment: None,
            observation,
            visit,
            exposure,
            detector,
            band: None,
        };
        parts.next().is_none().then_some(out)
    }

    fn ztf(name: &str) -> Option<Name> {
        let mut parts = name.strip_prefix("ztf_")?.split('_');
        let [night, time] = numbers(parts.next()?, [8, 6])?;
        let [field] = numbers(parts.next()?, [6])?;
        let band = match parts.next()? {
            "zg" => "ZTF_g",
            "zr" => "ZTF_r",
            "zi" => "ZTF_i",
            _ => return None,
        };
        let ccd: i32 = parts.next()?.strip_prefix('c')?.parse().ok()?;
        // An exposure of the sky.
        parts.next().filter(|kind| *kind == "o")?;
        let quadrant: i32 = parts.next()?.strip_prefix('q')?.parse().ok()?;
        let is_real = (1..=16).contains(&ccd) && (1..=4).contains(&quadrant);
        let out = Name {
            program: Some(field),
            plan: None,
            pass: None,
            segment: None,
            observation: night,
            visit: time,
            exposure: 1,
            detector: 4 * (ccd - 1) + quadrant,
            band: Some(band.into()),
        };
        (is_real && parts.next().is_none()).then_some(out)
    }

    fn decam(name: &str) -> Option<Name> {
        let (file, detector) = noirlab::detector(name)?;
        let mut parts = file.strip_prefix("c4d_")?.split('_');
        let [day] = numbers(parts.next()?, [6])?;
        let [time] = numbers(parts.next()?, [6])?;
        parts.next().filter(|kind| *kind == "ooi")?;
        let band = parts.next()?;
        // The version.
        parts.next()?;
        let out = Name {
            program: None,
            plan: None,
            pass: None,
            segment: None,
            observation: 20_000_000 + day,
            visit: time,
            exposure: 1,
            detector,
            band: Some(band.into()),
        };
        parts.next().is_none().then_some(out)
    }
}

/// The number of a detector of NIRCam.
pub(crate) fn nircam(detector: &str) -> Option<i32> {
    let same = |name: &&str| name.eq_ignore_ascii_case(detector);
    let place = NIRCAM.iter().position(same)?;
    Some(place as i32 + 1)
}

/// Whether a detector of NIRCam takes the long waves, with pixels twice as wide.
pub(crate) fn is_long(detector: i32) -> bool {
    detector % 5 == 0
}

/// Numbers with so many digits each, one after another.
fn numbers<const N: usize>(text: &str, digits: [usize; N]) -> Option<[i32; N]> {
    if text.len() != digits.iter().sum::<usize>() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut out = [0; N];
    let mut rest = text;
    for (number, digits) in out.iter_mut().zip(digits) {
        let (own, after) = rest.split_at(digits);
        *number = own.parse().ok()?;
        rest = after;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_gives_its_parts() {
        let name = Name::parse("r0104903003001002001_0001_wfi07_f158_cal.asdf").unwrap();
        let of_roman = [name.plan, name.pass, name.segment];
        assert_eq!((name.program, of_roman), (Some(1049), [3, 3, 1].map(Some)));
        assert_eq!((name.observation, name.visit), (2, 1));
        assert_eq!((name.exposure, name.detector), (1, 7));
        assert_eq!(name.band.as_deref(), Some("F158"));

        let name = Name::parse("jw01727053001_0210b_00003_nrcblong_cal.fits").unwrap();
        assert_eq!((name.program, name.plan), (Some(1727), None));
        assert_eq!((name.observation, name.visit), (53, 1));
        assert_eq!((name.exposure, name.detector), (3, 10));
        assert_eq!(name.band, None);

        let name = Name::parse("ztf_20180727289039_000679_zr_c04_o_q3_sciimg.fits").unwrap();
        assert_eq!((name.program, name.detector), (Some(679), 15));
        assert_eq!((name.observation, name.visit), (20_180_727, 289_039));
        assert_eq!(name.band.as_deref(), Some("ZTF_r"));

        let name = Name::parse("c4d_261227_044809_ooi_r_dsl_ccd28.fits.fz").unwrap();
        assert_eq!((name.program, name.detector), (None, 28));
        assert_eq!((name.observation, name.visit), (20_261_227, 44_809));
        assert_eq!(name.band.as_deref(), Some("r"));
    }

    #[test]
    fn other_names_are_refused() {
        for name in [
            "",
            "r01049",
            "r01400_p_v01061001001001_035m03x26y38_f087",
            "jw01727053001_02101_00001_mirimage",
            "jw01727-o053_t001_nircam_clear-f115w",
            "jw01727053001_02101_00001_nrcb4_i2d",
            "ztf_20180727289039_000679_zr_c04_f_q3",
            "ztf_000679_zr_c04_q3_refimg.fits",
            "c4d_261227_044809_ooi_r_dsl.fits.fz",
            "c4d_261227_044809_ood_r_dsl_ccd28.fits.fz",
            "c4d_261227_044809_ooi_r_dsl_ccd63",
        ] {
            assert!(Name::parse(name).is_err(), "{name}");
        }
    }
}
