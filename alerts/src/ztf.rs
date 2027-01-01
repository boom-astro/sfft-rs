//! Images of ZTF in a folder, as IRSA names them: each exposure (`sciimg`) with its mask
//! (`mskimg`), and the reference image (`refimg`) of its field, filter and quadrant.

use std::collections::HashSet;
use std::path::Path;
use std::time::UNIX_EPOCH;

use skydiff::{Fits, Header, Wcs};

use crate::{Error, Known, Name, Telescope};

/// 1970 (MJD).
const UNIX: f64 = 40_587.0;

/// The file of the reference image for an exposure.
pub(crate) fn reference(name: &str) -> Option<String> {
    if Telescope::of(name) != Telescope::Ztf {
        return None;
    }
    Name::parse(name).ok()?;
    let mut parts = name.split('_').skip(2);
    let mut part = || parts.next();
    let (field, filter, ccd, _, quadrant) = (part()?, part()?, part()?, part()?, part()?);
    Some(format!("ztf_{field}_{filter}_{ccd}_{quadrant}_refimg.fits"))
}

/// The exposures in a folder that are newer than a date (MJD), with their masks, but those
/// in `seen`, to which it adds them.
pub(crate) fn search(
    folder: &Path,
    since: f64,
    seen: &mut HashSet<String>,
) -> Result<Vec<Known>, Error> {
    let mut found = Vec::new();
    for file in std::fs::read_dir(folder)? {
        let file = file?;
        let name = file.file_name().to_string_lossy().into_owned();
        let Some(name) = name.strip_suffix(Telescope::Ztf.ending()) else {
            continue;
        };
        if seen.contains(name) || !folder.join(format!("{name}_mskimg.fits")).exists() {
            continue;
        }
        let age = file.metadata()?.modified()?.duration_since(UNIX_EPOCH);
        let filed = UNIX + age.map_or(0.0, |age| age.as_secs_f64() / 86_400.0);
        if filed < since {
            continue;
        }
        seen.insert(name.into());
        found.extend(known(name, &file.path(), filed));
    }
    Ok(found)
}

/// `None` if the file is no whole exposure.
fn known(name: &str, path: &Path, filed: f64) -> Option<Known> {
    let parts = Name::parse(name).ok()?;
    let fits = Fits::open(path).ok()?;
    let is_image = |header: &&Header| header.shape().is_some();
    let header = fits.headers().iter().find(is_image)?;
    let (ny, nx) = header.shape()?;
    let wcs = Wcs::from_header(header).ok()?;
    let [top, right] = [ny, nx].map(|n| n as f64 - 1.0);
    let corners = [[0.0, 0.0], [0.0, right], [top, right], [top, 0.0]];
    Some(Known {
        name: name.into(),
        program: parts.program?,
        detector: parts.detector,
        band: parts.band?,
        start: header.number("OBSMJD").ok()?,
        filed,
        exposure_time: header.number("EXPTIME").ok(),
        corners: corners.map(|at| wcs.sky(at)).to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exposure_tells_its_reference() {
        let name = "ztf_20180727289039_000679_zr_c04_o_q3";
        let own = reference(name).unwrap();
        assert_eq!(own, "ztf_000679_zr_c04_q3_refimg.fits");
        assert_eq!(reference("r0104903003001002001_0001_wfi07_f158"), None);
        assert_eq!(reference("c4d_270101_022353_ooi_g_dsl_ccd28"), None);
        assert_eq!(reference(&own), None);
    }
}
