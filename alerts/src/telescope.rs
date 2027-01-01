use std::str::FromStr;
use std::time::Duration;

use crate::Error;

/// A telescope whose public images can make alerts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Telescope {
    /// The Wide Field Instrument of the Roman Space Telescope.
    #[default]
    Roman,
    /// NIRCam on the James Webb Space Telescope.
    Jwst,
}

impl Telescope {
    /// The one that took an image, by its name.
    pub fn of(image: &str) -> Telescope {
        if image.starts_with("jw") {
            Telescope::Jwst
        } else {
            Telescope::Roman
        }
    }

    /// The end of the names of its files.
    pub(crate) fn ending(self) -> &'static str {
        match self {
            Telescope::Roman => "_cal.asdf",
            Telescope::Jwst => "_cal.fits",
        }
    }

    /// The Kafka topic of its alerts, if none is named.
    pub fn topic(self) -> &'static str {
        match self {
            Telescope::Roman => "roman_alerts",
            Telescope::Jwst => "jwst_alerts",
        }
    }

    /// No image was public before (MJD).
    pub(crate) fn beginning(self) -> f64 {
        match self {
            Telescope::Roman => 61_041.0,
            Telescope::Jwst => 59_700.0,
        }
    }

    /// Between two looks at its archive, which takes a minute to answer for JWST.
    pub(crate) fn pause(self) -> Duration {
        Duration::from_secs(match self {
            Telescope::Roman => 60,
            Telescope::Jwst => 600,
        })
    }
}

impl FromStr for Telescope {
    type Err = Error;

    fn from_str(name: &str) -> Result<Telescope, Error> {
        match name.to_lowercase().as_str() {
            "roman" => Ok(Telescope::Roman),
            "jwst" => Ok(Telescope::Jwst),
            _ => Err(Error::Input(format!("{name:?} is not roman or jwst"))),
        }
    }
}
