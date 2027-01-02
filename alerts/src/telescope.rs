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
    /// The Zwicky Transient Facility on the Samuel Oschin Telescope.
    Ztf,
    /// The Dark Energy Camera on the Blanco Telescope.
    Decam,
}

impl Telescope {
    /// The one that took an image, or those of a stack, by its name.
    pub fn of(image: &str) -> Telescope {
        let image = image.strip_prefix("stack_").unwrap_or(image);
        if image.starts_with("jw") {
            Telescope::Jwst
        } else if image.starts_with("ztf_") {
            Telescope::Ztf
        } else if image.starts_with("c4d_") {
            Telescope::Decam
        } else {
            Telescope::Roman
        }
    }

    /// The end of the names of its files.
    pub(crate) fn ending(self) -> &'static str {
        match self {
            Telescope::Roman => "_cal.asdf",
            Telescope::Jwst => "_cal.fits",
            Telescope::Ztf => "_sciimg.fits",
            Telescope::Decam => ".fits.fz",
        }
    }

    /// The Kafka topic of its alerts, if none is named.
    pub fn topic(self) -> &'static str {
        match self {
            Telescope::Roman => "roman_alerts",
            Telescope::Jwst => "jwst_alerts",
            Telescope::Ztf => "ztf_alerts",
            Telescope::Decam => "decam_alerts",
        }
    }

    /// Its code at the Minor Planet Center.
    pub(crate) fn observatory(self) -> &'static str {
        match self {
            Telescope::Roman => "289",
            Telescope::Jwst => "274",
            Telescope::Ztf => "I41",
            Telescope::Decam => "W84",
        }
    }

    /// No image was public before (MJD).
    pub(crate) fn beginning(self) -> f64 {
        match self {
            Telescope::Roman => 61_041.0,
            Telescope::Jwst => 59_700.0,
            Telescope::Ztf => 58_100.0,
            Telescope::Decam => 56_170.0,
        }
    }

    /// The score from which on a detection in a stack is taken to be real. The rule for
    /// stacks gives 0.5 to those on known sources.
    pub(crate) fn stack_threshold(self) -> f64 {
        match self {
            Telescope::Roman | Telescope::Jwst => 0.3,
            Telescope::Ztf => 0.55,
            Telescope::Decam => 0.7,
        }
    }

    /// Whether detections on a straight line are taken for the flashes of a satellite. Roman
    /// and JWST are far beyond those. In images of DECam most lines are in clusters of other
    /// false detections.
    pub(crate) fn has_flashes(self) -> bool {
        self == Telescope::Ztf
    }

    /// How many times further apart than in images of Roman the detections of a source can
    /// be, as its pixels are wider.
    pub(crate) fn coarse(self) -> f64 {
        match self {
            Telescope::Roman | Telescope::Jwst => 1.0,
            Telescope::Ztf => 10.0,
            Telescope::Decam => 5.0,
        }
    }

    /// An image, or a stack, reaches at most this far from its middle, in degrees.
    pub(crate) fn reach(self) -> f64 {
        match self {
            Telescope::Roman | Telescope::Jwst => 0.1,
            Telescope::Ztf => 0.66,
            Telescope::Decam => 0.18,
        }
    }

    /// Two images can share sky when their middles are this close, in degrees.
    pub(crate) fn near(self) -> f64 {
        match self {
            Telescope::Decam => 0.34,
            _ => 0.19,
        }
    }

    /// Between two looks at its archive, which takes a minute to answer for JWST.
    pub(crate) fn pause(self) -> Duration {
        Duration::from_secs(match self {
            Telescope::Roman | Telescope::Ztf | Telescope::Decam => 60,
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
            "ztf" => Ok(Telescope::Ztf),
            "decam" => Ok(Telescope::Decam),
            _ => Err(Error::Input(format!(
                "{name:?} is not roman, jwst, ztf or decam"
            ))),
        }
    }
}
