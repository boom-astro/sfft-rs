//! Forced photometry by image subtraction, on images of Roman, ZTF, DECam and ATLAS.
//!
//! [`Image`] has what a file of any camera is read into; [`Exposure`] is the part of
//! it that a measurement needs, with its PSF and its stars, and [`light_curve`]
//! measures a source in several of them.

mod atlas;
mod coordinates;
mod decam;
mod error;
mod exposure;
mod forced;
mod image;
mod mask;
mod psf;
pub mod roman;
mod run;
mod sky;
mod stars;
mod tie;
mod ztf;

pub use coordinates::{Wcs, separation, unit_vector};
pub use error::Error;
pub use exposure::{CatalogStar, Exposure};
pub use forced::{LeftOut, LightCurve, Point, light_curve};
pub use image::{Camera, Image, Light, Noise};
pub use mask::fit_pixels;
pub use psf::{Psf, solve3};
pub use roman::parse_mjd;
pub use run::run;
pub use sky::Sky;
pub use stars::{Source, Star, find as find_stars, sources as find_sources, width as star_width};
pub use tie::Tie;
