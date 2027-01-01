//! Astronomical image subtraction, mainly with the Saccadic Fast Fourier Transform
//! (SFFT) algorithm of Hu et al. (2022, ApJ 936, 157).
//!
//! A reference image is convolved with a kernel that varies over the field, so
//! that it matches a science image; the kernel, the flux scale and the
//! background difference come from one linear least-squares fit whose terms are
//! correlations, computed with FFTs.
//!
//! [`difference`] does this for two images on the same pixels. [`subtract_pair`]
//! also aligns them, matches their PSFs and decorrelates the noise.
//! [`subtract_zogy`] uses the PSFs of the two images instead of a fitted kernel.
//!
//! ```
//! use ndarray::Array2;
//! use skydiff::{Basis, Model, Scaling};
//!
//! let reference = Array2::from_shape_fn((64, 64), |(y, x)| ((y * 7 + x * 13) % 11) as f64);
//! let science = &reference * 0.8 + 3.0;
//! let model = Model {
//!     half_width: 1,
//!     kernel: Basis::Polynomial { degree: 0 },
//!     scaling: Scaling::Constant,
//!     background: Some(Basis::Polynomial { degree: 0 }),
//!     regularization: None,
//! };
//! let weights = Array2::ones(reference.dim());
//! let fit = model.fit(reference.view(), science.view(), weights.view()).unwrap();
//! let difference = fit.subtract(reference.view(), science.view()).unwrap();
//! assert!((fit.scale_at([32.0, 32.0]) - 0.8).abs() < 1e-8);
//! assert!(difference.iter().all(|d| d.abs() < 1e-6));
//! ```
//!
//! Arrays are `[y, x]`, and positions are `[y, x]` in pixels with the centre of
//! the first pixel at 0.

mod align;
mod basis;
mod blocks;
mod check;
mod coadd;
#[cfg(feature = "cuda")]
pub mod cuda;
mod decorrelate;
mod error;
mod fit;
mod fits;
mod fourier;
mod model;
mod mosaic;
mod pair;
mod pixel;
mod sources;
mod stack;
mod subtract;
mod system;
mod wcs;
mod wide;
mod zogy;

pub use align::{Interpolation, Mapping};
pub use basis::Basis;
pub use check::{Doubts, check_transients, find_cosmic_rays};
pub use coadd::{Coadd, Coadded};
pub use decorrelate::{Decorrelation, NoisePart, compose, convolve, psf_flux};
pub use error::Error;
pub use fit::{Noise, Solution};
pub use fits::{Fits, Header};
pub use model::{Model, Regularization, Scaling};
pub use mosaic::Mosaic;
pub use pair::{
    Changes, Exposure, MatchedPair, PairDifference, match_calibrated_pair, match_pair, residual,
    residuals, subtract_pair,
};
pub use pixel::Pixel;
pub use sources::{Selection, find_sources, grow};
pub use stack::{Detection, Layer, Stack};
pub use subtract::{Difference, difference, near};
pub use wcs::Wcs;
pub use zogy::{Calibration, Zogy, ZogyDifference, subtract_zogy};
