use std::io::Read;
use std::path::Path;

use ndarray::Array2;
use skydiff::{Fits, Interpolation};

use crate::{Error, Psf, Spikes, Wcs, atlas, decam, jwst, roman, ztf};

/// A calibrated image.
pub struct Image {
    /// NaN where a pixel is bad.
    pub data: Array2<f32>,
    /// The pixels that have a value which may be wrong, if the file tells.
    pub suspect: Option<Array2<bool>>,
    /// Whether the file tells which pixels cosmic rays hit.
    pub rays_marked: bool,
    /// The pixels where their light was taken out, if what remains can be far off.
    pub rays: Option<Array2<bool>>,
    /// Who ZTF lets see it: 1 for everyone, 2 for its partners, 3 for Caltech.
    pub access: Option<i32>,
    /// How far the stars that gave it its sky coordinates are from them, in arcseconds,
    /// if the file tells.
    pub scatter: Option<f64>,
    pub noise: Noise,
    pub wcs: Wcs,
    pub camera: Camera,
    /// The filter, such as `F158` or `ZTF_r`.
    pub band: String,
    /// The middle of the exposure, UTC; the last of its exposures for a stack.
    pub mjd: f64,
    /// Nanojanskys per unit of the image.
    pub njy: f64,
    /// In steradians, where the image holds surface brightness: `njy` is for a point
    /// source, once each pixel is multiplied by its area over this one.
    pub nominal_area: Option<f64>,
    /// Pixels this far above the sky may not respond linearly.
    pub linear: f32,
    /// The light that `njy` turns into the flux of a star.
    pub light: Light,
    /// What a star looks like, from a model of the telescope. Without one, it takes a
    /// dozen stars on the image to tell.
    pub model: Option<Psf>,
}

/// The noise of an image.
pub enum Noise {
    /// One standard deviation of each pixel.
    Error(Array2<f32>),
    /// Electrons per unit of the image: the noise is that of the sky, which is
    /// measured, and of the light of the sources.
    Gain(f64),
    /// The same for an image that still has its sky. The electrons of the sky and those
    /// that reading a pixel adds limit its noise.
    Counts { gain: f64, read: f64 },
}

/// The part of a star's light that its flux stands for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// All that falls on the image.
    All,
    /// The light within a number of pixels is this share of the flux.
    Within { radius: f64, share: f64 },
}

/// How to measure the images of a camera. Lengths are in pixels.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    /// The width of a star, as the standard deviation of a Gaussian; `None` if it
    /// changes with the seeing.
    pub width: Option<f64>,
    /// Whether the PSF is measured as in a crowded image; `None` if each image tells.
    /// Bright stars leave rings in the difference of two images that are not alike in
    /// this.
    pub crowded: Option<bool>,
    /// The PSF is that of this many stars nearest to the source, if stars change across
    /// a detector; of the brightest ones otherwise.
    pub nearest: Option<usize>,
    /// Side of the cells that the sky is measured in.
    pub sky_cell: usize,
    /// Side of the part of an image that is subtracted.
    pub cutout: usize,
    /// Of the kernel that matches two images.
    pub half_width: usize,
    /// The degree of that kernel's change across the image.
    pub kernel_degree: usize,
    pub interpolation: Interpolation,
    /// Whether stars are too sharp for `interpolation`, so that those of the templates are
    /// taken out of both images before.
    pub sharp: bool,
    /// Whether pixels that are bad without a flag can also be too dark.
    pub dark_defects: bool,
    /// How many times more of a star is left in a difference at the edges of a detector, and
    /// the pixels over which that falls by a factor of e.
    pub at_edges: Option<[f64; 2]>,
    /// The spikes of its stars, to be hidden unless the image is crowded.
    pub spikes: Option<Spikes>,
    /// How far a source may be from the position asked for.
    pub farthest: f64,
}

impl Image {
    /// From a file of a camera that is known, the detector that holds a position,
    /// `[right ascension, declination]` in degrees.
    pub fn open(path: &Path, position: [f64; 2]) -> Result<Image, Error> {
        let mut start = [0; 5];
        std::fs::File::open(path)?.read_exact(&mut start)?;
        if &start == b"#ASDF" {
            return roman::open(path);
        }
        let fits = Fits::open(path)?;
        if jwst::holds(&fits) {
            jwst::open(fits)
        } else if ztf::holds(&fits) {
            ztf::open(path, fits)
        } else if decam::holds(&fits) {
            decam::open(path, fits, position)
        } else if atlas::holds(&fits) {
            atlas::open(fits)
        } else {
            Err(Error::Input("it is not from a camera that is known".into()))
        }
    }
}

impl Image {
    /// A detector of DECam by its number (`CCDNUM`), from a file with all of them. Its own
    /// zero point is used if none is given.
    pub fn of_decam(path: &Path, number: i32, zero_point: Option<f64>) -> Result<Image, Error> {
        decam::numbered(path, number, zero_point)
    }
}

/// The path of the file beside an image whose name differs by one word, compressed
/// or not.
pub fn beside(path: &Path, word: &str, other: &str) -> Result<std::path::PathBuf, Error> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let Some((before, after)) = name.rsplit_once(word) else {
        return Err(Error::Input(format!("its name has no {word:?}")));
    };
    let plain = format!("{before}{other}{}", after.trim_end_matches(".fz"));
    [plain.clone(), format!("{plain}.fz")]
        .map(|name| path.with_file_name(name))
        .into_iter()
        .find(|path| path.exists())
        .ok_or_else(|| Error::Input(format!("{plain} is not beside it")))
}

/// Nanojanskys per unit of an image with an AB zero point.
pub fn njy(zero_point: f64) -> f64 {
    10_f64.powf((31.4 - zero_point) / 2.5)
}
