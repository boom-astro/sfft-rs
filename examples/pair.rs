//! Subtracts a reference from a science image through every step, from the
//! alignment to the decorrelation:
//!
//!     pair REFERENCE.npz SCIENCE.npz OUT.npz HALF_WIDTH KERNEL_DEGREE
//!
//! Each input holds a background-subtracted `image`, its `variance`, the pixels
//! `missing` from it, its `sources`, the `rms` of its sky, its `psf`, and the
//! text of its FITS `header` as bytes.

use std::fs::File;
use std::time::Instant;

use ndarray::{Array0, Array1, Array2, Zip};
use ndarray_npy::{NpzReader, NpzWriter};
use skydiff::{
    Basis, Changes, Exposure, Header, Interpolation, Mapping, Model, Scaling, Wcs, subtract_pair,
};

struct Input {
    image: Array2<f64>,
    variance: Array2<f64>,
    sources: Array2<bool>,
    rms: f64,
    psf: Array2<f64>,
    wcs: Wcs,
}

impl Input {
    fn read(path: &str) -> Result<Input, Box<dyn std::error::Error>> {
        let mut file = NpzReader::new(File::open(path)?)?;
        let mut image: Array2<f64> = file.by_name("image")?;
        let missing: Array2<bool> = file.by_name("missing")?;
        Zip::from(&mut image).and(&missing).for_each(|v, m| {
            if *m {
                *v = f64::NAN;
            }
        });
        let rms: Array0<f64> = file.by_name("rms")?;
        let header: Array1<u8> = file.by_name("header")?;
        Ok(Input {
            image,
            variance: file.by_name("variance")?,
            sources: file.by_name("sources")?,
            rms: rms.into_scalar(),
            psf: file.by_name("psf")?,
            wcs: Wcs::from_header(&Header::new(&String::from_utf8(header.to_vec())?))?,
        })
    }

    fn exposure(&self) -> Exposure<'_> {
        Exposure {
            image: self.image.view(),
            variance: self.variance.view(),
            psf: self.psf.view(),
            sky_sigma: self.rms,
            sources: self.sources.view(),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [reference, science, out, half_width, degree] = args.as_slice() else {
        return Err("see the top of examples/pair.rs for the arguments".into());
    };
    let (reference, science) = (Input::read(reference)?, Input::read(science)?);
    let model = Model {
        half_width: half_width.parse()?,
        kernel: Basis::Polynomial {
            degree: degree.parse()?,
        },
        scaling: Scaling::Constant,
        background: None,
        regularization: None,
    };
    let start = Instant::now();
    let map = Mapping::between(&science.wcs, &reference.wcs, science.image.dim());
    let d = subtract_pair(
        &model,
        &science.exposure(),
        &reference.exposure(),
        Some(&map),
        Interpolation::Bilinear,
        Some(&Changes::default()),
    )?;
    let (ny, nx) = science.image.dim();
    let center = [ny as f64 / 2.0, nx as f64 / 2.0];
    println!(
        "{:.2} s, {} pixels fitted, {} left out, flux scale {:.4}",
        start.elapsed().as_secs_f64(),
        d.fitted,
        d.changed,
        d.solution.scale_at(center)
    );
    let mut file = NpzWriter::new(File::create(out)?);
    file.add_array("image", &d.image)?;
    file.add_array("variance", &d.variance)?;
    file.add_array("science", &d.science)?;
    file.add_array("psf", &d.psf(science.psf.view())?)?;
    file.add_array("kernel", &d.solution.kernel_at(center))?;
    file.finish()?;
    Ok(())
}
