//! Subtracts two images saved as .npy files of 64-bit floats:
//!
//!     subtract REFERENCE SCIENCE OUT HALF_WIDTH KERNEL_DEGREE BACKGROUND_DEGREE [MASK]
//!
//! With MASK (nonzero where the fit may use a pixel) masked pixels stay out of
//! the fit; without it every pixel counts and the edges wrap around.

use std::time::Instant;

use ndarray::Array2;
use ndarray_npy::{read_npy, write_npy};
use skydiff::{Basis, Model, Scaling};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [reference, science, out, hw, kernel, background, mask @ ..] = args.as_slice() else {
        return Err("see the top of examples/subtract.rs for the arguments".into());
    };
    let (reference, science): (Array2<f64>, Array2<f64>) =
        (read_npy(reference)?, read_npy(science)?);
    let model = Model {
        half_width: hw.parse()?,
        kernel: Basis::Polynomial {
            degree: kernel.parse()?,
        },
        scaling: Scaling::Constant,
        background: Some(Basis::Polynomial {
            degree: background.parse()?,
        }),
        regularization: None,
    };
    let start = Instant::now();
    let (image, solution) = match mask.first() {
        Some(mask) => {
            let mask: Array2<f64> = read_npy(mask)?;
            let d = skydiff::difference(
                &model,
                reference.view(),
                science.view(),
                mask.mapv(|v| v != 0.0).view(),
            )?;
            println!("{} fitted pixels", d.fitted);
            (d.image, d.solution)
        }
        None => {
            let solution = model.fit_periodic(reference.view(), science.view(), None)?;
            (
                solution.subtract(reference.view(), science.view())?,
                solution,
            )
        }
    };
    let center = [
        reference.nrows() as f64 / 2.0,
        reference.ncols() as f64 / 2.0,
    ];
    println!(
        "{:.2} s, {} iterations, flux scale {:.6}",
        start.elapsed().as_secs_f64(),
        solution.iterations(),
        solution.scale_at(center)
    );
    write_npy(out, &image)?;
    Ok(())
}
