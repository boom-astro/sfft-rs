# sfft-rs

Image subtraction in Fourier space with the Saccadic Fast Fourier Transform (SFFT) algorithm of [Hu et al. (2022)](https://doi.org/10.3847/1538-4357/ac7394), in Rust. It is a port of [SFFT](https://github.com/thomasvrussell/sfft), the authors' Python package.

A reference image is convolved with a kernel that varies over the field, so that it matches a science image, and is subtracted from it. The kernel, the flux scale and the background difference are fitted together by linear least squares.

## What works

- The fit and the subtraction on CPUs. Kernel, flux scale and background each vary as a polynomial or a B-spline; the flux scale can also be constant or follow the kernel.
- Per-pixel weights. Masked and missing pixels stay out of the fit, instead of entering it as zeros.
- A penalty on rough kernels, and the error of the flux scale for given noise.

Still to come: aligning images, removing the noise correlation that the subtraction leaves, choosing the pixels to fit, and reading FITS files.

## Use

```rust
use sfft::{Basis, Model, Scaling, difference};

let model = Model {
    half_width: 4,
    kernel: Basis::Polynomial { degree: 2 },
    scaling: Scaling::Constant,
    background: Basis::Polynomial { degree: 2 },
    regularization: None,
};
// Images are [y, x] arrays on the same pixels, NaN where they have no value;
// `fit_pixels` is true around the sources to match.
let d = difference(&model, reference.view(), science.view(), fit_pixels.view())?;
println!("flux scale {}", d.solution.scale_at([512.0, 512.0]));
```

`examples/subtract.rs` does the same for images in `.npy` files.

## Tests

`cargo test` compares the fits with the answers of SFFT's own Python engine, stored in `tests/data`.

## Citation and license

Please cite Hu et al. 2022, ApJ, 936, 157, for the algorithm. MIT license; SFFT is copyright its author under the same license.
