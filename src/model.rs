use ndarray::Array2;

use crate::{Basis, Error};

/// How the flux scale (the kernel's sum) varies over the image.
#[derive(Debug, Clone, PartialEq)]
pub enum Scaling {
    /// One value for the whole image.
    Constant,
    /// The same variation as the kernel's shape.
    WithKernel,
    /// A variation of its own.
    Varying(Basis),
}

/// A penalty on the roughness of the kernel, which steadies fits with many
/// free pixels per kernel.
///
/// The fit minimizes the weighted mean squared residual plus `2 * strength`
/// times the mean over `positions` of the kernel's summed squared Laplacian.
#[derive(Debug, Clone, PartialEq)]
pub struct Regularization {
    pub strength: f64,
    /// Where the kernel is evaluated, `[y, x]` in pixels.
    pub positions: Vec<[f64; 2]>,
    /// Relative weights of the positions; equal when `None`.
    pub weights: Option<Vec<f64>>,
    /// Leaves the kernel's central pixel, which is sharp by nature, out of the
    /// penalty.
    pub ignore_center: bool,
}

/// What is fitted: a kernel of `2 * half_width + 1` pixels a side, its flux
/// scale, and the background difference.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub half_width: usize,
    pub kernel: Basis,
    pub scaling: Scaling,
    /// `None` when the images have no background left. A fit to sources alone
    /// cannot tell a background from the wings of their PSFs.
    pub background: Option<Basis>,
    pub regularization: Option<Regularization>,
}

impl Model {
    pub(crate) fn check(&self, shape: [usize; 2]) -> Result<(), Error> {
        if self.half_width == 0 || shape.iter().any(|&n| n < 4 * self.half_width + 1) {
            return Err(Error::Model(format!(
                "an image of {shape:?} pixels does not suit a kernel half-width of {}",
                self.half_width
            )));
        }
        self.kernel.check(shape)?;
        self.scaling_basis().check(shape)?;
        if let Some(background) = &self.background {
            background.check(shape)?;
        }
        let Some(r) = &self.regularization else {
            return Ok(());
        };
        let weights_match = match &r.weights {
            Some(w) => {
                w.len() == r.positions.len()
                    && w.iter().all(|w| *w >= 0.0)
                    && w.iter().sum::<f64>() > 0.0
            }
            None => true,
        };
        if r.positions.is_empty() || !weights_match || r.strength.is_nan() || r.strength <= 0.0 {
            return Err(Error::Model(
                "regularization needs a positive strength, positions, and one weight per position"
                    .into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn scaling_basis(&self) -> Basis {
        match &self.scaling {
            Scaling::Constant => Basis::Polynomial { degree: 0 },
            Scaling::WithKernel => self.kernel.clone(),
            Scaling::Varying(basis) => basis.clone(),
        }
    }

    pub(crate) fn unknowns(&self) -> Unknowns {
        let side = 2 * self.half_width + 1;
        Unknowns {
            side,
            kernel: self.kernel.n_terms(),
            scaling: self.scaling_basis().n_terms(),
            background: self.background.as_ref().map_or(0, Basis::n_terms),
        }
    }
}

/// One unknown of the linear system.
///
/// The kernel at a position has a free value in every pixel but the central
/// one, which takes the flux scale minus the sum of the others. The flux scale
/// is therefore fitted directly, whatever its variation over the image.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Unknown {
    /// A pixel of the kernel (its index in the kernel, row by row) times a
    /// kernel term.
    Pixel {
        term: usize,
        pixel: usize,
    },
    Scale {
        term: usize,
    },
    Background {
        term: usize,
    },
}

/// The order of the unknowns: kernel pixels term by term, then the flux scale,
/// then the background.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Unknowns {
    pub side: usize,
    pub kernel: usize,
    pub scaling: usize,
    pub background: usize,
}

impl Unknowns {
    pub fn center(&self) -> usize {
        self.side * self.side / 2
    }

    pub fn n_pixels(&self) -> usize {
        self.kernel * (self.side * self.side - 1)
    }

    pub fn len(&self) -> usize {
        self.n_pixels() + self.scaling + self.background
    }

    pub fn get(&self, i: usize) -> Unknown {
        let free = self.side * self.side - 1;
        if i < self.n_pixels() {
            let (term, pixel) = (i / free, i % free);
            let pixel = pixel + usize::from(pixel >= self.center());
            Unknown::Pixel { term, pixel }
        } else if i < self.n_pixels() + self.scaling {
            Unknown::Scale {
                term: i - self.n_pixels(),
            }
        } else {
            Unknown::Background {
                term: i - self.n_pixels() - self.scaling,
            }
        }
    }
}

/// The penalty as a quadratic form in the unknowns.
pub(crate) struct Penalty {
    unknowns: Unknowns,
    kernel: Array2<f64>,
    mixed: Array2<f64>,
    scaling: Array2<f64>,
    roughness: Array2<f64>,
}

impl Penalty {
    pub fn new(model: &Model, r: &Regularization, shape: [usize; 2]) -> Self {
        let unknowns = model.unknowns();
        let equal = vec![1.0; r.positions.len()];
        let weights = r.weights.as_ref().unwrap_or(&equal);
        let total: f64 = weights.iter().sum();
        let scaling_basis = model.scaling_basis();
        let mut kernel = Array2::zeros((unknowns.kernel, unknowns.kernel));
        let mut mixed = Array2::zeros((unknowns.kernel, unknowns.scaling));
        let mut scaling = Array2::zeros((unknowns.scaling, unknowns.scaling));
        let add = |out: &mut Array2<f64>, a: &[f64], b: &[f64], w: f64| {
            for ((i, j), out) in out.indexed_iter_mut() {
                *out += w * a[i] * b[j];
            }
        };
        for (position, w) in r.positions.iter().zip(weights) {
            let k = model.kernel.at(shape, *position);
            let s = scaling_basis.at(shape, *position);
            let w = r.strength * w / total;
            add(&mut kernel, &k, &k, w);
            add(&mut mixed, &k, &s, w);
            add(&mut scaling, &s, &s, w);
        }
        Penalty {
            unknowns,
            kernel,
            mixed,
            scaling,
            roughness: roughness(unknowns.side, r.ignore_center),
        }
    }

    pub fn entry(&self, i: usize, j: usize) -> f64 {
        use Unknown::*;
        let c = self.unknowns.center();
        match (self.unknowns.get(i), self.unknowns.get(j)) {
            (Pixel { term: k, pixel: a }, Pixel { term: l, pixel: b }) => {
                self.kernel[[k, l]] * self.roughness[[a, b]]
            }
            (Pixel { term, pixel }, Scale { term: s })
            | (Scale { term: s }, Pixel { term, pixel }) => {
                self.mixed[[term, s]] * self.roughness[[pixel, c]]
            }
            (Scale { term: s }, Scale { term: t }) => self.scaling[[s, t]] * self.roughness[[c, c]],
            _ => 0.0,
        }
    }
}

/// Twice the summed squared Laplacian of a kernel, as a quadratic form in its
/// free pixels and its sum (which takes the place of the central pixel).
fn roughness(side: usize, ignore_center: bool) -> Array2<f64> {
    let n = side * side;
    let c = n / 2;
    let mut laplacian = Array2::<f64>::zeros((n, n));
    for y in 0..side {
        for x in 0..side {
            let i = y * side + x;
            let mut neighbors = Vec::with_capacity(4);
            if y > 0 {
                neighbors.push(i - side);
            }
            if y + 1 < side {
                neighbors.push(i + side);
            }
            if x > 0 {
                neighbors.push(i - 1);
            }
            if x + 1 < side {
                neighbors.push(i + 1);
            }
            if ignore_center && (i == c || neighbors.contains(&c)) {
                continue;
            }
            laplacian[[i, i]] = neighbors.len() as f64;
            for j in neighbors {
                laplacian[[i, j]] = -1.0;
            }
        }
    }
    // A free pixel adds to its own value and takes the same from the centre.
    let central = laplacian.column(c).to_owned();
    for (i, mut column) in laplacian.columns_mut().into_iter().enumerate() {
        if i != c {
            column -= &central;
        }
    }
    2.0 * laplacian.t().dot(&laplacian)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknowns_skip_the_central_pixel() {
        let u = Unknowns {
            side: 3,
            kernel: 2,
            scaling: 1,
            background: 1,
        };
        assert_eq!(u.len(), 18);
        assert!(matches!(u.get(4), Unknown::Pixel { term: 0, pixel: 5 }));
        assert!(matches!(u.get(8), Unknown::Pixel { term: 1, pixel: 0 }));
        assert!(matches!(u.get(16), Unknown::Scale { term: 0 }));
        assert!(matches!(u.get(17), Unknown::Background { term: 0 }));
    }

    #[test]
    fn a_flat_kernel_is_not_rough() {
        // Every pixel at 1 on a 3 x 3 kernel: the sum is 9.
        let mut kernel = ndarray::Array1::from_elem(9, 1.0);
        kernel[4] = 9.0;
        assert!(kernel.dot(&roughness(3, false).dot(&kernel)).abs() < 1e-12);
        // A lone central pixel: Laplacian 4 there and -1 in four neighbours.
        let mut kernel = ndarray::Array1::zeros(9);
        kernel[4] = 1.0;
        assert!((kernel.dot(&roughness(3, false).dot(&kernel)) - 40.0).abs() < 1e-12);
        assert_eq!(kernel.dot(&roughness(3, true).dot(&kernel)), 0.0);
    }
}
