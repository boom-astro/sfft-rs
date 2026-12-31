use std::cell::LazyCell;

use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::fourier::fast_size;
use crate::model::{Penalty, Unknown};
use crate::system::{
    Factor, System, WeightedNormal, conjugate_gradients, multiply, symmetric_product,
};
use crate::wide::with_avx2;
use crate::{Error, Model, Pixel};

/// The noise of the science image, from which the flux scale gets its error.
#[derive(Debug, Clone, Copy)]
pub struct Noise<'a> {
    pub variance: ArrayView2<'a, f64>,
    /// The correlation between pixels against their separation, with zero
    /// separation at the centre of an array of odd sides; `None` for noise that
    /// is independent from pixel to pixel.
    pub correlation: Option<ArrayView2<'a, f64>>,
}

/// A fitted model.
#[derive(Debug, Clone)]
pub struct Solution {
    model: Model,
    shape: [usize; 2],
    grid: [usize; 2],
    pub(crate) unknowns: Vec<f64>,
    scale_covariance: Option<Array2<f64>>,
    iterations: usize,
}

impl Solution {
    /// That a reference looks like the science image as it is.
    pub(crate) fn unchanged(model: &Model, shape: [usize; 2]) -> Solution {
        let order = model.unknowns();
        let mut unknowns = vec![0.0; order.len()];
        unknowns[order.n_pixels()] = 1.0;
        Solution {
            model: model.clone(),
            shape,
            grid: shape.map(|n| fast_size(n + 2 * model.half_width)),
            unknowns,
            scale_covariance: None,
            iterations: 0,
        }
    }
}

impl Model {
    /// Fits the model over the pixels of nonzero weight, by weighted least
    /// squares.
    ///
    /// Every reference pixel within the kernel's half-width of such a pixel
    /// enters the fit and must hold a good value; outside the image the
    /// reference counts as zero. [`difference`](crate::difference) sees to both.
    pub fn fit<P: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        weights: ArrayView2<f64>,
    ) -> Result<Solution, Error> {
        self.fit_with_noise(reference, science, weights, None)
    }

    /// [`fit`](Self::fit), with the error of the flux scale.
    pub fn fit_with_noise<P: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        weights: ArrayView2<f64>,
        noise: Option<Noise>,
    ) -> Result<Solution, Error> {
        self.fit_from_sample(reference, science, weights, noise, None)
    }

    /// `pixels` limits the pixels behind the matrix that starts the fit; the
    /// result does not depend on it.
    pub(crate) fn fit_from_sample<P: Pixel, W: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        weights: ArrayView2<W>,
        noise: Option<Noise>,
        pixels: Option<usize>,
    ) -> Result<Solution, Error> {
        let shape = self.check_images(reference, science, noise)?;
        check_shape("the weight image", weights, reference.dim())?;
        let total: f64 = weights.iter().map(|w| w.value()).sum();
        if weights.iter().any(|w| w.value() < 0.0) || !total.is_finite() || total == 0.0 {
            return Err(Error::Weights);
        }
        let grid = shape.map(|n| fast_size(n + 2 * self.half_width));
        let system = System::new(self, shape, grid);
        let penalty = self.penalty(shape);

        let normal = system.weighted_normal(
            reference,
            science,
            weights,
            pixels.unwrap_or_else(|| system.affordable_pixels()),
        );
        let matrix = normalized(normal.matrix, total, penalty.as_ref(), &system);
        let near = Factor::new(matrix.clone(), system.unknowns.len())?;
        let planes = LazyCell::new(|| system.planes(reference));
        let apply = |x: &[f64]| {
            if normal.exact && near.steady {
                return symmetric_product(&matrix, x);
            }
            let model = system.evaluate(&planes, x);
            let mut out = system.project(&planes, multiply(model.view(), weights).view());
            out.iter_mut().for_each(|v| *v /= total);
            if let Some(penalty) = &penalty {
                out.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out += (0..system.unknowns.len())
                        .map(|j| penalty.entry(i, j) * x[j])
                        .sum::<f64>();
                });
            }
            out
        };
        let mut b = if normal.exact {
            normal.right
        } else {
            system.project(&planes, multiply(science, weights).view())
        };
        b.iter_mut().for_each(|v| *v /= total);
        let (unknowns, iterations) = conjugate_gradients(apply, &near, &b)?;
        let scale_covariance = noise
            .map(|noise| {
                self.scale_covariance(&system, noise, |unit| {
                    let (x, _) = conjugate_gradients(apply, &near, unit)?;
                    let response = system.evaluate(&planes, &x);
                    Ok(multiply(response.view(), weights) / total)
                })
            })
            .transpose()?;
        self.solution(shape, grid, unknowns, scale_covariance, iterations)
    }

    /// The solution from the sums over all `total` pixels of the fit; `None` when
    /// they are so close to singular that their rounding errors matter.
    pub(crate) fn fit_sums(
        &self,
        system: &System,
        shape: [usize; 2],
        sums: WeightedNormal,
        total: f64,
    ) -> Result<Option<Solution>, Error> {
        let matrix = normalized(sums.matrix, total, self.penalty(shape).as_ref(), system);
        let near = Factor::new(matrix.clone(), system.unknowns.len())?;
        if !near.steady {
            return Ok(None);
        }
        let b: Vec<f64> = sums.right.iter().map(|v| v / total).collect();
        let (x, iterations) = conjugate_gradients(|x| symmetric_product(&matrix, x), &near, &b)?;
        let grid = shape.map(|n| fast_size(n + 2 * self.half_width));
        self.solution(shape, grid, x, None, iterations).map(Some)
    }

    /// Fits the model over every pixel of images that wrap around at their
    /// edges, as SFFT does. The pixels that should not count are set to zero in
    /// both images beforehand; a zeroed pixel inside a source biases the fit.
    pub fn fit_periodic<P: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        noise: Option<Noise>,
    ) -> Result<Solution, Error> {
        let shape = self.check_images(reference, science, noise)?;
        let system = System::new(self, shape, shape);
        let planes = system.planes(reference);
        let total = reference.len() as f64;
        let penalty = self.penalty(shape);
        let matrix = normalized(system.normal(&planes), total, penalty.as_ref(), &system);
        let factor = Factor::new(matrix, system.unknowns.len())?;
        let mut b = system.project(&planes, science);
        b.iter_mut().for_each(|v| *v /= total);
        let scale_covariance = noise
            .map(|noise| {
                self.scale_covariance(&system, noise, |unit| {
                    Ok(system.evaluate(&planes, &factor.solve(unit)) / total)
                })
            })
            .transpose()?;
        self.solution(shape, shape, factor.solve(&b), scale_covariance, 0)
    }

    fn check_images<P: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
        noise: Option<Noise>,
    ) -> Result<[usize; 2], Error> {
        let shape = [reference.nrows(), reference.ncols()];
        self.check(shape)?;
        check_image("the reference image", reference, reference.dim())?;
        check_image("the science image", science, reference.dim())?;
        if let Some(noise) = noise {
            check_image("the variance image", noise.variance, reference.dim())?;
            if let Some(c) = noise.correlation
                && (c.nrows() % 2 == 0 || c.ncols() % 2 == 0)
            {
                return Err(Error::Model("the noise correlation needs odd sides".into()));
            }
        }
        Ok(shape)
    }

    fn penalty(&self, shape: [usize; 2]) -> Option<Penalty> {
        self.regularization
            .as_ref()
            .map(|r| Penalty::new(self, r, shape))
    }

    /// `response` gives, for a unit vector of the system, the change of its
    /// solution with each science pixel.
    fn scale_covariance(
        &self,
        system: &System,
        noise: Noise,
        response: impl Fn(&[f64]) -> Result<Array2<f64>, Error>,
    ) -> Result<Array2<f64>, Error> {
        let first = system.unknowns.n_pixels();
        let n = system.unknowns.scaling;
        let noise_images: Vec<Array2<f64>> = (0..n)
            .map(|term| {
                let mut unit = vec![0.0; system.unknowns.len()];
                unit[first + term] = 1.0;
                let mut image = response(&unit)?;
                Zip::from(&mut image)
                    .and(noise.variance)
                    .par_for_each(|g, v| *g *= v.max(0.0).sqrt());
                Ok(image)
            })
            .collect::<Result<_, Error>>()?;
        let independent = Array2::ones((1, 1));
        let correlation = noise.correlation.unwrap_or(independent.view());
        Ok(Array2::from_shape_fn((n, n), |(i, j)| {
            correlated_sum(&noise_images[i], &noise_images[j], correlation)
        }))
    }

    fn solution(
        &self,
        shape: [usize; 2],
        grid: [usize; 2],
        unknowns: Vec<f64>,
        scale_covariance: Option<Array2<f64>>,
        iterations: usize,
    ) -> Result<Solution, Error> {
        if unknowns.iter().any(|x| !x.is_finite()) {
            return Err(Error::Singular);
        }
        Ok(Solution {
            model: self.clone(),
            shape,
            grid,
            unknowns,
            scale_covariance,
            iterations,
        })
    }
}

/// The matrix of the mean squared residual plus the penalty, from sums over the
/// pixels.
fn normalized(
    mut matrix: Vec<f64>,
    total: f64,
    penalty: Option<&Penalty>,
    system: &System,
) -> Vec<f64> {
    let n = system.unknowns.len();
    matrix
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(j, column)| {
            for (i, value) in column.iter_mut().enumerate().skip(j) {
                *value = *value / total + penalty.map_or(0.0, |p| p.entry(i, j));
            }
        });
    matrix
}

/// `sum_x sum_d c(d) a(x) b(x + d)`, over separations `d` around the centre of
/// `c`.
fn correlated_sum(a: &Array2<f64>, b: &Array2<f64>, c: ArrayView2<f64>) -> f64 {
    let (my, mx) = (c.nrows() / 2, c.ncols() / 2);
    let (ny, nx) = a.dim();
    a.axis_iter(Axis(0))
        .into_par_iter()
        .enumerate()
        .map(|(y, a)| {
            let mut sum = 0.0;
            for ((dy, dx), c) in c.indexed_iter() {
                let y = y + dy;
                if y < my || y - my >= ny || *c == 0.0 {
                    continue;
                }
                let b = b.row(y - my);
                let range = mx.saturating_sub(dx)..nx.min((nx + mx).saturating_sub(dx));
                sum += c * range.map(|x| a[x] * b[x + dx - mx]).sum::<f64>();
            }
            sum
        })
        .sum()
}

fn check_shape<P: Pixel>(
    what: &'static str,
    image: ArrayView2<P>,
    expected: (usize, usize),
) -> Result<(), Error> {
    if image.dim() != expected {
        return Err(Error::Shape {
            what,
            found: image.dim(),
            expected,
        });
    }
    Ok(())
}

fn check_image<P: Pixel>(
    what: &'static str,
    image: ArrayView2<P>,
    expected: (usize, usize),
) -> Result<(), Error> {
    check_shape(what, image, expected)?;
    if !is_finite(image) {
        return Err(Error::NotFinite(what));
    }
    Ok(())
}

fn is_finite<P: Pixel>(image: ArrayView2<P>) -> bool {
    match image.as_slice() {
        Some(slice) => slice.par_chunks(16384).all(slice_is_finite),
        None => image
            .iter()
            .fold(true, |finite, v| finite & v.value().is_finite()),
    }
}

with_avx2! {
fn slice_is_finite[P: Pixel](slice: &[P]) -> bool {
    // To the end, because stopping early takes looking at one pixel at a time.
    slice.iter().fold(true, |finite, v| finite & v.value().is_finite())
}
}

impl Solution {
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Iterations of the weighted fit; zero for a fit solved directly.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// [`subtract`](Self::subtract) reusing an already constructed [`System`] on
    /// images already verified to be finite.
    pub(crate) fn subtract_with_system<P: Pixel>(
        &self,
        system: &System,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
    ) -> Array2<P> {
        let mut out = if system.is_small() {
            system.evaluate_directly(reference, &self.unknowns)
        } else {
            let planes = system.planes(reference);
            system.evaluate(&planes, &self.unknowns).mapv(P::from_value)
        };
        Zip::from(&mut out)
            .and(science)
            .par_for_each(|out, s| *out = P::from_value(s.value() - out.value()));
        out
    }

    /// The science image minus the matched reference and the background.
    pub fn subtract<P: Pixel>(
        &self,
        reference: ArrayView2<P>,
        science: ArrayView2<P>,
    ) -> Result<Array2<P>, Error> {
        let expected = (self.shape[0], self.shape[1]);
        check_image("the science image", science, expected)?;
        let mut out = self.matched(reference)?;
        Zip::from(&mut out)
            .and(science)
            .par_for_each(|out, s| *out = P::from_value(s.value() - out.value()));
        Ok(out)
    }

    /// The reference as the model expects it in the science image: convolved,
    /// scaled, and with the background difference added.
    pub fn matched<P: Pixel>(&self, reference: ArrayView2<P>) -> Result<Array2<P>, Error> {
        let expected = (self.shape[0], self.shape[1]);
        check_image("the reference image", reference, expected)?;
        let system = System::new(&self.model, self.shape, self.grid);
        if system.is_small() {
            return Ok(system.evaluate_directly(reference, &self.unknowns));
        }
        let planes = system.planes(reference);
        Ok(system.evaluate(&planes, &self.unknowns).mapv(P::from_value))
    }

    /// The kernel at a position; it sums to the flux scale there.
    pub fn kernel_at(&self, position: [f64; 2]) -> Array2<f64> {
        let unknowns = self.model.unknowns();
        let terms = self.model.kernel.at(self.shape, position);
        let side = unknowns.side;
        let mut kernel = Array2::zeros((side, side));
        for (i, value) in self.unknowns.iter().enumerate() {
            let Unknown::Pixel { term, pixel } = unknowns.get(i) else {
                break;
            };
            kernel[[pixel / side, pixel % side]] += terms[term] * value;
        }
        kernel[[side / 2, side / 2]] = self.scale_at(position) - kernel.sum();
        kernel
    }

    /// The flux scale at a position: science counts per reference count.
    pub fn scale_at(&self, position: [f64; 2]) -> f64 {
        let first = self.model.unknowns().n_pixels();
        let terms = self.model.scaling_basis().at(self.shape, position);
        terms
            .iter()
            .zip(&self.unknowns[first..])
            .map(|(t, x)| t * x)
            .sum()
    }

    /// The error of the flux scale at a position, for a fit given the noise.
    pub fn scale_error_at(&self, position: [f64; 2]) -> Option<f64> {
        let covariance = self.scale_covariance.as_ref()?;
        let terms = self.model.scaling_basis().at(self.shape, position);
        let variance: f64 = covariance
            .indexed_iter()
            .map(|((i, j), c)| terms[i] * c * terms[j])
            .sum();
        Some(variance.sqrt())
    }

    /// The background difference at a position.
    pub fn background_at(&self, position: [f64; 2]) -> f64 {
        let Some(background) = &self.model.background else {
            return 0.0;
        };
        let terms = background.at(self.shape, position);
        let first = self.unknowns.len() - terms.len();
        terms
            .iter()
            .zip(&self.unknowns[first..])
            .map(|(t, x)| t * x)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Basis, Scaling};

    #[test]
    fn a_fit_started_from_a_sample_ends_at_the_same_solution() {
        let n = 200;
        let mut state = 5u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(state >> 8) / f64::from(1u32 << 24)
        };
        // Noise, and stars of very different brightness.
        let mut reference = Array2::from_shape_fn((n, n), |_| random() - 0.5);
        for _ in 0..40 {
            let (y0, x0) = (random() * n as f64, random() * n as f64);
            let peak = 10f64.powf(4.0 * random());
            for ((y, x), v) in reference.indexed_iter_mut() {
                let r2 = (y as f64 - y0).powi(2) + (x as f64 - x0).powi(2);
                *v += peak * (-r2 / 3.0).exp();
            }
        }
        let science = Array2::from_shape_fn((n, n), |(y, x)| {
            0.7 * reference[[y, x]] + 0.2 * reference[[y, x.max(1) - 1]] + random()
        });
        let weights = Array2::from_shape_fn((n, n), |_| (random() * 1.2 - 0.2).max(0.0));
        let knots = [vec![90.0], vec![60.0, 130.0]];
        for kernel in [
            Basis::Polynomial { degree: 2 },
            Basis::BSpline { degree: 1, knots },
        ] {
            let model = Model {
                half_width: 2,
                kernel,
                scaling: Scaling::Constant,
                background: Some(Basis::Polynomial { degree: 1 }),
                regularization: None,
            };
            let fit = |pixels| {
                model
                    .fit_from_sample(
                        reference.view(),
                        science.view(),
                        weights.view(),
                        None,
                        Some(pixels),
                    )
                    .unwrap()
            };
            let (all, sampled) = (fit(n * n), fit(20 * model.unknowns().len()));
            assert!(all.iterations() <= 1);
            assert!(
                (2..40).contains(&sampled.iterations()),
                "{}",
                sampled.iterations()
            );
            for position in [[20.0, 20.0], [100.0, 180.0]] {
                let change = all.kernel_at(position) - sampled.kernel_at(position);
                assert!(change.iter().all(|c| c.abs() < 1e-8));
            }
        }
    }
}
