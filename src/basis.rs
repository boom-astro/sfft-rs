use crate::Error;

/// A family of smooth functions over the image.
#[derive(Debug, Clone, PartialEq)]
pub enum Basis {
    /// Polynomials in x and y of total degree up to `degree`.
    Polynomial { degree: usize },
    /// Products of B-splines in y and x, with internal knots at the given
    /// pixel positions along each axis (`[y, x]`).
    BSpline { degree: usize, knots: [Vec<f64>; 2] },
}

impl Basis {
    pub fn n_terms(&self) -> usize {
        match self {
            Basis::Polynomial { degree } => (degree + 1) * (degree + 2) / 2,
            Basis::BSpline { degree, knots } => {
                (knots[0].len() + degree + 1) * (knots[1].len() + degree + 1)
            }
        }
    }

    pub(crate) fn check(&self, shape: [usize; 2]) -> Result<(), Error> {
        let Basis::BSpline { degree, knots } = self else {
            return Ok(());
        };
        for (axis, knots) in knots.iter().enumerate() {
            let inside = |k: &f64| *k > -0.5 && *k < shape[axis] as f64 - 0.5;
            if !knots.iter().all(inside) || !knots.is_sorted() {
                return Err(Error::Model(format!(
                    "B-spline knots {knots:?} must be sorted and inside the image"
                )));
            }
            if *degree == 0 && !knots.is_empty() {
                return Err(Error::Model(
                    "a B-spline of degree 0 with knots is discontinuous".into(),
                ));
            }
        }
        Ok(())
    }

    /// The indices along y and x of the 1D functions whose product is each term.
    pub(crate) fn pairs(&self) -> Vec<(usize, usize)> {
        match self {
            Basis::Polynomial { degree } => (0..=*degree)
                .flat_map(|i| (0..=degree - i).map(move |j| (i, j)))
                .collect(),
            Basis::BSpline { degree, knots } => {
                let n1 = knots[1].len() + degree + 1;
                (0..knots[0].len() + degree + 1)
                    .flat_map(|i| (0..n1).map(move |j| (i, j)))
                    .collect()
            }
        }
    }

    /// The 1D functions along `axis` (of `n` pixels) at `position`.
    pub(crate) fn along(&self, axis: usize, n: usize, position: f64) -> Vec<f64> {
        match self {
            // Legendre polynomials span the same space as powers of x and keep
            // the linear system well conditioned.
            Basis::Polynomial { degree } => {
                let u = 2.0 * (position + 0.5) / n as f64 - 1.0;
                let mut p = vec![1.0, u];
                for k in 1..*degree {
                    let k_ = k as f64;
                    p.push(((2.0 * k_ + 1.0) * u * p[k] - k_ * p[k - 1]) / (k_ + 1.0));
                }
                p.truncate(degree + 1);
                p
            }
            Basis::BSpline { degree, knots } => bspline(*degree, &knots[axis], n, position),
        }
    }

    /// Every term at one position.
    pub(crate) fn at(&self, shape: [usize; 2], position: [f64; 2]) -> Vec<f64> {
        let u = self.along(0, shape[0], position[0]);
        let v = self.along(1, shape[1], position[1]);
        self.pairs().iter().map(|&(i, j)| u[i] * v[j]).collect()
    }

    /// Every term over the image, as its factors along y and x.
    pub(crate) fn terms(&self, shape: [usize; 2]) -> Vec<Term> {
        let table = |axis: usize| -> Vec<Vec<f64>> {
            (0..shape[axis])
                .map(|i| self.along(axis, shape[axis], i as f64))
                .collect()
        };
        let (u, v) = (table(0), table(1));
        self.pairs()
            .iter()
            .map(|&(i, j)| Term {
                y: u.iter().map(|t| t[i]).collect(),
                x: v.iter().map(|t| t[j]).collect(),
            })
            .collect()
    }
}

/// A function over the image that is a product of a function of y and one of x.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Term {
    pub y: Vec<f64>,
    pub x: Vec<f64>,
}

/// The B-splines of `degree` at `position` (Cox-de Boor recursion), on knots
/// clamped to the edges of the first and last pixels.
fn bspline(degree: usize, internal: &[f64], n: usize, position: f64) -> Vec<f64> {
    let (low, high) = (-0.5, n as f64 - 0.5);
    let position = position.clamp(low, high);
    let mut knots = vec![low; degree + 1];
    knots.extend_from_slice(internal);
    knots.extend(std::iter::repeat_n(high, degree + 1));

    let n_terms = internal.len() + degree + 1;
    let interval = (degree..n_terms)
        .rfind(|&i| knots[i] <= position && knots[i] < knots[i + 1])
        .unwrap_or(degree);
    let mut b = vec![0.0; n_terms + degree];
    b[interval] = 1.0;
    for d in 1..=degree {
        for i in 0..n_terms + degree - d {
            let part = |num: f64, den: f64, value: f64| {
                if den > 0.0 { num / den * value } else { 0.0 }
            };
            b[i] = part(position - knots[i], knots[i + d] - knots[i], b[i])
                + part(
                    knots[i + d + 1] - position,
                    knots[i + d + 1] - knots[i + 1],
                    b[i + 1],
                );
        }
    }
    b.truncate(n_terms);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bsplines_sum_to_one_up_to_the_image_edges() {
        for position in [-0.5, 0.0, 9.9, 10.0, 24.3, 49.0, 49.5] {
            let b = bspline(3, &[10.0, 24.3], 50, position);
            assert_eq!(b.len(), 6);
            assert!(
                (b.iter().sum::<f64>() - 1.0).abs() < 1e-14,
                "{position}: {b:?}"
            );
        }
    }

    #[test]
    fn polynomial_terms_are_legendre_products() {
        let basis = Basis::Polynomial { degree: 2 };
        assert_eq!(basis.pairs().len(), basis.n_terms());
        let (u, v) = (0.5, -0.25);
        let position = [(u + 1.0) * 20.0 - 0.5, (v + 1.0) * 10.0 - 0.5];
        let expected = [1.0, v, 1.5 * v * v - 0.5, u, u * v, 1.5 * u * u - 0.5];
        for (a, b) in basis.at([40, 20], position).iter().zip(expected) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn knots_outside_the_image_are_refused() {
        let basis = Basis::BSpline {
            degree: 2,
            knots: [vec![10.0], vec![80.0]],
        };
        assert!(basis.check([64, 64]).is_err());
    }
}
