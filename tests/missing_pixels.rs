//! Pixels without a value, inside sources too, leave the fit exact.

use ndarray::Array2;
use skydiff::{Basis, Model, Scaling, difference, near};

const N: usize = 160;
const HALF_WIDTH: usize = 2;
const SCALE: f64 = 0.96;

/// Repeatable values between 0 and 1.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
}

fn stars(random: &mut Random) -> Array2<f64> {
    let mut image = Array2::zeros((N, N));
    for _ in 0..80 {
        let (y0, x0) = (random.next() * N as f64, random.next() * N as f64);
        let peak = 10f64.powf(1.0 + 2.0 * random.next());
        for ((y, x), v) in image.indexed_iter_mut() {
            let r2 = (y as f64 - y0).powi(2) + (x as f64 - x0).powi(2);
            *v += peak * (-r2 / (2.0 * 1.3f64.powi(2))).exp();
        }
    }
    image
}

/// A kernel that is not symmetric, so that a flipped axis shows.
fn true_kernel() -> Array2<f64> {
    let k = Array2::from_shape_fn((5, 5), |(y, x)| {
        let (y, x) = (y as f64 - 2.2, x as f64 - 1.9);
        (-(y * y + 0.7 * x * x) / 0.8).exp()
    });
    let sum = k.sum();
    k / sum
}

fn convolve(image: &Array2<f64>, kernel: &Array2<f64>) -> Array2<f64> {
    let n = N as isize;
    Array2::from_shape_fn((N, N), |(y, x)| {
        kernel
            .indexed_iter()
            .filter_map(|((a, b), k)| {
                let y = y as isize - a as isize + 2;
                let x = x as isize - b as isize + 2;
                let inside = (0..n).contains(&y) && (0..n).contains(&x);
                inside.then(|| k * image[[y as usize, x as usize]])
            })
            .sum()
    })
}

#[test]
fn missing_pixels_in_sources_leave_the_kernel_exact() {
    let mut random = Random(7);
    let mut reference = stars(&mut random);
    let mut science = SCALE * convolve(&reference, &true_kernel()) + 2.5;
    let fit_pixels = near(reference.mapv(|v| v > 1.0).view(), 3);
    for v in reference.iter_mut() {
        if random.next() < 0.01 || (*v > 200.0 && random.next() < 0.3) {
            *v = f64::NAN;
        }
    }
    for v in science.iter_mut() {
        if random.next() < 0.02 {
            *v = f64::NAN;
        }
    }

    for degree in [0, 2] {
        let model = Model {
            half_width: HALF_WIDTH,
            kernel: Basis::Polynomial { degree },
            scaling: Scaling::Constant,
            background: Some(Basis::Polynomial { degree: 1 }),
            regularization: None,
        };
        let d = difference(&model, reference.view(), science.view(), fit_pixels.view()).unwrap();
        let position = [30.0, 100.0];
        assert!((d.solution.scale_at(position) - SCALE).abs() < 1e-8);
        assert!((d.solution.background_at(position) - 2.5).abs() < 1e-7);
        let kernel = d.solution.kernel_at(position) / SCALE;
        assert!((kernel - true_kernel()).iter().all(|e| e.abs() < 1e-8));

        let touched = near(reference.mapv(f64::is_nan).view(), HALF_WIDTH);
        let mut checked = 0;
        for ((p, value), touched) in d.image.indexed_iter().zip(&touched) {
            let edge = [p.0, p.1]
                .iter()
                .any(|i| *i < HALF_WIDTH || i + HALF_WIDTH >= N);
            let missing = reference[p].is_nan() || science[p].is_nan() || edge;
            assert_eq!(value.is_nan(), missing);
            if !missing && !touched {
                assert!(value.abs() < 1e-5, "{value} at {p:?}");
                checked += 1;
            }
        }
        assert!(checked > N * N / 2);
        assert!(d.fitted > 1000 && d.fitted < fit_pixels.iter().filter(|f| **f).count());
    }
}

#[test]
fn an_empty_reference_or_mask_is_refused() {
    let model = Model {
        half_width: 1,
        kernel: Basis::Polynomial { degree: 0 },
        scaling: Scaling::Constant,
        background: Some(Basis::Polynomial { degree: 0 }),
        regularization: None,
    };
    let image = Array2::from_shape_fn((32, 32), |(y, x)| ((y * 5 + x * 3) % 7) as f64);
    let (all, none) = (
        Array2::from_elem((32, 32), true),
        Array2::from_elem((32, 32), false),
    );
    let empty = Array2::zeros((32, 32));
    assert!(difference(&model, empty.view(), image.view(), all.view()).is_err());
    assert!(difference(&model, image.view(), image.view(), none.view()).is_err());
}
