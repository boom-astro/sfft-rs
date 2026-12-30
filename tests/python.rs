//! The fits agree with SFFT's Python engine (see data/make.py).

use ndarray::{Array1, Array2, Array3, Axis};
use ndarray_npy::NpzReader;
use skydiff::{Basis, Model, Noise, Regularization, Scaling, Solution};

struct Data(std::cell::RefCell<NpzReader<std::fs::File>>);

impl Data {
    fn open() -> Self {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/python.npz");
        let file = std::fs::File::open(path).unwrap();
        Data(NpzReader::new(file).unwrap().into())
    }

    fn image(&self, name: &str) -> Array2<f64> {
        self.0.borrow_mut().by_name(name).unwrap()
    }

    fn positions(&self) -> Vec<[f64; 2]> {
        let positions = self.image("positions");
        positions.rows().into_iter().map(|p| [p[0], p[1]]).collect()
    }

    fn check(&self, name: &str, solution: &Solution) {
        let kernels: Array3<f64> = self
            .0
            .borrow_mut()
            .by_name(&format!("{name}_kernels"))
            .unwrap();
        for (position, expected) in self.positions().into_iter().zip(kernels.axis_iter(Axis(0))) {
            let kernel = solution.kernel_at(position);
            let worst = largest(&(&kernel - &expected));
            assert!(
                worst < 1e-8,
                "{name}: kernel at {position:?} off by {worst:e}"
            );
            assert!((kernel.sum() - solution.scale_at(position)).abs() < 1e-12);
        }
        let difference = solution
            .subtract(self.image("reference").view(), self.image("science").view())
            .unwrap();
        let worst = largest(&(difference - self.image(&format!("{name}_difference"))));
        assert!(worst < 1e-6, "{name}: difference off by {worst:e}");
    }

    fn check_periodic(&self, name: &str, model: &Model) {
        let (reference, science) = (self.image("reference"), self.image("science"));
        let (variance, correlation) = (self.image("variance"), self.image("correlation"));
        let noise = Noise {
            variance: variance.view(),
            correlation: Some(correlation.view()),
        };
        let solution = model
            .fit_periodic(reference.view(), science.view(), Some(noise))
            .unwrap();
        self.check(name, &solution);
        let errors: Array1<f64> = self
            .0
            .borrow_mut()
            .by_name(&format!("{name}_errors"))
            .unwrap();
        for (position, expected) in self.positions().into_iter().zip(errors) {
            let error = solution.scale_error_at(position).unwrap();
            assert!(
                (error / expected - 1.0).abs() < 1e-7,
                "{name}: {error} {expected}"
            );
        }
    }
}

fn largest(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn polynomial(degree: usize) -> Basis {
    Basis::Polynomial { degree }
}

fn spline() -> Basis {
    Basis::BSpline {
        degree: 2,
        knots: [vec![19.0], vec![17.0, 40.0]],
    }
}

fn model(kernel: Basis, scaling: Scaling, background: Basis) -> Model {
    Model {
        half_width: 2,
        kernel,
        scaling,
        background: Some(background),
        regularization: None,
    }
}

#[test]
fn every_flux_scaling() {
    let data = Data::open();
    for (name, scaling, background) in [
        ("constant", Scaling::Constant, 1),
        ("with_kernel", Scaling::WithKernel, 2),
        ("varying", Scaling::Varying(polynomial(1)), 0),
    ] {
        data.check_periodic(name, &model(polynomial(2), scaling, polynomial(background)));
    }
}

#[test]
fn bsplines() {
    let data = Data::open();
    let background = Basis::BSpline {
        degree: 1,
        knots: [vec![], vec![29.0]],
    };
    data.check_periodic("spline", &model(spline(), Scaling::Constant, background));
    let varying = Scaling::Varying(polynomial(1));
    data.check_periodic("spline_varying", &model(spline(), varying, polynomial(1)));
}

#[test]
fn regularization() {
    let data = Data::open();
    let smooth = Model {
        regularization: Some(Regularization {
            strength: 30.0,
            positions: data.positions(),
            weights: Some(vec![1.0, 2.0, 0.5]),
            ignore_center: true,
        }),
        ..model(polynomial(1), Scaling::Constant, polynomial(1))
    };
    data.check_periodic("smooth", &smooth);
    let varying = Model {
        regularization: Some(Regularization {
            strength: 30.0,
            positions: data.positions(),
            weights: None,
            ignore_center: false,
        }),
        ..model(
            polynomial(2),
            Scaling::Varying(polynomial(1)),
            polynomial(1),
        )
    };
    data.check_periodic("smooth_varying", &varying);
}

#[test]
fn weights() {
    let data = Data::open();
    let (reference, science) = (data.image("reference"), data.image("science"));
    let weights = data.image("weights");
    let mut model = model(polynomial(1), Scaling::Constant, polynomial(1));
    for name in ["weighted", "weighted_smooth"] {
        let solution = model
            .fit(reference.view(), science.view(), weights.view())
            .unwrap();
        data.check(name, &solution);
        model.regularization = Some(Regularization {
            strength: 5.0,
            positions: data.positions(),
            weights: None,
            ignore_center: true,
        });
    }
}
