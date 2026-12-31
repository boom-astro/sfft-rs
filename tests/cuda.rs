//! The GPU's differences against the CPU's, on simulated images. Without a GPU
//! these tests pass and say that they checked nothing.
#![cfg(feature = "cuda")]

use ndarray::{Array2, ArrayView2, s};
use skydiff::cuda::{Gpu, device_count};
use skydiff::{
    Basis, Changes, Exposure, Interpolation, Mapping, Model, PairDifference, Scaling, near,
    subtract_pair,
};

/// Repeatable noise, by xorshift and Box and Muller's transform.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// A Gaussian PSF of unit flux.
fn star(offset: [f64; 2], sigma: f64) -> f64 {
    let r2 = offset[0].powi(2) + offset[1].powi(2);
    (-r2 / 2.0 / sigma.powi(2)).exp() / std::f64::consts::TAU / sigma.powi(2)
}

struct Image {
    pixels: Array2<f32>,
    variance: Array2<f32>,
    sources: Array2<bool>,
    psf: Array2<f64>,
    sigma: f64,
}

impl Image {
    fn new(shape: (usize, usize), stars: &[([f64; 2], f64)], width: f64, sigma: f64) -> Image {
        let mut random = Random(shape.0 as u64 * 7919 + (width * 1e6) as u64);
        let mut clean = Array2::<f64>::zeros(shape);
        for &([y0, x0], flux) in stars {
            let range = |c: f64, n: usize| {
                let c = c.max(0.0) as usize;
                c.saturating_sub(14)..(c + 15).min(n)
            };
            for y in range(y0, shape.0) {
                for x in range(x0, shape.1) {
                    clean[[y, x]] += flux * star([y as f64 - y0, x as f64 - x0], width);
                }
            }
        }
        let variance = clean.mapv(|v| sigma * sigma + 0.02 * v);
        let mut pixels = &clean + &variance.mapv(|v| v.sqrt() * random.normal());
        let mut variance = variance.mapv(|v| v as f32);
        for _ in 0..shape.0 * shape.1 / 200 {
            let at = [shape.0, shape.1].map(|n| (random.uniform() * n as f64) as usize);
            pixels[at] = f64::NAN;
        }
        let row = shape.0 / 3;
        pixels.slice_mut(s![row..row + 20, ..]).fill(f64::NAN);
        variance.slice_mut(s![row..row + 20, ..]).fill(f32::NAN);
        Image {
            pixels: pixels.mapv(|v| v as f32),
            variance,
            sources: near(clean.mapv(|v| v > 3.0 * sigma).view(), 2),
            psf: Array2::from_shape_fn((29, 29), |(y, x)| {
                star([y as f64 - 14.0, x as f64 - 14.0], width)
            }),
            sigma,
        }
    }

    fn exposure(&self) -> Exposure<'_, f32> {
        Exposure {
            image: self.pixels.view(),
            variance: self.variance.view(),
            psf: self.psf.view(),
            sky_sigma: self.sigma,
            sources: self.sources.view(),
        }
    }
}

const SINGULAR: &str = "a nearly singular fit";

/// The largest difference between two images, in units of the noise. Their
/// missing pixels must be the same.
fn apart(a: &Array2<f32>, b: &Array2<f32>, variance: ArrayView2<f32>) -> f32 {
    assert_eq!(a.mapv(f32::is_nan), b.mapv(f32::is_nan));
    let noise = variance.iter().copied().filter(|v| v.is_finite());
    let least = noise.fold(f32::INFINITY, f32::min).sqrt();
    (a - b)
        .iter()
        .filter(|v| !v.is_nan())
        .fold(0.0, |m, v| v.abs().max(m))
        / least
}

fn check(gpu: &PairDifference<f32>, cpu: &PairDifference<f32>, psf: ArrayView2<f64>, case: &str) {
    assert_eq!(
        (gpu.fitted, gpu.changed),
        (cpu.fitted, cpu.changed),
        "{case}"
    );
    let image = apart(&gpu.image, &cpu.image, cpu.variance.view());
    let science = apart(&gpu.science, &cpu.science, cpu.variance.view());
    let mut variance = &gpu.variance / &cpu.variance - 1.0;
    variance.mapv_inplace(|v| if v.is_nan() { 0.0 } else { v.abs() });
    let variance = variance.iter().copied().fold(0.0, f32::max);
    assert_eq!(
        gpu.variance.mapv(f32::is_nan),
        cpu.variance.mapv(f32::is_nan)
    );
    let psfs = gpu.psf(psf).unwrap() - cpu.psf(psf).unwrap();
    let psfs = psfs.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    println!(
        "{case}: image {image:.1e} science {science:.1e} variance {variance:.1e} PSF {psfs:.1e}"
    );
    // A nearly singular fit magnifies the last digits of the images.
    let more = if case == SINGULAR { 10.0 } else { 1.0 };
    assert!(image < 1e-3 * more && science < 1e-3 * more, "{case}");
    assert!(variance < 1e-5 * more && psfs < 1e-8, "{case}");
}

#[test]
fn a_gpu_gives_the_same_differences() {
    if device_count() == 0 {
        println!("no GPU: nothing was checked");
        return;
    }
    let mut gpu = Gpu::new(0).unwrap();
    let flat = Basis::Polynomial { degree: 0 };
    let slope = Basis::Polynomial { degree: 1 };
    let curved = Basis::Polynomial { degree: 2 };
    let knots = [vec![200.0], vec![150.0, 300.0]];
    let splines = Basis::BSpline { degree: 2, knots };
    let model = |half_width, kernel: &Basis, scaling, background: Option<&Basis>| Model {
        half_width,
        kernel: kernel.clone(),
        scaling,
        background: background.cloned(),
        regularization: None,
    };
    let bilinear = Interpolation::Bilinear;
    let lanczos = Interpolation::Lanczos3;
    // The noise filter reaches across the whole image where the stars are broad.
    let cases = [
        (
            "narrow stars",
            (400, 480),
            [1.1, 1.0],
            Some(bilinear),
            model(2, &curved, Scaling::Constant, None),
        ),
        (
            "broad stars",
            (640, 500),
            [2.2, 1.9],
            Some(lanczos),
            model(1, &slope, Scaling::WithKernel, None),
        ),
        (
            "the same pixels",
            (333, 501),
            [1.2, 1.1],
            None,
            model(1, &splines, Scaling::Varying(slope.clone()), Some(&curved)),
        ),
        (
            "a kernel of 9 pixels",
            (512, 512),
            [1.3, 1.1],
            Some(bilinear),
            model(4, &flat, Scaling::Constant, Some(&flat)),
        ),
        // The GPU leaves this fit to the CPU.
        (
            SINGULAR,
            (420, 400),
            [2.6, 2.5],
            Some(bilinear),
            model(3, &slope, Scaling::Constant, None),
        ),
    ];
    for (case, shape, widths, interpolation, model) in cases {
        let (sin, cos) = if interpolation.is_some() {
            0.3_f64.sin_cos()
        } else {
            (0.0, 1.0)
        };
        let middle = [shape.0, shape.1].map(|n| n as f64 / 2.0);
        let shift = if interpolation.is_some() {
            [3.2, -1.3]
        } else {
            [0.0; 2]
        };
        let turn = |[y, x]: [f64; 2]| {
            let (y, x) = (y - middle[0], x - middle[1]);
            [
                middle[0] + shift[0] + cos * y + sin * x,
                middle[1] + shift[1] - sin * y + cos * x,
            ]
        };
        let mut random = Random(88172645463325252);
        let stars: Vec<([f64; 2], f64)> = (0..shape.0 * shape.1 / 600)
            .map(|_| {
                let at = [shape.0, shape.1].map(|n| random.uniform() * n as f64);
                (at, 10f64.powf(2.0 + 2.0 * random.uniform()))
            })
            .collect();
        let there: Vec<_> = stars.iter().map(|&(at, f)| (turn(at), f / 0.8)).collect();
        // Some of them are brighter in the science image.
        let mut now = stars.clone();
        let brighter = now.iter_mut().filter(|s| s.1 > 1000.0).step_by(9);
        brighter.for_each(|star| star.1 *= 1.5);
        let science = Image::new(shape, &now, widths[0], 1.4);
        let reference = Image::new(shape, &there, widths[1], 1.0);
        let map = interpolation.map(|_| Mapping::new(shape, |p| Some(turn(p))));
        let (a, b) = (science.exposure(), reference.exposure());
        let interpolation = interpolation.unwrap_or_default();
        for changes in [None, Some(&Changes::default())] {
            let map = map.as_ref();
            let on_cpu = subtract_pair(&model, &a, &b, map, interpolation, changes).unwrap();
            assert_eq!(on_cpu.changed > 100, changes.is_some(), "{case}");
            // Twice, for what is kept from one pair to the next.
            for _ in 0..2 {
                let on_gpu = gpu.subtract_pair(&model, &a, &b, map, interpolation, changes);
                check(&on_gpu.unwrap(), &on_cpu, science.psf.view(), case);
            }
        }
    }
}
