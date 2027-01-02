//! The GPU's differences against the CPU's, on simulated images. Without a GPU
//! these tests pass and say that they checked nothing.
#![cfg(feature = "cuda")]

use ndarray::{Array2, Array4, ArrayView2, s};
use skydiff::cuda::{Gpu, device_count};
use skydiff::{
    Basis, Calibration, Changes, Exposure, Interpolation, Mapping, Model, PairDifference, Scaling,
    Zogy, near, subtract_pair, subtract_zogy,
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

#[test]
fn gpu_zogy_matches_cpu() {
    if device_count() == 0 {
        eprintln!("no GPU, skipping");
        return;
    }
    let mut gpu = Gpu::new(0).unwrap();
    let shape = (320, 300);
    let mut random = Random(987654321012345);
    let stars: Vec<([f64; 2], f64)> = (0..180)
        .map(|_| {
            let at = [shape.0, shape.1].map(|n| random.uniform() * n as f64);
            (at, 10f64.powf(2.2 + 1.8 * random.uniform()))
        })
        .collect();
    let middle = [shape.0 as f64 / 2.0, shape.1 as f64 / 2.0];
    let (sin, cos) = 0.2_f64.sin_cos();
    let turn = |[y, x]: [f64; 2]| {
        let (dy, dx) = (y - middle[0], x - middle[1]);
        [
            middle[0] + 2.3 + cos * dy + sin * dx,
            middle[1] - 1.7 - sin * dy + cos * dx,
        ]
    };
    let there: Vec<_> = stars.iter().map(|&(at, f)| (turn(at), f / 0.85)).collect();
    let aligned_ref_stars: Vec<_> = stars.iter().map(|&(at, f)| (at, f / 0.85)).collect();
    let mut now = stars.clone();
    now.push(([160.0, 150.0], 8000.0));
    let mut science = Image::new(shape, &now, 1.9, 1.5);
    let reference = Image::new(shape, &there, 2.3, 1.1);
    let reference_aligned = Image::new(shape, &aligned_ref_stars, 2.3, 1.1);
    // Inject missing NaN pixels to exercise `covered` and `!is_whole` paths.
    science.pixels[[100, 100]] = f32::NAN;
    science.pixels[[101, 100]] = f32::NAN;

    let map = Mapping::new(shape, |p| Some(turn(p)));
    let (a, b, b_aligned) = (
        science.exposure(),
        reference.exposure(),
        reference_aligned.exposure(),
    );

    // Spatially varying 2x2 PSF grid for the science image.
    let psf_side = science.psf.nrows();
    let psf_half = psf_side / 2;
    let mut varying = Array4::<f64>::zeros((2, 2, psf_side, psf_side));
    for r in 0..2 {
        for c in 0..2 {
            let w = 1.75 + 0.15 * (r as f64) + 0.1 * (c as f64);
            let mut sum = 0.0;
            for y in 0..psf_side {
                for x in 0..psf_side {
                    let v = star([y as f64 - psf_half as f64, x as f64 - psf_half as f64], w);
                    varying[[r, c, y, x]] = v;
                    sum += v;
                }
            }
            for y in 0..psf_side {
                for x in 0..psf_side {
                    varying[[r, c, y, x]] /= sum;
                }
            }
        }
    }

    let cases: [(&str, Zogy<'_>, Option<&Mapping>, Interpolation); 3] = [
        (
            "aligned fitted calibration",
            Zogy {
                part: 128,
                ..Zogy::default()
            },
            None,
            Interpolation::Bilinear,
        ),
        (
            "rotated given calibration",
            Zogy {
                calibration: Some(Calibration {
                    scale: 0.85,
                    background: 0.0,
                    shift: [0.1, -0.05],
                }),
                part: 128,
                ..Zogy::default()
            },
            Some(&map),
            Interpolation::Lanczos3,
        ),
        (
            "varying psfs",
            Zogy {
                part: 128,
                psfs: [Some(varying.view()), None],
                ..Zogy::default()
            },
            Some(&map),
            Interpolation::Lanczos3,
        ),
    ];

    let check_plane = |name: &str, case: &str, g: &Array2<f32>, c: &Array2<f32>, tol: f64| {
        assert_eq!(g.dim(), c.dim(), "{case} {name} shape");
        let scale = c
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| f64::from(v.abs()))
            .fold(1.0_f64, f64::max);
        let mut max_diff = 0.0_f64;
        for (gv, cv) in g.iter().zip(c) {
            assert_eq!(gv.is_nan(), cv.is_nan(), "{case} {name} NaN mismatch");
            if gv.is_finite() {
                max_diff = max_diff.max((f64::from(*gv) - f64::from(*cv)).abs());
            }
        }
        assert!(
            max_diff <= tol * scale,
            "{case} {name}: max_diff={max_diff:.3e} vs scale={scale:.3e}"
        );
    };

    for (case, settings, map_opt, interp) in cases {
        let ref_exp = if map_opt.is_some() { &b } else { &b_aligned };
        let on_cpu = subtract_zogy(&settings, &a, ref_exp, map_opt, interp).unwrap();
        let mut prev_img: Option<Array2<f32>> = None;
        for _ in 0..2 {
            let on_gpu = gpu
                .subtract_zogy(&settings, &a, ref_exp, map_opt, interp)
                .unwrap();
            assert_eq!(on_gpu.fitted, on_cpu.fitted, "{case} fitted");
            assert_eq!(on_gpu.changed, on_cpu.changed, "{case} changed");
            check_plane("image", case, &on_gpu.image, &on_cpu.image, 1e-5);
            check_plane("variance", case, &on_gpu.variance, &on_cpu.variance, 1e-5);
            check_plane("science", case, &on_gpu.science, &on_cpu.science, 1e-5);
            check_plane("flux", case, &on_gpu.flux, &on_cpu.flux, 1e-5);
            check_plane("error", case, &on_gpu.error, &on_cpu.error, 1e-5);
            check_plane(
                "corrected_score",
                case,
                &on_gpu.corrected_score,
                &on_cpu.corrected_score,
                1e-5,
            );
            check_plane("covered", case, &on_gpu.covered, &on_cpu.covered, 1e-5);
            if let Some(prev) = &prev_img {
                for (x, y) in prev.iter().zip(&on_gpu.image) {
                    assert_eq!(x.to_bits(), y.to_bits(), "{case} repeatability");
                }
            }
            prev_img = Some(on_gpu.image);
        }
    }
}
