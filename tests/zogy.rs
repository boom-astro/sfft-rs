//! ZOGY on simulated images whose truth is known.

use ndarray::{Array2, Array4, s};
use skydiff::{
    Calibration, Error, Exposure, Interpolation, Mapping, Zogy, ZogyDifference, near, psf_flux,
    residual, subtract_zogy,
};

const SIZE: usize = 400;
const HALF: usize = 12;
const SCALE: f64 = 0.8;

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

    /// Stars with fluxes from 100 to `brightest`, as `[y, x]` and flux.
    fn stars(&mut self, n: usize, brightest: f64) -> Vec<([f64; 2], f64)> {
        let star = |_| {
            let at = [self.uniform(), self.uniform()].map(|u| u * (SIZE - 1) as f64);
            (at, 100.0 * (brightest / 100.0).powf(self.uniform()))
        };
        (0..n).map(star).collect()
    }
}

/// The light of a star with a Gaussian PSF of unit flux at each pixel of a stamp.
fn stamp(half: usize, offset: [f64; 2], sigma: f64) -> Array2<f64> {
    Array2::from_shape_fn((2 * half + 1, 2 * half + 1), |(y, x)| {
        let [y, x] = [y as f64 - offset[0], x as f64 - offset[1]].map(|v| v - half as f64);
        (-(y * y + x * x) / 2.0 / sigma.powi(2)).exp() / std::f64::consts::TAU / sigma.powi(2)
    })
}

fn draw(stars: &[([f64; 2], f64)], sigma: impl Fn([f64; 2]) -> f64) -> Array2<f64> {
    let wide = HALF + 1;
    let mut image = Array2::zeros((SIZE + 2 * wide, SIZE + 2 * wide));
    for &(at, flux) in stars {
        let pixel = at.map(f64::round);
        let light = stamp(wide, [at[0] - pixel[0], at[1] - pixel[1]], sigma(at));
        let [y, x] = pixel.map(|v| v as usize);
        let mut under = image.slice_mut(s![y..=y + 2 * wide, x..=x + 2 * wide]);
        under.scaled_add(flux, &light);
    }
    image
        .slice(s![wide..SIZE + wide, wide..SIZE + wide])
        .to_owned()
}

struct Image {
    pixels: Array2<f64>,
    variance: Array2<f64>,
    sources: Array2<bool>,
    psf: Array2<f64>,
    sigma: f64,
}

impl Image {
    /// `clean` with the noise of the sky and that of its light, `gain` times it.
    fn new(clean: Array2<f64>, width: f64, sigma: f64, gain: f64, random: &mut Random) -> Self {
        let variance = clean.mapv(|v| sigma * sigma + gain * v);
        Image {
            pixels: &clean + &variance.mapv(|v| v.sqrt() * random.normal()),
            sources: near(clean.mapv(|v| v > 3.0 * sigma).view(), 2),
            variance,
            psf: stamp(HALF, [0.0; 2], width),
            sigma,
        }
    }

    fn exposure(&self) -> Exposure<'_> {
        Exposure {
            image: self.pixels.view(),
            variance: self.variance.view(),
            psf: self.psf.view(),
            sky_sigma: self.sigma,
            sources: self.sources.view(),
        }
    }
}

fn known(scale: f64) -> Zogy<'static> {
    Zogy {
        calibration: Some(Calibration {
            scale,
            background: 0.0,
            shift: [0.0; 2],
        }),
        position_error: 0.0,
        ..Zogy::default()
    }
}

fn subtract(settings: &Zogy, science: &Image, reference: &Image) -> ZogyDifference {
    let (science, reference) = (science.exposure(), reference.exposure());
    subtract_zogy(
        settings,
        &science,
        &reference,
        None,
        Interpolation::Bilinear,
    )
    .unwrap()
}

/// The mean and the standard deviation of the values that are finite.
fn moments(values: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let values: Vec<f64> = values.into_iter().filter(|v| v.is_finite()).collect();
    let n = values.len() as f64;
    assert!(n >= 100.0, "{n} values");
    let mean = values.iter().sum::<f64>() / n;
    let square = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, square.sqrt())
}

fn largest(image: &Array2<f64>) -> f64 {
    let finite = image.iter().filter(|v| v.is_finite());
    finite.fold(0.0, |most, v| v.abs().max(most))
}

fn empty() -> Array2<f64> {
    Array2::zeros((SIZE, SIZE))
}

#[test]
fn pure_noise_stays_white_with_the_expected_variance() {
    let mut random = Random(88172645463325252);
    let science = Image::new(empty(), 1.3, 1.4, 0.0, &mut random);
    let reference = Image::new(empty(), 1.1, 1.0, 0.0, &mut random);
    let d = subtract(&known(SCALE), &science, &reference);
    let expected = (1.4_f64.powi(2) + SCALE.powi(2)).sqrt();
    let (mean, spread) = moments(d.image.iter().copied());
    assert!(
        mean.abs() < 0.02 && (spread / expected - 1.0).abs() < 0.01,
        "{mean} {spread}"
    );
    let (_, pull) = moments(d.image.iter().zip(&d.variance).map(|(v, e)| v / e.sqrt()));
    assert!((pull - 1.0).abs() < 0.01, "{pull}");
    let inner = d.image.slice(s![HALF..SIZE - HALF, HALF..SIZE - HALF]);
    let (ny, nx) = inner.dim();
    for (y, x) in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (3, 4)] {
        let product = &inner.slice(s![y.., x..]) * &inner.slice(s![..ny - y, ..nx - x]);
        let correlation = product.mean().unwrap() / spread.powi(2);
        assert!(correlation.abs() < 0.01, "{y} {x}: {correlation}");
    }
    let (mean, spread) = moments(d.corrected_score.iter().copied());
    println!("S_corr {mean:.3} {spread:.3}");
    assert!(
        mean.abs() < 0.03 && (spread - 1.0).abs() < 0.02,
        "{mean} {spread}"
    );
    // The variance of the paper's S is F_S.
    let score = d.score();
    let information = score[[200, 200]] / d.flux[[200, 200]];
    let (_, spread) = moments(score.iter().copied());
    assert!((spread.powi(2) / information - 1.0).abs() < 0.04);
}

/// 100 transients far enough from each other, on random parts of a pixel.
fn transients(random: &mut Random, flux: f64) -> Vec<([f64; 2], f64)> {
    let place = |k: usize, random: &mut Random| 30.0 + 37.0 * k as f64 + random.uniform();
    let transient = |i: usize| ([place(i / 10, random), place(i % 10, random)], flux);
    (0..100).map(transient).collect()
}

#[test]
fn sources_have_unbiased_fluxes_with_the_right_errors() {
    let mut random = Random(2463534242);
    let steady = random.stars(120, 3000.0);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    let mut pulls = Vec::new();
    let mut ratios = Vec::new();
    for flux in [60.0, 400.0, 3000.0] {
        let new = transients(&mut random, flux);
        let all = [&steady[..], &new[..]].concat();
        let science = Image::new(draw(&all, |_| 1.4), 1.4, 1.4, 0.05, &mut random);
        let reference = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.02, &mut random);
        let d = subtract(&known(SCALE), &science, &reference);
        for &(at, flux) in &new {
            let (found, error) = d.flux_at(at).unwrap();
            pulls.push((found - flux) / error);
            if flux > 1000.0 {
                ratios.push(found / flux);
            }
        }
    }
    let (mean, spread) = moments(pulls);
    let (ratio, _) = moments(ratios);
    println!("pulls {mean:.3} {spread:.3}, ratio {ratio:.4}");
    assert!(
        mean.abs() < 0.2 && (spread - 1.0).abs() < 0.12,
        "{mean} {spread}"
    );
    assert!((ratio - 1.0).abs() < 0.002, "{ratio}");
}

#[test]
fn the_difference_and_its_psf_give_the_same_fluxes() {
    let mut random = Random(1181783497276652981);
    let new = transients(&mut random, 500.0);
    let science = Image::new(draw(&new, |_| 1.4), 1.4, 1.4, 0.0, &mut random);
    let reference = Image::new(empty(), 1.1, 1.0, 0.0, &mut random);
    let d = subtract(&known(SCALE), &science, &reference);
    let psf = d.psf(science.psf.view(), [200.0; 2]).unwrap();
    assert!((psf.sum() - 1.0).abs() < 1e-3);
    let (flux, error) = psf_flux(d.image.view(), d.variance.view(), psf.view()).unwrap();
    for at in [[67, 67], [67, 104], [200, 300], [310, 40]] {
        let apart = (flux[at] - d.flux[at]) / error[at];
        assert!(apart.abs() < 0.1, "{at:?}: {apart}");
        assert!((error[at] / d.error[at] - 1.0).abs() < 0.03);
    }
    // The deeper image makes less of the noise.
    let share = d.reference_share(psf.view(), [200.0; 2]).unwrap();
    assert!((0.1..0.35).contains(&share), "{share}");
}

#[test]
fn steady_stars_vanish_whatever_the_two_psfs() {
    let mut random = Random(314159265);
    let steady = random.stars(150, 1e5);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    for widths in [[1.0, 1.0], [1.4, 1.1], [1.1, 1.4], [2.5, 1.2], [2.2, 1.9]] {
        let clean = |stars: &[_], width| draw(stars, |_| width);
        let quiet = |stars: &[_], width, random: &mut Random| Image {
            pixels: clean(stars, width),
            ..Image::new(empty(), width, 1.0, 0.0, random)
        };
        let science = quiet(&steady, widths[0], &mut random);
        let reference = quiet(&there, widths[1], &mut random);
        let d = subtract(&known(SCALE), &science, &reference);
        let inner = s![40..SIZE - 40, 40..SIZE - 40];
        let left = largest(&d.image.slice(inner).to_owned()) / largest(&d.science);
        let flux = largest(&d.flux.slice(inner).to_owned()) / 1e5;
        println!("{widths:?}: {left:.1e} of the light, {flux:.1e} of the flux");
        assert!(
            left < 5e-4 && flux < 5e-4,
            "stars of {widths:?}: {left} {flux}"
        );
    }
}

#[test]
fn swapping_the_images_gives_the_negative() {
    let mut random = Random(271828182845);
    let steady = random.stars(120, 3000.0);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    let science = Image::new(draw(&steady, |_| 1.4), 1.4, 1.4, 0.05, &mut random);
    let reference = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.02, &mut random);
    let d = subtract(&known(SCALE), &science, &reference);
    let turned = subtract(&known(1.0 / SCALE), &reference, &science);
    // Each is in the counts of its own science image.
    for (a, b, scale) in [
        (&d.image, &turned.image, SCALE),
        (&d.flux, &turned.flux, SCALE),
        (&d.corrected_score, &turned.corrected_score, 1.0),
    ] {
        let apart = largest(&(a + &(b * scale))) / largest(a);
        assert!(apart < 1e-9, "{apart}");
    }
}

#[test]
fn bright_stars_are_not_taken_for_transients() {
    let mut random = Random(16180339887);
    let steady: Vec<_> = random.stars(150, 1e5);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    // The reference has every star a little off, each by another amount.
    let off = |random: &mut Random| {
        let moved = |v: f64, random: &mut Random| v + 0.04 * random.normal();
        let star = |&([y, x], f): &([f64; 2], f64)| ([moved(y, random), moved(x, random)], f);
        there.iter().map(star).collect::<Vec<_>>()
    };
    let elsewhere = off(&mut random);
    let science = Image::new(draw(&steady, |_| 1.4), 1.4, 1.4, 0.5, &mut random);
    let reference = Image::new(draw(&elsewhere, |_| 1.1), 1.1, 1.0, 0.5, &mut random);
    let placed = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.5, &mut random);
    let false_ones = |score: &Array2<f64>| score.iter().filter(|v| v.abs() > 5.0).count();

    let aligned = subtract(&known(SCALE), &science, &placed);
    let information = aligned.score()[[200, 200]] / aligned.flux[[200, 200]];
    let sky_alone = false_ones(&(aligned.score() / information.sqrt()));
    let with_sources = false_ones(&aligned.corrected_score);
    let apart = subtract(&known(SCALE), &science, &reference);
    let without = false_ones(&apart.corrected_score);
    let settings = Zogy {
        position_error: 0.04,
        ..known(SCALE)
    };
    let with = false_ones(&subtract(&settings, &science, &reference).corrected_score);
    println!(
        "pixels above 5 sigma: {sky_alone} with the noise of the sky, {with_sources} with that \
         of the sources; stars off by 0.04 pixels: {without}, and {with} if that counts"
    );
    assert!(sky_alone > 200 && with_sources == 0);
    assert!(without > 200 && with < without / 50);
}

#[test]
fn a_hole_does_not_spread() {
    let mut random = Random(141421356237);
    let steady = random.stars(150, 3e4);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    let mut all = steady.clone();
    let new = [([152.0, 90.0], 2000.0), ([200.0, 303.0], 2000.0)];
    all.extend(new);
    let mut science = Image::new(draw(&all, |_| 1.4), 1.4, 1.4, 0.05, &mut random);
    let mut reference = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.02, &mut random);
    let whole = subtract(&known(SCALE), &science, &reference);
    science
        .pixels
        .slice_mut(s![155..195, 60..330])
        .fill(f64::NAN);
    science
        .variance
        .slice_mut(s![155..195, 60..330])
        .fill(f64::NAN);
    // One pixel in thirty of the reference, as in images from space.
    let mut missing = science.pixels.mapv(f64::is_nan);
    for (at, v) in reference.pixels.indexed_iter_mut() {
        if random.uniform() < 1.0 / 30.0 {
            *v = f64::NAN;
            missing[at] = true;
        }
    }
    let d = subtract(&known(SCALE), &science, &reference);

    let border = |y: usize, x: usize| y.min(x) < HALF || y + HALF >= SIZE || x + HALF >= SIZE;
    for ((y, x), v) in d.image.indexed_iter() {
        assert_eq!(v.is_nan(), border(y, x) || missing[[y, x]], "{y} {x}");
    }
    let measured = d.flux.iter().filter(|v| v.is_finite()).count();
    let inner = (SIZE - 2 * HALF).pow(2) - 40 * 270;
    assert!(
        measured > inner - 100 && measured < inner + 700,
        "{measured} of {inner}"
    );
    // Far from the holes nothing changes, and beside them little beyond the noise.
    let mut far = 0;
    let mut pulls = Vec::new();
    for (at, covered) in d.covered.indexed_iter() {
        let apart = (d.flux[at] - whole.flux[at]) / whole.error[at];
        if *covered > 0.999_999 && !border(at.0, at.1) {
            far += 1;
            assert!(apart.abs() < 0.5, "{at:?}: {apart}");
        }
        let near_new = new
            .iter()
            .any(|(p, _)| (p[0] - at.0 as f64).hypot(p[1] - at.1 as f64) < 9.0);
        if !near_new {
            pulls.push(d.corrected_score[at]);
            let seen = *covered > 0.9 && d.corrected_score[at].abs() > 5.0;
            assert!(!seen, "{at:?}: {}", d.corrected_score[at]);
        }
    }
    let (_, spread) = moments(pulls);
    println!("{far} pixels far from holes, spread {spread:.3}");
    assert!((spread - 1.0).abs() < 0.03, "{spread}");
    for (at, flux) in new {
        let (found, error) = d.flux_at(at).unwrap();
        let covered = f64::from(d.covered[at.map(|v| v as usize)]);
        println!("flux {found:.0} +- {error:.0}, covered {covered:.3}");
        assert!(found < flux + 4.0 * error && found > covered.min(0.97) * flux - 4.0 * error);
    }
}

#[test]
fn small_parts_give_the_same_as_the_whole_image() {
    let mut random = Random(57721566490153);
    let steady = random.stars(150, 3e4);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    let mut science = Image::new(draw(&steady, |_| 1.9), 1.9, 1.4, 0.0, &mut random);
    let reference = Image::new(draw(&there, |_| 1.6), 1.6, 1.0, 0.0, &mut random);
    science.pixels.slice_mut(s![100..120, ..]).fill(f64::NAN);
    let parts = |part| {
        let settings = Zogy {
            part,
            position_error: 0.05,
            ..known(SCALE)
        };
        subtract(&settings, &science, &reference)
    };
    let (whole, small) = (parts(SIZE), parts(50));
    for (a, b) in [
        (&whole.image, &small.image),
        (&whole.variance, &small.variance),
        (&whole.science, &small.science),
        (&whole.flux, &small.flux),
        (&whole.error, &small.error),
        (&whole.corrected_score, &small.corrected_score),
        (&whole.score(), &small.score()),
    ] {
        assert_eq!(a.mapv(f64::is_nan), b.mapv(f64::is_nan));
        let apart = largest(&(a - b)) / largest(a);
        assert!(apart < 1e-10, "{apart}");
    }
}

#[test]
fn the_fit_finds_scale_background_and_shift() {
    let mut random = Random(66260701500000);
    let steady = random.stars(150, 1e4);
    let shift = [0.31, -0.18];
    let there = |&([y, x], f): &([f64; 2], f64)| ([y + shift[0], x + shift[1]], f / SCALE);
    let there: Vec<_> = steady.iter().map(there).collect();
    // Some of the stars changed a lot.
    let changed =
        |(i, &(at, f)): (usize, &([f64; 2], f64))| (at, if i % 8 == 0 { 3.0 * f } else { f });
    let steady: Vec<_> = steady.iter().enumerate().map(changed).collect();
    let mut science = Image::new(draw(&steady, |_| 1.4), 1.4, 1.4, 0.05, &mut random);
    science.pixels += 2.5;
    let reference = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.02, &mut random);
    let d = subtract(&Zogy::default(), &science, &reference);
    let found = d.calibration;
    println!("{found:?}, {} pixels, {} left out", d.fitted, d.changed);
    assert!((found.scale / SCALE - 1.0).abs() < 0.005, "{found:?}");
    assert!((found.background - 2.5).abs() < 0.1, "{found:?}");
    assert!(
        (0..2).all(|i| (found.shift[i] - shift[i]).abs() < 0.01),
        "{found:?}"
    );
    assert!(d.changed > 100 && d.fitted > 5000);
    // Of the pixels away from the stars that changed.
    let (_, spread) = moments(d.corrected_score.iter().copied().filter(|v| v.abs() < 5.0));
    assert!((spread - 1.0).abs() < 0.1, "{spread}");
}

#[test]
fn psfs_and_noise_may_vary_over_the_image() {
    let mut random = Random(137035999084);
    let width = |[_, x]: [f64; 2]| 1.2 + 0.4 * x / SIZE as f64;
    let steady = random.stars(120, 1e4);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    let new = transients(&mut random, 600.0);
    let all = [&steady[..], &new[..]].concat();
    let mut science = Image::new(draw(&all, width), 1.5, 1.4, 0.0, &mut random);
    // The lower half is noisier.
    for ((y, x), v) in science.variance.indexed_iter_mut() {
        if y >= SIZE / 2 {
            *v = 5.0_f64.powi(2);
            science.pixels[[y, x]] += (25.0_f64 - 1.96).sqrt() * random.normal();
        }
    }
    let reference = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.0, &mut random);
    let mut stamps = Array4::zeros((1, 8, 2 * HALF + 1, 2 * HALF + 1));
    for (i, mut column) in stamps.axis_iter_mut(ndarray::Axis(1)).enumerate() {
        let x = (i as f64 + 0.5) * SIZE as f64 / 8.0 - 0.5;
        column
            .index_axis_mut(ndarray::Axis(0), 0)
            .assign(&stamp(HALF, [0.0; 2], width([0.0, x])));
    }
    let settings = Zogy {
        psfs: [Some(stamps.view()), None],
        part: 40,
        ..Zogy::default()
    };
    let d = subtract(&settings, &science, &reference);
    assert!(
        (d.calibration.scale / SCALE - 1.0).abs() < 0.01,
        "{:?}",
        d.calibration
    );
    let pulls = new.iter().map(|&(at, flux)| {
        let (found, error) = d.flux_at(at).unwrap();
        (found - flux) / error
    });
    let (mean, spread) = moments(pulls);
    let ratio = d.error[[320, 200]] / d.error[[80, 200]];
    println!("pulls {mean:.3} {spread:.3}, noise ratio {ratio:.2}");
    assert!(
        mean.abs() < 0.4 && (spread - 1.0).abs() < 0.25,
        "{mean} {spread}"
    );
    assert!(ratio > 2.0);
    let wide = d
        .psf(stamp(HALF, [0.0; 2], 1.7).view(), [200.0, 350.0])
        .unwrap();
    let narrow = d
        .psf(stamp(HALF, [0.0; 2], 1.3).view(), [200.0, 50.0])
        .unwrap();
    assert!(narrow[[HALF, HALF]] > 1.1 * wide[[HALF, HALF]]);
}

#[test]
fn a_reference_on_other_pixels_is_aligned_first() {
    let mut random = Random(299792458);
    let steady = random.stars(150, 1e4);
    let (sin, cos) = 0.3_f64.sin_cos();
    let turn = |[y, x]: [f64; 2]| {
        let (y, x) = (y - 200.0, x - 200.0);
        [203.2 + cos * y + sin * x, 198.7 - sin * y + cos * x]
    };
    let there = |&(at, f): &([f64; 2], f64)| (turn(at), f / SCALE);
    let on_image = |(at, _): &([f64; 2], f64)| at.iter().all(|v| (0.0..399.0).contains(v));
    let there: Vec<_> = steady.iter().map(there).filter(on_image).collect();
    let mut all = steady.clone();
    let new = ([211.3, 187.6], 1500.0);
    all.push(new);
    let science = Image::new(draw(&all, |_| 1.7), 1.7, 1.4, 0.05, &mut random);
    let reference = Image::new(draw(&there, |_| 1.5), 1.5, 1.0, 0.02, &mut random);
    let map = Mapping::new((SIZE, SIZE), |p| Some(turn(p)));
    let pair = [&science, &reference].map(Image::exposure);
    let lanczos = Interpolation::Lanczos3;
    let d = subtract_zogy(&Zogy::default(), &pair[0], &pair[1], Some(&map), lanczos).unwrap();
    assert!(
        (d.calibration.scale / SCALE - 1.0).abs() < 0.01,
        "{:?}",
        d.calibration
    );
    let (found, error) = d.flux_at(new.0).unwrap();
    println!("{:?}, flux {found:.0} +- {error:.0}", d.calibration);
    assert!((found - new.1).abs() < 4.0 * error && error < 30.0);
    // The PSF counts how much each interpolation smooths the reference.
    for interpolation in [Interpolation::Bilinear, lanczos] {
        let d = subtract_zogy(
            &Zogy::default(),
            &pair[0],
            &pair[1],
            Some(&map),
            interpolation,
        );
        let d = d.unwrap();
        let views = (d.image.view(), d.variance.view(), d.science.view());
        let left = residual(views.0, views.1, views.2, science.sources.view()).unwrap();
        println!("{interpolation:?}: {left:?} of the light left");
        assert!(left.unwrap() < 0.03, "{left:?}");
    }
    assert!(d.flux_at([-3.0, 10.0]).is_none() && d.flux_at([1.0, 10.0]).is_none());
}

#[test]
fn single_precision_gives_the_same_and_wrong_input_is_refused() {
    let mut random = Random(602214076);
    let steady = random.stars(150, 1e4);
    let there: Vec<_> = steady.iter().map(|&(at, f)| (at, f / SCALE)).collect();
    let science = Image::new(draw(&steady, |_| 1.4), 1.4, 1.4, 0.05, &mut random);
    let mut reference = Image::new(draw(&there, |_| 1.1), 1.1, 1.0, 0.02, &mut random);
    let d = subtract(&known(SCALE), &science, &reference);
    let singles = [&science, &reference]
        .map(|e| [&e.pixels, &e.variance].map(|image| image.mapv(|v| v as f32)));
    let pair = [&science, &reference].map(Image::exposure);
    let [a, b] = [0, 1].map(|i| Exposure {
        image: singles[i][0].view(),
        variance: singles[i][1].view(),
        psf: pair[i].psf,
        sky_sigma: pair[i].sky_sigma,
        sources: pair[i].sources,
    });
    let bilinear = Interpolation::Bilinear;
    let single = subtract_zogy(&known(SCALE), &a, &b, None, bilinear).unwrap();
    assert!(largest(&(&d.flux - &single.flux.mapv(f64::from))) < 0.01);

    let refused = |settings: &Zogy, pair: [Exposure; 2]| {
        subtract_zogy(settings, &pair[0], &pair[1], None, bilinear).err()
    };
    assert!(matches!(refused(&known(0.0), pair), Some(Error::Model(_))));
    let unknown = Zogy {
        position_error: f64::NAN,
        ..known(SCALE)
    };
    assert!(matches!(refused(&unknown, pair), Some(Error::Model(_))));
    let none = Array2::from_elem((SIZE, SIZE), false);
    let dark = Exposure {
        sources: none.view(),
        ..pair[0]
    };
    assert!(matches!(
        refused(&Zogy::default(), [dark, pair[1]]),
        Some(Error::Singular)
    ));
    let even = Array2::ones((24, 25));
    let even = Exposure {
        psf: even.view(),
        ..pair[0]
    };
    assert!(matches!(
        refused(&known(SCALE), [even, pair[1]]),
        Some(Error::Model(_))
    ));
    // The PSFs need not have the same size.
    let small = stamp(8, [0.0; 2], 1.1);
    reference.psf = small;
    let other = subtract(&known(SCALE), &science, &reference);
    let inner = s![20..SIZE - 20, 20..SIZE - 20];
    let apart = (&d.flux - &other.flux).slice(inner).to_owned();
    assert!(
        largest(&apart) < 1e-3 * largest(&d.science),
        "{}",
        largest(&apart)
    );
}
