//! Stacks of differences whose noise and sources are known.

use ndarray::Array2;
use skydiff::{Decorrelation, Layer, Mapping, NoisePart, Stack};

const SHAPE: (usize, usize) = (260, 300);
const PSF: f64 = 1.3;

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

    fn image(&mut self, sigma: f64) -> Array2<f64> {
        Array2::from_shape_simple_fn(SHAPE, || sigma * self.normal())
    }
}

fn star(dy: f64, dx: f64, sigma: f64) -> f64 {
    (-(dy * dy + dx * dx) / 2.0 / sigma / sigma).exp() / std::f64::consts::TAU / sigma / sigma
}

fn psf(sigma: f64) -> Array2<f64> {
    Array2::from_shape_fn((21, 21), |(y, x)| {
        star(y as f64 - 10.0, x as f64 - 10.0, sigma)
    })
}

fn add(image: &mut Array2<f64>, at: [f64; 2], flux: f64, sigma: f64) {
    for ((y, x), v) in image.indexed_iter_mut() {
        *v += flux * star(y as f64 - at[0], x as f64 - at[1], sigma);
    }
}

fn layer<'a>(image: &'a Array2<f64>, variance: &'a Array2<f64>, psf: &'a Array2<f64>) -> Layer<'a> {
    Layer {
        image: image.view(),
        variance: variance.view(),
        psf: psf.view(),
        scale: 1.0,
        from_stack: None,
        shared: 0.0,
    }
}

#[test]
fn what_is_not_a_star_does_not_look_like_one() {
    let mut random = Random(88172645463325252);
    let mut image = random.image(1.0);
    let stars = [
        ([40.3, 60.8], 30.0),
        ([60.0, 200.5], 400.0),
        ([200.6, 90.2], -60.0),
    ];
    for (at, flux) in stars {
        add(&mut image, at, flux, PSF);
    }
    // Half of the star's pixels have no value.
    add(&mut image, [120.4, 150.0], 300.0, PSF);
    image.slice_mut(ndarray::s![121.., 140..160]).fill(f64::NAN);
    // A cosmic ray, a dipole and a trail.
    let others = [[150, 40], [180, 240]];
    image[others[0]] += 40.0;
    add(&mut image, [180.0, 239.3], 300.0, PSF);
    add(&mut image, [180.0, 241.3], -300.0, PSF);
    for x in 160..240 {
        add(&mut image, [230.0, f64::from(x)], 15.0, PSF);
    }
    let (variance, psf) = (Array2::ones(SHAPE), psf(PSF));
    let layers = [layer(&image, &variance, &psf)];
    let stack = Stack::new(SHAPE, &layers, Some(4.0)).unwrap();
    let found = stack.find_transients(&layers, 5.0).unwrap();

    let near = |at: [f64; 2], within: f64| {
        let apart = move |p: [f64; 2]| (p[0] - at[0]).hypot(p[1] - at[1]);
        found.iter().filter(move |d| apart(d.position) < within)
    };
    for (at, flux) in stars {
        let d = near(at, 1.0).next().expect("the star is found");
        println!("{at:?}: {d:?}");
        assert!((d.flux - flux).abs() < 4.0 * d.error && d.is_like_a_star());
    }
    let beside = near([120.4, 150.0], 1.0).next().unwrap();
    println!("beside a gap: {beside:?}");
    assert!((beside.flux / 300.0 - 1.0).abs() < 0.2 && beside.is_like_a_star());
    for at in others {
        let at = at.map(|v| v as f64);
        assert!(near(at, 5.0).count() > 0);
        assert!(near(at, 5.0).all(|d| !d.is_like_a_star()), "{at:?}");
    }
    let trail = found.iter().filter(|d| d.position[0] > 225.0);
    assert!(trail.clone().count() > 5 && trail.clone().all(|d| !d.is_like_a_star()));
}

#[test]
fn a_stack_has_the_error_it_says_and_drops_what_one_layer_has() {
    let mut random = Random(2463534242);

    let common = random.image(1.0);
    let shifts = [[0.0, 0.0], [3.4, -5.2], [-2.7, 1.9], [6.1, 4.5]];
    let widths = [1.3, 1.6, 1.9, 1.4];
    let sigmas = [1.0, 1.5, 0.8, 1.2];
    let (at, flux) = ([130.4, 170.7], 25.0);
    let mut images: Vec<Array2<f64>> = Vec::new();
    for ((shift, width), sigma) in shifts.iter().zip(widths).zip(sigmas) {
        let mut image = random.image(sigma);
        add(
            &mut image,
            [at[0] + shift[0], at[1] + shift[1]],
            flux,
            width,
        );
        images.push(image);
    }
    images[1][[80, 90]] = 60.0;
    let variances = sigmas.map(|sigma| Array2::from_elem(SHAPE, sigma * sigma));
    let psfs = widths.map(psf);
    let maps = shifts.map(|shift| Mapping::new(SHAPE, |[y, x]| Some([y + shift[0], x + shift[1]])));
    let layers: Vec<Layer> = (0..4)
        .map(|i| Layer {
            from_stack: Some(&maps[i]),
            ..layer(&images[i], &variances[i], &psfs[i])
        })
        .collect();
    let spread = |stack: &Stack| {
        let inside = ndarray::s![20..SHAPE.0 - 20, 20..SHAPE.1 - 20];
        let pulls = &stack.flux.slice(inside) / &stack.error.slice(inside);
        pulls.mapv(|v| f64::from(v).clamp(-4.0, 4.0)).std(0.0)
    };
    let stack = Stack::new(SHAPE, &layers, Some(4.0)).unwrap();
    println!("spread {:.3}", spread(&stack));
    assert!((spread(&stack) - 1.0).abs() < 0.06);
    let found = stack.find_transients(&layers, 5.0).unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    let d = found[0];
    assert!((d.position[0] - at[0]).hypot(d.position[1] - at[1]) < 1.0 && d.is_like_a_star());
    assert!((d.flux - flux).abs() < 3.0 * d.error);
    // The cosmic ray is far from the median of the layers there.
    let hit = [77, 95];
    assert_eq!(stack.used[hit], 3);
    let all = Stack::new(SHAPE, &layers, None).unwrap();
    assert!(all.used[hit] == 4 && all.flux[hit] > 5.0 * all.error[hit]);

    // The same reference in every layer, on pixels of its own.
    let images: Vec<Array2<f64>> = (0..4).map(|_| random.image(1.0) + &common).collect();
    let (variance, psf) = (Array2::from_elem(SHAPE, 2.0), psf(PSF));
    let shared: Vec<Layer> = images
        .iter()
        .map(|image| Layer {
            shared: 0.5,
            ..layer(image, &variance, &psf)
        })
        .collect();
    let stack = Stack::new(SHAPE, &shared, None).unwrap();
    println!("spread with shared noise {:.3}", spread(&stack));
    assert!((spread(&stack) - 1.0).abs() < 0.06);
}

#[test]
fn the_parts_of_the_noise_share_the_variance_of_a_flux() {
    let (narrow, broad) = (psf(1.0), psf(2.5));
    let part = |sigma, kernel| NoisePart { sigma, kernel };
    let shares = |parts: &[NoisePart], of: &Array2<f64>| {
        let decorrelation = Decorrelation::new((128, 128), parts).unwrap();
        decorrelation.shares(of.view()).unwrap()
    };
    let white = shares(&[part(1.0, None), part(2.0, None)], &narrow);
    assert!((white[0] - 0.2).abs() < 1e-9 && (white[1] - 0.8).abs() < 1e-9);
    // Noise that was smoothed matters more to a broad source than to a narrow one.
    let parts = [part(1.0, None), part(1.0, Some(broad.view()))];
    let (few, many) = (shares(&parts, &narrow)[1], shares(&parts, &broad)[1]);
    assert!(few < many && many < 0.5, "{few} {many}");
}

#[test]
fn layers_that_do_not_fit_are_refused() {
    let (image, psf) = (Array2::zeros(SHAPE), psf(PSF));
    let variance = Array2::ones(SHAPE);
    let one = layer(&image, &variance, &psf);
    assert!(Stack::new::<f64>(SHAPE, &[], None).is_err());
    assert!(Stack::new((100, 100), &[one], None).is_err());
    assert!(Stack::new(SHAPE, &[Layer { scale: 0.0, ..one }], None).is_err());
    let stack = Stack::new(SHAPE, &[one], None).unwrap();
    assert!(stack.find_transients(&[one], 0.0).is_err());
}
