//! Alignment, PSF matching and decorrelation agree with SFFT's Python flow for
//! space images, and the sky coordinates with astropy (see data/make_space.py).

use ndarray::{Array1, Array2, ArrayView2, s};
use ndarray_npy::NpzReader;
use skydiff::{
    Decorrelation, Header, Interpolation, Mapping, NoisePart, Wcs, compose, convolve, psf_flux,
};

struct Data(std::cell::RefCell<NpzReader<std::fs::File>>);

impl Data {
    fn open() -> Self {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/space.npz");
        let file = std::fs::File::open(path).unwrap();
        Data(NpzReader::new(file).unwrap().into())
    }

    fn image(&self, name: &str) -> Array2<f64> {
        self.0.borrow_mut().by_name(name).unwrap()
    }

    fn header(&self, name: &str) -> String {
        let bytes: Array1<u8> = self.0.borrow_mut().by_name(name).unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    fn wcs(&self, name: &str) -> Wcs {
        Wcs::from_header(&Header::new(&self.header(name))).unwrap()
    }

    /// From the target's pixels to the template's.
    fn mapping(&self) -> Mapping {
        let (target, template) = (self.wcs("target_header"), self.wcs("template_header"));
        Mapping::between(&target, &template, self.image("target").dim())
    }
}

/// The largest difference relative to the largest expected value.
fn off(found: ArrayView2<f64>, expected: ArrayView2<f64>) -> f64 {
    let largest = |a: ArrayView2<f64>| a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let difference = &found - &expected;
    assert!(difference.iter().all(|v| v.is_finite()));
    largest(difference.view()) / largest(expected)
}

#[test]
fn sky_coordinates_agree_with_astropy() {
    let data = Data::open();
    let positions = data.image("wcs_position");
    for name in ["pc", "sip", "tpv", "pole"] {
        let wcs = data.wcs(&format!("wcs_{name}_header"));
        let sky = data.image(&format!("wcs_{name}_sky"));
        for (position, expected) in positions.rows().into_iter().zip(sky.rows()) {
            let position = [position[0], position[1]];
            let [ra, dec] = wcs.sky(position);
            let across = (ra - expected[0] + 540.0).rem_euclid(360.0) - 180.0;
            let miss = (across * dec.to_radians().cos()).hypot(dec - expected[1]);
            assert!(miss * 3600.0 < 1e-7, "{name}: {miss:e} degrees");
            let back = wcs.pixel([ra, dec]).unwrap();
            let miss = (back[0] - position[0]).hypot(back[1] - position[1]);
            assert!(miss < 1e-6, "{name}: {miss:e} pixels");
        }
        let [ra, dec] = wcs.sky([2000.0, 2000.0]);
        assert_eq!(wcs.pixel([ra + 180.0, -dec]), None);
    }
}

#[test]
fn headers_that_cannot_be_read_are_refused() {
    let header = Data::open().header("target_header");
    for (from, to, why) in [
        ("TAN-SIP", "ZPN    ", "projection"),
        ("CRVAL1", "XXVAL1", "CRVAL1"),
        ("RA---", "GLON-", "CTYPE1"),
    ] {
        let error = Wcs::from_header(&Header::new(&header.replace(from, to))).unwrap_err();
        assert!(error.to_string().contains(why), "{error}");
    }
}

#[test]
fn aligned_images_agree() {
    let data = Data::open();
    let map = data.mapping();
    for (input, output) in [
        ("template", "aligned"),
        ("template_variance", "aligned_variance"),
    ] {
        let found = map.resample(data.image(input).view(), Interpolation::Bilinear);
        let expected = data.image(output);
        // SFFT takes missing neighbours for zeros, and undoes the distortion to
        // 1e-4 pixels at worst.
        let inside = |((y, x), v): ((usize, usize), &f64)| v.is_finite().then_some([y, x]);
        let inside: Vec<[usize; 2]> = found.indexed_iter().filter_map(inside).collect();
        assert!(inside.len() > found.len() * 3 / 4);
        for p in inside {
            assert!((found[p] - expected[p]).abs() < 1e-5, "{output} at {p:?}");
        }
    }
}

#[test]
fn aligned_psfs_agree() {
    let data = Data::open();
    let (psf, expected) = (data.image("template_psf"), data.image("aligned_psf"));
    // SFFT only turns the PSF, by one angle.
    let angle: Array1<f64> = data.0.borrow_mut().by_name("angle").unwrap();
    let (sin, cos) = (-angle[0]).to_radians().sin_cos();
    let turn = Mapping::new((100, 100), |[y, x]| {
        Some([sin * x + cos * y, cos * x - sin * y])
    });
    let found = turn.resample_psf(psf.view(), [50.0, 50.0], Interpolation::Bilinear);
    assert!(off(found.view(), expected.view()) < 1e-10);
    let found = data
        .mapping()
        .resample_psf(psf.view(), [27.5, 23.5], Interpolation::Bilinear);
    let off = off(found.view(), expected.view());
    assert!(off < 2e-3, "{off:e}");
}

#[test]
fn convolved_images_agree() {
    let data = Data::open();
    let unit = |name: &str| {
        let psf = data.image(name);
        &psf / psf.sum()
    };
    for (image, psf, output) in [
        ("target", "aligned_psf", "matched_target"),
        ("aligned", "target_psf", "matched_template"),
    ] {
        let found = convolve(data.image(image).view(), unit(psf).view()).unwrap();
        assert!(off(found.view(), data.image(output).view()) < 1e-12);
    }
    let whole = compose(data.image("target_psf").view(), unit("aligned_psf").view());
    let center = whole.slice(s![7..22, 7..22]);
    assert!(off(center, data.image("matched_psf").view()) < 1e-12);
}

/// SFFT's filter has no floor, which shows at the frequencies the PSFs remove.
const FLOOR_EFFECT: f64 = 1e-4;

#[test]
fn decorrelation_agrees() {
    let data = Data::open();
    let reference = compose(data.image("target_psf").view(), data.image("kernel").view());
    let science = data.image("aligned_psf");
    let parts = [(1.0, &science), (0.7, &reference)].map(|(sigma, kernel)| NoisePart {
        sigma,
        kernel: Some(kernel.view()),
    });
    let difference = data.image("difference");
    let filter = Decorrelation::periodic(difference.dim(), &parts).unwrap();
    let found = filter.image(difference.view()).unwrap();
    let miss = off(found.view(), data.image("decorrelated").view());
    assert!(miss < FLOOR_EFFECT, "{miss:e}");
    let found = filter.kernel(data.image("matched_psf").view(), 15).unwrap();
    let miss = off(found.view(), data.image("decorrelated_psf").view());
    assert!(miss < FLOOR_EFFECT, "{miss:e}");
}

#[test]
fn the_variance_agrees() {
    let data = Data::open();
    let (science, reference) = (data.image("aligned_psf"), data.image("target_psf"));
    let parts = [(1.0, &science), (0.7, &reference)].map(|(sigma, kernel)| NoisePart {
        sigma,
        kernel: Some(kernel.view()),
    });
    let variances = [
        data.image("target_variance"),
        data.image("aligned_variance"),
    ];
    let filter = Decorrelation::periodic(variances[0].dim(), &parts).unwrap();
    let found = filter
        .variance(&variances.each_ref().map(|v| v.view()))
        .unwrap();
    let miss = off(found.view(), data.image("variance").view());
    assert!(miss < FLOOR_EFFECT, "{miss:e}");
}

#[test]
fn psf_fluxes_are_least_squares_fits() {
    let data = Data::open();
    let (image, variance) = (data.image("target"), data.image("target_variance"));
    let psf = data.image("target_psf");
    let (flux, error) = psf_flux(image.view(), variance.view(), psf.view()).unwrap();
    for (y, x) in [(20, 20), (31, 12), (10, 36)] {
        let stamp = |a: &Array2<f64>| a.slice(s![y - 7..y + 8, x - 7..x + 8]).to_owned();
        let norm = psf.mapv(|v| v * v).sum();
        let expected = (&stamp(&image) * &psf).sum() / norm;
        let spread = (&stamp(&variance) * &psf * &psf).sum().sqrt() / norm;
        assert!((flux[[y, x]] - expected).abs() < 1e-9 * expected.abs().max(1.0));
        assert!((error[[y, x]] - spread).abs() < 1e-9 * spread);
    }
}
