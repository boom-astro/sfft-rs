//! Light curves from simulated images of Roman, whose fluxes are known.

mod common;

use std::path::Path;

use common::Random;
use ndarray::Array2;
use phot::roman::{File, Gwcs};
use phot::{
    Aim, Camera, Exposure, Image, LeftOut, Light, Noise, Wcs, light_curve, separation, unit_vector,
};
use skydiff::Interpolation;

const SIDE: usize = 640;
/// Nanojanskys per DN/s, and the area of a nominal pixel.
const NJY: f64 = 150.0;
const AREA: f64 = 2.72e-13;
const NOISE: f64 = 0.02;

/// The share of a simulated star's light within 10 pixels.
const WITHIN_10: f64 = 1.0 - 1.0 / 201.0;

/// An undersampled star of unit flux, integrated over the pixel this far from it.
fn star(y: f64, x: f64) -> f64 {
    const PARTS: i32 = 6;
    let part = |i: i32| (f64::from(i) + 0.5) / f64::from(PARTS) - 0.5;
    let mut sum = 0.0;
    for (i, j) in (0..PARTS).flat_map(|i| (0..PARTS).map(move |j| (i, j))) {
        let r2 = (y + part(i)).powi(2) + (x + part(j)).powi(2);
        sum += (1.0 + r2 / 0.5).powf(-2.0);
    }
    sum / f64::from(PARTS * PARTS) / (std::f64::consts::PI * 0.5)
}

/// Right ascension, declination and flux in nanojanskys.
type Source = ([f64; 2], f64);

fn wcs(origin: [usize; 2]) -> Wcs {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/wcs.asdf");
    let file = File::open(&path).unwrap();
    let wcs = Gwcs::from_node(file.tree().at("wcs").unwrap(), (4088, 4088));
    Wcs::Roman(wcs.unwrap().part(origin))
}

/// Stars all over the images, away from their middle.
fn stars(seed: u64) -> Vec<Source> {
    let (wcs, mut random) = (wcs([1700, 1700]), Random(seed));
    let mut out = Vec::new();
    for i in 0..13 * 13 {
        let at = [i / 13, i % 13].map(|k| (k * 48 + 32) as f64 + 16.0 * random.uniform() - 8.0);
        if (at[0] - 320.0).hypot(at[1] - 320.0) > 30.0 {
            out.push((wcs.sky(at), 1000.0 * 20_f64.powf(random.uniform())));
        }
    }
    out
}

/// An image whose sources lie `shift` pixels from where its coordinates say.
fn image(sources: &[Source], origin: [usize; 2], shift: [f64; 2], seed: u64) -> Image {
    let (wcs, mut random) = (wcs(origin), Random(seed));
    let mut data = Array2::from_shape_fn((SIDE, SIDE), |_| 0.5 + NOISE * random.normal());
    let mut variance = Array2::from_elem((SIDE, SIDE), NOISE * NOISE);
    for (sky, flux) in sources {
        let at = wcs.pixel(*sky).unwrap();
        let flux = flux / (NJY * wcs.pixel_area(at) / AREA);
        let at = [at[0] + shift[0], at[1] + shift[1]];
        let near = |at: f64| {
            (at.round() as i64 - 20..at.round() as i64 + 21)
                .filter(|p| (0..SIDE as i64).contains(p))
        };
        for (y, x) in near(at[0]).flat_map(|y| near(at[1]).map(move |x| (y, x))) {
            let value = flux * star(y as f64 - at[0], x as f64 - at[1]);
            let shot = value.max(0.0) * 0.002;
            data[[y as usize, x as usize]] += value + shot.sqrt() * random.normal();
            variance[[y as usize, x as usize]] += shot;
        }
    }
    Image {
        data: data.mapv(|v| v as f32),
        suspect: None,
        rays_marked: true,
        rays: None,
        access: None,
        scatter: None,
        noise: Noise::Error(variance.mapv(|v| v.sqrt() as f32)),
        wcs,
        camera: Camera {
            width: Some(0.64),
            crowded: None,
            nearest: None,
            sky_cell: 64,
            cutout: 1024,
            half_width: 2,
            kernel_degree: 0,
            interpolation: Interpolation::Bilinear,
            sharp: true,
            dark_defects: false,
            at_edges: None,
            spikes: None,
            farthest: 5.5,
        },
        band: "F158".into(),
        mjd: 61_375.0,
        njy: NJY,
        nominal_area: Some(AREA),
        linear: 1000.0,
        light: Light::Within {
            radius: 10.0,
            share: WITHIN_10,
        },
        model: None,
    }
}

#[test]
fn a_transient_is_measured_where_it_is() {
    let stars = stars(7);
    let truth = wcs([1700, 1700]).sky([320.3, 319.6]);
    // 0.03 arcseconds south of it.
    let asked = [truth[0], truth[1] - 0.03 / 3600.0];
    let with = |flux: f64| [stars.as_slice(), &[(truth, flux)]].concat();

    let without = |pixel: [usize; 2]| {
        let mut image = image(&with(900.0), [1700, 1700], [0.0, 0.0], 14);
        image.data[pixel] = f32::NAN;
        image
    };
    let exposures = [
        image(&with(900.0), [1712, 1691], [0.0, 0.0], 11),
        // Its coordinates are three pixels off.
        image(&with(450.0), [1695, 1704], [1.7, -2.4], 12),
        image(&stars, [1700, 1700], [0.0, 0.0], 13),
        without([321, 321]),
        without([320, 320]),
    ]
    .map(|image| Exposure::new(image, asked).unwrap());
    let template = Exposure::new(image(&stars, [1706, 1698], [0.4, 0.3], 15), asked).unwrap();
    let elsewhere = image(&self::stars(8), [1700, 1700], [0.0, 0.0], 16);
    let elsewhere = Exposure::new(elsewhere, asked).unwrap();

    let curve = light_curve(&exposures, &[elsewhere.clone(), template], asked, Aim::Near);
    // The template's own coordinates are what positions are on.
    let on_template = wcs([1706, 1698]);
    let place = on_template.pixel(truth).unwrap();
    let expected = on_template.sky([place[0] + 0.4, place[1] + 0.3]);
    let off = separation(unit_vector(curve.position), unit_vector(expected));
    assert!(off < 0.008 && curve.detected, "{off} arcseconds off");
    for (point, flux) in curve.points.iter().zip([900.0, 450.0, 0.0, 900.0]) {
        let point = point.as_ref().unwrap();
        let off = (point.flux - flux) / point.error;
        assert!(off.abs() < 3.0, "{point:?}, and {flux} was put in");
        assert!((5.0..40.0).contains(&point.error), "{point:?}");
        assert_eq!(point.templates, [1]);
        let (before, error) = point.reference.unwrap();
        assert!(before.abs() < 3.0 * error, "{point:?}");
        let (offset, stars) = point.zero_point.unwrap();
        assert!(offset.abs() < 0.01 && stars > 60, "{point:?}");
    }
    assert_eq!(curve.points[4], Err(LeftOut::BadPixels));

    let curve = light_curve(&exposures, &[elsewhere], asked, Aim::Near);
    assert!(curve.points.iter().all(|p| *p == Err(LeftOut::NoMatch)));
    assert_eq!((curve.position, curve.offset), (asked, None));
}

#[test]
fn a_bright_star_that_stays_the_same_has_no_flux() {
    let stars = stars(7);
    let truth = wcs([1700, 1700]).sky([320.3, 319.6]);
    let asked = [truth[0], truth[1] - 0.05 / 3600.0];
    let with = |flux: f64| [stars.as_slice(), &[(truth, flux)]].concat();
    let steady = 50_000.0;
    let changes = [0.0, 0.0, 5000.0, -5000.0];
    let places = [[1712, 1691], [1695, 1704], [1703, 1709], [1698, 1693]];
    let exposures: Vec<Exposure> = changes
        .iter()
        .zip(places)
        .zip(21..)
        .map(|((change, place), seed)| {
            let image = image(&with(steady + change), place, [0.3, -0.2], seed);
            Exposure::new(image, asked).unwrap()
        })
        .collect();
    let template = image(&with(steady), [1706, 1698], [0.4, 0.3], 15);
    let template = Exposure::new(template, asked).unwrap();

    let curve = light_curve(&exposures, &[template], asked, Aim::Near);
    assert!((curve.offset.unwrap() - 0.05).abs() < 0.1, "{curve:?}");
    for (point, change) in curve.points.iter().zip(changes) {
        let point = point.as_ref().unwrap();
        assert!(
            (point.flux - change).abs() < 0.01 * steady,
            "{point:?}, and {change} was put in"
        );
        assert!(
            (0.015..0.025).contains(&(point.error / steady)),
            "{point:?}"
        );
        let (before, error) = point.reference.unwrap();
        assert!((before / steady - 1.0).abs() < 0.01, "{point:?}");
        assert!(error < 0.005 * steady, "{point:?}");
    }
}

#[test]
fn the_light_of_a_galaxy_under_the_source_adds_to_the_error() {
    let at = |y: f64, x: f64| wcs([1700, 1700]).sky([320.0 + y, 320.0 + x]);
    let steps = (-12..=12).flat_map(|y| (-12..=12).map(move |x| [y, x].map(f64::from)));
    let galaxy = steps.map(|[y, x]| (at(y / 2.0, x / 2.0), 4000.0 * (-y.hypot(x) / 4.0).exp()));
    let all: Vec<Source> = stars(7).into_iter().chain(galaxy).collect();
    let source = at(1.0, 0.5);
    let seen = |origin, seed| {
        let image = image(&all, origin, [0.0; 2], seed);
        Exposure::new(image, source).unwrap()
    };
    let exposures = [seen([1712, 1691], 41), seen([1695, 1704], 42)];
    let curve = light_curve(&exposures, &[seen([1706, 1698], 43)], source, Aim::Known);
    for point in &curve.points {
        let point = point.as_ref().unwrap();
        let (before, _) = point.reference.unwrap();
        assert!(before > 10_000.0, "{point:?}");
        let share = point.error / before;
        assert!((0.02..0.03).contains(&share), "{point:?}");
        assert!(point.flux.abs() < 3.0 * point.error, "{point:?}");
    }
}

#[test]
fn a_nucleus_is_measured_where_the_templates_show_it() {
    let stars = stars(7);
    let truth = wcs([1700, 1700]).sky([320.3, 319.6]);
    let asked = [truth[0], truth[1] - 0.2 / 3600.0];
    let with = |flux: f64| [stars.as_slice(), &[(truth, flux)]].concat();
    let seen = |flux, origin, shift, seed| {
        let image = image(&with(flux), origin, shift, seed);
        Exposure::new(image, asked).unwrap()
    };
    let flux = 20_000.0;
    let exposures = [
        seen(flux, [1712, 1691], [0.3, -0.2], 51),
        seen(1.2 * flux, [1695, 1704], [-0.2, 0.4], 52),
    ];
    let templates = [seen(flux, [1706, 1698], [0.0; 2], 53)];

    let curve = light_curve(&exposures[..1], &templates, asked, Aim::Near);
    assert_eq!(curve.offset, None);
    let curve = light_curve(&exposures, &templates, asked, Aim::Nucleus);
    assert!((curve.offset.unwrap() - 0.2).abs() < 0.01, "{curve:?}");
    assert!(!curve.detected);
    for (point, change) in curve.points.iter().zip([0.0, 0.2 * flux]) {
        let point = point.as_ref().unwrap();
        assert!((point.flux - change).abs() < 0.015 * flux, "{point:?}");
        let (before, _) = point.reference.unwrap();
        assert!((before / flux - 1.0).abs() < 0.01, "{point:?}");
    }

    // A cosmic ray that outshines it in the first of two templates.
    let mut hit = image(&with(flux), [1706, 1698], [0.0; 2], 56);
    let ray = hit.wcs.pixel(asked).unwrap().map(|v| v.round() as usize);
    hit.data[ray] += 4.0 * (flux / NJY) as f32;
    let hit = Exposure::new(hit, asked).unwrap();
    let both = [hit, templates[0].clone()];
    let curve = light_curve(&exposures, &both, asked, Aim::Nucleus);
    assert!((curve.offset.unwrap() - 0.2).abs() < 0.01, "{curve:?}");

    let empty = [seen(0.0, [1706, 1698], [0.0; 2], 54)];
    let curve = light_curve(
        &[seen(0.0, [1712, 1691], [0.0; 2], 55)],
        &empty,
        asked,
        Aim::Nucleus,
    );
    assert_eq!((curve.position, curve.offset), (asked, None));
}

#[test]
fn a_bad_pixel_does_not_hide_the_flux_in_the_templates() {
    let at = |y: f64, x: f64| wcs([1700, 1700]).sky([320.0 + y, 320.0 + x]);
    let steps = (-20..=20).flat_map(|y| (-20..=20).map(move |x| [y, x].map(f64::from)));
    let light = |[y, x]: [f64; 2]| 300.0 * (-(y * y + x * x) / 100.0).exp();
    let galaxy = steps.map(|[y, x]| (at(y, x), light([y, x])));
    let all: Vec<Source> = stars(7).into_iter().chain(galaxy).collect();
    let source = at(0.0, 0.0);
    let seen = |bad: bool, seed| {
        let mut image = image(&all, [1700, 1700], [0.0; 2], seed);
        if bad {
            image.data[[320, 320]] = f32::NAN;
        }
        Exposure::new(image, source).unwrap()
    };
    let exposures = [seen(false, 44)];
    let before = |templates: &[Exposure]| {
        let curve = light_curve(&exposures, templates, source, Aim::Known);
        let point = curve.points[0].as_ref().unwrap();
        assert_eq!(point.templates.len(), templates.len());
        let (before, _) = point.reference.unwrap();
        assert!(point.error > 0.02 * before, "{point:?}");
        before
    };
    let right = before(&[seen(false, 43)]);
    let ratio = before(&[seen(true, 43)]) / right;
    assert!((ratio - 1.0).abs() < 0.03, "{ratio}");
}

#[test]
fn a_faint_transient_next_to_a_star_is_measured_where_it_is_known_to_be() {
    let stars = stars(7);
    let on = wcs([1700, 1700]);
    let (star, truth) = (on.sky([320.3, 319.6]), on.sky([320.9, 320.2]));
    let with = |flux: f64| [stars.as_slice(), &[(star, 1000.0), (truth, flux)]].concat();
    let places = [[1712, 1691], [1695, 1704], [1703, 1709], [1698, 1693]];
    let exposures = |flux: f64| -> Vec<Exposure> {
        let seen = |(place, seed)| image(&with(flux), place, [0.0; 2], seed);
        let images = places.into_iter().zip(31..).map(seen);
        images.map(|i| Exposure::new(i, truth).unwrap()).collect()
    };
    let template = image(&with(0.0), [1706, 1698], [0.0; 2], 35);
    let templates = [Exposure::new(template, truth).unwrap()];
    let (before, after) = (exposures(0.0), exposures(180.0));

    // The noise is the same in both.
    let gained = |aim: Aim| {
        let flux = |exposures: &[Exposure]| {
            let curve = light_curve(exposures, &templates, truth, aim);
            assert!(
                !curve.detected && curve.offset.is_some() == (aim == Aim::Near),
                "{curve:?}"
            );
            let fluxes = curve.points.iter().map(|p| p.as_ref().unwrap().flux);
            fluxes.sum::<f64>() / places.len() as f64
        };
        flux(&after) - flux(&before)
    };
    let (known, unknown) = (gained(Aim::Known), gained(Aim::Near));
    assert!((known - 180.0).abs() < 9.0, "{known}");
    assert!(unknown < 0.8 * 180.0, "{unknown}");
}

#[test]
fn a_spike_that_turns_does_not_spoil_the_match() {
    // Too faint for the kernel, and not for the PSF.
    let faint: Vec<Source> = stars(7).iter().map(|s| (s.0, 80.0 * s.1.ln())).collect();
    let on = wcs([1700, 1700]);
    let (at, bright) = (on.sky([320.3, 319.6]), on.sky([320.0, 440.0]));
    let seen = |flux: f64, origin, angle: f64, seed| {
        let sources = [faint.as_slice(), &[(at, flux)]].concat();
        let mut image = image(&sources, origin, [0.0; 2], seed);
        let from = wcs(origin).pixel(bright).unwrap();
        for ((y, x), v) in image.data.indexed_iter_mut() {
            let [y, x] = [y as f64 - from[0], x as f64 - from[1]];
            let across = y * angle.cos() - x * angle.sin();
            let light = 3.0 * (-0.5 * (across / 2.0).powi(2)).exp();
            *v += if y.hypot(x) < 100.0 {
                light as f32
            } else {
                0.0
            };
        }
        Exposure::new(image, at).unwrap()
    };
    let exposures = [
        seen(1500.0, [1712, 1691], 0.0, 61),
        seen(1000.0, [1695, 1704], 0.1, 62),
    ];
    let templates = [seen(1000.0, [1706, 1698], 1.2, 63)];
    let curve = light_curve(&exposures, &templates, at, Aim::Known);
    for (point, change) in curve.points.iter().zip([500.0, 0.0]) {
        let point = point.as_ref().unwrap();
        assert!((point.flux - change).abs() < 3.0 * point.error, "{point:?}");
    }
}
