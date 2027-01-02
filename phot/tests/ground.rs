//! Light curves from simulated images from the ground, whose seeing changes and
//! whose sky and noise are not given.

mod common;

use common::Random;
use ndarray::Array2;
use phot::{Aim, Camera, Exposure, Image, Light, Noise, Wcs, light_curve};
use skydiff::{Header, Interpolation};

const SIDE: usize = 900;
/// Electrons per unit.
const GAIN: f64 = 4.0;
const NJY: f64 = 2.0;
const SKY: f64 = 400.0;

/// The light of a star with a Moffat profile within this many pixels.
fn within(radius: f64, fwhm: f64) -> f64 {
    let alpha2 = (fwhm / 2.0).powi(2) / (2_f64.powf(1.0 / 3.0) - 1.0);
    1.0 - (1.0 + radius * radius / alpha2).powi(-2)
}

/// Stars brighter towards one side, all of them away from the middle.
fn stars(random: &mut Random) -> Vec<([f64; 2], f64)> {
    (0..15 * 15)
        .filter(|i| *i != 112)
        .map(|i| {
            let mut place = |k: usize| (k * 60) as f64 + 30.0 + 16.0 * random.uniform();
            let at = [place(i / 15), place(i % 15)];
            (at, 4000.0 * 15_f64.powf(random.uniform()))
        })
        .collect()
}

fn image(sources: &[([f64; 2], f64)], fwhm: f64, shift: [f64; 2], seed: u64) -> Image {
    let mut random = Random(seed);
    let alpha2 = (fwhm / 2.0).powi(2) / (2_f64.powf(1.0 / 3.0) - 1.0);
    let mut light = Array2::from_elem((SIDE, SIDE), SKY);
    for (at, flux) in sources {
        let at = [at[0] + shift[0], at[1] + shift[1]];
        let near = |at: f64| {
            let middle = at.round() as i64;
            (middle - 45..middle + 46).filter(|p| (0..SIDE as i64).contains(p))
        };
        for (y, x) in near(at[0]).flat_map(|y| near(at[1]).map(move |x| (y, x))) {
            let r2 = (y as f64 - at[0]).powi(2) + (x as f64 - at[1]).powi(2);
            let profile = (1.0 + r2 / alpha2).powi(-3) * 2.0 / (std::f64::consts::PI * alpha2);
            light[[y as usize, x as usize]] += flux / NJY * profile;
        }
    }
    let header = format!(
        "CTYPE1  = 'RA---TAN'\nCTYPE2  = 'DEC--TAN'\nCRVAL1  = 150.0\nCRVAL2  = 2.0\n\
         CRPIX1  = {}\nCRPIX2  = {}\nCD1_1   = -7.3E-5\nCD2_2   = 7.3E-5\n",
        450.0 + shift[1],
        450.0 + shift[0]
    );
    Image {
        data: light.mapv(|v| (v + (v / GAIN).sqrt() * random.normal()) as f32),
        suspect: None,
        rays_marked: true,
        rays: None,
        access: None,
        scatter: None,
        noise: Noise::Gain(GAIN),
        wcs: Wcs::Fits(Box::new(
            skydiff::Wcs::from_header(&Header::new(&header)).unwrap(),
        )),
        camera: Camera {
            width: None,
            crowded: None,
            nearest: Some(100),
            sky_cell: 128,
            cutout: 1024,
            half_width: 1,
            kernel_degree: 2,
            interpolation: Interpolation::Lanczos3,
            sharp: false,
            dark_defects: false,
            at_edges: None,
            spikes: None,
            farthest: 3.0,
        },
        band: "r".into(),
        mjd: 58_000.0,
        njy: NJY,
        nominal_area: None,
        linear: 40_000.0,
        light: Light::Within {
            radius: 12.0,
            share: within(12.0, fwhm),
        },
        model: None,
    }
}

#[test]
fn fluxes_are_right_in_any_seeing() {
    let stars = stars(&mut Random(5));
    let at = [452.3, 448.7];
    let with = |flux: f64| [stars.as_slice(), &[(at, flux)]].concat();
    let template = image(&stars, 3.5, [0.0, 0.0], 21);
    let asked = template.wcs.sky([at[0] + 0.8, at[1] - 0.6]);
    let put = [20_000.0, 3000.0, 0.0];
    let exposures = [
        image(&with(put[0]), 4.2, [3.4, -2.7], 22),
        image(&with(put[1]), 2.4, [-1.2, 0.6], 23),
        image(&with(put[2]), 5.0, [0.5, 5.5], 24),
    ]
    .map(|image| Exposure::new(image, asked).unwrap());
    let widths = exposures.each_ref().map(|e| e.psf.scale());
    for (width, fwhm) in widths.iter().zip([4.2, 2.4, 5.0]) {
        // This profile peaks like a Gaussian 0.4 times as wide.
        assert!((width / (0.4 * fwhm) - 1.0).abs() < 0.1, "{widths:?}");
    }
    let template = Exposure::new(template, asked).unwrap();
    let curve = light_curve(&exposures, &[template], asked, Aim::Near);
    assert!((curve.offset.unwrap() - 0.263).abs() < 0.02, "{curve:?}");
    for (point, flux) in curve.points.iter().zip(put) {
        let point = point.as_ref().unwrap();
        let off = (point.flux - flux) / point.error.hypot(0.01 * flux);
        assert!(off.abs() < 3.0, "{point:?}, and {flux} was put in");
        assert!((40.0..300.0).contains(&point.error), "{point:?}");
    }
}
