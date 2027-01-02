//! From simulated images, whose pixels are wider than the PSF, to an alert.

#[path = "../../phot/tests/common/mod.rs"]
mod common;

use std::sync::{Arc, Mutex};

use alerts::{
    Area, Candidate, Error, FEATURES, Grid, Job, Model, Pack, Packed, Packets, Quality, Stacks,
    Store, Stored, Subtraction, Survey, choose, examine, measure, stack,
};
use apache_avro::types::Value;
use common::Random;
use ndarray::Array2;
use phot::{Camera, Exposure, Image, Light, Noise, Spikes, Wcs};
use serde_json::json;
use skydiff::{Fits, Header, Interpolation};

const SIDE: usize = 640;
const NOISE: f64 = 10.0;
const WIDTH: f64 = 0.55;
/// Degrees.
const PIXEL: f64 = 0.11 / 3600.0;

/// The part of the light of a source in a pixel this far from it along one axis.
fn part(d: f64, width: f64) -> f64 {
    const STEPS: usize = 12;
    let at = |i: usize| (d - 0.5 + (i as f64 + 0.5) / STEPS as f64) / width;
    let sum: f64 = (0..STEPS).map(|i| (-0.5 * at(i).powi(2)).exp()).sum();
    sum / STEPS as f64 / (width * std::f64::consts::TAU.sqrt())
}

/// Position on the first image, flux and width.
type Source = ([f64; 2], f64, f64);

fn field() -> Vec<Source> {
    let mut random = Random(3);
    let mut sources = Vec::new();
    for i in 0..13 * 13 {
        let mut place = |k: usize| (k * 48) as f64 + 24.0 + 10.0 * random.uniform();
        let at = [place(i / 13), place(i % 13)];
        // One in three is a galaxy.
        let width = if i % 3 == 2 { 2.5 } else { WIDTH };
        sources.push((at, 3000.0 * 20_f64.powf(random.uniform()), width));
    }
    sources
}

fn exposure(sources: &[Source], shift: [f64; 2], mjd: f64, seed: u64) -> Exposure {
    Exposure::whole(image(sources, shift, mjd, seed)).unwrap()
}

fn image(sources: &[Source], shift: [f64; 2], mjd: f64, seed: u64) -> Image {
    let mut random = Random(seed);
    let mut light = Array2::<f64>::zeros((SIDE, SIDE));
    for (at, flux, width) in sources {
        let at = [at[0] + shift[0], at[1] + shift[1]];
        let near = |at: f64| {
            let middle = at.round() as i64;
            (middle - 12..middle + 13).filter(|p| (0..SIDE as i64).contains(p))
        };
        for y in near(at[0]) {
            for x in near(at[1]) {
                light[[y as usize, x as usize]] +=
                    flux * part(y as f64 - at[0], *width) * part(x as f64 - at[1], *width);
            }
        }
    }
    let variance = light.mapv(|v| NOISE * NOISE + v);
    let header = format!(
        "CTYPE1  = 'RA---TAN'\nCTYPE2  = 'DEC--TAN'\nCRVAL1  = 150.0\nCRVAL2  = 2.0\n\
         CRPIX1  = {}\nCRPIX2  = {}\nCD1_1   = -{PIXEL}\nCD2_2   = {PIXEL}\n",
        321.0 + shift[1],
        321.0 + shift[0]
    );
    Image {
        data: Array2::from_shape_fn((SIDE, SIDE), |p| {
            (light[p] + variance[p].sqrt() * random.normal()) as f32
        }),
        suspect: None,
        rays_marked: true,
        rays: None,
        access: None,
        scatter: None,
        noise: Noise::Error(variance.mapv(|v| v.sqrt() as f32)),
        wcs: Wcs::Fits(Box::new(
            skydiff::Wcs::from_header(&Header::new(&header)).unwrap(),
        )),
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
        mjd,
        njy: 1.0,
        nominal_area: None,
        linear: 1e6,
        light: Light::All,
        model: None,
    }
}

/// Gives everything the same score.
fn model() -> Model {
    let model = json!({"name": "all", "threshold": 0.5, "features": FEATURES.to_vec(), "base": 2.2, "trees": []});
    serde_json::from_value(model).unwrap()
}

/// Subtracts four earlier images from a new one and measures it.
fn pack(science: &Exposure, earlier: &[Source], name: &str, model: &Model) -> Pack {
    let mut subtraction = Subtraction::new(science);
    let shifts = [[0.3, 0.1], [2.62, -1.4], [-3.17, 4.83], [5.9, 3.55]];
    for (i, shift) in shifts.into_iter().enumerate() {
        let reference = exposure(earlier, shift, 61_300.0 + i as f64 / 100.0, 40 + i as u64);
        subtraction.add(&reference).unwrap();
    }
    let subtracted = subtraction.finish().unwrap();
    examine(name, science, &subtracted, &[], 5.0, Some(model)).unwrap()
}

fn field_of<'a>(record: &'a Value, name: &str) -> &'a Value {
    let Value::Record(fields) = record else {
        panic!("{record:?} is no record");
    };
    let (_, value) = fields.iter().find(|(own, _)| own == name).unwrap();
    match value {
        Value::Union(_, value) => value,
        value => value,
    }
}

#[test]
fn a_new_source_becomes_an_alert() {
    let earlier = field();
    // On the side of a galaxy.
    let (host, ..) = earlier[7 * 13 + 4];
    let galaxy = earlier.iter().find(|s| s.0 == host).unwrap();
    assert!(galaxy.2 > 1.0);
    let at = [host[0] + 3.3, host[1] - 2.4];
    let now = [earlier.as_slice(), &[(at, 3000.0, WIDTH)]].concat();

    let folder = std::env::temp_dir().join(format!("skydiff-alerts-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let model = model();
    let mut paths = Vec::new();
    let mut sky = [0.0; 2];
    for (i, shift) in [[0.0, 0.0], [7.4, -3.7]].into_iter().enumerate() {
        let name = format!("r0104903003001002001_000{}_wfi07_f158", i + 1);
        let science = exposure(&now, shift, 61_375.0 + i as f64 / 100.0, 50 + i as u64);
        let pack = pack(&science, &earlier, &name, &model);
        sky = science.wcs.sky([at[0] + shift[0], at[1] + shift[1]]);
        let off = |sky2: [f64; 2]| (sky2[0] - sky[0]).hypot(sky2[1] - sky[1]) / PIXEL;
        let candidates = &pack.header.candidates;
        let found = candidates.iter().find(|c| off(c.sky) < 0.3);
        let found = found.unwrap_or_else(|| panic!("not found among {}", candidates.len()));
        let error = found.error.hypot(0.03 * 3000.0);
        assert!((found.flux - 3000.0).abs() < 4.0 * error, "{found:?}");
        // Bright sources leave something, but blank sky nothing.
        let blank = candidates.iter().filter(|c| {
            let at = [c.at[0] - shift[0], c.at[1] - shift[1]];
            now.iter()
                .all(|(s, ..)| (s[0] - at[0]).hypot(s[1] - at[1]) > 6.0)
        });
        assert!(blank.count() < 3);
        // The stored maps give the same flux.
        let path = folder.join(format!("{name}.pack"));
        pack.write(&path).unwrap();
        let forced = Packed::open(&path).unwrap().fluxes(&[sky]).unwrap()[0].unwrap();
        assert!((forced.flux / found.flux - 1.0).abs() < 0.2, "{forced:?}");
        // So does the image of them, at the middle of the nearest pixel.
        let packed = Packed::open(&path).unwrap();
        let fits = folder.join(format!("{name}.fits"));
        packed.write_fits(&fits).unwrap();
        let mut fits = Fits::open(&fits).unwrap();
        let near = found.at.map(f64::round);
        let wcs = skydiff::Wcs::from_header(&fits.headers()[0]).unwrap();
        let middle = wcs.sky(near);
        let there = packed.fluxes(&[middle]).unwrap()[0].unwrap();
        for (part, value) in [(0, there.flux), (1, there.error)] {
            let image = fits.image(part).unwrap();
            assert_eq!(image.dim(), (SIDE, SIDE));
            let shown = f64::from(image[near.map(|v| v as usize)]);
            assert!((shown / value - 1.0).abs() < 1e-3, "{shown} {value}");
        }
        paths.push(path);
    }

    let mut store = Store::open(&folder.join("store.sqlite")).unwrap();
    store.add(&paths, 0.5).unwrap();
    assert_eq!(store.add(&paths, 0.5).unwrap(), Vec::<i64>::new());
    let sources = store.unsent(0.5).unwrap();
    let place = |s: &&alerts::Source| (s.sky[0] - sky[0]).hypot(s.sky[1] - sky[1]) < 0.5 * PIXEL;
    let same: Vec<_> = sources.iter().filter(place).collect();
    let [first, last] = same[..] else {
        panic!("{same:?}")
    };
    assert_eq!(first.object, last.object);
    assert!(first.image.mjd < last.image.mjd);

    // Parts of the sky that are linked on their own show the same.
    let mut part = Store::open(&folder.join("part.sqlite")).unwrap();
    assert_eq!(part.register(&paths).unwrap(), 2);
    part.part(7).unwrap();
    let area = Area {
        ra: [sky[0] - 0.2, sky[0] + 0.2],
        dec: [sky[1] - 0.2, sky[1] + 0.2],
    };
    part.link(&area, 0.5, 0.5).unwrap();
    let all = |sources: &[alerts::Source]| {
        let about = |s: &alerts::Source| (s.image.name.clone(), s.candidate, s.sky);
        sources.iter().map(about).collect::<Vec<_>>()
    };
    let own = part.unsent(0.5).unwrap();
    assert_eq!(all(&own), all(&sources));
    let mut totals = own.iter().zip(&sources).map(|(a, b)| a.total - b.total);
    assert!(totals.all(|off| off.abs() < 1e-5));
    assert!(own.iter().all(|s| s.object - first.object >= 6_999_000_000));
    let points = |store: &Store, s: &alerts::Source| store.points(s.object).unwrap().len();
    assert_eq!(points(&part, &own[0]), points(&store, &sources[0]));

    let packets = Packets::new(0.5, "test").unwrap();
    let shown = Pack::shown(&last.image.pack, &[last.candidate]).unwrap();
    assert_eq!(shown.1[last.candidate].side, 63);
    let history = store.history(last.object).unwrap();
    let alert = packets.alert(last, &history, &shown, 61_376.0).unwrap();
    let message = packets.message(alert.clone()).unwrap();
    assert_eq!(message[..5], [0, 0, 0, 0, 10]);
    let datum = apache_avro::from_avro_datum(packets.schema(), &mut &message[5..], None);
    assert_eq!(datum.unwrap(), alert);
    let file = folder.join("alerts.avro");
    packets.write(&file, vec![alert]).unwrap();
    let from = std::fs::File::open(&file).unwrap();
    let read: Vec<Value> = apache_avro::Reader::new(from)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let [alert] = &read[..] else {
        panic!("one alert")
    };
    let object = field_of(alert, "diaObject");
    assert_eq!(field_of(object, "nDiaSources"), &Value::Int(2));
    let Value::Array(before) = field_of(alert, "prvDiaSources") else {
        panic!()
    };
    let Value::Array(points) = field_of(alert, "prvDiaForcedSources") else {
        panic!()
    };
    assert_eq!((before.len(), points.len()), (1, 2));
    let nearest = |kind: &str| {
        let Value::Array(matches) = field_of(alert, kind) else {
            panic!()
        };
        let number = |name: &str| match field_of(&matches[0], name) {
            Value::Float(v) => f64::from(*v),
            v => panic!("{v:?}"),
        };
        [
            "sep",
            "classStar",
            "magAuto",
            "halfLightRadius",
            "elongation",
        ]
        .map(number)
    };
    let [away, point, magnitude, half, elongation] = nearest("refGalaxyMatches");
    assert!(
        (away / (3600.0 * PIXEL * 3.3_f64.hypot(2.4)) - 1.0).abs() < 0.05,
        "{away}"
    );
    assert!(
        (half / (3600.0 * PIXEL * 1.177 * galaxy.2) - 1.0).abs() < 0.1,
        "{half}"
    );
    assert!(
        (magnitude - 31.4 + 2.5 * galaxy.1.log10()).abs() < 0.1,
        "{magnitude}"
    );
    assert!(point < 0.1 && elongation < 1.1, "{point} {elongation}");
    let [away, point, ..] = nearest("refStarMatches");
    assert!(away > 1.0 && point > 0.8, "{away} {point}");
    let Value::Bytes(cutout) = field_of(alert, "cutoutDifference") else {
        panic!()
    };
    assert!(cutout.starts_with(b"SIMPLE  =                    T"));

    store
        .sent(&sources.iter().map(|s| s.id).collect::<Vec<_>>(), 61_376.0)
        .unwrap();
    assert!(store.unsent(0.5).unwrap().is_empty());
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn alerts_of_jwst_have_the_same_schema() {
    let earlier = field();
    let at = [300.0, 420.0];
    let now = [earlier.as_slice(), &[(at, 6000.0, WIDTH)]].concat();
    let mut science = exposure(&now, [0.0; 2], 61_375.0, 90);
    science.band = "F115W".into();
    let sky = science.wcs.sky(at);
    let name = "jw01727053001_02101_00003_nrcb4";
    let folder = std::env::temp_dir().join(format!("skydiff-jwst-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{name}.pack"));
    pack(&science, &earlier, name, &model())
        .write(&path)
        .unwrap();
    let mut store = Store::open(&folder.join("store.sqlite")).unwrap();
    store.add(&[path], 0.5).unwrap();
    let sources = store.unsent(0.5).unwrap();
    let place = |s: &&alerts::Source| (s.sky[0] - sky[0]).hypot(s.sky[1] - sky[1]) < 0.5 * PIXEL;
    let source = sources.iter().find(place).unwrap();

    let packets = Packets::new(0.5, "test").unwrap();
    let shown = Pack::shown(&source.image.pack, &[source.candidate]).unwrap();
    let history = store.history(source.object).unwrap();
    let alert = packets.alert(source, &history, &shown, 61_376.0).unwrap();
    assert_eq!(
        packets.message(alert.clone()).unwrap()[..5],
        [0, 0, 0, 0, 10]
    );
    let about = field_of(&alert, "diaSource");
    for (field, number) in [
        ("detector", 9),
        ("program", 1727),
        ("observation", 53),
        ("visit", 1),
        ("exposure", 3),
    ] {
        assert_eq!(field_of(about, field), &Value::Int(number), "{field}");
    }
    for field in ["plan", "pass", "segment", "survey", "programCategory"] {
        assert_eq!(field_of(about, field), &Value::Null, "{field}");
    }
    assert_eq!(field_of(about, "band"), &Value::String("F115W".into()));
    assert_eq!(
        field_of(about, "observationId"),
        &Value::String(name.into())
    );
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Who may see the alert of an image may not see all images before it.
#[test]
fn alerts_of_ztf_only_have_what_their_readers_may_see() {
    let earlier = field();
    let at = [300.0, 420.0];
    let now = [earlier.as_slice(), &[(at, 6000.0, WIDTH)]].concat();
    let folder = std::env::temp_dir().join(format!("skydiff-access-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let packs = [Some(2), Some(1), None, Some(2)].into_iter().enumerate();
    let packs = packs.map(|(i, access)| {
        let mut science = exposure(&now, [0.0; 2], 61_375.0 + i as f64, 90 + i as u64);
        science.access = access;
        let name = format!("ztf_2018060927566{i}_000679_zr_c04_o_q3");
        let path = folder.join(format!("{name}.pack"));
        let pack = pack(&science, &earlier, &name, &model());
        pack.write(&path).unwrap();
        path
    });
    let packs: Vec<_> = packs.collect();
    let sky = exposure(&now, [0.0; 2], 0.0, 1).wcs.sky(at);
    let mut store = Store::open(&folder.join("store.sqlite")).unwrap();
    store.add(&packs, 0.5).unwrap();

    let sources = store.unsent(0.5).unwrap();
    let place = |s: &&alerts::Source| (s.sky[0] - sky[0]).hypot(s.sky[1] - sky[1]) < 0.5 * PIXEL;
    let mut sources: Vec<_> = sources.iter().filter(place).collect();
    sources.sort_by(|a, b| a.mjd.total_cmp(&b.mjd));
    let packets = Packets::new(0.5, "test").unwrap();
    let history = store.history(sources[0].object).unwrap();
    let text = |access: &str| Value::String(access.into());
    for (source, access, before) in [
        (sources[0], text("2"), 0),
        (sources[1], text("1"), 0),
        (sources[2], Value::Null, 2),
        (sources[3], text("2"), 2),
    ] {
        let shown = Pack::shown(&source.image.pack, &[source.candidate]).unwrap();
        let alert = packets.alert(source, &history, &shown, 61_380.0).unwrap();
        assert_eq!(
            field_of(field_of(&alert, "diaSource"), "programCategory"),
            &access
        );
        for (list, count) in [
            ("prvDiaSources", before),
            ("prvDiaForcedSources", before + 1),
        ] {
            let Value::Array(points) = field_of(&alert, list) else {
                panic!("{list}")
            };
            assert_eq!(points.len(), count, "{list} for {access:?}");
        }
    }

    let none = |_: &str| Ok(None);
    for (first, count, access) in [(0, 2, Some(2)), (1, 1, Some(1)), (0, 4, None)] {
        let images = &store.taken("F158", [0.0, 1e6]).unwrap()[first..first + count];
        let cell = images[0].grid().cell(sky);
        let window = [61_374.0, 8.0];
        let stacked = stack(images, &none, &[], cell, window, (1, 5.0)).unwrap();
        assert_eq!(stacked.unwrap().header.access, access);
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

/// As an image from the ground shows them, with stars this wide.
fn from_the_ground(sources: &[Source], width: f64, shift: [f64; 2], seed: u64) -> Exposure {
    let wider = |own: f64| {
        if own == WIDTH {
            width
        } else {
            own.hypot(width)
        }
    };
    let seen = sources
        .iter()
        .map(|(at, flux, own)| (*at, *flux, wider(*own)));
    let mut image = image(&seen.collect::<Vec<_>>(), shift, 61_375.0, seed);
    image.camera = Camera {
        width: None,
        nearest: Some(100),
        interpolation: Interpolation::Lanczos3,
        sharp: false,
        ..image.camera
    };
    Exposure::whole(image).unwrap()
}

#[test]
fn an_image_from_the_ground_is_matched_to_its_reference() {
    let earlier = field();
    let new = [([300.0, 420.0], 4000.0), ([190.0, 200.0], 9000.0)];
    let more: Vec<Source> = new.iter().map(|(at, flux)| (*at, *flux, WIDTH)).collect();
    let science = from_the_ground(&[earlier.clone(), more].concat(), 1.3, [0.0; 2], 90);
    let mut subtraction = Subtraction::new(&science);
    let reference = from_the_ground(&earlier, 1.0, [2.62, -1.4], 91);
    subtraction.add(&reference).unwrap();
    let subtracted = subtraction.finish().unwrap();
    let name = "ztf_20180609275660_000679_zr_c04_o_q3";
    let pack = examine(name, &science, &subtracted, &[], 5.0, Some(&model())).unwrap();

    for (at, flux) in new {
        let near = |one: &&Candidate| (one.at[0] - at[0]).hypot(one.at[1] - at[1]) < 0.3;
        let found = pack.header.candidates.iter().find(near).unwrap();
        assert!((found.flux / flux - 1.0).abs() < 4.0 * found.error / flux + 0.02);
        assert!(found.chi2 < 2.0);
    }
    let others = pack.header.candidates.len() - new.len();
    assert!(others <= 3, "{others} others");
}

#[test]
fn a_source_near_the_edge_of_an_image_from_the_ground_is_found() {
    let earlier = field();
    let new = [([300.0, 16.0], 6000.0), ([622.0, 430.0], 6000.0)];
    let more: Vec<Source> = new.iter().map(|(at, flux)| (*at, *flux, WIDTH)).collect();
    let science = from_the_ground(&[earlier.clone(), more].concat(), 1.3, [0.0; 2], 95);
    let mut subtraction = Subtraction::new(&science);
    let reference = from_the_ground(&earlier, 1.0, [-2.62, 1.4], 96);
    subtraction.add(&reference).unwrap();
    let subtracted = subtraction.finish().unwrap();
    let name = "ztf_20180609275660_000679_zr_c04_o_q3";
    let pack = examine(name, &science, &subtracted, &[], 5.0, None).unwrap();
    for (at, flux) in new {
        let near = |one: &&Candidate| (one.at[0] - at[0]).hypot(one.at[1] - at[1]) < 0.3;
        let found = pack.header.candidates.iter().find(near).unwrap();
        assert!((found.flux / flux - 1.0).abs() < 4.0 * found.error / flux + 0.02);
    }
}

#[test]
fn sources_are_added_to_stars_and_galaxies_but_not_to_cosmic_rays() {
    let sources = field();
    let mut image = from_the_ground(&sources, 1.7, [0.0; 2], 94);
    let rays: Vec<[usize; 2]> = (0..40)
        .map(|i| [50 + 48 * (i / 8), 50 + 48 * (i % 8)])
        .collect();
    for [y, x] in &rays {
        for k in 0..9 {
            image.image[[y + k, x + k / 2]] = 3000.0;
            image.image[[y + k, x + k / 2 + 1]] = 2500.0;
        }
    }
    let fakes = choose(&image, 900, [1000.0, 10_000.0], "image");
    // No more than there are sources, and two others for each.
    assert!((150..=510).contains(&fakes.len()), "{}", fakes.len());
    let places: Vec<[f64; 2]> = fakes
        .iter()
        .map(|fake| image.wcs.pixel(fake.sky).unwrap())
        .collect();
    let apart = |a: &[f64; 2], b: &[f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    for (i, at) in places.iter().enumerate() {
        assert!(places[..i].iter().all(|other| apart(at, other) > 9.9));
        if i % 3 == 2 {
            assert!(sources.iter().any(|(source, ..)| apart(at, source) < 1.0));
        }
    }
}

#[test]
fn the_light_of_a_source_in_each_reference_from_the_ground_is_known() {
    let (at, flux) = ([300.0, 420.0], 8000.0);
    let with = |flux: f64| [field(), vec![(at, flux, WIDTH)]].concat();
    let science = from_the_ground(&with(flux), 1.3, [0.0; 2], 90);
    let mut subtraction = Subtraction::new(&science);
    let references = [(0.0, 1.0, [2.62, -1.4]), (3000.0, 1.5, [-3.3, 0.8])];
    for (i, (flux, width, shift)) in references.into_iter().enumerate() {
        let reference = from_the_ground(&with(flux), width, shift, 91 + i as u64);
        subtraction.add(&reference).unwrap();
    }
    assert_eq!(subtraction.len(), 2);
    let subtracted = subtraction.finish().unwrap();
    let name = "c4d_261227_044809_ooi_r_dsl_ccd28";
    let pack = examine(name, &science, &subtracted, &[], 5.0, Some(&model())).unwrap();
    let near = |one: &&Candidate| (one.at[0] - at[0]).hypot(one.at[1] - at[1]) < 0.3;
    let found = pack.header.candidates.iter().find(near).unwrap();

    let path = std::env::temp_dir().join(format!("skydiff-shares-{}", std::process::id()));
    pack.write(&path).unwrap();
    let shares = Packed::open(&path).unwrap().shares(&[found.sky]).unwrap();
    std::fs::remove_file(&path).unwrap();
    let shares = shares[0].as_ref().unwrap();
    // The sharper reference shows faint sources better.
    assert!(shares[0] > 0.55 && (shares[0] + shares[1] - 1.0).abs() < 1e-6);
    let whole = found.flux + 3000.0 * shares[1];
    assert!((whole / flux - 1.0).abs() < 4.0 * found.error / flux + 0.02);
}

#[test]
fn what_spikes_leave_is_no_source() {
    let mut random = Random(8);
    // Between the rows of sources.
    let row = 5.0 * 48.0 + 5.0;
    let star = ([row, 250.0], 200_000.0, 2.5);
    let earlier = [field().as_slice(), &[star]].concat();
    let spike = (20..120).filter(|i| (i - 50_i32).abs() > 2).map(|i| {
        let flux = 1000.0 * random.uniform();
        ([row, 5.0 * f64::from(i)], flux, 1.0)
    });
    let at = [row, 332.0];
    let new = (at, 20_000.0, WIDTH);
    let now: Vec<Source> = earlier.iter().copied().chain(spike).chain([new]).collect();
    let mut science = exposure(&now, [0.0; 2], 61_375.0, 95);
    let found = |science: &Exposure| {
        let name = "r0104903003001001002_0001_wfi07_f158";
        let pack = pack(science, &earlier, name, &model());
        let on = |c: &[f64; 2]| (c[0] - row).abs() < 3.0 && (c[1] - star.0[1]).abs() > 16.0;
        let all = pack.header.candidates.iter().map(|c| c.at);
        all.filter(on).collect::<Vec<_>>()
    };
    assert!(found(&science).len() > 20);
    science.camera.spikes = Some(Spikes {
        directions: &[0.0, 180.0],
        loose: 0.0,
        between: 12.0,
        least: 2,
        fades: false,
        halo: false,
    });
    let left = found(&science);
    assert_eq!(left.len(), 1, "{left:?}");
    assert!((left[0][1] - at[1]).abs() < 0.3, "{left:?}");
}

#[test]
fn a_star_that_changes_is_found_where_it_is() {
    let earlier = field();
    let star = (0..earlier.len())
        .filter(|i| i % 3 != 2 && (3..10).contains(&(i / 13)) && (3..10).contains(&(i % 13)))
        .max_by(|a, b| earlier[*a].1.total_cmp(&earlier[*b].1))
        .unwrap();
    let mut now = earlier.clone();
    let change = 0.3 * now[star].1;
    now[star].1 += change;
    let science = exposure(&now, [0.0; 2], 61_375.0, 60);
    let model = model();
    let pack = pack(
        &science,
        &earlier,
        "r0104903003001002001_0003_wfi07_f158",
        &model,
    );
    let at = now[star].0;
    let off = |c: &&alerts::Candidate| (c.at[0] - at[0]).hypot(c.at[1] - at[1]) < 0.3;
    let found = pack.header.candidates.iter().find(off).unwrap();
    assert!(
        (found.flux / change - 1.0).abs() < 0.2,
        "{found:?} for {change}"
    );
    assert!(found.flux > 5.0 * found.error);
}

#[test]
fn an_image_with_poor_coordinates_takes_those_of_a_reference() {
    let earlier = field();
    let at = [300.0, 420.0];
    let now = [earlier.as_slice(), &[(at, 6000.0, WIDTH)]].concat();
    let mut science = exposure(&now, [0.0; 2], 61_375.0, 70);
    let sky = science.wcs.sky(at);
    // A pixel away in the middle, and half of one more at the edges.
    let header = format!(
        "CTYPE1  = 'RA---TAN'\nCTYPE2  = 'DEC--TAN'\nCRVAL1  = 150.0\nCRVAL2  = 2.0\n\
         CRPIX1  = 321.8\nCRPIX2  = 320.4\nCD1_1   = -{}\nCD2_2   = {PIXEL}\nCD1_2   = {}\n",
        PIXEL * 1.0015,
        PIXEL * 0.0015
    );
    let wcs = skydiff::Wcs::from_header(&Header::new(&header)).unwrap();
    science.wcs = Wcs::Fits(Box::new(wcs));
    let model = model();
    let name = "r0104903003001002001_0004_wfi07_f158";
    let off = |pack: &Pack| {
        let near = |c: &&alerts::Candidate| (c.at[0] - at[0]).hypot(c.at[1] - at[1]) < 0.3;
        let found = pack.header.candidates.iter().find(near).unwrap().sky;
        (found[0] - sky[0]).hypot(found[1] - sky[1]) / PIXEL
    };
    let own = pack(&science, &earlier, name, &model);
    science.scatter = Some(0.2);
    let better = pack(&science, &earlier, name, &model);
    assert!(off(&own) > 0.7 && off(&better) < 0.1);
    assert!(better.header.candidates.len() <= own.header.candidates.len() + 2);
}

#[test]
fn references_with_poor_coordinates_do_not_move_an_image() {
    let earlier = field();
    let at = [300.0, 420.0];
    let now = [earlier.as_slice(), &[(at, 6000.0, WIDTH)]].concat();
    let science = exposure(&now, [0.0; 2], 61_375.0, 80);
    let name = "r0104903003001002001_0005_wfi07_f158";
    let mut pack = pack(&science, &earlier, name, &model());
    let folder = std::env::temp_dir().join(format!("skydiff-placed-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{name}.pack"));
    let sky = science.wcs.sky(at);
    let mut off = |scatters: &[f64]| {
        let reference = |(i, scatter): (usize, &f64)| {
            let north = if *scatter > 0.1 { PIXEL } else { 0.0 };
            let quality = Quality {
                expected: 100,
                found: 100,
                shift: [0.0; 2],
                offset: [north, 0.0],
                scale: 1.0,
                scatter: Some(*scatter),
            };
            (format!("reference {i}"), 61_300.0, quality)
        };
        pack.header.references = scatters.iter().enumerate().map(reference).collect();
        pack.write(&path).unwrap();
        let mut store = Store::open(&folder.join(format!("{}.sqlite", scatters.len()))).unwrap();
        store.add(std::slice::from_ref(&path), 0.5).unwrap();
        let sources = store.unsent(0.5).unwrap();
        let off = |s: &alerts::Source| (s.sky[0] - sky[0]).hypot(s.sky[1] - sky[1]) / PIXEL;
        sources.iter().map(off).fold(f64::MAX, f64::min)
    };
    assert!(off(&[0.2]) < 0.1);
    assert!(off(&[0.2, 0.01, 0.2]) < 0.1);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn no_more_references_are_opened_than_are_needed() {
    let sources = field();
    let opened = Mutex::new(Vec::new());
    let get = |name: &str, _: Option<bool>| {
        opened.lock().unwrap().push(name.to_string());
        let seed = name.bytes().map(u64::from).sum();
        if name == "b" {
            return Err(Error::Input("cannot be read".into()));
        }
        Ok(Arc::new(exposure(&sources, [0.0; 2], 61_000.0, seed)))
    };
    let job: Job = serde_json::from_value(json!({
        "science": "new", "references": ["a", "b", "c", "d", "e"], "most": 2,
    }))
    .unwrap();
    let pack = measure(&job, None, &get, &|_| {}).unwrap();
    let used: Vec<&str> = pack
        .header
        .references
        .iter()
        .map(|r| r.0.as_str())
        .collect();
    assert_eq!(used, ["a", "c"]);
    let mut opened = opened.into_inner().unwrap();
    opened.sort();
    assert_eq!(opened, ["a", "b", "c", "new"]);
}

#[test]
fn a_stack_has_the_date_of_the_images_that_a_place_is_on() {
    let earlier = field();
    // Later images do not reach this far.
    let at = [615.25, 7.0 * 48.0 + 5.0];
    let now = [earlier.as_slice(), &[(at, 400.0, WIDTH)]].concat();
    let folder = std::env::temp_dir().join(format!("skydiff-dates-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let sky = exposure(&earlier, [0.0; 2], 61_375.0, 1).wcs.sky(at);
    let far = |a: [f64; 2]| (a[0] - sky[0]).hypot(a[1] - sky[1]) / PIXEL;
    let model = model();
    let packs = (0..6).map(|i| {
        let name = format!("r0104903003001002001_000{}_wfi07_f158", i + 1);
        let shift = [if i < 3 { 0.0 } else { 40.0 }, 5.37 * f64::from(i)];
        let science = exposure(&now, shift, 61_375.0 + f64::from(i), 70 + i as u64);
        let path = folder.join(format!("{name}.pack"));
        let pack = pack(&science, &earlier, &name, &model);
        pack.write(&path).unwrap();
        path
    });
    let packs: Vec<_> = packs.collect();
    let mut store = Store::open(&folder.join("store.sqlite")).unwrap();
    store.add(&packs, 0.5).unwrap();
    let images = store.taken("F158", [0.0, 1e6]).unwrap();
    let stacked = |images: &[Stored], threshold: f64| {
        let stack = stack(
            images,
            &|_| Ok(None),
            &[],
            Grid::Roman.cell(sky),
            [61_374.0, 8.0],
            (3, threshold),
        );
        let stack = stack.unwrap().unwrap();
        let path = folder.join(format!("{}.pack", stack.header.name));
        stack.write(&path).unwrap();
        path
    };
    // Nothing is found in the first.
    let some = [&images[..2], &images[4..5]].concat();
    let stacks = [stacked(&some, 1e9), stacked(&images, 5.0)];

    let mut both = [1, 2].map(|i| Store::open(&folder.join(format!("{i}.sqlite"))).unwrap());
    both[0].add(&stacks, 0.05).unwrap();
    both[1].register(&stacks).unwrap();
    let area = Area {
        ra: [149.9, 150.1],
        dec: [1.9, 2.1],
    };
    both[1].link(&area, 0.05, 0.05).unwrap();
    for stacks in both {
        let sources = stacks.unsent(0.05).unwrap();
        let source = sources.iter().find(|s| far(s.sky) < 0.5).unwrap();
        assert!((source.image.mjd - 61_377.5).abs() < 1e-6);
        assert!((source.mjd - 61_376.0).abs() < 0.1, "{}", source.mjd);
        let history = stacks.history(source.object).unwrap();
        let [first, second] = &history.points[..] else {
            panic!("{:?}", history.points)
        };
        assert!((first.mjd - 61_375.5).abs() < 0.1, "{}", first.mjd);
        assert_eq!(second.mjd, source.mjd);
        let shown = Pack::shown(&source.image.pack, &[source.candidate]).unwrap();
        let packets = Packets::stacked(0.05, "test").unwrap();
        let alert = packets.alert(source, &history, &shown, 61_384.0).unwrap();
        let date = &Value::Double(source.mjd);
        assert_eq!(field_of(field_of(&alert, "diaSource"), "midpointMjd"), date);
        let object = field_of(&alert, "diaObject");
        assert_eq!(field_of(object, "firstDiaSourceMjd"), date);
        assert_eq!(field_of(object, "lastDiaSourceMjd"), date);
        let Value::Array(points) = field_of(&alert, "prvDiaForcedSources") else {
            panic!("no fluxes")
        };
        assert_eq!(field_of(&points[1], "midpointMjd"), date);
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_source_too_faint_for_an_image_becomes_an_alert_of_a_stack() {
    let earlier = field();
    // As far from others as it can be, and a quarter of a pixel off the middle of one.
    let at = [7.0 * 48.0 + 5.25, 6.0 * 48.0 + 5.0];
    let near = |s: &Source| (s.0[0] - at[0]).hypot(s.0[1] - at[1]) < 12.0;
    assert!(!earlier.iter().any(near));
    let flux = 75.0;
    let now = [earlier.as_slice(), &[(at, flux, WIDTH)]].concat();
    let folder = std::env::temp_dir().join(format!("skydiff-stacks-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let model = model();
    let sky = exposure(&earlier, [0.0; 2], 61_375.0, 1).wcs.sky(at);
    let far = |a: [f64; 2]| (a[0] - sky[0]).hypot(a[1] - sky[1]) / PIXEL;
    let shifts = (0..8).map(|i| {
        [
            f64::from(i) * 5.37 - 14.0,
            f64::from(i * 3 % 8) * 4.71 - 11.0,
        ]
    });
    let packs = shifts.enumerate().map(|(i, shift)| {
        let name = format!("r0104903003001002001_000{}_wfi07_f158", i + 1);
        let science = exposure(&now, shift, 61_375.0 + i as f64, 70 + i as u64);
        let pack = pack(&science, &earlier, &name, &model);
        let there = pack.header.candidates.iter().filter(|c| far(c.sky) < 1.0);
        assert!(there.count() == 0, "one image is enough");
        let path = folder.join(format!("{name}.pack"));
        pack.write(&path).unwrap();
        path
    });
    let packs: Vec<_> = packs.collect();
    let mut store = Store::open(&folder.join("store.sqlite")).unwrap();
    store.add(&packs, 0.5).unwrap();

    assert_eq!(store.taken("F158", [61_375.0, 61_380.0]).unwrap().len(), 5);
    assert!(store.taken("F129", [0.0, 1e6]).unwrap().is_empty());
    let images = store.taken("F158", [0.0, 1e6]).unwrap();
    let cell = Grid::Roman.cell(sky);
    let none = |_: &str| Ok(None);
    assert!(
        stack(&images, &none, &[], cell, [61_374.0, 8.0], (9, 5.0))
            .unwrap()
            .is_none()
    );
    let stacked = stack(&images, &none, &[], cell, [61_374.0, 8.0], (3, 5.0))
        .unwrap()
        .unwrap();
    let found = stacked
        .header
        .candidates
        .iter()
        .filter(|c| far(c.sky) < 0.5);
    let found: Vec<_> = found.collect();
    let [found] = found[..] else {
        panic!("{found:?}")
    };
    assert!((found.flux - flux).abs() < 3.0 * found.error, "{found:?}");
    // All have the noise of the same four references.
    let best = (1.0_f64 / 8.0 + 1.0 / 4.0).sqrt() / (1.0_f64 + 1.0 / 4.0).sqrt();
    let share = found.error / images[0].depth / best;
    assert!((0.9..1.3).contains(&share), "{share}");
    for i in 0..9 {
        let [dy, dx] = [i / 3, i % 3].map(|k| 0.1 * f64::from(k - 1));
        let near = Grid::Roman.cell([sky[0] + dx, sky[1] + dy]);
        let beside = stack(&images, &none, &[], near, [61_374.0, 8.0], (3, 5.0)).unwrap();
        let depth = beside.map(|pack| pack.header.depth);
        assert!(depth.is_none_or(f64::is_finite), "{near:?}: {depth:?}");
    }
    let span = found.span.as_ref().unwrap();
    assert_eq!((span.images, span.places), (8, 8));
    assert!(
        span.single < 5.0 && span.rest > 4.0 && span.chi2 < 3.0,
        "{span:?}"
    );
    assert!((span.middle - 61_378.5).abs() < 0.5, "{span:?}");
    assert!(found.score >= Some(0.5), "{found:?}");

    // What was there long before is no news.
    let window = [61_374.0, 8.0];
    let again = stack(&images, &none, &images, cell, window, (3, 5.0));
    let again = again.unwrap().unwrap().header.candidates;
    let again = again.iter().find(|c| far(c.sky) < 0.5).unwrap();
    let theirs = again.span.as_ref().unwrap().theirs.unwrap();
    assert!((theirs[0] + flux).abs() < 3.0 * theirs[1], "{theirs:?}");
    assert!(again.score < Some(0.1), "{again:?}");

    let path = folder.join(format!("{}.pack", stacked.header.name));
    stacked.write(&path).unwrap();
    let forced = Packed::open(&path).unwrap().fluxes(&[sky]).unwrap()[0].unwrap();
    assert!((forced.flux / found.flux - 1.0).abs() < 0.1, "{forced:?}");
    let mut stacks = Store::open(&folder.join("stacks.sqlite")).unwrap();
    stacks.add(&[path], 0.3).unwrap();
    let sources = stacks.unsent(0.3).unwrap();
    let source = sources.iter().find(|s| far(s.sky) < 0.5).unwrap();
    let packets = Packets::stacked(0.3, "test").unwrap();
    let shown = Pack::shown(&source.image.pack, &[source.candidate]).unwrap();
    let history = stacks.history(source.object).unwrap();
    let alert = packets.alert(source, &history, &shown, 61_384.0).unwrap();
    let about = field_of(&alert, "stack");
    assert_eq!(field_of(about, "alertCadence"), &Value::Int(8 * 86_400));
    assert_eq!(field_of(about, "nImages"), &Value::Int(8));
    assert!(matches!(
        field_of(&alert, "cutoutDifference"),
        Value::Bytes(_)
    ));
    assert_eq!(field_of(&alert, "cutoutScience"), &Value::Null);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_survey_makes_stacks_of_its_images() {
    let earlier = field();
    let at = [7.0 * 48.0 + 5.25, 6.0 * 48.0 + 5.0];
    let now = [earlier.as_slice(), &[(at, 75.0, WIDTH)]].concat();
    let folder = std::env::temp_dir().join(format!("skydiff-live-{}", std::process::id()));
    let mut survey = Survey::new(&folder).unwrap();
    let stacks = [8.0, 7.0].map(|days| Stacks { days, topic: None });
    survey.stacks = stacks.into();
    let model = model();
    let wcs = exposure(&earlier, [0.0; 2], 61_375.0, 1).wcs;
    let sky = wcs.sky(at);
    let far = |a: [f64; 2]| (a[0] - sky[0]).hypot(a[1] - sky[1]) / PIXEL;
    let mut packs = Vec::new();
    for i in 0..9 {
        let name = format!("r0104903003001002001_000{}_wfi07_f158", i + 1);
        let shift = [
            f64::from(i) * 5.37 - 14.0,
            f64::from(i * 3 % 8) * 4.71 - 11.0,
        ];
        // The last one is after the first seven days.
        let mjd = 61_375.0 + f64::from(i) * 0.8 + if i == 8 { 3.0 } else { 0.0 };
        let path = folder.join(format!("packs/{name}.pack"));
        let science = exposure(&now, shift, mjd, 70 + i as u64);
        pack(&science, &earlier, &name, &model)
            .write(&path)
            .unwrap();
        packs.push(path);
    }
    let mut store = Store::open(&folder.join("store.sqlite")).unwrap();
    store.add(&packs, 0.0).unwrap();
    let alerts = folder.join("stacks/7d/alerts");
    let files = || std::fs::read_dir(&alerts).unwrap().count();
    survey.stack(&|_| ()).unwrap();
    let stacks = Store::open(&folder.join("stacks/7d/store.sqlite")).unwrap();
    let images = stacks.taken("F158", [0.0, 1e6]).unwrap();
    let cell = Grid::Roman.cell(sky);
    let of_cell = |image: &&Stored| Grid::Roman.cell(image.middle) == cell;
    let image = images.iter().find(of_cell).unwrap();
    let header = Pack::header(&image.pack).unwrap();
    assert_eq!(header.stacked.unwrap().images.len(), 8);
    let place = header.candidates.iter().position(|c| far(c.sky) < 0.5);
    let sources = (1..).map_while(|i| stacks.source(8_000_001_000_000_000 + i).ok());
    let mut sources = sources.filter(|s| s.image.id == image.id);
    let source = sources.find(|s| Some(s.candidate) == place).unwrap();
    assert!(source.sent && files() > 0);
    // The longer window has the same images.
    let packs = std::fs::read_dir(folder.join("stacks/8d/packs")).unwrap();
    assert_eq!(packs.count(), 0);
    // No window is stacked twice.
    let made = (images.len(), files());
    survey.stack(&|_| ()).unwrap();
    assert_eq!(
        (stacks.taken("F158", [0.0, 1e6]).unwrap().len(), files()),
        made
    );
    std::fs::remove_dir_all(&folder).unwrap();
}
