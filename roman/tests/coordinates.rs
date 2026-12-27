use std::fs::File as Open;
use std::path::Path;

use roman::{File, Wcs, separation, unit_vector};

fn wcs() -> Wcs {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/wcs.asdf");
    let file = File::read(Open::open(path).unwrap()).unwrap();
    Wcs::from_node(file.tree().at("wcs").unwrap(), (4088, 4088)).unwrap()
}

#[test]
fn positions_agree_with_the_gwcs_package() {
    // `[y, x]` and the right ascension and declination there, of the exposure
    // r0108413002001002001_0001_wfi02_f158.
    let expected = [
        ([0.0, 0.0], [263.97484523393723, 73.275235874702]),
        ([0.0, 4087.0], [264.3480384926439, 73.3370741547676]),
        ([4087.0, 0.0], [264.18468149214016, 73.17157101342184]),
        ([4087.0, 4087.0], [264.5588676431205, 73.23351371171138]),
        ([2043.5, 2043.5], [264.2659872847749, 73.25484382902494]),
        ([3000.75, 512.25], [264.17541721237797, 73.20719385628705]),
        ([777.7, 3333.3], [264.3189247113438, 73.30627585105657]),
    ];
    let wcs = wcs();
    for (pixel, sky) in expected {
        let off = separation(wcs.direction(pixel), unit_vector(sky));
        assert!(off < 1e-8, "{off} arcseconds off at {pixel:?}");
        let back = wcs.pixel(sky).unwrap();
        assert!((back[0] - pixel[0]).hypot(back[1] - pixel[1]) < 1e-7);
    }
}

#[test]
fn a_part_of_the_image_has_the_same_sky() {
    let (wcs, at) = (wcs(), [1500.25, 700.75]);
    let part = wcs.part([1400, 600]);
    assert_eq!(part.sky([100.25, 100.75]), wcs.sky(at));
    assert!((part.pixel_area([100.25, 100.75]) / wcs.pixel_area(at) - 1.0).abs() < 1e-9);
}

#[test]
fn places_far_from_the_image_are_not_on_it() {
    let wcs = wcs();
    let far = wcs.sky([2000.0, 2000.0]);
    let found = wcs.pixel([far[0] + 180.0, -far[1]]);
    assert!(found.is_none_or(|p| p.iter().any(|p| !(0.0..4088.0).contains(p))));
}
