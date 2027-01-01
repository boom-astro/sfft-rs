//! What is read from the files of ZTF, DECam and ATLAS.

use std::path::PathBuf;

use phot::{Error, Image, Light, Noise, zero_file};

fn open(name: &str, position: [f64; 2]) -> Result<Image, Error> {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    Image::open(&data.join(name), position)
}

fn gain(image: &Image) -> f64 {
    match image.noise {
        Noise::Gain(gain) | Noise::Counts { gain, .. } => gain,
        Noise::Error(_) => panic!("the noise is given"),
    }
}

/// The pixels without a value.
fn missing(image: &Image) -> Vec<(usize, usize)> {
    let pixels = image.data.indexed_iter();
    pixels.filter(|(_, v)| v.is_nan()).map(|(p, _)| p).collect()
}

#[test]
fn a_ztf_exposure_has_its_mask_and_zero_point() {
    let name = "ztf_20180619298125_000584_zr_c15_o_q2_sciimg.fits";
    let image = open(name, [244.0, 22.0]).unwrap();
    assert_eq!((image.band.as_str(), image.data[[7, 0]]), ("ZTF_r", 1007.0));
    assert_eq!(missing(&image), [(2, 4), (2, 5)]);
    assert!((image.mjd - (58288.25 + 15.0 / 86400.0)).abs() < 1e-9);
    assert!((image.njy - 100.0).abs() < 1e-9 && gain(&image) == 6.2);
    let Light::Within { radius, share } = image.light else {
        panic!("{:?}", image.light);
    };
    assert!(radius == 7.0 && (share - 1.009253).abs() < 1e-6);
}

#[test]
fn a_ztf_reference_needs_no_mask() {
    let image = open("ztf_000584_zr_c15_q2_refimg.fits", [244.0, 22.0]).unwrap();
    assert!((image.mjd - 58_217.48).abs() < 1e-6 && image.light == Light::All);
    assert_eq!(missing(&image), [(0, 9)]);
    assert!((gain(&image) - 6.2 * 15.0 / 1.2).abs() < 1e-9);
}

#[test]
fn the_decam_detector_with_the_position_is_read() {
    let name = "c4d_180802_062754_ooi_i_v1.fits.fz";
    for (ra, zero, bad) in [(316.8, 1000.0, vec![]), (316.9, 1100.0, vec![(6, 2)])] {
        let image = open(name, [ra, -66.0]).unwrap();
        assert!((image.data[[9, 0]] - zero - 9.0).abs() < 0.02);
        assert_eq!(missing(&image), bad);
        assert_eq!(image.band, "i");
        assert!((image.njy - 1.0).abs() < 1e-9);
        assert!((gain(&image) - if ra < 316.85 { 4.2 } else { 5.2 }).abs() < 1e-9);
        let at = image.wcs.pixel([ra, -66.0]).unwrap();
        assert!((at[0] - 9.0).hypot(at[1] - 4.0) < 1e-6);
    }
    let elsewhere = open(name, [316.85, -66.0]).err().unwrap().to_string();
    assert_eq!(elsewhere, "the position is not on the image");
}

#[test]
fn a_zero_point_that_was_measured_replaces_that_of_the_file() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let folder = std::env::temp_dir().join(format!("phot-zero-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    for kind in ["ooi", "ood"] {
        let name = format!("c4d_180802_062754_{kind}_i_v1.fits.fz");
        std::fs::copy(data.join(&name), folder.join(&name)).unwrap();
    }
    let path = folder.join("c4d_180802_062754_ooi_i_v1.fits.fz");
    let njy = || Image::open(&path, [316.8, -66.0]).unwrap().njy;
    let zero = zero_file(&path);
    assert_eq!(zero, folder.join("c4d_180802_062754_ooi_i_v1.zero"));
    std::fs::write(&zero, "28.9\n").unwrap();
    assert!((njy() - 10.0).abs() < 1e-9);
    std::fs::write(&zero, "3 stars of Gaia are on it\n").unwrap();
    assert!((njy() - 1.0).abs() < 1e-9);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn an_atlas_zero_point_is_for_units_per_second() {
    let image = open("02a58995o0131o.fits", [137.0, 14.7]).unwrap();
    assert_eq!(image.band, "ATLAS_o");
    assert_eq!(image.data[[7, 0]], 1007.0);
    assert_eq!(missing(&image), [(2, 4)]);
    assert!((image.mjd - (58995.25 + 15.0 / 86400.0)).abs() < 1e-9);
    assert!((image.njy - 10_f64.powf(0.4 * (31.4 - 22.5)) / 30.0).abs() < 1e-9);
    assert!(gain(&image) == 2.05 && image.light == Light::All);
    let at = image.wcs.pixel([137.0, 14.7 + 5.17e-4 * 4.0]).unwrap();
    assert!((at[0] - 9.0).hypot(at[1] - 7.0) < 1e-3, "{at:?}");
}

#[test]
fn other_files_are_refused() {
    let position = [316.8, -66.0];
    let reason = |name: &str| open(name, position).err().unwrap().to_string();
    let mask = "ztf_20180619298125_000584_zr_c15_o_q2_mskimg.fits";
    assert!(reason(mask).contains("OBSMJD"), "{}", reason(mask));
    assert!(reason("make_images.py").contains("not one"));
}
