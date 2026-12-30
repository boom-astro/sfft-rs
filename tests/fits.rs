//! Compares the images in FITS files with those that astropy reads.

use std::fs::File;
use std::path::Path;

use ndarray::Array2;
use ndarray_npy::NpzReader;
use skydiff::Fits;

fn data(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

#[test]
fn images_agree_with_astropy() {
    let mut fits = Fits::open(&data("fits.fits")).unwrap();
    let mut expected = NpzReader::new(File::open(data("fits.npz")).unwrap()).unwrap();
    assert_eq!(fits.headers()[0].shape(), None);
    for part in 1..fits.headers().len() {
        let name = fits.headers()[part].text("EXTNAME").unwrap().to_owned();
        let truth: Array2<f32> = expected.by_name(&name).unwrap();
        let image = fits.image(part).unwrap();
        assert_eq!(fits.headers()[part].shape(), Some(truth.dim()));
        assert_eq!(image.dim(), truth.dim());
        for (v, truth) in image.iter().zip(&truth) {
            let same = v.is_nan() && truth.is_nan() || (v - truth).abs() <= 1e-7 * truth.abs();
            assert!(same, "{v} in {name}, and {truth} with astropy");
        }
    }
}

#[test]
fn files_cut_short_and_other_files_are_refused() {
    let whole = std::fs::read(data("fits.fits")).unwrap();
    let path = std::env::temp_dir().join(format!("skydiff-{}.fits", std::process::id()));
    for (bytes, message) in [
        (&whole[..whole.len() - 2880], "failed to fill whole buffer"),
        (&whole[..100], "failed to fill whole buffer"),
        (&[b'x'; 4000], "it is not one"),
    ] {
        std::fs::write(&path, bytes).unwrap();
        let error = Fits::open(&path).and_then(|mut f| f.image(f.headers().len() - 1));
        let error = error.unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
    std::fs::remove_file(path).unwrap();
}
