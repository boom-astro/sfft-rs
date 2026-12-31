use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;
use skydiff::grow;

/// A source is this many times brighter than the sky noise, in this many
/// neighbouring pixels.
const SOURCE_SIGMA: f64 = 15.0;
const SOURCE_PIXELS: usize = 10;
/// Pixels around a source that belong to it, where the PSF's scale is 1.
const SOURCE_REACH: f64 = 10.0;

/// A bad pixel is in a star's core when its neighbours are this many times
/// brighter than the sky noise.
const CORE_SIGMA: f64 = 20.0;
/// The wings of a saturated star spread this far through the PSFs and the kernel,
/// where the PSF's scale is 1.
const SATURATED_REACH: f64 = 21.0;

/// The pixels a kernel can be fitted to: those of sources, without saturated
/// stars, whose pixels are above `linear`. The image has its sky subtracted, and is
/// NaN where it has no value; `scale` is that of its PSF.
pub fn fit_pixels(image: ArrayView2<f32>, noise: f64, linear: f32, scale: f64) -> Array2<bool> {
    let reach = |pixels: f64| (pixels * scale).round() as usize;
    let (ny, nx) = image.dim();
    let bright_lim = SOURCE_SIGMA * noise;
    let core_lim = CORE_SIGMA * noise;
    let mut bright = Array2::from_elem((ny, nx), false);
    let mut saturated = Array2::from_elem((ny, nx), false);
    let has_saturated = bright
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(saturated.axis_iter_mut(Axis(0)).into_par_iter())
        .enumerate()
        .map(|(y, (mut b_row, mut s_row))| {
            let img_row = image.row(y);
            let b_slice = b_row.as_slice_mut().expect("contiguous bright row");
            let s_slice = s_row.as_slice_mut().expect("contiguous saturated row");
            let mut any_sat = false;
            for x in 0..nx {
                let v = img_row[x];
                b_slice[x] = f64::from(v) > bright_lim;
                let sat = v.abs() > linear || (v.is_nan() && around(image, (y, x)) > core_lim);
                if sat {
                    s_slice[x] = true;
                    any_sat = true;
                }
            }
            any_sat
        })
        .reduce(|| false, |a, b| a || b);
    let mut sources = grow(large(bright, SOURCE_PIXELS).view(), reach(SOURCE_REACH));
    if has_saturated {
        let saturated = grow(saturated.view(), reach(SATURATED_REACH));
        Zip::from(&mut sources)
            .and(&saturated)
            .par_for_each(|s, &saturated| *s &= !saturated);
    }
    sources
}

/// The mean of a pixel's neighbours; NaN if none has a value.
fn around(image: ArrayView2<f32>, (y, x): (usize, usize)) -> f64 {
    let (ny, nx) = image.dim();
    let (mut sum, mut n) = (0.0, 0.0);
    for y in y.saturating_sub(1)..(y + 2).min(ny) {
        for x in x.saturating_sub(1)..(x + 2).min(nx) {
            let v = f64::from(image[[y, x]]);
            if !v.is_nan() {
                (sum, n) = (sum + v, n + 1.0);
            }
        }
    }
    sum / n
}

/// The set pixels in groups of at least `least` that touch, corners included.
fn large(mut mask: Array2<bool>, least: usize) -> Array2<bool> {
    let (ny, nx) = mask.dim();
    let mask_slice = mask.as_slice_mut().expect("contiguous mask");
    let mut out_buf = vec![false; ny * nx];
    let mut group: Vec<usize> = Vec::new();
    for start in 0..ny * nx {
        if !std::mem::take(&mut mask_slice[start]) {
            continue;
        }
        group.clear();
        group.push(start);
        let mut next = 0;
        while let Some(&p) = group.get(next) {
            next += 1;
            let (y, x) = (p / nx, p % nx);
            for yy in y.saturating_sub(1)..(y + 2).min(ny) {
                let row_off = yy * nx;
                for xx in x.saturating_sub(1)..(x + 2).min(nx) {
                    let q = row_off + xx;
                    if std::mem::take(&mut mask_slice[q]) {
                        group.push(q);
                    }
                }
            }
        }
        if group.len() >= least {
            for &p in &group {
                out_buf[p] = true;
            }
        }
    }
    Array2::from_shape_vec((ny, nx), out_buf).expect("buffer matches shape")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_groups_are_dropped() {
        let mut mask = Array2::from_elem((20, 20), false);
        (0..10).for_each(|i| mask[[i, i]] = true);
        (0..9).for_each(|i| mask[[15, i]] = true);
        let kept = large(mask, 10);
        assert_eq!(kept.iter().filter(|k| **k).count(), 10);
        assert!(kept[[9, 9]] && !kept[[15, 0]]);
    }

    #[test]
    fn saturated_stars_are_left_out_and_stars_beside_bad_pixels_kept() {
        let mut image = Array2::from_elem((200, 200), 0.0_f32);
        for (cy, cx, value) in [(50, 50, 40.0), (50, 150, 40.0), (150, 50, 2000.0)] {
            image
                .slice_mut(ndarray::s![cy - 2..cy + 3, cx - 2..cx + 3])
                .fill(value);
        }
        image[[50, 150]] = f32::NAN;
        image[[50, 56]] = f32::NAN;
        let fit = fit_pixels(image.view(), 1.0, 1000.0, 1.0);
        assert!(fit[[50, 50]] && fit[[50, 62]] && !fit[[50, 63]]);
        assert!(!fit[[50, 150]] && !fit[[150, 50]] && !fit[[150, 62]]);
    }
}
