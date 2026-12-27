use ndarray::{Array2, ArrayView2, Axis, Zip};

/// A source is this many times brighter than the sky noise, in this many
/// neighbouring pixels.
const SOURCE_SIGMA: f64 = 15.0;
const SOURCE_PIXELS: usize = 10;
/// Pixels around a source that belong to it.
const SOURCE_REACH: usize = 10;

/// Pixels brighter than this, in DN/s, may not respond linearly.
const NONLINEAR: f32 = 1000.0;
/// A bad pixel is in a star's core when its neighbours are this many times
/// brighter than the sky noise.
const CORE_SIGMA: f64 = 20.0;
/// The wings of a saturated star spread this far through the PSFs and the kernel.
const SATURATED_REACH: usize = 21;

/// The pixels a kernel can be fitted to: those of sources, without saturated
/// stars. The image has its sky subtracted, and is NaN where it has no value.
pub fn fit_pixels(image: ArrayView2<f32>, noise: f64) -> Array2<bool> {
    let bright = image.mapv(|v| f64::from(v) > SOURCE_SIGMA * noise);
    let mut sources = grow(large(bright, SOURCE_PIXELS).view(), SOURCE_REACH);
    let saturated = Zip::indexed(image).map_collect(|p, &v| {
        v.abs() > NONLINEAR || (v.is_nan() && around(image, p) > CORE_SIGMA * noise)
    });
    let saturated = grow(saturated.view(), SATURATED_REACH);
    Zip::from(&mut sources)
        .and(&saturated)
        .for_each(|s, &saturated| *s &= !saturated);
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
    let mut out = Array2::from_elem((ny, nx), false);
    let mut group = Vec::new();
    for start in ndarray::indices((ny, nx)) {
        if !std::mem::take(&mut mask[start]) {
            continue;
        }
        group.clear();
        group.push(start);
        let mut next = 0;
        while let Some(&(y, x)) = group.get(next) {
            next += 1;
            for y in y.saturating_sub(1)..(y + 2).min(ny) {
                for x in x.saturating_sub(1)..(x + 2).min(nx) {
                    if std::mem::take(&mut mask[[y, x]]) {
                        group.push((y, x));
                    }
                }
            }
        }
        if group.len() >= least {
            for &p in &group {
                out[p] = true;
            }
        }
    }
    out
}

/// The pixels within a distance of a set pixel.
fn grow(mask: ArrayView2<bool>, radius: usize) -> Array2<bool> {
    let (ny, nx) = mask.dim();
    let half_widths: Vec<usize> = (0..=radius)
        .map(|dy| (radius * radius - dy * dy).isqrt())
        .collect();
    let set: Vec<Vec<usize>> = mask
        .rows()
        .into_iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, set)| **set)
                .map(|(x, _)| x)
                .collect()
        })
        .collect();
    let mut out = Array2::from_elem((ny, nx), false);
    Zip::indexed(out.axis_iter_mut(Axis(0))).par_for_each(|y, mut row| {
        for from in y.saturating_sub(radius)..(y + radius + 1).min(ny) {
            let half = half_widths[from.abs_diff(y)];
            // The first pixel that no earlier set pixel has reached.
            let mut done = 0;
            for &x in &set[from] {
                let end = (x + half + 1).min(nx);
                for x in x.saturating_sub(half).max(done)..end {
                    row[x] = true;
                }
                done = done.max(end);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_is_a_disc() {
        let mut mask = Array2::from_elem((40, 50), false);
        let set = [(20, 25), (0, 0), (20, 27), (39, 49)];
        set.iter().for_each(|&p| mask[p] = true);
        for ((y, x), grown) in grow(mask.view(), 6).indexed_iter() {
            let expected = set
                .iter()
                .any(|&(a, b)| y.abs_diff(a).pow(2) + x.abs_diff(b).pow(2) <= 36);
            assert_eq!(*grown, expected, "{y} {x}");
        }
    }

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
        let fit = fit_pixels(image.view(), 1.0);
        assert!(fit[[50, 50]] && fit[[50, 62]] && !fit[[50, 63]]);
        assert!(!fit[[50, 150]] && !fit[[150, 50]] && !fit[[150, 62]]);
    }
}
