use ndarray::{Array2, ArrayView2, Zip, s};
use rayon::prelude::*;

use crate::{Error, Model, Solution};

#[derive(Debug, Clone)]
pub struct Difference {
    /// The science image minus the matched reference and background: NaN where
    /// either image has no value, and at the edges, where the kernel reaches
    /// outside the image.
    pub image: Array2<f64>,
    pub solution: Solution,
    /// The number of pixels that entered the fit.
    pub fitted: usize,
}

/// Matches a reference to a science image on the same pixels and subtracts it.
///
/// NaN marks pixels without a value in either image. The fit uses the pixels
/// set in `fit_pixels`, except those whose kernel footprint holds a missing
/// reference pixel or leaves the image.
pub fn difference(
    model: &Model,
    reference: ArrayView2<f64>,
    science: ArrayView2<f64>,
    fit_pixels: ArrayView2<bool>,
) -> Result<Difference, Error> {
    for (what, found) in [
        ("the science image", science.dim()),
        ("the mask of fitted pixels", fit_pixels.dim()),
    ] {
        if found != reference.dim() {
            return Err(Error::Shape {
                what,
                found,
                expected: reference.dim(),
            });
        }
    }
    let hw = model.half_width;
    let (ny, nx) = reference.dim();
    let missing_reference = reference.mapv(|v| !v.is_finite());
    let missing_science = science.mapv(|v| !v.is_finite());
    let touched = near(missing_reference.view(), hw);
    let edge = |y: usize, x: usize| y < hw || x < hw || y + hw >= ny || x + hw >= nx;
    let weights = Array2::from_shape_fn((ny, nx), |(y, x)| {
        let use_it =
            fit_pixels[[y, x]] && !touched[[y, x]] && !missing_science[[y, x]] && !edge(y, x);
        f64::from(u8::from(use_it))
    });

    let reference = fill(reference, hw);
    let science = science.mapv(|v| if v.is_finite() { v } else { 0.0 });
    let solution = model.fit(reference.view(), science.view(), weights.view())?;
    let mut image = solution.subtract(reference.view(), science.view())?;
    Zip::indexed(&mut image)
        .and(&missing_reference)
        .and(&missing_science)
        .for_each(|(y, x), out, r, s| {
            if *r || *s || edge(y, x) {
                *out = f64::NAN;
            }
        });
    Ok(Difference {
        image,
        solution,
        fitted: weights.sum() as usize,
    })
}

/// The pixels within `radius` of a set pixel along both axes.
pub fn near(mask: ArrayView2<bool>, radius: usize) -> Array2<bool> {
    let spread = |mask: ArrayView2<bool>| {
        let mut out = Array2::from_elem(mask.dim(), false);
        for (row, mut out) in mask.rows().into_iter().zip(out.rows_mut()) {
            let n = row.len();
            // One past the last pixel that the latest set pixel reaches.
            let mut reach = 0;
            for x in 0..n + radius {
                if x < n && row[x] {
                    reach = x + 2 * radius + 1;
                }
                if x >= radius {
                    out[x - radius] = x < reach;
                }
            }
        }
        out
    };
    let along_x = spread(mask);
    spread(along_x.t()).reversed_axes()
}

/// Gives missing pixels the mean of their neighbours, up to `depth` pixels from
/// a good one, and zero beyond.
pub(crate) fn fill(image: ArrayView2<f64>, depth: usize) -> Array2<f64> {
    let mut out = image.mapv(|v| if v.is_finite() { v } else { f64::NAN });
    let (ny, nx) = out.dim();
    let around = |(y, x): (usize, usize)| {
        let columns = x.saturating_sub(1)..(x + 2).min(nx);
        (y.saturating_sub(1)..(y + 2).min(ny))
            .flat_map(move |y| columns.clone().map(move |x| (y, x)))
    };
    // The missing pixels that touch one with a value.
    let mut edge: Vec<(usize, usize)> = (0..ny)
        .into_par_iter()
        .flat_map_iter(|y| {
            let rows = out.slice(s![y.saturating_sub(1)..(y + 2).min(ny), ..]);
            let lit: Vec<bool> = rows
                .columns()
                .into_iter()
                .map(|column| column.iter().any(|v| !v.is_nan()))
                .collect();
            let out = &out;
            (0..nx).filter_map(move |x| {
                let touches = || lit[x.saturating_sub(1)..(x + 2).min(nx)].contains(&true);
                (out[(y, x)].is_nan() && touches()).then_some((y, x))
            })
        })
        .collect();
    for _ in 0..depth {
        let means: Vec<f64> = edge
            .iter()
            .map(|&p| {
                let (sum, n) = around(p)
                    .map(|p| out[p])
                    .filter(|v| !v.is_nan())
                    .fold((0.0, 0), |(sum, n), v| (sum + v, n + 1));
                sum / n as f64
            })
            .collect();
        for (&p, mean) in edge.iter().zip(means) {
            out[p] = mean;
        }
        edge = edge
            .iter()
            .flat_map(|&p| around(p))
            .filter(|&p| out[p].is_nan())
            .collect();
        edge.sort_unstable();
        edge.dedup();
    }
    out.par_mapv_inplace(|v| if v.is_nan() { 0.0 } else { v });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_reaches_a_square_around_each_set_pixel() {
        let mut mask = Array2::from_elem((12, 9), false);
        mask[[5, 7]] = true;
        mask[[0, 0]] = true;
        let grown = near(mask.view(), 2);
        for ((y, x), value) in grown.indexed_iter() {
            let expected = (y.abs_diff(5) <= 2 && x.abs_diff(7) <= 2) || (y <= 2 && x <= 2);
            assert_eq!(*value, expected, "{y} {x}");
        }
    }

    #[test]
    fn fill_stops_at_its_depth() {
        let mut image = Array2::from_elem((9, 9), 2.0);
        image.slice_mut(ndarray::s![1..8, 1..8]).fill(f64::NAN);
        let filled = fill(image.view(), 2);
        assert_eq!(filled[[1, 4]], 2.0);
        assert_eq!(filled[[2, 4]], 2.0);
        assert_eq!(filled[[3, 4]], 0.0);
    }
}
