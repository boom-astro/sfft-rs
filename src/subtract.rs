use ndarray::{Array2, ArrayView2, CowArray, Ix2, Zip, s};
use rayon::prelude::*;

use crate::{Error, Model, Pixel, Solution};

#[derive(Debug, Clone)]
pub struct Difference<P = f64> {
    /// The science image minus the matched reference and background: NaN where
    /// either image has no value, and at the edges, where the kernel reaches
    /// outside the image.
    pub image: Array2<P>,
    pub solution: Solution,
    /// The number of pixels that entered the fit.
    pub fitted: usize,
}

/// Matches a reference to a science image on the same pixels and subtracts it.
///
/// NaN marks pixels without a value in either image. The fit uses the pixels
/// set in `fit_pixels`, except those whose kernel footprint holds a missing
/// reference pixel or leaves the image.
pub fn difference<P: Pixel>(
    model: &Model,
    reference: ArrayView2<P>,
    science: ArrayView2<P>,
    fit_pixels: ArrayView2<bool>,
) -> Result<Difference<P>, Error> {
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
    let missing_reference = reference.mapv(|v| !v.value().is_finite());
    let missing_science = science.mapv(|v| !v.value().is_finite());
    let touched = near(missing_reference.view(), hw);
    let fit_pixels = Array2::from_shape_fn(reference.dim(), |p| {
        fit_pixels[p] && !touched[p] && !missing_science[p]
    });
    drop(touched);
    let mut d = difference_of_filled(
        model,
        fill(reference, hw),
        fill(science, 0).view(),
        fit_pixels,
    )?;
    keep_missing(&mut d.image, &missing_reference);
    keep_missing(&mut d.image, &missing_science);
    Ok(d)
}

/// [`difference`] for images whose missing pixels hold assumed values. The fit
/// uses all of `fit_pixels` but those at the edges.
pub(crate) fn difference_of_filled<P: Pixel>(
    model: &Model,
    reference: CowArray<P, Ix2>,
    science: ArrayView2<P>,
    mut fit_pixels: Array2<bool>,
) -> Result<Difference<P>, Error> {
    let hw = model.half_width;
    let (ny, nx) = reference.dim();
    let edge = |y: usize, x: usize| y < hw || x < hw || y + hw >= ny || x + hw >= nx;
    Zip::indexed(&mut fit_pixels).for_each(|(y, x), fit| *fit &= !edge(y, x));
    let weights = fit_pixels.mapv(|fit| f32::from(u8::from(fit)));
    let solution = model.fit_from_sample(reference.view(), science, weights.view(), None, None)?;
    let fitted = fit_pixels.iter().filter(|fit| **fit).count();
    drop(weights);
    let mut image = solution.subtract(reference.view(), science)?;
    Zip::indexed(&mut image).par_for_each(|(y, x), out| {
        if edge(y, x) {
            *out = P::from_value(f64::NAN);
        }
    });
    Ok(Difference {
        image,
        solution,
        fitted,
    })
}

/// Marks pixels of `out` as missing.
pub(crate) fn keep_missing<P: Pixel>(out: &mut Array2<P>, missing: &Array2<bool>) {
    Zip::from(out).and(missing).par_for_each(|out, missing| {
        if *missing {
            *out = P::from_value(f64::NAN);
        }
    });
}

/// The pixels within `radius` of a set pixel along both axes.
pub fn near(mask: ArrayView2<bool>, radius: usize) -> Array2<bool> {
    let spread = |mask: ArrayView2<bool>| {
        let mut out = Array2::from_elem(mask.dim(), false);
        Zip::from(mask.rows())
            .and(out.rows_mut())
            .par_for_each(|row, mut out| {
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
            });
        out
    };
    let along_x = spread(mask);
    spread(along_x.t()).reversed_axes()
}

/// Gives missing pixels the mean of their neighbours, up to `depth` pixels from
/// a good one, and zero beyond.
///
/// An image without missing pixels is returned as it is.
pub(crate) fn fill<P: Pixel>(image: ArrayView2<'_, P>, depth: usize) -> CowArray<'_, P, Ix2> {
    let all_finite = match image.as_slice() {
        Some(slice) => slice.par_iter().all(|v| v.value().is_finite()),
        None => image.iter().all(|v| v.value().is_finite()),
    };
    if all_finite {
        return image.into();
    }
    let mut out = image.to_owned();
    fill_in_place(&mut out, depth);
    out.into()
}

/// [`fill`] an image and return the pixels it was missing.
pub(crate) fn fill_in_place<P: Pixel>(out: &mut Array2<P>, depth: usize) -> Array2<bool> {
    let missing = Zip::from(&*out).par_map_collect(|v| !v.value().is_finite());
    let any_missing = match missing.as_slice() {
        Some(slice) => slice.par_iter().any(|&m| m),
        None => missing.iter().any(|&m| m),
    };
    if !any_missing {
        return missing;
    }
    let (ny, nx) = out.dim();
    let around = |(y, x): (usize, usize)| {
        let columns = x.saturating_sub(1)..(x + 2).min(nx);
        (y.saturating_sub(1)..(y + 2).min(ny))
            .flat_map(move |y| columns.clone().map(move |x| (y, x)))
    };
    // The missing pixels that touch one with a value; reuse one `lit` scratch per thread.
    let mut edge: Vec<(usize, usize)> = (0..ny)
        .into_par_iter()
        .map_init(
            || vec![false; nx],
            |lit, y| {
                lit.fill(false);
                for row in missing
                    .slice(s![y.saturating_sub(1)..(y + 2).min(ny), ..])
                    .rows()
                {
                    lit.iter_mut()
                        .zip(row)
                        .for_each(|(lit, gone)| *lit |= !gone);
                }
                let row = missing.row(y);
                let mut row_edge = Vec::new();
                for x in 0..nx {
                    if row[x] && lit[x.saturating_sub(1)..(x + 2).min(nx)].contains(&true) {
                        row_edge.push((y, x));
                    }
                }
                row_edge
            },
        )
        .flatten_iter()
        .collect();
    for _ in 0..depth {
        let means: Vec<f64> = edge
            .iter()
            .map(|&p| {
                let (sum, n) = around(p)
                    .map(|p| out[p].value())
                    .filter(|v| v.is_finite())
                    .fold((0.0, 0), |(sum, n), v| (sum + v, n + 1));
                sum / n as f64
            })
            .collect();
        for (&p, mean) in edge.iter().zip(means) {
            out[p] = P::from_value(mean);
        }
        edge = edge
            .iter()
            .flat_map(|&p| around(p))
            .filter(|&p| !out[p].value().is_finite())
            .collect();
        edge.sort_unstable();
        edge.dedup();
    }
    out.par_mapv_inplace(|v| {
        if v.value().is_finite() {
            v
        } else {
            P::from_value(0.0)
        }
    });
    missing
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
