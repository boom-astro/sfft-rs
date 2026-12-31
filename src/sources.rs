use std::f64::consts::PI;

use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::system::{add_convolved_f32, add_rows_f32};
use crate::{Error, Pixel};

/// Touching sources are apart when the light between them drops by this share.
const DIP: f32 = 0.05;
/// The core of a saturated star is missing when a missing pixel touches one
/// that is this bright, relative to the star's brightest.
const CORE: f64 = 0.8;

/// Which sources of an image [`find_sources`] gives.
#[derive(Debug, Clone, Copy)]
pub struct Selection<'a> {
    /// The faintest source, in units of the noise of the image smoothed to the
    /// width of its PSF.
    pub threshold: f64,
    /// Sources with a pixel of at least this value are left out. So are, always,
    /// those whose brightest pixels are missing.
    pub saturation: Option<f64>,
    /// The positions `[y, x]` of sources to leave out: stars, for a fit to
    /// galaxies alone, or known transients.
    pub exclude: &'a [[f64; 2]],
}

impl Default for Selection<'_> {
    fn default() -> Self {
        Selection {
            threshold: 5.0,
            saturation: None,
            exclude: &[],
        }
    }
}

/// The pixels that the sources of an image cover, for [`Exposure`](crate::Exposure).
///
/// The image has its background subtracted, and NaN where a pixel has no value.
/// Sources that touch are told apart, so that leaving one out keeps the other.
pub fn find_sources<P: Pixel>(
    image: ArrayView2<P>,
    sky_sigma: f64,
    psf: ArrayView2<f64>,
    selection: &Selection,
) -> Result<Array2<bool>, Error> {
    let radius = psf_radius(psf);
    if !(radius.is_finite() && sky_sigma > 0.0 && selection.threshold > 0.0) {
        return Err(Error::Model(
            "finding sources takes a PSF, noise and a threshold above zero".into(),
        ));
    }
    let taper = taper(radius / 2.0);
    let quieter: f64 = taper.iter().map(|t| t * t).sum();
    let least = (selection.threshold * sky_sigma * quieter) as f32;
    let smooth = smoothed(image.dim(), &taper, |at| image[at].value());
    let territories = Territories::new(&smooth, least);
    drop(smooth);
    let out = territories.left_out(image, selection, radius.ceil() as usize);

    let reach = (2.0 * radius).ceil() as usize;
    let covered = |left_out: bool| {
        let pixels = territories
            .labels
            .mapv(|label| label != 0 && out[label as usize - 1] == left_out);
        grow(pixels.view(), reach)
    };
    let mut kept = covered(false);
    if out.contains(&true) {
        kept.zip_mut_with(&covered(true), |kept, gone| *kept &= !gone);
    }
    Ok(kept)
}

/// The radius of a disc with as much noise as a PSF: twice a Gaussian's sigma.
pub(crate) fn psf_radius(psf: ArrayView2<f64>) -> f64 {
    let squares: f64 = psf.iter().map(|v| v * v).sum();
    (psf.sum().powi(2) / squares / PI).sqrt()
}

/// A Gaussian of unit sum.
pub(crate) fn taper(sigma: f64) -> Vec<f64> {
    let half = (3.0 * sigma).ceil();
    let values =
        (0..=2 * half as usize).map(|i| (-((i as f64 - half) / sigma).powi(2) / 2.0).exp());
    let values: Vec<f64> = values.collect();
    let sum: f64 = values.iter().sum();
    values.iter().map(|v| v / sum).collect()
}

/// An image convolved with a taper along both axes, missing pixels as zero.
pub(crate) fn smoothed(
    (ny, nx): (usize, usize),
    taper: &[f64],
    image: impl Fn([usize; 2]) -> f64 + Sync,
) -> Array2<f32> {
    let half = taper.len() / 2;
    let taper_f32: Vec<f32> = taper.iter().map(|&t| t as f32).collect();
    let mut values = vec![0.0f32; ny * nx];
    values
        .par_chunks_mut(nx)
        .enumerate()
        .for_each(|(y, values)| {
            for (x, value) in values.iter_mut().enumerate() {
                let v = image([y, x]);
                *value = if v.is_finite() { v as f32 } else { 0.0 };
            }
        });
    let mut out = Array2::zeros((ny, nx));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each_init(
            || (vec![0.0f32; nx + 2 * half], Vec::with_capacity(taper.len())),
            |(line, rows), (y, mut out_row)| {
                line.fill(0.0);
                rows.clear();
                for (i, &t) in taper_f32.iter().enumerate() {
                    if let Some(from) = (y + i).checked_sub(half).filter(|from| *from < ny) {
                        rows.push((&values[from * nx..(from + 1) * nx], t));
                    }
                }
                add_rows_f32(&mut line[half..half + nx], rows);
                let out_slice = out_row.as_slice_mut().expect("rows are contiguous");
                add_convolved_f32(out_slice, line, &taper_f32);
            },
        );
    out
}

/// The pixels that belong to each peak of an image.
struct Territories {
    /// The number of each pixel's peak, from one; zero below the threshold.
    labels: Array2<u32>,
    peaks: usize,
}

impl Territories {
    /// Goes through the pixels from the brightest down. A pixel joins the
    /// highest peak beside it, and lower ones that meet there join it too unless
    /// they stand out.
    fn new(image: &Array2<f32>, least: f32) -> Territories {
        let (ny, nx) = image.dim();
        let values = image.as_slice().expect("the image is stored row by row");
        let mut order: Vec<u32> = (0..values.len() as u32)
            .into_par_iter()
            .filter(|&p| values[p as usize] >= least)
            .collect();
        order.par_sort_unstable_by(|&a, &b| {
            let brighter = values[b as usize].total_cmp(&values[a as usize]);
            brighter.then(a.cmp(&b))
        });
        let mut labels: Array2<u32> = Array2::zeros((ny, nx));
        let mut parents: Vec<u32> = Vec::new();
        let mut heights: Vec<f32> = Vec::new();
        // The peaks beside a pixel, the highest first.
        let mut beside: Vec<u32> = Vec::new();
        for p in order {
            let v = values[p as usize];
            let (y, x) = (p as usize / nx, p as usize % nx);
            beside.clear();
            for y in y.saturating_sub(1)..(y + 2).min(ny) {
                for x in x.saturating_sub(1)..(x + 2).min(nx) {
                    if labels[[y, x]] != 0 {
                        beside.push(root(&mut parents, labels[[y, x]] - 1));
                    }
                }
            }
            // An earlier peak is at least as high.
            beside.sort_unstable();
            beside.dedup();
            let Some((&highest, lower)) = beside.split_first() else {
                parents.push(parents.len() as u32);
                heights.push(v);
                labels[[y, x]] = parents.len() as u32;
                continue;
            };
            labels[[y, x]] = highest + 1;
            for &peak in lower {
                if heights[peak as usize] - v < least.max(DIP * v) {
                    parents[peak as usize] = highest;
                }
            }
        }
        let roots: Vec<u32> = (0..parents.len() as u32)
            .map(|p| root(&mut parents, p))
            .collect();
        labels.par_mapv_inplace(|l| if l == 0 { 0 } else { roots[l as usize - 1] + 1 });
        Territories {
            labels,
            peaks: roots.len(),
        }
    }

    /// Whether to leave each source out.
    fn left_out<P: Pixel>(
        &self,
        image: ArrayView2<P>,
        selection: &Selection,
        radius: usize,
    ) -> Vec<bool> {
        let (ny, nx) = image.dim();
        let source = |p: (usize, usize)| (self.labels[p] as usize).checked_sub(1);
        let around = |[y, x]: [usize; 2], radius: usize| {
            let columns = x.saturating_sub(radius)..(x + radius + 1).min(nx);
            (y.saturating_sub(radius)..(y + radius + 1).min(ny))
                .flat_map(move |y| columns.clone().map(move |x| (y, x)))
        };
        let mut out = vec![false; self.peaks];
        let mut brightest = vec![f64::NEG_INFINITY; self.peaks];
        for (p, v) in image.indexed_iter() {
            if let Some(source) = source(p).filter(|_| v.value().is_finite()) {
                brightest[source] = brightest[source].max(v.value());
            }
        }
        if let Some(saturation) = selection.saturation {
            for (out, brightest) in out.iter_mut().zip(&brightest) {
                *out |= *brightest >= saturation;
            }
        }
        for ((y, x), v) in image.indexed_iter() {
            if v.value().is_finite() {
                continue;
            }
            for p in around([y, x], 1) {
                if let Some(source) = source(p)
                    && image[p].value() > CORE * brightest[source]
                {
                    out[source] = true;
                }
            }
        }
        for at in selection.exclude {
            let inside = |v: f64, n: usize| v > -0.5 && v < n as f64 - 0.5;
            if inside(at[0], ny) && inside(at[1], nx) {
                let at = at.map(|v| v.round().max(0.0) as usize);
                around(at, radius)
                    .filter_map(source)
                    .for_each(|source| out[source] = true);
            }
        }
        out
    }
}

fn root(parents: &mut [u32], mut peak: u32) -> u32 {
    while parents[peak as usize] != peak {
        let above = parents[peak as usize];
        parents[peak as usize] = parents[above as usize];
        peak = above;
    }
    peak
}

/// The pixels within a distance of a set pixel.
pub fn grow(mask: ArrayView2<bool>, radius: usize) -> Array2<bool> {
    let (ny, nx) = mask.dim();
    let half_widths: Vec<usize> = (0..=radius)
        .map(|dy| (radius * radius - dy * dy).isqrt())
        .collect();
    let set: Vec<Vec<usize>> = mask
        .axis_iter(Axis(0))
        .into_par_iter()
        .map(|row| {
            let set = row.iter().enumerate().filter(|(_, set)| **set);
            set.map(|(x, _)| x).collect()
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

    const PSF: f64 = 1.7;

    fn gaussian(shape: (usize, usize), at: [f64; 2], sigma: f64) -> Array2<f64> {
        Array2::from_shape_fn(shape, |(y, x)| {
            let r2 = (y as f64 - at[0]).powi(2) + (x as f64 - at[1]).powi(2);
            (-r2 / 2.0 / sigma.powi(2)).exp()
        })
    }

    /// Two sources whose light runs into each other's, and one on its own.
    fn image() -> Array2<f64> {
        let source = |at, sigma, peak| gaussian((120, 160), at, sigma) * peak;
        source([60.0, 60.0], PSF, 900.0)
            + source([60.0, 71.0], 3.0, 400.0)
            + source([30.0, 120.0], 2.5, 100.0)
    }

    fn select(image: &Array2<f64>, selection: &Selection) -> Array2<bool> {
        let psf = gaussian((25, 25), [12.0, 12.0], PSF);
        find_sources(image.view(), 1.0, psf.view(), selection).unwrap()
    }

    #[test]
    fn leaving_a_source_out_keeps_the_one_that_touches_it() {
        let all = select(&image(), &Selection::default());
        assert!(all[[60, 60]] && all[[60, 71]] && all[[30, 120]] && !all[[90, 90]]);
        let some = select(
            &image(),
            &Selection {
                exclude: &[[60.8, 59.4], [90.0, 90.0], [-3.0, 500.0]],
                ..Selection::default()
            },
        );
        assert!(!some[[60, 60]] && !some[[54, 56]] && some[[60, 76]] && some[[30, 120]]);
    }

    #[test]
    fn saturated_stars_are_left_out() {
        let saturation = Some(800.0);
        let selection = Selection {
            saturation,
            ..Selection::default()
        };
        let at_the_limit = select(&image(), &selection);
        let mut masked = image();
        masked.mapv_inplace(|v| if v > 500.0 { f64::NAN } else { v });
        // A bad pixel on the outskirts of a source does not matter.
        masked[[30, 125]] = f64::NAN;
        for kept in [at_the_limit, select(&masked, &Selection::default())] {
            assert!(!kept[[60, 60]] && !kept[[63, 60]] && kept[[60, 76]] && kept[[30, 120]]);
        }
    }

    #[test]
    fn a_source_that_a_bad_column_divides_is_left_out_whole() {
        let mut divided = image();
        divided.column_mut(123).fill(f64::NAN);
        let selection = Selection {
            exclude: &[[30.0, 120.0]],
            ..Selection::default()
        };
        assert!(select(&divided, &Selection::default())[[30, 127]]);
        let kept = select(&divided, &selection);
        assert!((100..140).all(|x| !kept[[30, x]]) && kept[[60, 60]]);
    }
}
