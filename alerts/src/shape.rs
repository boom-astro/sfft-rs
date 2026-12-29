use ndarray::{Array2, ArrayView2, s};
use phot::{Psf, solve3};
use rayon::prelude::*;

/// Positions within a pixel that the shape is known at, on each side of the centre.
const PHASES: usize = 6;
const PHASE: f64 = 0.1;
// Lengths are in pixels, where the scale of the PSF is 1.
/// A source is fitted in a box of this half-width, above the sky between these
/// distances from it.
const FIT: f64 = 2.0;
const SKY: [f64; 2] = [15.0, 25.0];
/// The least part of the squares of the shape that must be on pixels with a value.
const COVERED: f64 = 0.5;

/// What a source looks like in an image, wherever it falls within a pixel.
pub struct Shape {
    /// For each position within a pixel, in units of `PHASE`.
    stamps: Array2<Array2<f64>>,
    /// How many pixels a stamp reaches from its middle.
    reach: usize,
    pub scale: f64,
}

/// A source fitted at the place where it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fitted {
    pub at: [f64; 2],
    pub at_error: [f64; 2],
    pub flux: f64,
    pub error: f64,
    /// The level around it.
    pub sky: f64,
    /// The mean square of what is left in the pixels of the fit, in units of the noise.
    pub chi2: f64,
    pub pixels: usize,
}

/// The stamps of the positions within a pixel around one, and the share of each.
struct Around<'a>([(&'a Array2<f64>, f64); 4]);

impl Around<'_> {
    fn light(&self, p: (usize, usize)) -> f64 {
        let light = |(stamp, share): &(&Array2<f64>, f64)| stamp.get(p).map(|v| share * v);
        self.0.iter().filter_map(light).sum()
    }
}

impl Shape {
    pub fn new(psf: &Psf) -> Shape {
        let side = 2 * PHASES + 1;
        let phase = |i: usize| (i as f64 - PHASES as f64) * PHASE;
        let stamps: Vec<Array2<f64>> = (0..side * side)
            .into_par_iter()
            .map(|i| psf.stamp([phase(i / side), phase(i % side)]))
            .collect();
        Shape {
            stamps: Array2::from_shape_vec((side, side), stamps).expect("one stamp for each phase"),
            reach: psf.reach(),
            scale: psf.scale(),
        }
    }

    /// That of a source at the centre of a pixel.
    pub fn centered(&self) -> ArrayView2<'_, f64> {
        self.stamps[[PHASES, PHASES]].view()
    }

    /// The light in a pixel this far from the one that a source is in, `offset` from
    /// its centre.
    pub fn light(&self, pixel: [isize; 2], offset: [f64; 2]) -> f64 {
        let place = |i: usize| self.reach.checked_add_signed(pixel[i]);
        let Some(p) = place(0).zip(place(1)) else {
            return 0.0;
        };
        self.around(offset).light(p)
    }

    fn around(&self, offset: [f64; 2]) -> Around<'_> {
        let part = |v: f64| {
            let v = (v / PHASE + PHASES as f64).clamp(0.0, 2.0 * PHASES as f64);
            let first = (v as usize).min(2 * PHASES - 1);
            (first, v - first as f64)
        };
        let ((i, v), (j, u)) = (part(offset[0]), part(offset[1]));
        Around([
            (&self.stamps[[i, j]], (1.0 - v) * (1.0 - u)),
            (&self.stamps[[i, j + 1]], (1.0 - v) * u),
            (&self.stamps[[i + 1, j]], v * (1.0 - u)),
            (&self.stamps[[i + 1, j + 1]], v * u),
        ])
    }

    /// The light this far from a source's centre, along both axes.
    pub fn away(&self, distance: [f64; 2]) -> f64 {
        let pixel = distance.map(f64::round);
        let offset = [pixel[0] - distance[0], pixel[1] - distance[1]];
        self.light(pixel.map(|v| v as isize), offset)
    }

    /// The pixels around the one that a source is in, with their light and how it changes
    /// as the source moves along both axes.
    pub fn core(&self, offset: [f64; 2]) -> impl Iterator<Item = ([isize; 2], f64, [f64; 2])> {
        const SMALL: f64 = 0.05;
        let half = (FIT * self.scale).round() as isize;
        let steps = (-half..=half).flat_map(move |y| (-half..=half).map(move |x| [y, x]));
        let [y, x] = offset;
        let ends = [
            [y - SMALL, x],
            [y + SMALL, x],
            [y, x - SMALL],
            [y, x + SMALL],
        ];
        let (here, ends) = (self.around(offset), ends.map(|end| self.around(end)));
        steps.map(move |step| {
            let p = step.map(|v| self.reach.wrapping_add_signed(v));
            let [a, b, c, d] = ends.each_ref().map(|end| end.light(p.into()));
            let slope = [b - a, d - c].map(|v| v / (2.0 * SMALL));
            (step, here.light(p.into()), slope)
        })
    }

    /// Adds a source to an image. Its light fades out before the end of the stamp, so
    /// that it is the same whichever way the image is turned.
    pub fn add(&self, image: &mut Array2<f32>, at: [f64; 2], flux: f64) {
        let near = at.map(|v| v.round() as isize);
        let offset = [at[0] - near[0] as f64, at[1] - near[1] as f64];
        let reach = self.reach as isize;
        let end = self.reach as f64;
        let (ny, nx) = image.dim();
        let on = |middle: isize, n: usize| {
            let clamp = |v: isize| v.clamp(0, n as isize) as usize;
            clamp(middle - reach)..clamp(middle + reach + 1)
        };
        let columns = on(near[1], nx);
        let on_stamp = |v: usize, middle: isize| (v as isize - middle + reach) as usize;
        let first = on_stamp(columns.start, near[1]);
        let parts = self.around(offset).0;
        for y in on(near[0], ny) {
            let row = on_stamp(y, near[0]);
            let part = s![row, first..first + columns.len()];
            let [a, b, c, d] = parts.map(|(stamp, _)| stamp.slice(part));
            let shares = parts.map(|(_, share)| share);
            let dy = row as f64 - end - offset[0];
            let left = first as f64 - end - offset[1];
            let mut out = image.slice_mut(s![y, columns.clone()]);
            let out = out.as_slice_mut().expect("a row is in one piece");
            let [a, b, c, d] =
                [&a, &b, &c, &d].map(|v| v.as_slice().expect("a row is in one piece"));
            for (k, out) in out.iter_mut().enumerate() {
                let dx = left + k as f64;
                let share = (2.0 * (1.0 - (dy * dy + dx * dx).sqrt() / end)).clamp(0.0, 1.0);
                let share = share * share * (3.0 - 2.0 * share);
                let light =
                    shares[0] * a[k] + shares[1] * b[k] + shares[2] * c[k] + shares[3] * d[k];
                *out += (flux * share * light) as f32;
            }
        }
    }

    /// The flux that the centred shape gives a source of flux 1 this far from the
    /// centre of a pixel.
    pub fn response(&self, offset: [f64; 2]) -> f64 {
        let center = self.centered();
        let reach = self.reach as isize;
        let (mut top, mut bottom) = (0.0, 0.0);
        for ((y, x), model) in center.indexed_iter() {
            top += model * self.light([y as isize - reach, x as isize - reach], offset);
            bottom += model * model;
        }
        top / bottom
    }

    /// Fits a source near a position, which stays where it is unless `moves`. `None`
    /// where too few pixels have a value, or if the source is not there.
    pub fn fit(
        &self,
        image: ArrayView2<f32>,
        variance: ArrayView2<f32>,
        at: [f64; 2],
        moves: bool,
    ) -> Option<Fitted> {
        let sky = self.sky(image, at);
        let half = (FIT * self.scale).round() as isize;
        let steps = (-half..=half).flat_map(|y| (-half..=half).map(move |x| [y, x]));
        let steps: Vec<[isize; 2]> = steps.collect();
        let start = at;
        let mut at = at;
        let mut last = None;
        for _ in 0..12 {
            let pixel = at.map(f64::round);
            let offset = [at[0] - pixel[0], at[1] - pixel[1]];
            let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
            let (mut covered, mut all, mut noise, mut chi2, mut pixels) = (0.0, 0.0, 0.0, 0.0, 0);
            let mut values = Vec::with_capacity(steps.len());
            for &step in &steps {
                let light = self.light(step, offset);
                all += light * light;
                let p = [0, 1].map(|i| usize::try_from(pixel[i] as isize + step[i]).ok());
                let p = p[0].zip(p[1]);
                let Some((v, var)) = p.and_then(|p| Some((*image.get(p)?, *variance.get(p)?)))
                else {
                    continue;
                };
                if !(v.is_finite() && var > 0.0) {
                    continue;
                }
                const SMALL: f64 = 0.05;
                let slope = [0, 1].map(|i| {
                    let mut ends = [offset, offset];
                    ends[0][i] -= SMALL;
                    ends[1][i] += SMALL;
                    (self.light(step, ends[1]) - self.light(step, ends[0])) / (2.0 * SMALL)
                });
                let terms = [light, slope[0], slope[1]];
                let v = f64::from(v) - sky;
                for i in 0..3 {
                    b[i] += terms[i] * v;
                    (0..3).for_each(|j| a[i][j] += terms[i] * terms[j]);
                }
                covered += light * light;
                noise += light * light * f64::from(var);
                values.push((v, light, f64::from(var)));
                pixels += 1;
            }
            if covered < COVERED * all {
                return None;
            }
            let flux = b[0] / a[0][0];
            for (v, light, var) in &values {
                chi2 += (v - flux * light).powi(2) / var;
            }
            let error = noise.sqrt() / covered;
            let mean = values.iter().map(|v| v.2).sum::<f64>() / pixels as f64;
            let place = |i: usize| (mean / a[i][i]).sqrt() / flux.abs();
            let fitted = Fitted {
                at,
                at_error: [place(1), place(2)],
                flux,
                error,
                sky,
                chi2: chi2 / pixels as f64,
                pixels,
            };
            if !moves {
                return Some(fitted);
            }
            let better = last.is_none_or(|last: Fitted| fitted.chi2 <= last.chi2 * 1.001);
            if better {
                last = Some(fitted);
            }
            let [flux, y, x] = solve3(a, b)?;
            let step = [y, x].map(|v| (v / flux).clamp(-0.4, 0.4));
            if !step.iter().all(|v| v.is_finite()) || step[0].hypot(step[1]) < 1e-3 {
                break;
            }
            at = [at[0] + step[0], at[1] + step[1]];
            if (at[0] - start[0]).hypot(at[1] - start[1]) > 1.5 * self.scale {
                break;
            }
        }
        last
    }

    /// The level between two distances from a position.
    fn sky(&self, image: ArrayView2<f32>, at: [f64; 2]) -> f64 {
        let [inner, outer] = SKY.map(|r| r * self.scale);
        let ends = |i: usize, n: usize| {
            let on = |v: f64| v.clamp(0.0, n as f64) as usize;
            on(at[i] - outer)..on(at[i] + outer + 1.0)
        };
        let mut values = Vec::new();
        for y in ends(0, image.nrows()) {
            for x in ends(1, image.ncols()) {
                let r = (y as f64 - at[0]).hypot(x as f64 - at[1]);
                let v = image[[y, x]];
                if (inner..outer).contains(&r) && v.is_finite() {
                    values.push(v);
                }
            }
        }
        if values.is_empty() {
            return 0.0;
        }
        let middle = values.len() / 2;
        f64::from(*values.select_nth_unstable_by(middle, f32::total_cmp).1)
    }
}
