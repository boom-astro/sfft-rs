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
    /// The same stamps pre-multiplied by the radial smoothstep taper, in `f32`,
    /// for fast rendering in [`add`](Self::add).
    tapered: Array2<Array2<f32>>,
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
pub(crate) struct Around<'a>([(&'a Array2<f64>, f64); 4]);

impl Around<'_> {
    pub(crate) fn light(&self, p: (usize, usize)) -> f64 {
        let light = |(stamp, share): &(&Array2<f64>, f64)| stamp.get(p).map(|v| share * v);
        self.0.iter().filter_map(light).sum()
    }

    pub(crate) fn pixel_light(&self, step: [isize; 2], reach: usize) -> f64 {
        let Some(p) = reach
            .checked_add_signed(step[0])
            .zip(reach.checked_add_signed(step[1]))
        else {
            return 0.0;
        };
        self.light(p)
    }
}

impl Shape {
    pub fn new(psf: &Psf) -> Shape {
        Shape::from_stamps(|offset| psf.stamp(offset), psf.reach(), psf.scale())
    }

    /// `stamp` gives a source this far from the middle of a pixel, on the pixels that are
    /// up to `reach` from it.
    pub(crate) fn from_stamps(
        stamp: impl Fn([f64; 2]) -> Array2<f64> + Sync,
        reach: usize,
        scale: f64,
    ) -> Shape {
        let side = 2 * PHASES + 1;
        let phase = |i: usize| (i as f64 - PHASES as f64) * PHASE;
        let end = reach as f64;
        let (stamps, tapered): (Vec<Array2<f64>>, Vec<Array2<f32>>) = (0..side * side)
            .into_par_iter()
            .map(|i| {
                let off = [phase(i / side), phase(i % side)];
                let stamp = stamp(off);
                let tap = Array2::from_shape_fn(stamp.dim(), |(y, x)| {
                    let dy = y as f64 - end - off[0];
                    let dx = x as f64 - end - off[1];
                    let share = (2.0 * (1.0 - (dy * dy + dx * dx).sqrt() / end)).clamp(0.0, 1.0);
                    let share = share * share * (3.0 - 2.0 * share);
                    (share * stamp[[y, x]]) as f32
                });
                (stamp, tap)
            })
            .unzip();
        Shape {
            stamps: Array2::from_shape_vec((side, side), stamps).expect("one stamp for each phase"),
            tapered: Array2::from_shape_vec((side, side), tapered)
                .expect("one tapered stamp for each phase"),
            reach,
            scale,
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

    pub(crate) fn reach(&self) -> usize {
        self.reach
    }

    pub(crate) fn around(&self, offset: [f64; 2]) -> Around<'_> {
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
        let (ny, nx) = image.dim();
        let on = |middle: isize, n: usize| {
            let clamp = |v: isize| v.clamp(0, n as isize) as usize;
            clamp(middle - reach)..clamp(middle + reach + 1)
        };
        let columns = on(near[1], nx);
        if columns.is_empty() {
            return;
        }
        let rows = on(near[0], ny);
        if rows.is_empty() {
            return;
        }
        let on_stamp = |v: usize, middle: isize| (v as isize - middle + reach) as usize;
        let first = on_stamp(columns.start, near[1]);
        let part = |v: f64| {
            let v = (v / PHASE + PHASES as f64).clamp(0.0, 2.0 * PHASES as f64);
            let first = (v as usize).min(2 * PHASES - 1);
            (first, v - first as f64)
        };
        let ((i, v), (j, u)) = (part(offset[0]), part(offset[1]));
        let w00 = (flux * (1.0 - v) * (1.0 - u)) as f32;
        let w01 = (flux * (1.0 - v) * u) as f32;
        let w10 = (flux * v * (1.0 - u)) as f32;
        let w11 = (flux * v * u) as f32;
        let s00 = &self.tapered[[i, j]];
        let s01 = &self.tapered[[i, j + 1]];
        let s10 = &self.tapered[[i + 1, j]];
        let s11 = &self.tapered[[i + 1, j + 1]];
        let stamp_stride = s00.ncols();
        let img_stride = nx;
        let len = columns.len();
        let a_all = s00.as_slice().expect("a stamp is contiguous");
        let b_all = s01.as_slice().expect("a stamp is contiguous");
        let c_all = s10.as_slice().expect("a stamp is contiguous");
        let d_all = s11.as_slice().expect("a stamp is contiguous");
        if let Some(img_all) = image.as_slice_mut() {
            for y in rows {
                let s_off = on_stamp(y, near[0]) * stamp_stride + first;
                let i_off = y * img_stride + columns.start;
                let a = &a_all[s_off..s_off + len];
                let b = &b_all[s_off..s_off + len];
                let c = &c_all[s_off..s_off + len];
                let d = &d_all[s_off..s_off + len];
                let out = &mut img_all[i_off..i_off + len];
                for k in 0..len {
                    out[k] += w00 * a[k] + w01 * b[k] + w10 * c[k] + w11 * d[k];
                }
            }
        } else {
            for y in rows {
                let s_off = on_stamp(y, near[0]) * stamp_stride + first;
                let a = &a_all[s_off..s_off + len];
                let b = &b_all[s_off..s_off + len];
                let c = &c_all[s_off..s_off + len];
                let d = &d_all[s_off..s_off + len];
                let mut out = image.slice_mut(s![y, columns.clone()]);
                for (k, out) in out.iter_mut().enumerate() {
                    *out += w00 * a[k] + w01 * b[k] + w10 * c[k] + w11 * d[k];
                }
            }
        }
    }

    /// The flux that the centred shape gives a source of flux 1 this far from the
    /// centre of a pixel.
    pub fn response(&self, offset: [f64; 2]) -> f64 {
        let center = self.centered();
        let around = self.around(offset);
        let (mut top, mut bottom) = (0.0, 0.0);
        for (p, &model) in center.indexed_iter() {
            top += model * around.light(p);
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
        const SMALL: f64 = 0.05;
        let sky = self.sky(image, at);
        let half = (FIT * self.scale).round() as isize;
        let side = (2 * half + 1) as usize;
        let start = at;
        let mut at = at;
        let mut last = None;
        let mut values = Vec::with_capacity(side * side);
        for _ in 0..12 {
            let pixel = at.map(f64::round);
            let offset = [at[0] - pixel[0], at[1] - pixel[1]];
            let here = self.around(offset);
            let [oy, ox] = offset;
            let ends = [
                self.around([oy - SMALL, ox]),
                self.around([oy + SMALL, ox]),
                self.around([oy, ox - SMALL]),
                self.around([oy, ox + SMALL]),
            ];
            let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
            let (mut covered, mut all, mut noise, mut chi2, mut pixels) = (0.0, 0.0, 0.0, 0.0, 0);
            values.clear();
            let py0 = pixel[0] as isize;
            let px0 = pixel[1] as isize;
            for sy in -half..=half {
                let py = usize::try_from(py0 + sy).ok();
                let stamp_y = self.reach.checked_add_signed(sy);
                for sx in -half..=half {
                    let sp = stamp_y.zip(self.reach.checked_add_signed(sx));
                    let light = sp.map_or(0.0, |sp| here.light(sp));
                    all += light * light;
                    let p = py.zip(usize::try_from(px0 + sx).ok());
                    let Some((v, var)) = p.and_then(|p| Some((*image.get(p)?, *variance.get(p)?)))
                    else {
                        continue;
                    };
                    if !(v.is_finite() && var > 0.0) {
                        continue;
                    }
                    let slope = match sp {
                        Some(sp) => [
                            (ends[1].light(sp) - ends[0].light(sp)) / (2.0 * SMALL),
                            (ends[3].light(sp) - ends[2].light(sp)) / (2.0 * SMALL),
                        ],
                        None => [0.0, 0.0],
                    };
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

    /// Fits flux at a fixed position against two variance maps in a single pass
    /// (reusing sky and PSF evaluation), returning `(flux, error_a, error_b)`.
    pub(crate) fn fit_pair_errors(
        &self,
        image: ArrayView2<f32>,
        var_a: ArrayView2<f32>,
        var_b: ArrayView2<f32>,
        at: [f64; 2],
    ) -> Option<(f64, f64, f64)> {
        let sky = self.sky(image, at);
        let half = (FIT * self.scale).round() as isize;
        let pixel = at.map(f64::round);
        let offset = [at[0] - pixel[0], at[1] - pixel[1]];
        let here = self.around(offset);
        let (mut b0_a, mut cov_a, mut noise_a) = (0.0, 0.0, 0.0);
        let (mut cov_b, mut noise_b, mut all) = (0.0, 0.0, 0.0);
        for sy in -half..=half {
            let py = usize::try_from(pixel[0] as isize + sy).ok();
            let stamp_y = self.reach.wrapping_add_signed(sy);
            for sx in -half..=half {
                let stamp_x = self.reach.wrapping_add_signed(sx);
                let light = here.light((stamp_y, stamp_x));
                let l2 = light * light;
                all += l2;
                let Some(p) = py.zip(usize::try_from(pixel[1] as isize + sx).ok()) else {
                    continue;
                };
                let Some(&v) = image.get(p) else { continue };
                if !v.is_finite() {
                    continue;
                }
                let va = var_a[p];
                if va > 0.0 {
                    b0_a += light * (f64::from(v) - sky);
                    cov_a += l2;
                    noise_a += l2 * f64::from(va);
                }
                let vb = var_b[p];
                if vb > 0.0 {
                    cov_b += l2;
                    noise_b += l2 * f64::from(vb);
                }
            }
        }
        if cov_a < COVERED * all || cov_b < COVERED * all {
            return None;
        }
        Some((b0_a / cov_a, noise_a.sqrt() / cov_a, noise_b.sqrt() / cov_b))
    }

    /// The level between two distances from a position.
    fn sky(&self, image: ArrayView2<f32>, at: [f64; 2]) -> f64 {
        let [inner, outer] = SKY.map(|r| r * self.scale);
        let (inner2, outer2) = (inner * inner, outer * outer);
        let ends = |i: usize, n: usize| {
            let on = |v: f64| v.clamp(0.0, n as f64) as usize;
            on(at[i] - outer)..on(at[i] + outer + 1.0)
        };
        let mut values = Vec::with_capacity(((outer2 - inner2) * std::f64::consts::PI) as usize);
        let cols = ends(1, image.ncols());
        for y in ends(0, image.nrows()) {
            let dy = y as f64 - at[0];
            let dy2 = dy * dy;
            let row = image.row(y);
            for x in cols.clone() {
                let dx = x as f64 - at[1];
                let r2 = dy2 + dx * dx;
                if r2 >= inner2 && r2 < outer2 {
                    let v = row[x];
                    if v.is_finite() {
                        values.push(v);
                    }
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
