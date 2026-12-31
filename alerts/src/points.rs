//! Stars as points of light. Pixels wider than the PSF do not tell what is between them,
//! but they do tell where a star is and how bright, and so what any other image shows.

use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;
use skydiff::Mapping;

use crate::Shape;

const PASSES: usize = 12;
/// The share of each correction that is made, as neighbours are corrected together.
const STEP: f64 = 0.6;
/// The error of the PSF, relative to the light of a star.
pub const INEXACT: f64 = 0.03;
/// How far a star may be from where it was found, as a standard deviation in pixels.
const PLACED: f64 = 0.15;
/// The least signal-to-noise ratio of a star, and of one that ties images together.
const DETECTED: f64 = 5.0;
const BRIGHT: f64 = 30.0;
/// Pixels this many times their noise from the model count less.
const CLIP: f64 = 5.0;
/// The least part of the squares of the PSF that must be on pixels with a value.
const COVERED: f64 = 0.7;

/// An image that points of light are fitted to.
pub struct Frame<'a> {
    pub image: ArrayView2<'a, f32>,
    pub variance: ArrayView2<'a, f32>,
    pub shape: &'a Shape,
    /// Where the positions of the points are on it, if not the same.
    pub back: Option<&'a Mapping>,
}

impl Frame<'_> {
    /// Where a position is, without computing the Jacobian.
    #[inline]
    fn place_only(&self, at: [f64; 2]) -> Option<[f64; 2]> {
        let q = match self.back {
            Some(back) => back.at(at),
            None => at,
        };
        let size = self.image.dim();
        let on = |v: f64, n: usize| v > -0.5 && v < n as f64 - 0.5;
        (on(q[0], size.0) && on(q[1], size.1)).then_some(q)
    }

    /// Where a position is, and how that changes with it.
    fn place(&self, at: [f64; 2]) -> Option<([f64; 2], [[f64; 2]; 2])> {
        let (q, turn) = match self.back {
            Some(back) => back.at_and_jacobian(at),
            None => (at, [[1.0, 0.0], [0.0, 1.0]]),
        };
        let size = self.image.dim();
        let on = |v: f64, n: usize| v > -0.5 && v < n as f64 - 0.5;
        (on(q[0], size.0) && on(q[1], size.1)).then_some((q, turn))
    }
}

type Placement = Option<([f64; 2], [[f64; 2]; 2])>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// `[y, x]` on the new image.
    pub at: [f64; 2],
    /// Zero for what is not a star.
    pub flux: f64,
    pub error: f64,
}

/// The points at these places that together look most like the images, along with
/// their rendered models in each frame.
pub fn fit_and_render(places: &[[f64; 2]], frames: &[Frame]) -> (Vec<Point>, Vec<Array2<f32>>) {
    let n_points = places.len();
    let n_frames = frames.len();
    let mut points: Vec<Point> = places
        .iter()
        .map(|&at| Point {
            at,
            flux: 0.0,
            error: 0.0,
        })
        .collect();
    let mut models: Vec<Array2<f32>> = frames
        .iter()
        .map(|f| Array2::zeros(f.image.dim()))
        .collect();
    // Cache `(q, turn)` per `(point, frame)` across passes and reuse `q` in `draw`.
    let mut placements: Vec<Placement> = (0..n_points)
        .into_par_iter()
        .flat_map_iter(|p| {
            let at = places[p];
            frames.iter().map(move |f| f.place(at))
        })
        .collect();
    let mut prev_at: Vec<[f64; 2]> = places.to_vec();
    for pass in 0..PASSES {
        let has_model = pass > 0;
        let clip = pass > 1;
        points = points
            .par_iter()
            .zip(places)
            .enumerate()
            .map_init(Vec::new, |core_buf, (p_idx, (point, place))| {
                let gone = Point {
                    at: *place,
                    flux: 0.0,
                    error: 0.0,
                };
                let placed = &placements[p_idx * n_frames..(p_idx + 1) * n_frames];
                let Some(best) = better_placed(
                    point, *place, frames, &models, placed, has_model, clip, core_buf,
                ) else {
                    return gone;
                };
                let flux = point.flux + STEP * (best.flux - point.flux);
                if best.flux < DETECTED * best.error || flux <= 0.0 {
                    return gone;
                }
                Point { flux, ..best }
            })
            .collect();
        // Refresh cached placements only for points that moved.
        if n_frames > 0 {
            placements
                .par_chunks_mut(n_frames)
                .zip(points.par_iter())
                .zip(prev_at.par_iter_mut())
                .for_each(|((row, pt), last_at)| {
                    if pt.at != *last_at {
                        for (slot, frame) in row.iter_mut().zip(frames) {
                            *slot = frame.place(pt.at);
                        }
                        *last_at = pt.at;
                    }
                });
        }
        draw_placed(&points, frames, &placements, &mut models);
    }
    (points, models)
}

/// The points in the images.
pub fn render(points: &[Point], frames: &[Frame]) -> Vec<Array2<f32>> {
    let empty = |frame: &Frame| Array2::zeros(frame.image.dim());
    let mut out = frames.iter().map(empty).collect::<Vec<_>>();
    draw(points, frames, &mut out);
    out
}

/// Horizontal band height for L2-resident parallel stamp rendering.
const DRAW_BAND: usize = 128;

fn draw(points: &[Point], frames: &[Frame], images: &mut [Array2<f32>]) {
    let per_frame: Vec<Vec<([f64; 2], f64)>> = frames
        .par_iter()
        .map(|frame| {
            points
                .iter()
                .filter(|p| p.flux > 0.0)
                .filter_map(|p| frame.place_only(p.at).map(|q| (q, p.flux)))
                .collect()
        })
        .collect();
    draw_active(&per_frame, frames, images);
}

fn draw_placed(
    points: &[Point],
    frames: &[Frame],
    placements: &[Placement],
    images: &mut [Array2<f32>],
) {
    let n_frames = frames.len();
    let per_frame: Vec<Vec<([f64; 2], f64)>> = (0..n_frames)
        .into_par_iter()
        .map(|f| {
            let mut active = Vec::new();
            for (p_idx, p) in points.iter().enumerate() {
                if p.flux > 0.0
                    && let Some((q, _)) = placements[p_idx * n_frames + f]
                {
                    active.push((q, p.flux));
                }
            }
            active
        })
        .collect();
    draw_active(&per_frame, frames, images);
}

/// Renders active `(q, flux)` stamps into each frame in parallel across `(frame, band)`
/// while preserving exact point index order on every pixel.
fn draw_active(per_frame: &[Vec<([f64; 2], f64)>], frames: &[Frame], images: &mut [Array2<f32>]) {
    struct BandTask<'a> {
        y0: usize,
        band_h: usize,
        shape: &'a Shape,
        nx: usize,
        slice: &'a mut [f32],
        list: Vec<([f64; 2], f64)>,
    }

    let mut tasks: Vec<BandTask<'_>> = Vec::new();
    for ((image, frame), active) in images.iter_mut().zip(frames).zip(per_frame) {
        let (ny, nx) = image.dim();
        let reach = frame.shape.reach() as isize;
        let n_bands = ny.div_ceil(DRAW_BAND);
        let mut buckets: Vec<Vec<([f64; 2], f64)>> = vec![Vec::new(); n_bands];
        for &(q, flux) in active {
            let near_y = q[0].round() as isize;
            let r_lo = (near_y - reach).clamp(0, ny as isize) as usize;
            let r_hi = (near_y + reach + 1).clamp(0, ny as isize) as usize;
            if r_lo >= r_hi {
                continue;
            }
            let b_lo = r_lo / DRAW_BAND;
            let b_hi = (r_hi - 1) / DRAW_BAND;
            for bucket in &mut buckets[b_lo..=b_hi] {
                bucket.push((q, flux));
            }
        }
        if image.as_slice_mut().is_some() {
            for (b, (band, list)) in image
                .axis_chunks_iter_mut(Axis(0), DRAW_BAND)
                .zip(buckets)
                .enumerate()
            {
                let y0 = b * DRAW_BAND;
                let band_h = band.nrows();
                let slice = band.into_slice().expect("band is contiguous");
                tasks.push(BandTask {
                    y0,
                    band_h,
                    shape: frame.shape,
                    nx,
                    slice,
                    list,
                });
            }
        } else {
            image.fill(0.0);
            for &(q, flux) in active {
                frame.shape.add(image, q, flux);
            }
        }
    }
    tasks.into_par_iter().for_each(|task| {
        task.slice.fill(0.0);
        for (q, flux) in task.list {
            task.shape
                .add_band(task.slice, task.y0, task.band_h, task.nx, q, flux);
        }
    });
}

/// A point fitted to what the others leave, with a level around it.
fn better(
    point: &Point,
    place: [f64; 2],
    frames: &[Frame],
    models: &[Array2<f32>],
    clip: bool,
) -> Option<Point> {
    let mut core_buf = Vec::new();
    let placed: Vec<Placement> = frames.iter().map(|f| f.place(point.at)).collect();
    better_placed(
        point,
        place,
        frames,
        models,
        &placed,
        true,
        clip,
        &mut core_buf,
    )
}

#[allow(clippy::too_many_arguments)]
fn better_placed(
    point: &Point,
    place: [f64; 2],
    frames: &[Frame],
    models: &[Array2<f32>],
    placed: &[Placement],
    has_model: bool,
    clip: bool,
    core_buf: &mut Vec<(f64, [f64; 2])>,
) -> Option<Point> {
    let (mut a, mut b) = ([[0.0; 4]; 4], [0.0; 4]);
    let (mut covered, mut all) = (0.0, 0.0);
    for ((frame, model), &placement) in frames.iter().zip(models).zip(placed) {
        let Some((q, turn)) = placement else {
            continue;
        };
        let near = q.map(f64::round);
        let offset = [q[0] - near[0], q[1] - near[1]];
        frame.shape.eval_core(offset, core_buf);
        let half = frame.shape.core_half() as isize;
        let (ny, nx) = frame.image.dim();
        let ny_i = near[0] as isize;
        let nx_i = near[1] as isize;
        let interior =
            ny_i >= half && ny_i + half < ny as isize && nx_i >= half && nx_i + half < nx as isize;

        let mut accumulate = |light: f64, slope: [f64; 2], v: f64, variance: f64, m: f64| {
            covered += light * light;
            let error2 = if has_model {
                variance + (INEXACT * m).powi(2)
            } else {
                variance
            };
            let left = v - m;
            let far = left * left / (CLIP * CLIP * error2);
            let weight = if clip && far > 1.0 { 1.0 / far } else { 1.0 } / error2;
            let along0 = slope[0] * turn[0][0] + slope[1] * turn[1][0];
            let along1 = slope[0] * turn[0][1] + slope[1] * turn[1][1];
            let terms = [light, along0, along1, 1.0];
            let rhs = left + point.flux * light;
            for i in 0..4 {
                let wt = weight * terms[i];
                b[i] += wt * rhs;
                for j in i..4 {
                    a[i][j] += wt * terms[j];
                }
            }
        };

        if interior
            && let (Some(img_s), Some(var_s), Some(mod_s)) = (
                frame.image.as_slice(),
                frame.variance.as_slice(),
                model.as_slice(),
            )
        {
            let y0 = (ny_i - half) as usize;
            let x0 = (nx_i - half) as usize;
            let side = 2 * frame.shape.core_half() + 1;
            let mut k = 0usize;
            for dy in 0..side {
                let row = (y0 + dy) * nx + x0;
                for dx in 0..side {
                    let (light, slope) = core_buf[k];
                    k += 1;
                    all += light * light;
                    let idx = row + dx;
                    let v = f64::from(img_s[idx]);
                    let variance = f64::from(var_s[idx]);
                    if !(v.is_finite() && variance > 0.0) {
                        continue;
                    }
                    let m = if has_model {
                        f64::from(mod_s[idx])
                    } else {
                        0.0
                    };
                    accumulate(light, slope, v, variance, m);
                }
            }
        } else {
            let mut k = 0usize;
            for sy in -half..=half {
                let py = usize::try_from(ny_i + sy).ok();
                for sx in -half..=half {
                    let (light, slope) = core_buf[k];
                    k += 1;
                    all += light * light;
                    let Some(p) = py.zip(usize::try_from(nx_i + sx).ok()) else {
                        continue;
                    };
                    let Some(&v_f) = frame.image.get(p) else {
                        continue;
                    };
                    let Some(&var_f) = frame.variance.get(p) else {
                        continue;
                    };
                    let v = f64::from(v_f);
                    let variance = f64::from(var_f);
                    if !(v.is_finite() && variance > 0.0) {
                        continue;
                    }
                    let m = if has_model {
                        let Some(&mf) = model.get(p) else { continue };
                        f64::from(mf)
                    } else {
                        0.0
                    };
                    accumulate(light, slope, v, variance, m);
                }
            }
        }
    }
    for i in 0..4 {
        let (before, after) = a.split_at_mut(i + 1);
        let row = &before[i];
        for (offset, dst) in after.iter_mut().enumerate() {
            dst[i] = row[i + 1 + offset];
        }
    }
    if covered < COVERED * all || a[0][0] <= 0.0 {
        return None;
    }
    let error = a[0][0].sqrt().recip();
    let flux = point.flux.max(b[0] / a[0][0]).max(DETECTED * error);
    for i in 0..2 {
        // The unknown is the flux times the step.
        let hold = (flux * PLACED).powi(-2);
        a[i + 1][i + 1] += hold;
        b[i + 1] -= hold * flux * (point.at[i] - place[i]);
    }
    let [flux, dy, dx, _] = solve(a, b)?;
    let step = [dy, dx].map(|v| (v / flux).clamp(-0.2, 0.2));
    let at = [point.at[0] + step[0], point.at[1] + step[1]];
    let near = (at[0] - place[0]).hypot(at[1] - place[1]) < 1.0;
    (flux.is_finite() && step.iter().all(|v| v.is_finite()) && near).then_some(Point {
        at,
        flux,
        error,
    })
}

/// How the stars of a new image differ from the points: smoothly in place and brightness.
pub struct Change {
    /// In pixels along y and x, and in the logarithm of the flux.
    along: [Smooth; 3],
}

impl Change {
    /// None where too few stars tell.
    pub fn between(points: &[Point], frame: &Frame) -> Change {
        let size = frame.image.dim();
        let models = render(points, std::slice::from_ref(frame));
        let seen: Vec<([f64; 2], [f64; 3])> = points
            .par_iter()
            .filter(|p| p.flux > BRIGHT * p.error)
            .filter_map(|p| {
                let here = better(p, p.at, std::slice::from_ref(frame), &models, true)?;
                let ratio = (here.flux / p.flux).ln();
                let moved = [here.at[0] - p.at[0], here.at[1] - p.at[1]];
                (here.flux > BRIGHT * here.error && ratio.abs() < 0.3)
                    .then_some((p.at, [moved[0], moved[1], ratio]))
            })
            .collect();
        let along = [0, 1, 2].map(|i| {
            let values = seen.iter().map(|(at, v)| (*at, v[i])).collect();
            Smooth::through(values, size)
        });
        Change { along }
    }

    pub fn shift(&self, at: [f64; 2]) -> [f64; 2] {
        [self.along[0].value(at), self.along[1].value(at)]
    }

    pub fn scale(&self, at: [f64; 2]) -> f64 {
        self.along[2].value(at).exp()
    }
}

/// A polynomial of a position.
struct Smooth {
    size: (usize, usize),
    coefficients: Vec<f64>,
}

impl Smooth {
    /// Through the values, without those far from most others.
    fn through(mut values: Vec<([f64; 2], f64)>, size: (usize, usize)) -> Smooth {
        let mut smooth = Smooth {
            size,
            coefficients: Vec::new(),
        };
        for _ in 0..5 {
            let terms = match values.len() {
                0..8 => 0,
                8..30 => 1,
                30..100 => 3,
                _ => 6,
            };
            let mut a = [[0.0; 6]; 6];
            let mut b = [0.0; 6];
            for (at, v) in &values {
                let t = smooth.terms(*at);
                for i in 0..terms {
                    b[i] += t[i] * v;
                    (0..terms).for_each(|j| a[i][j] += t[i] * t[j]);
                }
            }
            (terms..6).for_each(|i| a[i][i] = 1.0);
            let Some(solved) = solve(a, b) else {
                break;
            };
            smooth.coefficients = solved[..terms].to_vec();
            let mut left: Vec<f64> = values
                .iter()
                .map(|(at, v)| (v - smooth.value(*at)).abs())
                .collect();
            if left.is_empty() {
                break;
            }
            let middle = left.len() / 2;
            let typical = *left.select_nth_unstable_by(middle, f64::total_cmp).1;
            let n = values.len();
            values.retain(|(at, v)| (v - smooth.value(*at)).abs() <= 4.5 * typical);
            if values.len() == n {
                break;
            }
        }
        smooth
    }

    fn terms(&self, at: [f64; 2]) -> [f64; 6] {
        let [y, x] = [
            2.0 * at[0] / self.size.0 as f64 - 1.0,
            2.0 * at[1] / self.size.1 as f64 - 1.0,
        ];
        [1.0, y, x, y * y, y * x, x * x]
    }

    fn value(&self, at: [f64; 2]) -> f64 {
        let terms = self.terms(at);
        self.coefficients
            .iter()
            .zip(terms)
            .map(|(c, t)| c * t)
            .sum()
    }
}

/// The solution of linear equations, by elimination.
pub fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for i in 0..N {
        let best = (i..N).max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))?;
        a.swap(i, best);
        b.swap(i, best);
        if a[i][i].abs() < 1e-300 {
            return None;
        }
        let (row, v) = (a[i], b[i]);
        for (other, b) in a.iter_mut().zip(&mut b).skip(i + 1) {
            let factor = other[i] / row[i];
            let rest = other.iter_mut().zip(&row).skip(i);
            rest.for_each(|(a, r)| *a -= factor * r);
            *b -= factor * v;
        }
    }
    for i in (0..N).rev() {
        let rest: f64 = (i + 1..N).map(|j| a[i][j] * b[j]).sum();
        b[i] = (b[i] - rest) / a[i][i];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equations_are_solved() {
        let x = solve([[0.0, 2.0], [4.0, 1.0]], [6.0, 11.0]).unwrap();
        assert!((x[0] - 2.0).abs() < 1e-12 && (x[1] - 3.0).abs() < 1e-12);
        assert_eq!(solve([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0]), None);
    }

    #[test]
    fn a_few_values_far_from_the_others_do_not_count() {
        let place = |i: usize| [(i % 20) as f64 * 5.0, (i / 20) as f64 * 5.0];
        let truth = |at: [f64; 2]| 0.1 + 0.002 * at[0] - 0.001 * at[1];
        let values = (0..400).map(|i| {
            let wrong = if i % 10 == 0 { 3.0 } else { 0.0 };
            (place(i), truth(place(i)) + wrong)
        });
        let smooth = Smooth::through(values.collect(), (100, 100));
        assert!((smooth.value([30.0, 70.0]) - truth([30.0, 70.0])).abs() < 1e-3);
    }

    #[test]
    fn band_render_matches_sequential_and_fit_is_thread_deterministic() {
        let dim = (280, 280); // Spans 3 DRAW_BAND=128 bands.
        let mut cal = Array2::<f32>::zeros(dim);
        let mut cal_stars = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                let cy = 35.2 + iy as f64 * 60.0;
                let cx = 35.7 + ix as f64 * 60.0;
                cal_stars.push(phot::Star {
                    at: [cy, cx],
                    flux: 2000.0,
                });
                for y in (cy as usize - 8)..=(cy as usize + 8) {
                    for x in (cx as usize - 8)..=(cx as usize + 8) {
                        let dy = y as f64 - cy;
                        let dx = x as f64 - cx;
                        cal[[y, x]] += (2000.0 * (-(dy * dy + dx * dx) / 2.0).exp()
                            / std::f64::consts::TAU) as f32;
                    }
                }
            }
        }
        let err = Array2::from_elem(dim, 1.0f32);
        let (psf, _) =
            phot::Psf::from_stars(cal.view(), err.view(), &cal_stars, 1.0, phot::Light::All)
                .unwrap();
        let shape = Shape::new(&psf);
        let mut truth = Array2::<f32>::zeros(dim);
        let places: Vec<[f64; 2]> = (0..36)
            .map(|i| {
                let y = 20.3 + (i / 6) as f64 * 42.1;
                let x = 22.7 + (i % 6) as f64 * 41.9;
                [y, x]
            })
            .collect();
        for (i, &at) in places.iter().enumerate() {
            shape.add(&mut truth, at, 1000.0 + 50.0 * i as f64);
        }
        let variance = Array2::from_elem(dim, 16.0f32);
        let frame = Frame {
            image: truth.view(),
            variance: variance.view(),
            shape: &shape,
            back: None,
        };
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| fit_and_render(&places, std::slice::from_ref(&frame)))
        };
        let (pts_a, mod_a) = run(2);
        let (pts_b, mod_b) = run(6);
        assert_eq!(pts_a, pts_b);
        assert_eq!(
            mod_a[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            mod_b[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        // Band-parallel render must be bit-identical to sequential `Shape::add`.
        let mut seq = Array2::<f32>::zeros(dim);
        for p in pts_a.iter().filter(|p| p.flux > 0.0) {
            shape.add(&mut seq, p.at, p.flux);
        }
        assert_eq!(
            mod_a[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
    }
}
