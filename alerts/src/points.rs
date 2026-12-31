//! Stars as points of light. Pixels wider than the PSF do not tell what is between them,
//! but they do tell where a star is and how bright, and so what any other image shows.

use ndarray::{Array2, ArrayView2};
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
            Some(back) => (back.at(at), back.jacobian(at)),
            None => (at, [[1.0, 0.0], [0.0, 1.0]]),
        };
        let size = self.image.dim();
        let on = |v: f64, n: usize| v > -0.5 && v < n as f64 - 0.5;
        (on(q[0], size.0) && on(q[1], size.1)).then_some((q, turn))
    }
}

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
    for pass in 0..PASSES {
        points = points
            .par_iter()
            .zip(places)
            .map(|(point, place)| {
                let gone = Point {
                    at: *place,
                    flux: 0.0,
                    error: 0.0,
                };
                let Some(best) = better(point, *place, frames, &models, pass > 1) else {
                    return gone;
                };
                let flux = point.flux + STEP * (best.flux - point.flux);
                if best.flux < DETECTED * best.error || flux <= 0.0 {
                    return gone;
                }
                Point { flux, ..best }
            })
            .collect();
        draw(&points, frames, &mut models);
    }
    (points, models)
}

/// The points at these places that together look most like the images.
#[allow(dead_code)]
pub fn fit(places: &[[f64; 2]], frames: &[Frame]) -> Vec<Point> {
    fit_and_render(places, frames).0
}

/// The points in the images.
pub fn render(points: &[Point], frames: &[Frame]) -> Vec<Array2<f32>> {
    let empty = |frame: &Frame| Array2::zeros(frame.image.dim());
    let mut out = frames.iter().map(empty).collect::<Vec<_>>();
    draw(points, frames, &mut out);
    out
}

fn draw(points: &[Point], frames: &[Frame], images: &mut [Array2<f32>]) {
    let both = images.par_iter_mut().zip(frames);
    both.for_each(|(image, frame)| {
        image.fill(0.0);
        for point in points.iter().filter(|p| p.flux > 0.0) {
            if let Some(q) = frame.place_only(point.at) {
                frame.shape.add(image, q, point.flux);
            }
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
    let (mut a, mut b) = ([[0.0; 4]; 4], [0.0; 4]);
    let (mut covered, mut all) = (0.0, 0.0);
    for (frame, model) in frames.iter().zip(models) {
        let Some((q, turn)) = frame.place(point.at) else {
            continue;
        };
        let near = q.map(f64::round);
        let offset = [q[0] - near[0], q[1] - near[1]];
        for (step, light, slope) in frame.shape.core(offset) {
            all += light * light;
            let p = [0, 1].map(|i| usize::try_from(near[i] as isize + step[i]).ok());
            let value = |of: &ArrayView2<f32>| of.get(p[0].zip(p[1])?).map(|v| f64::from(*v));
            let Some((v, variance)) = value(&frame.image).zip(value(&frame.variance)) else {
                continue;
            };
            let Some(model) = value(&model.view()).filter(|_| v.is_finite() && variance > 0.0)
            else {
                continue;
            };
            covered += light * light;
            let error2 = variance + (INEXACT * model).powi(2);
            let left = v - model;
            let far = left * left / (CLIP * CLIP * error2);
            let weight = if clip && far > 1.0 { 1.0 / far } else { 1.0 } / error2;
            let along = |k: usize| slope[0] * turn[0][k] + slope[1] * turn[1][k];
            let terms = [light, along(0), along(1), 1.0];
            let v = left + point.flux * light;
            for i in 0..4 {
                b[i] += weight * terms[i] * v;
                (0..4).for_each(|j| a[i][j] += weight * terms[i] * terms[j]);
            }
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
}
