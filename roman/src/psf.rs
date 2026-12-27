//! The point-spread function of an image, measured from its stars.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::Error;
use crate::stars::Star;

/// Spline nodes per pixel.
const FINE: f64 = 3.0;
/// Nodes on a side, and the one at the PSF's centre.
const NODES: usize = 81;
const CENTER: f64 = 40.0;
/// PSF stamps, and the parts of the stars that make it, reach this far.
pub const REACH: usize = 12;
/// Pixels on a side of a stamp.
pub const STAMP: usize = 2 * REACH + 1;

const LEAST_STARS: usize = 25;
const MOST_STARS: usize = 300;
const ROUNDS: usize = 8;
/// How far stars differ from one PSF, as a share of it.
const VARIATION: f64 = 0.02;
/// How sharply the PSF may bend between nodes, as a share of its brightness there.
const BEND: f64 = 1.0;
/// Pixels this many errors from the PSF belong to another source.
const OUTLIER: f64 = 5.0;
/// The PSF is scaled to hold a known share of the light within this many pixels.
pub const NORM_RADIUS: f64 = 10.0;

/// A PSF as a cubic spline, already integrated over a pixel.
#[derive(Debug, Clone)]
pub struct Psf {
    nodes: Array2<f64>,
    /// Where the centre of light lies on the nodes, in pixels from `CENTER`.
    middle: [f64; 2],
}

/// One star's pixels with its position on the stamp and its flux.
struct Stamp {
    /// The first pixel `[y, x]` on the image.
    first: [usize; 2],
    data: Array2<f64>,
    variance: Array2<f64>,
    center: [f64; 2],
    flux: f64,
}

impl Psf {
    /// From stars of an image whose sky is subtracted, NaN where it has no value.
    /// `within` is the share of a star's light within `NORM_RADIUS` pixels. The
    /// stars it was made from come with their fluxes and exact positions.
    pub fn from_stars(
        image: ArrayView2<f32>,
        error: ArrayView2<f32>,
        stars: &[Star],
        within: f64,
    ) -> Result<(Psf, Vec<Star>), Error> {
        let mut stamps: Vec<Stamp> = stars
            .iter()
            .take(MOST_STARS)
            .map(|star| Stamp::cut(image, error, star))
            .collect();
        let mut psf = Psf {
            nodes: Array2::from_shape_fn((NODES, NODES), |(y, x)| {
                let r2 = (y as f64 - CENTER).powi(2) + (x as f64 - CENTER).powi(2);
                (-r2 / (2.0 * (FINE * 0.6).powi(2))).exp() * 0.4 + 1e-4
            }),
            middle: [0.0; 2],
        };
        for round in 0..ROUNDS {
            stamps.par_iter_mut().for_each(|stamp| stamp.fit(&psf));
            stamps.retain(|stamp| stamp.is_placed());
            if round > 2 {
                psf.drop_misfits(&mut stamps);
            }
            if stamps.len() < LEAST_STARS {
                return Err(Error::Psf(format!(
                    "{} usable stars, and it takes {LEAST_STARS}",
                    stamps.len()
                )));
            }
            psf = psf.refined(&stamps, round > 1);
            let shift = psf.off_center();
            for stamp in &mut stamps {
                stamp.center = std::array::from_fn(|i| stamp.center[i] + shift[i]);
            }
        }
        psf.middle = psf.off_center();
        psf.nodes *= within / psf.light_within(NORM_RADIUS);
        stamps.par_iter_mut().for_each(|stamp| stamp.fit(&psf));
        let stars = stamps.iter().map(|stamp| Star {
            at: [0, 1].map(|i| (stamp.first[i] as f64) + stamp.center[i]),
            flux: stamp.flux,
        });
        Ok((psf, stars.collect()))
    }

    /// The PSF of a source `[y, x]` pixels from the centre of the stamp's middle
    /// pixel. The stamp's sum is the share of the light that falls on it.
    pub fn stamp(&self, offset: [f64; 2]) -> Array2<f64> {
        Array2::from_shape_fn((STAMP, STAMP), |(y, x)| {
            let from = |p: usize, i: usize| p as f64 - REACH as f64 - offset[i];
            self.value([from(y, 0), from(x, 1)])
        })
    }

    /// The PSF this many pixels from its centre.
    fn value(&self, offset: [f64; 2]) -> f64 {
        let (first, [wy, wx]) = weights(self.on_nodes(offset), spline);
        self.sum(first, &wy, &wx)
    }

    fn on_nodes(&self, offset: [f64; 2]) -> [f64; 2] {
        [offset[0] + self.middle[0], offset[1] + self.middle[1]]
    }

    /// The change of the PSF per pixel along y and x.
    fn slope(&self, offset: [f64; 2]) -> [f64; 2] {
        let offset = self.on_nodes(offset);
        let (first, [wy, wx]) = weights(offset, spline);
        let (_, [sy, sx]) = weights(offset, spline_slope);
        [self.sum(first, &sy, &wx), self.sum(first, &wy, &sx)].map(|s| s * FINE)
    }

    fn sum(&self, [y, x]: [usize; 2], wy: &[f64; 4], wx: &[f64; 4]) -> f64 {
        let row = |i: usize| {
            (0..4)
                .map(|j| wx[j] * self.nodes[[y + i, x + j]])
                .sum::<f64>()
        };
        (0..4).map(|i| wy[i] * row(i)).sum()
    }

    /// Positions a third of a pixel apart, with their distance from the centre.
    fn fine_grid(radius: f64) -> impl Iterator<Item = ([f64; 2], f64)> {
        let n = (radius * FINE) as i32;
        (-n..=n)
            .flat_map(move |y| (-n..=n).map(move |x| [y, x].map(|v| f64::from(v) / FINE)))
            .map(|p| (p, p[0].hypot(p[1])))
            .filter(move |(_, r)| *r <= radius)
    }

    fn light_within(&self, radius: f64) -> f64 {
        Psf::fine_grid(radius)
            .map(|(p, _)| self.value(p))
            .sum::<f64>()
            / (FINE * FINE)
    }

    /// The position of the core's centre of light.
    fn off_center(&self) -> [f64; 2] {
        let mut sums = [0.0; 3];
        for (p, r) in Psf::fine_grid(2.5) {
            let light = self.value(p) * (-r * r / 2.0).exp();
            sums[0] += light;
            sums[1] += light * p[0];
            sums[2] += light * p[1];
        }
        [sums[1] / sums[0], sums[2] / sums[0]]
    }

    /// Leaves out stamps whose cores differ from the PSF much more than others'.
    fn drop_misfits(&self, stamps: &mut Vec<Stamp>) {
        let misfits: Vec<f64> = stamps.iter().map(|s| s.misfit(self)).collect();
        let middle = crate::sky::median(&mut misfits.clone());
        let mut distances: Vec<f64> = misfits.iter().map(|m| (m - middle).abs()).collect();
        let limit = middle + 6.0 * crate::sky::median(&mut distances);
        let mut keep = misfits.iter().map(|m| *m <= limit);
        stamps.retain(|_| keep.next().unwrap());
    }

    /// The smooth PSF that fits every stamp best, given the stars' positions and
    /// fluxes.
    fn refined(&self, stamps: &[Stamp], clip: bool) -> Psf {
        let mut system = System::new();
        for stamp in stamps {
            for (p, &data) in stamp.data.indexed_iter() {
                let offset = stamp.offset(p);
                if data.is_nan() || offset.iter().any(|o| o.abs() > REACH as f64 + 0.5) {
                    continue;
                }
                let (value, model) = (data / stamp.flux, self.value(offset));
                let error = stamp.variance[p].sqrt() / stamp.flux;
                let error2 = error * error + (VARIATION * model).powi(2);
                if clip
                    && (value - model).powi(2)
                        > OUTLIER * OUTLIER * (error2 + (0.1 * model).powi(2))
                {
                    continue;
                }
                system.add_pixel(offset, value, 1.0 / error2);
            }
        }
        system.add_smoothness(&self.brightness());
        let mut psf = Psf {
            nodes: system.solve(&self.nodes),
            middle: [0.0; 2],
        };
        psf.even_out();
        psf
    }

    /// Makes the light of a source the same wherever it falls within a pixel.
    /// The stars alone do not tell, as each has an unknown flux.
    fn even_out(&mut self) {
        const PHASES: usize = FINE as usize;
        let mut light = [[0.0; PHASES]; PHASES];
        for ((y, x), v) in self.nodes.indexed_iter() {
            let r = (y as f64 - CENTER).hypot(x as f64 - CENTER) / FINE;
            // Fades out from 3 to 5 pixels, so that no pixel is cut by an edge.
            let share = ((5.0 - r) / 2.0).clamp(0.0, 1.0);
            light[y % PHASES][x % PHASES] += v * share * share * (3.0 - 2.0 * share);
        }
        let mean = light.iter().flatten().sum::<f64>() / (PHASES * PHASES) as f64;
        for ((y, x), v) in self.nodes.indexed_iter_mut() {
            *v *= mean / light[y % PHASES][x % PHASES];
        }
    }

    /// The typical brightness at each distance from the centre, in pixels.
    fn brightness(&self) -> Vec<f64> {
        let bins = (NODES as f64 / FINE) as usize;
        let mut sums = vec![(0.0, 0.0); bins];
        for ((y, x), v) in self.nodes.indexed_iter() {
            let r = (y as f64 - CENTER).hypot(x as f64 - CENTER) / FINE;
            let bin = &mut sums[(r.round() as usize).min(bins - 1)];
            *bin = (bin.0 + v.abs(), bin.1 + 1.0);
        }
        sums.iter().map(|(sum, n)| (sum / n).max(1e-6)).collect()
    }
}

impl Stamp {
    fn cut(image: ArrayView2<f32>, error: ArrayView2<f32>, star: &Star) -> Stamp {
        let [y, x] = star.at.map(|v| v.round() as usize);
        let part = ndarray::s![y - REACH..=y + REACH, x - REACH..=x + REACH];
        Stamp {
            first: [y - REACH, x - REACH],
            data: image.slice(part).mapv(f64::from),
            variance: error.slice(part).mapv(|e| f64::from(e).powi(2)),
            center: std::array::from_fn(|i| REACH as f64 + star.at[i] - star.at[i].round()),
            flux: star.flux,
        }
    }

    fn offset(&self, (y, x): (usize, usize)) -> [f64; 2] {
        [y as f64 - self.center[0], x as f64 - self.center[1]]
    }

    fn core(&self) -> impl Iterator<Item = (usize, usize)> {
        let near = |i: usize| i.abs_diff(REACH) <= 2;
        ndarray::indices((STAMP, STAMP))
            .into_iter()
            .filter(move |&(y, x)| near(y) && near(x))
    }

    /// Moves and scales the star to fit the PSF in its core.
    fn fit(&mut self, psf: &Psf) {
        for _ in 0..3 {
            // Normal equations for the flux and for the flux times the shift.
            let mut a = [[0.0; 3]; 3];
            let mut b = [0.0; 3];
            for p in self.core() {
                let offset = self.offset(p);
                let model = psf.value(offset);
                let [sy, sx] = psf.slope(offset);
                let terms = [model, -sy, -sx];
                let error2 = self.variance[p] + (VARIATION * model * self.flux).powi(2);
                for i in 0..3 {
                    b[i] += terms[i] * self.data[p] / error2;
                    (0..3).for_each(|j| a[i][j] += terms[i] * terms[j] / error2);
                }
            }
            let Some([flux, dy, dx]) = solve3(a, b) else {
                self.flux = f64::NAN;
                return;
            };
            self.flux = flux;
            self.center = [
                self.center[0] + (dy / flux).clamp(-0.3, 0.3),
                self.center[1] + (dx / flux).clamp(-0.3, 0.3),
            ];
        }
    }

    fn is_placed(&self) -> bool {
        let near = |c: f64| (c - REACH as f64).abs() < 1.0;
        self.flux > 0.0 && self.center.iter().all(|c| near(*c))
    }

    /// The difference from the PSF in the core, as a share of the PSF.
    fn misfit(&self, psf: &Psf) -> f64 {
        let (mut off, mut all) = (0.0, 0.0);
        for p in self.core() {
            let model = psf.value(self.offset(p));
            off += (self.data[p] / self.flux - model).powi(2);
            all += model * model;
        }
        (off / all).sqrt()
    }
}

/// Least-squares equations for the nodes. Each row couples a node to those up to
/// three away along both axes.
struct System {
    matrix: Vec<[f64; 49]>,
    right: Vec<f64>,
}

impl System {
    fn new() -> System {
        System {
            matrix: vec![[0.0; 49]; NODES * NODES],
            right: vec![0.0; NODES * NODES],
        }
    }

    fn add_pixel(&mut self, offset: [f64; 2], value: f64, weight: f64) {
        let ([y, x], [wy, wx]) = weights(offset, spline);
        for i in 0..16 {
            let (iy, ix) = (i / 4, i % 4);
            let node = (y + iy) * NODES + x + ix;
            let w = weight * wy[iy] * wx[ix];
            self.right[node] += w * value;
            let row = &mut self.matrix[node];
            for (jy, wy) in wy.iter().enumerate() {
                for (jx, wx) in wx.iter().enumerate() {
                    row[(jy + 3 - iy) * 7 + jx + 3 - ix] += w * wy * wx;
                }
            }
        }
    }

    /// Asks the second differences of the nodes to be small next to the PSF.
    fn add_smoothness(&mut self, brightness: &[f64]) {
        const DIFFERENCE: [(isize, f64); 3] = [(-1, 1.0), (0, -2.0), (1, 1.0)];
        for y in 0..NODES {
            for x in 0..NODES {
                let r = (y as f64 - CENTER).hypot(x as f64 - CENTER) / FINE;
                let scale = brightness[(r.round() as usize).min(brightness.len() - 1)];
                let weight = 1.0 / (BEND * scale).powi(2);
                for (dy, dx, p) in [(1, 0, y), (0, 1, x)] {
                    if p == 0 || p == NODES - 1 {
                        continue;
                    }
                    for (i, a) in DIFFERENCE {
                        let node = (y as isize + i * dy) * NODES as isize + x as isize + i * dx;
                        for (j, b) in DIFFERENCE {
                            let column = ((j - i) * dy + 3) * 7 + (j - i) * dx + 3;
                            self.matrix[node as usize][column as usize] += weight * a * b;
                        }
                    }
                }
            }
        }
    }

    fn multiply(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for (node, (out, row)) in out.iter_mut().zip(&self.matrix).enumerate() {
            let (y, x) = (node / NODES, node % NODES);
            for (dy, row) in row.as_chunks::<7>().0.iter().enumerate() {
                let Some(y) = (y + dy).checked_sub(3).filter(|&y| y < NODES) else {
                    continue;
                };
                for (dx, a) in row.iter().enumerate() {
                    if let Some(x) = (x + dx).checked_sub(3).filter(|&x| x < NODES) {
                        *out += a * v[y * NODES + x];
                    }
                }
            }
        }
        out
    }

    /// Conjugate gradients, from a first guess.
    fn solve(&self, start: &Array2<f64>) -> Array2<f64> {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let scaled = |r: &[f64]| -> Vec<f64> {
            r.iter()
                .zip(&self.matrix)
                .map(|(r, row)| r / row[24].max(1e-300))
                .collect()
        };
        let mut v: Vec<f64> = start.iter().copied().collect();
        let mut rest: Vec<f64> = self
            .multiply(&v)
            .iter()
            .zip(&self.right)
            .map(|(a, b)| b - a)
            .collect();
        let mut z = scaled(&rest);
        let mut direction = z.clone();
        let mut size = dot(&rest, &z);
        let goal = 1e-10 * dot(&self.right, &scaled(&self.right));
        for _ in 0..1000 {
            if size <= goal {
                break;
            }
            let image = self.multiply(&direction);
            let step = size / dot(&direction, &image);
            for i in 0..v.len() {
                v[i] += step * direction[i];
                rest[i] -= step * image[i];
            }
            z = scaled(&rest);
            let next = dot(&rest, &z);
            for (d, z) in direction.iter_mut().zip(&z) {
                *d = z + next / size * *d;
            }
            size = next;
        }
        Array2::from_shape_vec((NODES, NODES), v).unwrap()
    }
}

/// The first of the four nodes around a position along both axes, and their
/// weights there.
fn weights(offset: [f64; 2], spline: fn(f64) -> [f64; 4]) -> ([usize; 2], [[f64; 4]; 2]) {
    let node = offset.map(|o| (o * FINE + CENTER).clamp(1.0, NODES as f64 - 2.001));
    (
        node.map(|n| n as usize - 1),
        node.map(|n| spline(n - n.floor())),
    )
}

fn spline(t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    [
        u * u * u / 6.0,
        (4.0 + t * t * (3.0 * t - 6.0)) / 6.0,
        (4.0 + u * u * (3.0 * u - 6.0)) / 6.0,
        t * t * t / 6.0,
    ]
}

fn spline_slope(t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    [
        -u * u / 2.0,
        t * (1.5 * t - 2.0),
        -u * (1.5 * u - 2.0),
        t * t / 2.0,
    ]
}

pub fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let determinant = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let all = determinant(a);
    let x = std::array::from_fn(|k| {
        let mut m = a;
        (0..3).for_each(|i| m[i][k] = b[i]);
        determinant(m) / all
    });
    x.iter().all(|v: &f64| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A star of unit flux whose core is narrower than a pixel, integrated over
    /// the pixel at an offset from its centre.
    fn truth([y, x]: [f64; 2]) -> f64 {
        const PARTS: i32 = 8;
        let part = |i: i32| (f64::from(i) + 0.5) / f64::from(PARTS) - 0.5;
        let mut sum = 0.0;
        for (i, j) in (0..PARTS).flat_map(|i| (0..PARTS).map(move |j| (i, j))) {
            let (v, u) = (y + part(i), x + part(j));
            let r2 = v * v + 1.1 * u * u + 0.1 * u * v;
            // A Moffat profile with a half-light radius near 0.6 pixels.
            sum += (1.0 + r2 / 0.36).powf(-2.2);
        }
        let (alpha2, beta): (f64, f64) = (0.36, 2.2);
        let area = std::f64::consts::PI * alpha2 / (beta - 1.0) / (1.1_f64 - 0.0025).sqrt();
        sum / f64::from(PARTS * PARTS) / area
    }

    struct Noise(u64);

    impl Noise {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
        }
    }

    #[test]
    fn undersampled_stars_give_the_psf_at_any_place_in_a_pixel() {
        const SIDE: usize = 40;
        const ROWS: usize = 12;
        let mut noise = Noise(88_172_645_463_325_252);
        let n = ROWS * SIDE;
        let mut image = Array2::from_shape_fn((n, n), |_| noise.normal());
        let mut stars = Vec::new();
        for i in 0..ROWS * ROWS {
            let middle = [i / ROWS, i % ROWS].map(|k| (k * SIDE + SIDE / 2) as f64);
            let at = middle.map(|m| m + noise.uniform() - 0.5);
            let flux = 200.0 * 20_f64.powf(noise.uniform());
            for dy in 0..SIDE {
                for dx in 0..SIDE {
                    let p = [i / ROWS * SIDE + dy, i % ROWS * SIDE + dx];
                    image[p] += flux * truth([p[0] as f64 - at[0], p[1] as f64 - at[1]]);
                }
            }
            // As rough as the star finder's values.
            let rough = at.map(|a| a.round() + 0.7 * (a - a.round()));
            stars.push(Star {
                at: rough,
                flux: flux * 0.7,
            });
        }
        let image = image.mapv(|v| v as f32);
        let error = Array2::from_elem((n, n), 1.0_f32);
        let steps = 48_i32;
        let within: f64 = (-10 * steps..=10 * steps)
            .step_by(8)
            .flat_map(|y| (-10 * steps..=10 * steps).step_by(8).map(move |x| [y, x]))
            .map(|p| p.map(|v| f64::from(v) / f64::from(steps)))
            .filter(|[y, x]| y.hypot(*x) <= NORM_RADIUS)
            .map(|p| truth(p) / 36.0)
            .sum();
        let (psf, _) = Psf::from_stars(image.view(), error.view(), &stars, within).unwrap();
        for (y, x) in (0..25).map(|i| (f64::from(i / 5 - 2) / 5.0, f64::from(i % 5 - 2) / 5.0)) {
            // The flux that a fit of the measured PSF gives for the true one.
            let (mut top, mut bottom) = (0.0, 0.0);
            for ((j, i), model) in psf.stamp([y, x]).indexed_iter() {
                let center = REACH as f64;
                top += model * truth([j as f64 - center - y, i as f64 - center - x]);
                bottom += model * model;
            }
            let flux = top / bottom;
            assert!((flux - 1.0).abs() < 0.01, "flux {flux} at {y}, {x}");
        }
    }
}
