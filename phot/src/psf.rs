//! The point-spread function of an image, measured from its stars.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::stars::{Source, Star};
use crate::{Error, Light};

/// The width of Roman's stars, in pixels.
pub const SHARP: f64 = 0.64;
/// Spline nodes per pixel, where the scale is 1.
const FINE: f64 = 3.0;
/// Nodes beyond the stamps on every side.
const MARGIN: usize = 4;
/// PSF stamps, and the parts of the stars that make it, reach this many pixels
/// where the scale is 1.
const REACH: f64 = 12.0;

/// So many give fluxes within 1% of those with all stars of an image.
const LEAST_STARS: usize = 12;
const MOST_STARS: usize = 300;
const ROUNDS: usize = 8;
/// How far stars differ from one PSF, as a share of it.
const VARIATION: f64 = 0.02;
/// How sharply the PSF may bend between nodes, as a share of its brightness there.
const BEND: f64 = 1.0;
/// How far the equations for the nodes are solved, and in how many steps at most. The nodes
/// that few stars hold are the last to settle, and would stay where rounding leaves them.
const SOLVED: f64 = 1e-20;
const MOST_STEPS: usize = 5000;
/// Pixels this many errors from the PSF belong to another source.
const OUTLIER: f64 = 5.0;
/// How often the light of stars' neighbours is taken out with a better PSF.
const CLEANINGS: usize = 3;
/// How far a neighbour may be from where it was found, in pixels where the scale is 1,
/// and which share of its light may remain.
const MOVED: f64 = 0.2;
const REMAINS: f64 = 0.1;
/// What the misfit of the stars can grow by when the light of neighbours is taken out.
const WORSE: f64 = 1.1;
/// All light is taken to fall within this many pixels, where the scale is 1.
const ALL: f64 = 10.0;
/// How far a PSF may be from the model of it, as a share of its brightness there.
const DRIFT: f64 = 0.1;
/// A source whose core differs more than this from the model, beyond its noise, is not a star.
const UNLIKE: f64 = 0.15;

/// Lengths in pixels suit stars up to one pixel wide, and are to be multiplied by
/// this for others.
pub fn scale(width: f64) -> f64 {
    width.max(1.0)
}

/// How far a stamp reaches from its middle, in pixels.
pub fn reach(scale: f64) -> usize {
    (REACH * scale).ceil() as usize
}

/// A PSF as a cubic spline, already integrated over a pixel.
#[derive(Debug, Clone)]
pub struct Psf {
    grid: Grid,
    nodes: Array2<f64>,
    /// Where the centre of light lies, in pixels from the middle node.
    middle: [f64; 2],
}

/// The nodes of a PSF.
#[derive(Debug, Clone, Copy)]
struct Grid {
    scale: f64,
    reach: usize,
    /// Nodes per pixel.
    fine: usize,
}

impl Grid {
    fn new(scale: f64) -> Grid {
        Grid {
            scale,
            reach: reach(scale),
            fine: (FINE / scale).ceil() as usize,
        }
    }

    /// The node at the PSF's centre.
    fn center(&self) -> usize {
        self.reach * self.fine + MARGIN
    }

    /// Nodes on a side.
    fn side(&self) -> usize {
        2 * self.center() + 1
    }

    /// Pixels on a side of a stamp.
    fn stamp(&self) -> usize {
        2 * self.reach + 1
    }

    /// How far a node is from the centre, in pixels.
    fn distance(&self, (y, x): (usize, usize)) -> f64 {
        let center = self.center() as f64;
        (y as f64 - center).hypot(x as f64 - center) / self.fine as f64
    }

    /// The first of the four nodes around a position along both axes, and their
    /// weights there.
    fn weights(
        &self,
        offset: [f64; 2],
        spline: fn(f64) -> [f64; 4],
    ) -> ([usize; 2], [[f64; 4]; 2]) {
        let last = self.side() as f64 - 2.001;
        let on = |o: f64| (o * self.fine as f64 + self.center() as f64).clamp(1.0, last);
        let node = offset.map(on);
        (
            node.map(|n| n as usize - 1),
            node.map(|n| spline(n - n.floor())),
        )
    }

    /// Positions as far apart as the nodes, with their distance from the centre.
    fn positions(&self, radius: f64) -> impl Iterator<Item = ([f64; 2], f64)> {
        let fine = self.fine as f64;
        let n = (radius * fine) as i32;
        (-n..=n)
            .flat_map(move |y| (-n..=n).map(move |x| [y, x].map(|v| f64::from(v) / fine)))
            .map(|p| (p, p[0].hypot(p[1])))
            .filter(move |(_, r)| *r <= radius)
    }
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
    /// The stars have about the given width, and their fluxes stand for `light`. The
    /// ones it was made from come with their fluxes and exact positions.
    pub fn from_stars(
        image: ArrayView2<f32>,
        error: ArrayView2<f32>,
        stars: &[Star],
        width: f64,
        light: Light,
    ) -> Result<(Psf, Vec<Star>), Error> {
        let grid = Grid::new(scale(width));
        let stamps: Vec<Stamp> = stars
            .iter()
            .take(MOST_STARS)
            .filter_map(|star| Stamp::cut(image, error, star, grid.reach))
            .collect();
        let wider = width / SHARP;
        let psf = Psf {
            grid,
            nodes: Array2::from_shape_fn((grid.side(), grid.side()), |(y, x)| {
                let center = grid.center() as f64;
                let r2 = (y as f64 - center).powi(2) + (x as f64 - center).powi(2);
                let gaussian = (-r2 / (2.0 * (grid.fine as f64 * 0.6 * wider).powi(2))).exp();
                gaussian * 0.4 / wider.powi(2) + 1e-4
            }),
            middle: [0.0; 2],
        };
        psf.settle(stamps, light, false)
    }

    /// A model of the PSF, from its nodes.
    pub(crate) fn from_nodes(scale: f64, nodes: Array2<f64>) -> Result<Psf, Error> {
        let grid = Grid::new(scale);
        if nodes.dim() != (grid.side(), grid.side()) {
            return Err(Error::Psf("the model has another size".into()));
        }
        let mut psf = Psf {
            grid,
            nodes,
            middle: [0.0; 2],
        };
        psf.middle = psf.off_center();
        Ok(psf)
    }

    /// How many nodes a PSF has along an axis.
    pub(crate) fn nodes_along(reach: usize, fine: usize) -> usize {
        2 * (reach * fine + MARGIN) + 1
    }

    /// This model of the PSF, changed as far as the stars of an image ask for it, and those
    /// stars. It holds without any.
    pub fn adjusted(
        self,
        image: ArrayView2<f32>,
        error: ArrayView2<f32>,
        stars: &[Star],
    ) -> (Psf, Vec<Star>) {
        let cut = |star: &Star| Stamp::cut(image, error, star, self.reach());
        let mut stamps: Vec<Stamp> = stars.iter().take(MOST_STARS).filter_map(cut).collect();
        let light = self.light_within(ALL * self.grid.scale);
        let mut psf = self.clone();
        for _ in 0..ROUNDS / 2 {
            stamps.par_iter_mut().for_each(|stamp| stamp.fit(&psf));
            stamps.retain(|stamp| stamp.is_placed() && stamp.unlike(&self) < UNLIKE);
            psf = self.moved(&stamps, &psf);
            psf.middle = psf.off_center();
            psf.nodes *= light / psf.light_within(ALL * self.grid.scale);
        }
        stamps.par_iter_mut().for_each(|stamp| stamp.fit(&psf));
        (psf, stamps.iter().map(Stamp::star).collect())
    }

    /// The PSF near this one that fits every stamp best. The stars are where the `last` one
    /// has them.
    fn moved(&self, stamps: &[Stamp], last: &Psf) -> Psf {
        let mut system = System::new(self.grid);
        for stamp in stamps {
            for (p, &data) in stamp.data.indexed_iter() {
                let offset = stamp.offset(p);
                if data.is_nan() || offset.iter().any(|o| o.abs() > self.reach() as f64 + 0.5) {
                    continue;
                }
                let (value, model) = (data / stamp.flux, last.value(offset));
                let error2 = stamp.variance[p] / stamp.flux.powi(2) + (VARIATION * model).powi(2);
                let far = OUTLIER * OUTLIER * (error2 + (DRIFT * model).powi(2));
                if (value - model).powi(2) <= far {
                    system.add_pixel(offset, value - self.value(offset), 1.0 / error2);
                }
            }
        }
        let brightness: Vec<f64> = self.brightness().iter().map(|b| b * DRIFT).collect();
        system.add_smoothness(&brightness);
        system.add_level(&brightness);
        let change = system.solve(&Array2::zeros(self.nodes.dim()));
        let mut psf = Psf {
            grid: self.grid,
            nodes: &self.nodes + &change,
            middle: self.middle,
        };
        psf.even_out();
        psf
    }

    /// The same PSF without the light of the stars' neighbours, which are among the
    /// `sources` of the image, in the order of their rows, as far as taking it out helps.
    pub fn without_neighbours(
        self,
        image: ArrayView2<f32>,
        error: ArrayView2<f32>,
        stars: &[Star],
        sources: &[Source],
        light: Light,
    ) -> (Psf, Vec<Star>) {
        let mut cleaned = (self, stars.to_vec());
        for _ in 0..CLEANINGS {
            let (psf, stars) = &cleaned;
            let stamps = stars.par_iter().filter_map(|star| {
                let mut stamp = Stamp::cut(image, error, star, psf.reach())?;
                stamp.remove_neighbours(psf, sources);
                Some(stamp)
            });
            let Ok(better) = psf.clone().settle(stamps.collect(), light, true) else {
                break;
            };
            cleaned = better;
        }
        cleaned
    }

    /// Fits the PSF and the stars to each other. With `level`, the PSF ends in darkness.
    fn settle(
        mut self,
        mut stamps: Vec<Stamp>,
        light: Light,
        level: bool,
    ) -> Result<(Psf, Vec<Star>), Error> {
        let grid = self.grid;
        let psf = &mut self;
        let mut first = f64::INFINITY;
        for round in 0..ROUNDS {
            stamps.par_iter_mut().for_each(|stamp| stamp.fit(psf));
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
            if round == 0 {
                first = psf.typical_misfit(&stamps);
            }
            *psf = psf.refined(&stamps, round > 1);
            if level {
                psf.end_dark();
            }
            let shift = psf.off_center();
            if !shift.iter().all(|v| v.is_finite()) {
                return Err(Error::Psf("the stars have no shape in common".into()));
            }
            for stamp in &mut stamps {
                stamp.center = std::array::from_fn(|i| stamp.center[i] + shift[i]);
            }
        }
        psf.middle = psf.off_center();
        let (radius, share) = match light {
            Light::All => (ALL * grid.scale, 1.0),
            Light::Within { radius, share } => (radius, share),
        };
        psf.nodes *= share / psf.light_within(radius);
        stamps.par_iter_mut().for_each(|stamp| stamp.fit(psf));
        // Where neighbours are most of the light, they can take over.
        let last = psf.typical_misfit(&stamps);
        if level && (last.is_nan() || last > WORSE * first) {
            return Err(Error::Psf("the stars fit it worse and worse".into()));
        }
        Ok((self, stamps.iter().map(Stamp::star).collect()))
    }

    /// The PSF of a source `[y, x]` pixels from the centre of the stamp's middle
    /// pixel. The stamp's sum is the share of the light that falls on it.
    pub fn stamp(&self, offset: [f64; 2]) -> Array2<f64> {
        let side = self.grid.stamp();
        Array2::from_shape_fn((side, side), |(y, x)| {
            let from = |p: usize, i: usize| p as f64 - self.reach() as f64 - offset[i];
            self.value([from(y, 0), from(x, 1)])
        })
    }

    /// How far a stamp reaches from its middle, in pixels.
    pub fn reach(&self) -> usize {
        self.grid.reach
    }

    /// How many times wider the stars are than the sharpest that lengths are given for.
    pub fn scale(&self) -> f64 {
        self.grid.scale
    }

    /// The PSF this many pixels from its centre.
    fn value(&self, offset: [f64; 2]) -> f64 {
        let (first, [wy, wx]) = self.grid.weights(self.on_nodes(offset), spline);
        self.sum(first, &wy, &wx)
    }

    fn on_nodes(&self, offset: [f64; 2]) -> [f64; 2] {
        [offset[0] + self.middle[0], offset[1] + self.middle[1]]
    }

    /// The PSF and its change per pixel along y and x at an offset, computed
    /// from one 4x4 node patch read.
    #[inline]
    fn value_and_slope(&self, offset: [f64; 2]) -> (f64, [f64; 2]) {
        let offset = self.on_nodes(offset);
        let last = self.grid.side() as f64 - 2.001;
        let fine = self.grid.fine as f64;
        let center = self.grid.center() as f64;
        let ny = (offset[0] * fine + center).clamp(1.0, last);
        let nx = (offset[1] * fine + center).clamp(1.0, last);
        let (y, x) = (ny as usize - 1, nx as usize - 1);
        let (ty, tx) = (ny - ny.floor(), nx - nx.floor());
        let (wy, wx) = (spline(ty), spline(tx));
        let (sy, sx) = (spline_slope(ty), spline_slope(tx));
        let stride = self.nodes.ncols();
        let nodes = self.nodes.as_slice().expect("psf nodes are contiguous");
        let (mut val, mut dy, mut dx) = (0.0, 0.0, 0.0);
        for i in 0..4 {
            let row = &nodes[(y + i) * stride + x..][..4];
            let rx = wx[0] * row[0] + wx[1] * row[1] + wx[2] * row[2] + wx[3] * row[3];
            let rsx = sx[0] * row[0] + sx[1] * row[1] + sx[2] * row[2] + sx[3] * row[3];
            val += wy[i] * rx;
            dy += sy[i] * rx;
            dx += wy[i] * rsx;
        }
        (val, [dy * fine, dx * fine])
    }

    #[inline]
    fn sum(&self, [y, x]: [usize; 2], wy: &[f64; 4], wx: &[f64; 4]) -> f64 {
        let stride = self.nodes.ncols();
        let nodes = self.nodes.as_slice().expect("psf nodes are contiguous");
        let mut total = 0.0;
        for i in 0..4 {
            let row = &nodes[(y + i) * stride + x..][..4];
            total += wy[i] * (wx[0] * row[0] + wx[1] * row[1] + wx[2] * row[2] + wx[3] * row[3]);
        }
        total
    }

    fn light_within(&self, radius: f64) -> f64 {
        let light: f64 = self
            .grid
            .positions(radius)
            .map(|(p, _)| self.value(p))
            .sum();
        light / self.grid.fine.pow(2) as f64
    }

    /// The position of the core's centre of light.
    fn off_center(&self) -> [f64; 2] {
        let mut sums = [0.0; 3];
        let scale = self.grid.scale;
        for (p, r) in self.grid.positions(2.5 * scale) {
            let light = self.value(p) * (-r * r / (2.0 * scale * scale)).exp();
            sums[0] += light;
            sums[1] += light * p[0];
            sums[2] += light * p[1];
        }
        [sums[1] / sums[0], sums[2] / sums[0]]
    }

    fn typical_misfit(&self, stamps: &[Stamp]) -> f64 {
        let mut misfits: Vec<f64> = stamps.iter().map(|s| s.misfit(self)).collect();
        crate::sky::median(&mut misfits)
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
        let reach_lim = self.reach() as f64 + 0.5;
        let parts: Vec<System> = stamps
            .par_chunks(16)
            .map(|chunk| {
                let mut local = System::new(self.grid);
                for stamp in chunk {
                    let inv_flux = 1.0 / stamp.flux;
                    for (p, &data) in stamp.data.indexed_iter() {
                        let offset = stamp.offset(p);
                        if data.is_nan()
                            || offset[0].abs() > reach_lim
                            || offset[1].abs() > reach_lim
                        {
                            continue;
                        }
                        let (value, model) = (data * inv_flux, self.value(offset));
                        let error2 =
                            stamp.variance[p] * (inv_flux * inv_flux) + (VARIATION * model).powi(2);
                        if clip
                            && (value - model).powi(2)
                                > OUTLIER * OUTLIER * (error2 + (0.1 * model).powi(2))
                        {
                            continue;
                        }
                        local.add_pixel(offset, value, 1.0 / error2);
                    }
                }
                local
            })
            .collect();
        let mut system = System::new(self.grid);
        for part in parts {
            for (ar, br) in system.matrix.iter_mut().zip(&part.matrix) {
                for k in 0..49 {
                    ar[k] += br[k];
                }
            }
            for (ar, br) in system.right.iter_mut().zip(&part.right) {
                *ar += *br;
            }
        }
        system.add_smoothness(&self.brightness());
        let mut psf = Psf {
            grid: self.grid,
            nodes: system.solve(&self.nodes),
            middle: [0.0; 2],
        };
        psf.even_out();
        psf
    }

    /// Takes out the light at the end of the stamps, which in a crowded image is more an
    /// error of the sky than the PSF's.
    fn end_dark(&mut self) {
        let grid = self.grid;
        let end = |node| grid.distance(node) > ALL * grid.scale;
        let (mut sum, mut n) = (0.0, 0.0);
        for (node, v) in self.nodes.indexed_iter() {
            if end(node) && grid.distance(node) < REACH * grid.scale {
                (sum, n) = (sum + v, n + 1.0);
            }
        }
        self.nodes -= sum / n;
        for (node, v) in self.nodes.indexed_iter_mut() {
            if end(node) {
                *v = 0.0;
            }
        }
    }

    /// Makes the light of a source the same wherever it falls within a pixel.
    /// The stars alone do not tell, as each has an unknown flux.
    fn even_out(&mut self) {
        let grid = self.grid;
        let mut light = Array2::<f64>::zeros((grid.fine, grid.fine));
        for ((y, x), v) in self.nodes.indexed_iter() {
            let r = grid.distance((y, x)) / grid.scale;
            // Fades out from 3 to 5 pixels, where the scale is 1, so that no pixel is cut by an edge.
            let share = ((5.0 - r) / 2.0).clamp(0.0, 1.0);
            light[[y % grid.fine, x % grid.fine]] += v * share * share * (3.0 - 2.0 * share);
        }
        let mean = light.iter().sum::<f64>() / light.len() as f64;
        for ((y, x), v) in self.nodes.indexed_iter_mut() {
            *v *= mean / light[[y % grid.fine, x % grid.fine]];
        }
    }

    /// The typical brightness at each distance from the centre, in pixels.
    fn brightness(&self) -> Vec<f64> {
        let bins = self.grid.side() / self.grid.fine;
        let mut sums = vec![(0.0, 0.0); bins];
        for (node, v) in self.nodes.indexed_iter() {
            let r = self.grid.distance(node);
            let bin = &mut sums[(r.round() as usize).min(bins - 1)];
            *bin = (bin.0 + v.abs(), bin.1 + 1.0);
        }
        // Where the PSF is dark, that of the last place with light.
        let mut last = 1e-6;
        let typical = sums.iter().map(|(sum, n)| {
            if *sum > 0.0 {
                last = (sum / n).max(1e-6);
            }
            last
        });
        typical.collect()
    }
}

impl Stamp {
    /// None for a star too near the edge of the image, where its fits can take it.
    fn cut(
        image: ArrayView2<f32>,
        error: ArrayView2<f32>,
        star: &Star,
        reach: usize,
    ) -> Option<Stamp> {
        let [y, x] = star.at.map(|v| v.round() as usize);
        let (ny, nx) = image.dim();
        if y < reach || x < reach || y + reach >= ny || x + reach >= nx {
            return None;
        }
        let part = ndarray::s![y - reach..=y + reach, x - reach..=x + reach];
        Some(Stamp {
            first: [y - reach, x - reach],
            data: image.slice(part).mapv(f64::from),
            variance: error.slice(part).mapv(|e| f64::from(e).powi(2)),
            center: std::array::from_fn(|i| reach as f64 + star.at[i] - star.at[i].round()),
            flux: star.flux,
        })
    }

    fn offset(&self, (y, x): (usize, usize)) -> [f64; 2] {
        [y as f64 - self.center[0], x as f64 - self.center[1]]
    }

    fn core(&self, grid: Grid) -> impl Iterator<Item = (usize, usize)> + use<> {
        let core = (2.0 * grid.scale).round() as usize;
        let near = move |i: usize| i.abs_diff(grid.reach) <= core;
        ndarray::indices((grid.stamp(), grid.stamp()))
            .into_iter()
            .filter(move |&(y, x)| near(y) && near(x))
    }

    /// Fits the star and its neighbours together, and takes the neighbours' light and the
    /// sky out, which is lower between sources than where the image has most of them.
    fn remove_neighbours(&mut self, psf: &Psf, sources: &[Source]) {
        let reach = psf.reach() as f64;
        let row = self.first[0] as f64 + reach;
        let first = sources.partition_point(|s| s.at[0] < row - 1.5 * reach);
        let near = sources[first..].iter();
        let near = near.take_while(|s| s.at[0] < row + 1.5 * reach);
        // Where each one is on the stamp, the star itself first.
        let mut at = vec![self.center];
        at.extend(near.filter_map(|source| {
            let on = [0, 1].map(|i| source.at[i] - self.first[i] as f64);
            let far = |c: f64| (c - reach).abs() > reach + 2.0 * psf.scale();
            let own = (on[0] - self.center[0]).hypot(on[1] - self.center[1]) < 1.5 * psf.scale();
            (!own && !on.iter().any(|c| far(*c))).then_some(on)
        }));
        let start = at.clone();
        let most = MOVED * psf.scale();
        let mut flux = vec![0.0; at.len()];
        let mut sky = 0.0;
        let pixels: Vec<((usize, usize), f64)> =
            self.data.indexed_iter().map(|(p, v)| (p, *v)).collect();
        let pixels = pixels.into_iter().filter(|(_, v)| v.is_finite());
        let pixels: Vec<((usize, usize), f64)> = pixels.collect();
        for round in 0..4 {
            // The sky, the fluxes, and from the second round on the shifts times them.
            let n = 1 + at.len() * if round == 0 { 1 } else { 3 };
            let (mut a, mut b) = (vec![0.0; n * n], vec![0.0; n]);
            let mut terms = vec![(0, 1.0)];
            for &(p, v) in &pixels {
                terms.truncate(1);
                for (i, on) in at.iter().enumerate() {
                    let offset = [p.0 as f64 - on[0], p.1 as f64 - on[1]];
                    if offset[0].abs() > reach || offset[1].abs() > reach {
                        continue;
                    }
                    if round > 0 {
                        let (val, [sy, sx]) = psf.value_and_slope(offset);
                        terms.push((1 + i, val));
                        terms.push((1 + at.len() + 2 * i, -sy * flux[i]));
                        terms.push((2 + at.len() + 2 * i, -sx * flux[i]));
                    } else {
                        terms.push((1 + i, psf.value(offset)));
                    }
                }
                let weight = 1.0 / (self.variance[p] + (VARIATION * v).powi(2));
                // Accumulate only the lower triangle; star flux and shift indices are interleaved.
                for (idx_a, &(i, s)) in terms.iter().enumerate() {
                    let ws = weight * s;
                    b[i] += ws * v;
                    a[i * n + i] += ws * s;
                    for &(j, t) in &terms[..idx_a] {
                        let (row, col) = if i >= j { (i, j) } else { (j, i) };
                        a[row * n + col] += ws * t;
                    }
                }
            }
            for i in 0..n {
                // Shifts are only as large as positions are uncertain.
                a[i * n + i] *= 1.0 + 1e-6;
                a[i * n + i] += if i > at.len() { most.powi(-2) } else { 1e-12 };
            }
            let Some(solved) = solve_symmetric(a, b) else {
                return;
            };
            sky = solved[0];
            for i in 0..at.len() {
                flux[i] = solved[1 + i].max(0.0);
                if round > 0 {
                    for k in 0..2 {
                        let step = solved[1 + at.len() + 2 * i + k].clamp(-most, most);
                        at[i][k] = (at[i][k] + step)
                            .clamp(start[i][k] - 2.0 * most, start[i][k] + 2.0 * most);
                    }
                }
            }
        }
        for (p, v) in self.data.indexed_iter_mut() {
            let light = at.iter().zip(&flux).skip(1).map(|(on, flux)| {
                let offset = [p.0 as f64 - on[0], p.1 as f64 - on[1]];
                let on_it = offset.iter().all(|o| o.abs() <= reach);
                if on_it { flux * psf.value(offset) } else { 0.0 }
            });
            let light: f64 = light.sum();
            *v -= light + sky;
            self.variance[p] += (REMAINS * light).powi(2);
        }
    }

    /// Moves and scales the star to fit the PSF in its core.
    fn fit(&mut self, psf: &Psf) {
        for _ in 0..3 {
            // Normal equations for the flux and for the flux times the shift.
            let mut a = [[0.0; 3]; 3];
            let mut b = [0.0; 3];
            for p in self.core(psf.grid) {
                let offset = self.offset(p);
                let (model, [sy, sx]) = psf.value_and_slope(offset);
                let terms = [model, -sy, -sx];
                let inv_error2 = 1.0 / (self.variance[p] + (VARIATION * model * self.flux).powi(2));
                let v = self.data[p];
                for i in 0..3 {
                    let wt = terms[i] * inv_error2;
                    b[i] += wt * v;
                    for j in 0..3 {
                        a[i][j] += wt * terms[j];
                    }
                }
            }
            let solved = solve3(a, b).filter(|v| v.iter().all(|v| v.is_finite()) && v[0] != 0.0);
            let Some([flux, dy, dx]) = solved else {
                self.flux = f64::NAN;
                return;
            };
            self.flux = flux;
            let most = 0.3 * psf.scale();
            self.center = [
                self.center[0] + (dy / flux).clamp(-most, most),
                self.center[1] + (dx / flux).clamp(-most, most),
            ];
        }
    }

    fn is_placed(&self) -> bool {
        let reach = (self.data.nrows() / 2) as f64;
        let near = |c: f64| (c - reach).abs() < 1.0;
        self.flux > 0.0 && self.center.iter().all(|c| near(*c))
    }

    fn star(&self) -> Star {
        Star {
            at: [0, 1].map(|i| (self.first[i] as f64) + self.center[i]),
            flux: self.flux,
        }
    }

    /// Like `misfit`, without what the noise adds to it.
    fn unlike(&self, psf: &Psf) -> f64 {
        let mut all = 0.0;
        let mut off = 0.0;
        for p in self.core(psf.grid) {
            let model = psf.value(self.offset(p));
            let own = (self.data[p] / self.flux - model).powi(2);
            off += own - self.variance[p] / self.flux.powi(2);
            all += model * model;
        }
        (off / all).max(0.0).sqrt()
    }

    /// The difference from the PSF in the core, as a share of the PSF.
    fn misfit(&self, psf: &Psf) -> f64 {
        let (mut off, mut all) = (0.0, 0.0);
        for p in self.core(psf.grid) {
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
    grid: Grid,
    matrix: Vec<[f64; 49]>,
    right: Vec<f64>,
}

impl System {
    fn new(grid: Grid) -> System {
        System {
            grid,
            matrix: vec![[0.0; 49]; grid.side().pow(2)],
            right: vec![0.0; grid.side().pow(2)],
        }
    }

    fn add_pixel(&mut self, offset: [f64; 2], value: f64, weight: f64) {
        let ([y, x], [wy, wx]) = self.grid.weights(offset, spline);
        let side = self.grid.side();
        for i in 0..16 {
            let (iy, ix) = (i / 4, i % 4);
            let node = (y + iy) * side + x + ix;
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
        let side = self.grid.side();
        for y in 0..side {
            for x in 0..side {
                let r = self.grid.distance((y, x));
                let scale = brightness[(r.round() as usize).min(brightness.len() - 1)];
                let weight = 1.0 / (BEND * scale).powi(2);
                for (dy, dx, p) in [(1, 0, y), (0, 1, x)] {
                    if p == 0 || p == side - 1 {
                        continue;
                    }
                    for (i, a) in DIFFERENCE {
                        let node = (y as isize + i * dy) * side as isize + x as isize + i * dx;
                        for (j, b) in DIFFERENCE {
                            let column = ((j - i) * dy + 3) * 7 + (j - i) * dx + 3;
                            self.matrix[node as usize][column as usize] += weight * a * b;
                        }
                    }
                }
            }
        }
    }

    /// Asks the nodes themselves to be small next to the PSF.
    fn add_level(&mut self, brightness: &[f64]) {
        let side = self.grid.side();
        for (node, row) in self.matrix.iter_mut().enumerate() {
            let r = self.grid.distance((node / side, node % side));
            let scale = brightness[(r.round() as usize).min(brightness.len() - 1)];
            row[24] += scale.powi(-2);
        }
    }

    fn multiply_into(&self, v: &[f64], around: &mut [f64], out: &mut [f64]) {
        let side = self.grid.side();
        let wide = side + 6;
        // Only the interior rows/cols are nonzero; padding stays 0 from initialization.
        for (y, row) in v.chunks_exact(side).enumerate() {
            around[(y + 3) * wide + 3..][..side].copy_from_slice(row);
        }
        for y in 0..side {
            let mat_row = &self.matrix[y * side..(y + 1) * side];
            let out_row = &mut out[y * side..(y + 1) * side];
            let y_base = y * wide;
            for x in 0..side {
                let row = &mat_row[x];
                let mut sum = 0.0;
                for dy in 0..7 {
                    let m = &row[dy * 7..dy * 7 + 7];
                    let a = &around[y_base + dy * wide + x..][..7];
                    sum += m[0] * a[0]
                        + m[1] * a[1]
                        + m[2] * a[2]
                        + m[3] * a[3]
                        + m[4] * a[4]
                        + m[5] * a[5]
                        + m[6] * a[6];
                }
                out_row[x] = sum;
            }
        }
    }

    /// Conjugate gradients, from a first guess.
    fn solve(&self, start: &Array2<f64>) -> Array2<f64> {
        let n = self.right.len();
        let side = self.grid.side();
        let wide = side + 6;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let inv_diag: Vec<f64> = self
            .matrix
            .iter()
            .map(|row| 1.0 / row[24].max(1e-300))
            .collect();
        let mut around = vec![0.0; wide * wide];
        let mut image = vec![0.0; n];
        let mut v: Vec<f64> = start.iter().copied().collect();
        self.multiply_into(&v, &mut around, &mut image);
        let mut rest: Vec<f64> = image.iter().zip(&self.right).map(|(a, b)| b - a).collect();
        let mut z: Vec<f64> = rest.iter().zip(&inv_diag).map(|(r, d)| r * d).collect();
        let mut direction = z.clone();
        let mut size = dot(&rest, &z);
        let goal = SOLVED
            * self
                .right
                .iter()
                .zip(&inv_diag)
                .map(|(r, d)| r * r * d)
                .sum::<f64>();
        for _ in 0..MOST_STEPS {
            if size <= goal {
                break;
            }
            self.multiply_into(&direction, &mut around, &mut image);
            let step = size / dot(&direction, &image);
            let mut next = 0.0;
            for i in 0..n {
                v[i] += step * direction[i];
                let r = rest[i] - step * image[i];
                rest[i] = r;
                let zi = r * inv_diag[i];
                z[i] = zi;
                next += r * zi;
            }
            let beta = next / size;
            for i in 0..n {
                direction[i] = z[i] + beta * direction[i];
            }
            size = next;
        }
        Array2::from_shape_vec(start.dim(), v).unwrap()
    }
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

/// The solution of equations whose lower triangle, by rows, is symmetric and positive.
/// Uses row-major Cholesky-Banachiewicz so all inner loops are contiguous unit-stride.
fn solve_symmetric(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let (above, rest) = a.split_at_mut(i * n);
        let row_i = &mut rest[..n];
        for j in 0..i {
            let row_j = &above[j * n..j * n + j];
            let mut sum = 0.0;
            for k in 0..j {
                sum += row_i[k] * row_j[k];
            }
            row_i[j] = (row_i[j] - sum) / above[j * n + j];
        }
        let mut diag = row_i[i];
        for &v in &row_i[..i] {
            diag -= v * v;
        }
        if diag.is_nan() || diag <= 0.0 {
            return None;
        }
        row_i[i] = diag.sqrt();
    }
    for i in 0..n {
        let row_i = &a[i * n..i * n + i];
        let mut sum = 0.0;
        for k in 0..i {
            sum += row_i[k] * b[k];
        }
        b[i] = (b[i] - sum) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let xi = b[i] / a[i * n + i];
        b[i] = xi;
        let row_i = &a[i * n..i * n + i];
        for k in 0..i {
            b[k] -= row_i[k] * xi;
        }
    }
    Some(b)
}

/// The solution of three equations; `None` if there is not one.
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
            .filter(|[y, x]| y.hypot(*x) <= 10.0)
            .map(|p| truth(p) / 36.0)
            .sum();
        let light = Light::Within {
            radius: 10.0,
            share: within,
        };
        let (psf, _) = Psf::from_stars(image.view(), error.view(), &stars, SHARP, light).unwrap();
        for (y, x) in (0..25).map(|i| (f64::from(i / 5 - 2) / 5.0, f64::from(i % 5 - 2) / 5.0)) {
            // The flux that a fit of the measured PSF gives for the true one.
            let (mut top, mut bottom) = (0.0, 0.0);
            for ((j, i), model) in psf.stamp([y, x]).indexed_iter() {
                let center = REACH;
                top += model * truth([j as f64 - center - y, i as f64 - center - x]);
                bottom += model * model;
            }
            let flux = top / bottom;
            assert!((flux - 1.0).abs() < 0.01, "flux {flux} at {y}, {x}");
        }
    }

    #[test]
    fn the_nodes_do_not_depend_on_the_first_guess() {
        // Two stars hold few of the nodes, and the smoothness the others.
        let grid = Grid::new(1.0);
        let psf = Psf {
            grid,
            nodes: Array2::from_shape_fn((grid.side(), grid.side()), |node| {
                0.1 / (1.0 + grid.distance(node).powi(2)).powf(2.2) + 1e-4
            }),
            middle: [0.0; 2],
        };
        let mut noise = Noise(88_172_645_463_325_252);
        let mut system = System::new(grid);
        let reach = REACH as i32;
        for (star, y, x) in (0..2)
            .flat_map(|s| (-reach..=reach).map(move |y| (s, y)))
            .flat_map(|(s, y)| (-reach..=reach).map(move |x| (s, y, x)))
        {
            let offset = [y, x].map(|v| f64::from(v) + 0.4 * f64::from(star));
            system.add_pixel(offset, truth(offset) + 0.01 * noise.normal(), 1e4);
        }
        system.add_smoothness(&psf.brightness());
        let from_psf = system.solve(&psf.nodes);
        let from_zero = system.solve(&Array2::zeros(psf.nodes.dim()));
        let peak = from_psf.iter().copied().fold(0.0, f64::max);
        let apart = (&from_psf - &from_zero)
            .iter()
            .fold(0.0_f64, |most, d| most.max(d.abs()));
        assert!(apart < 2e-6 * peak, "{apart} of {peak}");
    }

    #[test]
    fn crowded_stars_give_the_same_psf() {
        const SIDE: usize = 400;
        const AWAY: isize = 20;
        const PHASES: usize = 4;
        let side = 2 * AWAY as usize + 1;
        let phase = |k: usize| k as f64 / PHASES as f64 - 0.5;
        let stamps: Vec<Array2<f64>> = (0..PHASES * PHASES)
            .map(|k| {
                let at = [k / PHASES, k % PHASES].map(phase);
                let away = |i: usize, at: f64| i as f64 - AWAY as f64 - at;
                Array2::from_shape_fn((side, side), |(y, x)| {
                    truth([away(y, at[0]), away(x, at[1])])
                })
            })
            .collect();
        let mut noise = Noise(88_172_645_463_325_252);
        let mut image = Array2::from_shape_fn((SIDE, SIDE), |_| noise.normal());
        // One in 15 pixels, most of them faint.
        for _ in 0..SIDE * SIDE / 15 {
            let flux = (10.0 / noise.uniform()).min(20_000.0);
            let at = [0, 1].map(|_| (noise.uniform() * SIDE as f64) as isize);
            let stamp = &stamps[(noise.uniform() * stamps.len() as f64) as usize];
            for ((y, x), light) in stamp.indexed_iter() {
                let p = [at[0] + y as isize - AWAY, at[1] + x as isize - AWAY];
                if p.iter().all(|i| (0..SIDE as isize).contains(i)) {
                    image[p.map(|i| i as usize)] += flux * light;
                }
            }
        }
        let mut image = image.mapv(|v| v as f32);
        crate::Sky::measure(image.view(), 64).subtract(&mut image);
        let error = Array2::from_elem((SIDE, SIDE), 1.0_f32);
        let sources = crate::find_sources(image.view(), 1.0, SHARP);
        assert!(crate::stars::are_crowded(&sources, image.len(), SHARP));
        let view = image.view();
        let stars = crate::find_stars(view, 1.0, &sources, SHARP, None);
        let (crowded, _) = Psf::from_stars(view, error.view(), &stars, SHARP, Light::All).unwrap();
        let mut plenty = crate::stars::find_plenty(view, 1.0, &sources, SHARP);
        // Fits can move stars this near the edges.
        let far = SIDE as f64 - 3.0;
        plenty.extend([[3.0, 60.0], [60.0, far]].map(|at| Star { at, flux: 100.0 }));
        let clean = |stars: &[Star]| {
            crowded
                .clone()
                .without_neighbours(view, error.view(), stars, &sources, Light::All)
        };
        // Where taking out neighbours fails, the PSF stays as it was.
        let (same, _) = clean(&plenty[..LEAST_STARS - 1]);
        assert_eq!(same.nodes, crowded.nodes);
        let (clean, _) = clean(&plenty);
        // Fluxes scale with the area that the light seems to cover.
        let area = |light: &[f64]| {
            let squares: f64 = light.iter().map(|v| v * v).sum();
            light.iter().sum::<f64>().powi(2) / squares
        };
        let place = ndarray::indices((side - 16, side - 16)).into_iter();
        let real: Vec<f64> = place
            .map(|(y, x)| truth([y as f64 - REACH, x as f64 - REACH]))
            .collect();
        let off = |psf: &Psf| area(psf.stamp([0.0; 2]).as_slice().unwrap()) / area(&real) - 1.0;
        let (before, after) = (off(&crowded), off(&clean));
        assert!(before > 0.08 && after.abs() < 0.04, "{before} {after}");
    }
}
