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
const SOLVED: f64 = 1e-24;
const MOST_STEPS: usize = 500;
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
        let mut pool = SystemPool::new(self.grid, stamps.len());
        for _ in 0..ROUNDS / 2 {
            stamps.par_iter_mut().for_each(|stamp| stamp.fit(&psf));
            stamps.retain(|stamp| stamp.is_placed() && stamp.unlike(&self) < UNLIKE);
            psf = self.moved(&stamps, &psf, &mut pool);
            psf.middle = psf.off_center();
            psf.nodes *= light / psf.light_within(ALL * self.grid.scale);
        }
        stamps.par_iter_mut().for_each(|stamp| stamp.fit(&psf));
        (psf, stamps.iter().map(Stamp::star).collect())
    }

    /// The PSF near this one that fits every stamp best. The stars are where the `last` one
    /// has them.
    fn moved(&self, stamps: &[Stamp], last: &Psf, pool: &mut SystemPool) -> Psf {
        let reach_lim = self.reach() as f64 + 0.5;
        let system = pool.build(stamps, |local, stamp| {
            let inv_flux = 1.0 / stamp.flux;
            let inv_flux2 = inv_flux * inv_flux;
            for (p, &data) in stamp.data.indexed_iter() {
                let offset = stamp.offset(p);
                if data.is_nan() || offset[0].abs() > reach_lim || offset[1].abs() > reach_lim {
                    continue;
                }
                let (value, model) = (data * inv_flux, last.value(offset));
                let error2 = stamp.variance[p] * inv_flux2 + (VARIATION * model).powi(2);
                let far = OUTLIER * OUTLIER * (error2 + (DRIFT * model).powi(2));
                if (value - model).powi(2) <= far {
                    local.add_pixel(offset, value - self.value(offset), 1.0 / error2);
                }
            }
        });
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
            let stamps = stars
                .par_iter()
                .map_init(RemoveScratch::default, |scratch, star| {
                    let mut stamp = Stamp::cut(image, error, star, psf.reach())?;
                    stamp.remove_neighbours(psf, sources, scratch);
                    Some(stamp)
                })
                .flatten();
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
        let mut pool = SystemPool::new(grid, stamps.len());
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
            *psf = psf.refined(&stamps, round > 1, &mut pool);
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

    /// Evaluates the PSF over `[rows, cols]` relative to `on`, using separable 1D spline passes.
    fn eval_box(
        &self,
        on: [f64; 2],
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        scratch: &mut EvalScratch,
        mut visit: impl FnMut(usize, usize, f64),
    ) {
        if rows.is_empty() || cols.is_empty() {
            return;
        }
        let fine = self.grid.fine;
        let (fine_f, center, stride) = (fine as f64, self.grid.center() as f64, self.grid.side());
        let last = stride as f64 - 2.001;
        let nodes = self.nodes.as_slice().expect("psf nodes are contiguous");
        let (my, mx) = (self.middle[0] - on[0], self.middle[1] - on[1]);

        let ny0 = (rows.start as f64 + my) * fine_f + center;
        let ny1 = ((rows.end - 1) as f64 + my) * fine_f + center;
        let nx0 = (cols.start as f64 + mx) * fine_f + center;
        let nx1 = ((cols.end - 1) as f64 + mx) * fine_f + center;
        let interior = ny0 >= 1.0 && ny1 <= last && nx0 >= 1.0 && nx1 <= last;

        if interior {
            let (ry0, rx0) = (ny0 as usize - 1, nx0 as usize - 1);
            let (wy, wx) = (spline(ny0 - ny0.floor()), spline(nx0 - nx0.floor()));
            let ncols = (cols.end - 1 - cols.start) * fine + 4;
            scratch.vy.resize(ncols, 0.0);
            let vy = &mut scratch.vy[..ncols];
            for y in rows.clone() {
                let ry = ry0 + (y - rows.start) * fine;
                let r0 = &nodes[ry * stride + rx0..][..ncols];
                let r1 = &nodes[(ry + 1) * stride + rx0..][..ncols];
                let r2 = &nodes[(ry + 2) * stride + rx0..][..ncols];
                let r3 = &nodes[(ry + 3) * stride + rx0..][..ncols];
                for c in 0..ncols {
                    vy[c] = wy[0] * r0[c] + wy[1] * r1[c] + wy[2] * r2[c] + wy[3] * r3[c];
                }
                for (k, x) in cols.clone().enumerate() {
                    let p = &vy[k * fine..][..4];
                    visit(
                        y,
                        x,
                        wx[0] * p[0] + wx[1] * p[1] + wx[2] * p[2] + wx[3] * p[3],
                    );
                }
            }
            return;
        }

        for y in rows {
            for x in cols.clone() {
                visit(y, x, self.value([y as f64 - on[0], x as f64 - on[1]]));
            }
        }
    }

    /// Evaluates the PSF and its `[dy, dx]` slopes over `[rows, cols]` relative to `on`.
    fn eval_box_and_slope(
        &self,
        on: [f64; 2],
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        scratch: &mut EvalScratch,
        mut visit: impl FnMut(usize, usize, f64, [f64; 2]),
    ) {
        if rows.is_empty() || cols.is_empty() {
            return;
        }
        let fine = self.grid.fine;
        let (fine_f, center, stride) = (fine as f64, self.grid.center() as f64, self.grid.side());
        let last = stride as f64 - 2.001;
        let nodes = self.nodes.as_slice().expect("psf nodes are contiguous");
        let (my, mx) = (self.middle[0] - on[0], self.middle[1] - on[1]);

        let ny0 = (rows.start as f64 + my) * fine_f + center;
        let ny1 = ((rows.end - 1) as f64 + my) * fine_f + center;
        let nx0 = (cols.start as f64 + mx) * fine_f + center;
        let nx1 = ((cols.end - 1) as f64 + mx) * fine_f + center;
        let interior = ny0 >= 1.0 && ny1 <= last && nx0 >= 1.0 && nx1 <= last;

        if interior {
            let (ry0, rx0) = (ny0 as usize - 1, nx0 as usize - 1);
            let (ty, tx) = (ny0 - ny0.floor(), nx0 - nx0.floor());
            let (wy, sy) = (spline(ty), spline_slope(ty));
            let (wx, sx) = (spline(tx), spline_slope(tx));
            let ncols = (cols.end - 1 - cols.start) * fine + 4;
            scratch.vy.resize(ncols, 0.0);
            scratch.dsy.resize(ncols, 0.0);
            let (vy, dsy) = (&mut scratch.vy[..ncols], &mut scratch.dsy[..ncols]);
            for y in rows.clone() {
                let ry = ry0 + (y - rows.start) * fine;
                let r0 = &nodes[ry * stride + rx0..][..ncols];
                let r1 = &nodes[(ry + 1) * stride + rx0..][..ncols];
                let r2 = &nodes[(ry + 2) * stride + rx0..][..ncols];
                let r3 = &nodes[(ry + 3) * stride + rx0..][..ncols];
                for c in 0..ncols {
                    let (a0, a1, a2, a3) = (r0[c], r1[c], r2[c], r3[c]);
                    vy[c] = wy[0] * a0 + wy[1] * a1 + wy[2] * a2 + wy[3] * a3;
                    dsy[c] = sy[0] * a0 + sy[1] * a1 + sy[2] * a2 + sy[3] * a3;
                }
                for (k, x) in cols.clone().enumerate() {
                    let (p, q) = (&vy[k * fine..][..4], &dsy[k * fine..][..4]);
                    let val = wx[0] * p[0] + wx[1] * p[1] + wx[2] * p[2] + wx[3] * p[3];
                    let dy = (wx[0] * q[0] + wx[1] * q[1] + wx[2] * q[2] + wx[3] * q[3]) * fine_f;
                    let dx = (sx[0] * p[0] + sx[1] * p[1] + sx[2] * p[2] + sx[3] * p[3]) * fine_f;
                    visit(y, x, val, [dy, dx]);
                }
            }
            return;
        }

        for y in rows {
            for x in cols.clone() {
                let (val, slope) = self.value_and_slope([y as f64 - on[0], x as f64 - on[1]]);
                visit(y, x, val, slope);
            }
        }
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
        let mut misfits: Vec<f64> = stamps.par_iter().map(|s| s.misfit(self)).collect();
        crate::sky::median(&mut misfits)
    }

    /// Leaves out stamps whose cores differ from the PSF much more than others'.
    fn drop_misfits(&self, stamps: &mut Vec<Stamp>) {
        let misfits: Vec<f64> = stamps.par_iter().map(|s| s.misfit(self)).collect();
        let middle = crate::sky::median(&mut misfits.clone());
        let mut distances: Vec<f64> = misfits.iter().map(|m| (m - middle).abs()).collect();
        let limit = middle + 6.0 * crate::sky::median(&mut distances);
        let mut keep = misfits.iter().map(|m| *m <= limit);
        stamps.retain(|_| keep.next().unwrap());
    }

    /// The smooth PSF that fits every stamp best, given the stars' positions and
    /// fluxes.
    fn refined(&self, stamps: &[Stamp], clip: bool, pool: &mut SystemPool) -> Psf {
        let reach_lim = self.reach() as f64 + 0.5;
        let system = pool.build(stamps, |local, stamp| {
            local.add_stamp_refined(self, stamp, clip, reach_lim);
        });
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
    fn remove_neighbours(&mut self, psf: &Psf, sources: &[Source], scratch: &mut RemoveScratch) {
        let reach = psf.reach() as f64;
        let (side, _) = self.data.dim();
        let npix = side * side;
        let row = self.first[0] as f64 + reach;
        let first = sources.partition_point(|s| s.at[0] < row - 1.5 * reach);
        let near = sources[first..].iter();
        let near = near.take_while(|s| s.at[0] < row + 1.5 * reach);
        // Where each one is on the stamp, the star itself first.
        scratch.at.clear();
        scratch.at.push(self.center);
        scratch.at.extend(near.filter_map(|source| {
            let on = [0, 1].map(|i| source.at[i] - self.first[i] as f64);
            let far = |c: f64| (c - reach).abs() > reach + 2.0 * psf.scale();
            let own = (on[0] - self.center[0]).hypot(on[1] - self.center[1]) < 1.5 * psf.scale();
            (!own && !on.iter().any(|c| far(*c))).then_some(on)
        }));
        scratch.start.clear();
        scratch.start.extend_from_slice(&scratch.at);
        let m = scratch.at.len();
        let most = MOVED * psf.scale();
        scratch.flux.clear();
        scratch.flux.resize(m, 0.0);
        let mut sky = 0.0;

        // Pixel weights stay fixed across all four rounds.
        scratch.sw.resize(npix, 0.0);
        scratch.sw_v.resize(npix, 0.0);
        let data_slice = self.data.as_slice().expect("contiguous stamp data");
        let var_slice = self.variance.as_slice().expect("contiguous stamp variance");
        for idx in 0..npix {
            let v = data_slice[idx];
            if v.is_finite() {
                let sw = (1.0 / (var_slice[idx] + (VARIATION * v).powi(2))).sqrt();
                scratch.sw[idx] = sw;
                scratch.sw_v[idx] = sw * v;
            } else {
                scratch.sw[idx] = 0.0;
                scratch.sw_v[idx] = 0.0;
            }
        }

        for round in 0..4 {
            // The sky, the fluxes, and from the second round on the shifts times them.
            let with_shifts = round > 0;
            let n = 1 + m * if with_shifts { 3 } else { 1 };
            let planes = m * if with_shifts { 3 } else { 1 };
            scratch.basis.resize(planes * npix, 0.0);
            scratch.boxes.clear();
            scratch.boxes.resize(m, [0, 0, 0, 0]);

            let sw = &scratch.sw[..npix];
            for i in 0..m {
                let on = scratch.at[i];
                let rows = active_span(on[0], reach, side);
                let cols = active_span(on[1], reach, side);
                if rows.is_empty() || cols.is_empty() {
                    continue;
                }
                scratch.boxes[i] = [rows.start, rows.end, cols.start, cols.end];
                if !with_shifts {
                    let dst = &mut scratch.basis[i * npix..(i + 1) * npix];
                    psf.eval_box(on, rows, cols, &mut scratch.eval, |y, x, val| {
                        let idx = y * side + x;
                        dst[idx] = val * sw[idx];
                    });
                } else {
                    let f = scratch.flux[i];
                    let base = 3 * i * npix;
                    let basis = &mut scratch.basis;
                    psf.eval_box_and_slope(
                        on,
                        rows,
                        cols,
                        &mut scratch.eval,
                        |y, x, val, [sy, sx]| {
                            let idx = y * side + x;
                            let w = sw[idx];
                            basis[base + idx] = val * w;
                            if f != 0.0 {
                                let wf = -f * w;
                                basis[base + npix + idx] = sy * wf;
                                basis[base + 2 * npix + idx] = sx * wf;
                            }
                        },
                    );
                }
            }

            scratch.a.resize(n * n, 0.0);
            scratch.a[..n * n].fill(0.0);
            scratch.b.resize(n, 0.0);
            scratch.b[..n].fill(0.0);
            build_normal_equations(
                &scratch.basis[..planes * npix],
                &scratch.sw[..npix],
                &scratch.sw_v[..npix],
                &scratch.boxes,
                &scratch.flux,
                with_shifts,
                side,
                &mut scratch.a[..n * n],
                &mut scratch.b[..n],
            );
            for i in 0..n {
                // Shifts are only as large as positions are uncertain.
                scratch.a[i * n + i] *= 1.0 + 1e-6;
                scratch.a[i * n + i] += if i > m { most.powi(-2) } else { 1e-12 };
            }
            if !solve_symmetric_in_place(&mut scratch.a[..n * n], &mut scratch.b[..n]) {
                return;
            }
            sky = scratch.b[0];
            for i in 0..m {
                scratch.flux[i] = scratch.b[1 + i].max(0.0);
                if with_shifts {
                    for k in 0..2 {
                        let step = scratch.b[1 + m + 2 * i + k].clamp(-most, most);
                        scratch.at[i][k] = (scratch.at[i][k] + step).clamp(
                            scratch.start[i][k] - 2.0 * most,
                            scratch.start[i][k] + 2.0 * most,
                        );
                    }
                }
            }
        }

        scratch.light.resize(npix, 0.0);
        scratch.light[..npix].fill(0.0);
        let light = &mut scratch.light[..npix];
        for i in 1..m {
            let f = scratch.flux[i];
            if f == 0.0 {
                continue;
            }
            let on = scratch.at[i];
            let rows = active_span(on[0], reach, side);
            let cols = active_span(on[1], reach, side);
            psf.eval_box(on, rows, cols, &mut scratch.eval, |y, x, val| {
                light[y * side + x] += f * val;
            });
        }
        let data_slice = self.data.as_slice_mut().expect("contiguous stamp data");
        let var_slice = self
            .variance
            .as_slice_mut()
            .expect("contiguous stamp variance");
        for idx in 0..npix {
            let l = light[idx];
            data_slice[idx] -= l + sky;
            var_slice[idx] += (REMAINS * l).powi(2);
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

#[derive(Default)]
struct EvalScratch {
    vy: Vec<f64>,
    dsy: Vec<f64>,
}

#[derive(Default)]
struct RemoveScratch {
    at: Vec<[f64; 2]>,
    start: Vec<[f64; 2]>,
    flux: Vec<f64>,
    sw: Vec<f64>,
    sw_v: Vec<f64>,
    basis: Vec<f64>,
    boxes: Vec<[usize; 4]>,
    a: Vec<f64>,
    b: Vec<f64>,
    light: Vec<f64>,
    eval: EvalScratch,
}

/// Integer pixel range `[start..end)` where `|p as f64 - center| <= reach`.
#[inline]
fn active_span(center: f64, reach: f64, side: usize) -> std::ops::Range<usize> {
    let mut lo = (center - reach).ceil().max(0.0) as usize;
    let mut hi = ((center + reach).floor() + 1.0).clamp(0.0, side as f64) as usize;
    while lo < hi && (lo as f64 - center).abs() > reach {
        lo += 1;
    }
    while hi > lo && ((hi - 1) as f64 - center).abs() > reach {
        hi -= 1;
    }
    lo..hi
}

/// 4-lane dot product so SIMD FMA units stay full while keeping fixed reduction order.
#[inline(always)]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0; 4];
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&x, &y) in ar.iter().zip(br) {
        sum += x * y;
    }
    sum
}

/// Builds the lower triangle of the normal equations over exact 2D source overlap boxes.
#[allow(clippy::too_many_arguments)]
fn build_normal_equations(
    basis: &[f64],
    sw: &[f64],
    sw_v: &[f64],
    boxes: &[[usize; 4]],
    flux: &[f64],
    with_shifts: bool,
    side: usize,
    a: &mut [f64],
    b: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn wide(
            basis: &[f64],
            sw: &[f64],
            sw_v: &[f64],
            boxes: &[[usize; 4]],
            flux: &[f64],
            with_shifts: bool,
            side: usize,
            a: &mut [f64],
            b: &mut [f64],
        ) {
            build_normal_equations_inner(basis, sw, sw_v, boxes, flux, with_shifts, side, a, b);
        }
        // SAFETY: the processor supports AVX2 and FMA.
        unsafe { wide(basis, sw, sw_v, boxes, flux, with_shifts, side, a, b) };
        return;
    }
    build_normal_equations_inner(basis, sw, sw_v, boxes, flux, with_shifts, side, a, b);
}

#[inline(always)]
fn rect_dot(a: &[f64], b: &[f64], y0: usize, y1: usize, x0: usize, x1: usize, side: usize) -> f64 {
    let mut sum = 0.0;
    for y in y0..y1 {
        let off = y * side;
        sum += dot4(&a[off + x0..off + x1], &b[off + x0..off + x1]);
    }
    sum
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn build_normal_equations_inner(
    basis: &[f64],
    sw: &[f64],
    sw_v: &[f64],
    boxes: &[[usize; 4]],
    flux: &[f64],
    with_shifts: bool,
    side: usize,
    a: &mut [f64],
    b: &mut [f64],
) {
    let m = boxes.len();
    let n = b.len();
    let npix = side * side;
    a[0] = dot4(sw, sw);
    b[0] = dot4(sw, sw_v);

    if !with_shifts {
        for i in 0..m {
            let [iy0, iy1, ix0, ix1] = boxes[i];
            if iy0 >= iy1 || ix0 >= ix1 {
                continue;
            }
            let fi = &basis[i * npix..(i + 1) * npix];
            a[(1 + i) * n] = rect_dot(fi, sw, iy0, iy1, ix0, ix1, side);
            b[1 + i] = rect_dot(fi, sw_v, iy0, iy1, ix0, ix1, side);
            for j in 0..=i {
                let [jy0, jy1, jx0, jx1] = boxes[j];
                let (y0, y1) = (iy0.max(jy0), iy1.min(jy1));
                let (x0, x1) = (ix0.max(jx0), ix1.min(jx1));
                if y0 < y1 && x0 < x1 {
                    let fj = &basis[j * npix..(j + 1) * npix];
                    a[(1 + i) * n + (1 + j)] = rect_dot(fi, fj, y0, y1, x0, x1, side);
                }
            }
        }
        return;
    }

    for i in 0..m {
        let [iy0, iy1, ix0, ix1] = boxes[i];
        if iy0 >= iy1 || ix0 >= ix1 {
            continue;
        }
        let base_i = 3 * i * npix;
        let fi = &basis[base_i..base_i + npix];
        let dyi = &basis[base_i + npix..base_i + 2 * npix];
        let dxi = &basis[base_i + 2 * npix..base_i + 3 * npix];
        let has_i = flux[i] != 0.0;
        let (rf_i, ry_i, rx_i) = (1 + i, 1 + m + 2 * i, 2 + m + 2 * i);

        // Sky column and RHS over source i's box.
        a[rf_i * n] = rect_dot(fi, sw, iy0, iy1, ix0, ix1, side);
        b[rf_i] = rect_dot(fi, sw_v, iy0, iy1, ix0, ix1, side);
        if has_i {
            a[ry_i * n] = rect_dot(dyi, sw, iy0, iy1, ix0, ix1, side);
            a[rx_i * n] = rect_dot(dxi, sw, iy0, iy1, ix0, ix1, side);
            b[ry_i] = rect_dot(dyi, sw_v, iy0, iy1, ix0, ix1, side);
            b[rx_i] = rect_dot(dxi, sw_v, iy0, iy1, ix0, ix1, side);
        }

        // Diagonal 3x3 block for source i.
        if has_i {
            let mut c = [[0.0; 4]; 6];
            for y in iy0..iy1 {
                let off = y * side;
                let (sf, sy, sx) = (
                    &fi[off + ix0..off + ix1],
                    &dyi[off + ix0..off + ix1],
                    &dxi[off + ix0..off + ix1],
                );
                let (fc, fr) = sf.as_chunks::<4>();
                let (yc, yr) = sy.as_chunks::<4>();
                let (xc, xr) = sx.as_chunks::<4>();
                for ((vf, vy), vx) in fc.iter().zip(yc).zip(xc) {
                    for l in 0..4 {
                        c[0][l] += vf[l] * vf[l];
                        c[1][l] += vy[l] * vf[l];
                        c[2][l] += vx[l] * vf[l];
                        c[3][l] += vy[l] * vy[l];
                        c[4][l] += vx[l] * vy[l];
                        c[5][l] += vx[l] * vx[l];
                    }
                }
                for ((&vf, &vy), &vx) in fr.iter().zip(yr).zip(xr) {
                    c[0][0] += vf * vf;
                    c[1][0] += vy * vf;
                    c[2][0] += vx * vf;
                    c[3][0] += vy * vy;
                    c[4][0] += vx * vy;
                    c[5][0] += vx * vx;
                }
            }
            let s = c.map(|v| (v[0] + v[1]) + (v[2] + v[3]));
            a[rf_i * n + rf_i] = s[0];
            a[ry_i * n + rf_i] = s[1];
            a[rx_i * n + rf_i] = s[2];
            a[ry_i * n + ry_i] = s[3];
            a[rx_i * n + ry_i] = s[4];
            a[rx_i * n + rx_i] = s[5];
        } else {
            a[rf_i * n + rf_i] = rect_dot(fi, fi, iy0, iy1, ix0, ix1, side);
        }

        // Off-diagonal pairs j < i: lower triangle has (rf_i, rf_j), (ry_i/rx_i, rf_j),
        // (ry_j/rx_j, rf_i), and (ry_i/rx_i, ry_j/rx_j).
        for j in 0..i {
            let [jy0, jy1, jx0, jx1] = boxes[j];
            let (y0, y1) = (iy0.max(jy0), iy1.min(jy1));
            let (x0, x1) = (ix0.max(jx0), ix1.min(jx1));
            if y0 >= y1 || x0 >= x1 {
                continue;
            }
            let base_j = 3 * j * npix;
            let fj = &basis[base_j..base_j + npix];
            let has_j = flux[j] != 0.0;
            let (rf_j, ry_j, rx_j) = (1 + j, 1 + m + 2 * j, 2 + m + 2 * j);

            if has_i && has_j {
                let dyj = &basis[base_j + npix..base_j + 2 * npix];
                let dxj = &basis[base_j + 2 * npix..base_j + 3 * npix];
                let mut c = [[0.0; 4]; 9];
                for y in y0..y1 {
                    let off = y * side;
                    let (a0, a1, a2) = (
                        &fi[off + x0..off + x1],
                        &dyi[off + x0..off + x1],
                        &dxi[off + x0..off + x1],
                    );
                    let (b0, b1, b2) = (
                        &fj[off + x0..off + x1],
                        &dyj[off + x0..off + x1],
                        &dxj[off + x0..off + x1],
                    );
                    let (a0c, a0r) = a0.as_chunks::<4>();
                    let (a1c, a1r) = a1.as_chunks::<4>();
                    let (a2c, a2r) = a2.as_chunks::<4>();
                    let (b0c, b0r) = b0.as_chunks::<4>();
                    let (b1c, b1r) = b1.as_chunks::<4>();
                    let (b2c, b2r) = b2.as_chunks::<4>();
                    for (((p0, p1), p2), ((q0, q1), q2)) in a0c
                        .iter()
                        .zip(a1c)
                        .zip(a2c)
                        .zip(b0c.iter().zip(b1c).zip(b2c))
                    {
                        for l in 0..4 {
                            let (u0, u1, u2) = (p0[l], p1[l], p2[l]);
                            let (v0, v1, v2) = (q0[l], q1[l], q2[l]);
                            c[0][l] += u0 * v0;
                            c[1][l] += u0 * v1;
                            c[2][l] += u0 * v2;
                            c[3][l] += u1 * v0;
                            c[4][l] += u1 * v1;
                            c[5][l] += u1 * v2;
                            c[6][l] += u2 * v0;
                            c[7][l] += u2 * v1;
                            c[8][l] += u2 * v2;
                        }
                    }
                    for (((&u0, &u1), &u2), ((&v0, &v1), &v2)) in a0r
                        .iter()
                        .zip(a1r)
                        .zip(a2r)
                        .zip(b0r.iter().zip(b1r).zip(b2r))
                    {
                        c[0][0] += u0 * v0;
                        c[1][0] += u0 * v1;
                        c[2][0] += u0 * v2;
                        c[3][0] += u1 * v0;
                        c[4][0] += u1 * v1;
                        c[5][0] += u1 * v2;
                        c[6][0] += u2 * v0;
                        c[7][0] += u2 * v1;
                        c[8][0] += u2 * v2;
                    }
                }
                let s = c.map(|v| (v[0] + v[1]) + (v[2] + v[3]));
                a[rf_i * n + rf_j] = s[0];
                a[ry_j * n + rf_i] = s[1];
                a[rx_j * n + rf_i] = s[2];
                a[ry_i * n + rf_j] = s[3];
                a[ry_i * n + ry_j] = s[4];
                a[ry_i * n + rx_j] = s[5];
                a[rx_i * n + rf_j] = s[6];
                a[rx_i * n + ry_j] = s[7];
                a[rx_i * n + rx_j] = s[8];
            } else {
                a[rf_i * n + rf_j] = rect_dot(fi, fj, y0, y1, x0, x1, side);
                if has_i {
                    a[ry_i * n + rf_j] = rect_dot(dyi, fj, y0, y1, x0, x1, side);
                    a[rx_i * n + rf_j] = rect_dot(dxi, fj, y0, y1, x0, x1, side);
                }
                if has_j {
                    let dyj = &basis[base_j + npix..base_j + 2 * npix];
                    let dxj = &basis[base_j + 2 * npix..base_j + 3 * npix];
                    a[ry_j * n + rf_i] = rect_dot(dyj, fi, y0, y1, x0, x1, side);
                    a[rx_j * n + rf_i] = rect_dot(dxj, fi, y0, y1, x0, x1, side);
                }
            }
        }
    }
}

/// Least-squares equations for the nodes. Each row couples a node to those up to
/// three away along both axes.
struct System {
    grid: Grid,
    matrix: Vec<[f64; 49]>,
    right: Vec<f64>,
}

/// Upper-triangle accumulator for one parallel chunk of stamps (stencil entries `24..49`).
struct SystemPart {
    grid: Grid,
    upper: Vec<[f64; 25]>,
    right: Vec<f64>,
    model: Vec<f64>,
    eval: EvalScratch,
}

impl SystemPart {
    fn new(grid: Grid) -> Self {
        let n = grid.side().pow(2);
        SystemPart {
            grid,
            upper: vec![[0.0; 25]; n],
            right: vec![0.0; n],
            model: Vec::new(),
            eval: EvalScratch::default(),
        }
    }

    fn clear(&mut self) {
        self.upper.fill([0.0; 25]);
        self.right.fill(0.0);
    }

    fn add_pixel(&mut self, offset: [f64; 2], value: f64, weight: f64) {
        let ([y, x], [wy, wx]) = self.grid.weights(offset, spline);
        let wx_rows = [0, 1, 2, 3].map(|ix| [0, 1, 2, 3].map(|jx| wx[ix] * wx[jx]));
        add_upper_pixel(
            &mut self.upper,
            &mut self.right,
            self.grid.side(),
            y,
            x,
            &wy,
            &wx,
            &wx_rows,
            value,
            weight,
        );
    }

    fn add_stamp_refined(&mut self, psf: &Psf, stamp: &Stamp, clip: bool, reach_lim: f64) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            fn wide(part: &mut SystemPart, psf: &Psf, stamp: &Stamp, clip: bool, reach_lim: f64) {
                part.add_stamp_refined_inner(psf, stamp, clip, reach_lim);
            }
            // SAFETY: the processor supports AVX2 and FMA.
            unsafe { wide(self, psf, stamp, clip, reach_lim) };
            return;
        }
        self.add_stamp_refined_inner(psf, stamp, clip, reach_lim);
    }

    #[inline(always)]
    fn add_stamp_refined_inner(&mut self, psf: &Psf, stamp: &Stamp, clip: bool, reach_lim: f64) {
        let (ny_s, nx_s) = stamp.data.dim();
        let rows = active_span(stamp.center[0], reach_lim, ny_s);
        let cols = active_span(stamp.center[1], reach_lim, nx_s);
        if rows.is_empty() || cols.is_empty() {
            return;
        }
        let npix = ny_s * nx_s;
        if self.model.len() < npix {
            self.model.resize(npix, 0.0);
        }
        let model_mut = &mut self.model[..npix];
        psf.eval_box(
            stamp.center,
            rows.clone(),
            cols.clone(),
            &mut self.eval,
            |y, x, val| {
                model_mut[y * nx_s + x] = val;
            },
        );
        let model = &self.model[..npix];

        let (fine, fine_f, center_f, side) = (
            self.grid.fine,
            self.grid.fine as f64,
            self.grid.center() as f64,
            self.grid.side(),
        );
        let last = side as f64 - 2.001;
        let ny0 = (rows.start as f64 - stamp.center[0]) * fine_f + center_f;
        let ny1 = ((rows.end - 1) as f64 - stamp.center[0]) * fine_f + center_f;
        let nx0 = (cols.start as f64 - stamp.center[1]) * fine_f + center_f;
        let nx1 = ((cols.end - 1) as f64 - stamp.center[1]) * fine_f + center_f;
        let interior = ny0 >= 1.0 && ny1 <= last && nx0 >= 1.0 && nx1 <= last;

        let inv_flux = 1.0 / stamp.flux;
        let inv_flux2 = inv_flux * inv_flux;
        let data_slice = stamp.data.as_slice().expect("contiguous stamp data");
        let var_slice = stamp
            .variance
            .as_slice()
            .expect("contiguous stamp variance");

        // Interior stamps share one fractional node offset across every integer pixel.
        let fixed = interior.then(|| {
            let (ry0, rx0) = (ny0 as usize - 1, nx0 as usize - 1);
            let (wy, wx) = (spline(ny0 - ny0.floor()), spline(nx0 - nx0.floor()));
            let wx_rows = [0, 1, 2, 3].map(|ix| [0, 1, 2, 3].map(|jx| wx[ix] * wx[jx]));
            (ry0, rx0, wy, wx, wx_rows)
        });

        for y in rows.clone() {
            let row_off = y * nx_s;
            for x in cols.clone() {
                let idx = row_off + x;
                let data = data_slice[idx];
                if data.is_nan() {
                    continue;
                }
                let (value, m) = (data * inv_flux, model[idx]);
                let error2 = var_slice[idx] * inv_flux2 + (VARIATION * m).powi(2);
                if clip && (value - m).powi(2) > OUTLIER * OUTLIER * (error2 + (0.1 * m).powi(2)) {
                    continue;
                }
                let (ry, rx, wy, wx, wx_rows) = if let Some((ry0, rx0, wy, wx, wx_rows)) = fixed {
                    (
                        ry0 + (y - rows.start) * fine,
                        rx0 + (x - cols.start) * fine,
                        wy,
                        wx,
                        wx_rows,
                    )
                } else {
                    let ([ry, rx], [wy, wx]) = self.grid.weights(stamp.offset((y, x)), spline);
                    let wx_rows = [0, 1, 2, 3].map(|ix| [0, 1, 2, 3].map(|jx| wx[ix] * wx[jx]));
                    (ry, rx, wy, wx, wx_rows)
                };
                add_upper_pixel(
                    &mut self.upper,
                    &mut self.right,
                    side,
                    ry,
                    rx,
                    &wy,
                    &wx,
                    &wx_rows,
                    value,
                    1.0 / error2,
                );
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn add_upper_pixel(
    upper: &mut [[f64; 25]],
    right: &mut [f64],
    side: usize,
    y: usize,
    x: usize,
    wy: &[f64; 4],
    wx: &[f64; 4],
    wx_rows: &[[f64; 4]; 4],
    value: f64,
    weight: f64,
) {
    for iy in 0..4 {
        let row_base = (y + iy) * side + x;
        let urow = &mut upper[row_base..row_base + 4];
        let rrow = &mut right[row_base..row_base + 4];
        let wy_i = weight * wy[iy];
        let wy_diag = wy_i * wy[iy];
        let wy_v = wy_i * value;
        for ix in 0..4 {
            rrow[ix] += wy_v * wx[ix];
            let dst = &mut urow[ix];
            let wxr = &wx_rows[ix];
            for jx in ix..4 {
                dst[jx - ix] += wy_diag * wxr[jx];
            }
        }
        for (jy, &wy_j) in wy.iter().enumerate().skip(iy + 1) {
            let s = wy_i * wy_j;
            let dy_off = (jy - iy) * 7;
            for ix in 0..4 {
                let d = &mut urow[ix][dy_off - ix..][..4];
                let wxr = &wx_rows[ix];
                d[0] += s * wxr[0];
                d[1] += s * wxr[1];
                d[2] += s * wxr[2];
                d[3] += s * wxr[3];
            }
        }
    }
}

/// Reusable per-chunk [`SystemPart`] buffers across PSF refinement rounds.
struct SystemPool {
    parts: Vec<SystemPart>,
    total: System,
}

impl SystemPool {
    /// Fixed chunk cap so partial sums and merge order are independent of thread count.
    const MAX_PARTS: usize = 16;
    const MIN_CHUNK: usize = 16;

    fn new(grid: Grid, n_stamps: usize) -> Self {
        let n_parts = n_stamps.div_ceil(Self::MIN_CHUNK).clamp(1, Self::MAX_PARTS);
        SystemPool {
            parts: (0..n_parts).map(|_| SystemPart::new(grid)).collect(),
            total: System::new(grid),
        }
    }

    /// Accumulates stamps across fixed `parts` in parallel, then merges in deterministic order.
    fn build(
        &mut self,
        stamps: &[Stamp],
        add_stamp: impl Fn(&mut SystemPart, &Stamp) + Sync,
    ) -> &mut System {
        let n_parts = self
            .parts
            .len()
            .min(stamps.len().div_ceil(Self::MIN_CHUNK).max(1));
        let used = if n_parts <= 1 {
            self.parts[0].clear();
            for stamp in stamps {
                add_stamp(&mut self.parts[0], stamp);
            }
            1
        } else {
            let chunk_size = stamps.len().div_ceil(n_parts);
            let used = stamps.len().div_ceil(chunk_size);
            self.parts[..used]
                .par_iter_mut()
                .zip(stamps.par_chunks(chunk_size))
                .for_each(|(local, chunk)| {
                    local.clear();
                    for stamp in chunk {
                        add_stamp(local, stamp);
                    }
                });
            used
        };

        let parts = &self.parts[..used];
        self.total
            .matrix
            .par_iter_mut()
            .zip(self.total.right.par_iter_mut())
            .enumerate()
            .for_each(|(node, (row, rhs))| {
                *row = [0.0; 49];
                let mut sum_rhs = 0.0;
                for part in parts {
                    let src = &part.upper[node];
                    for k in 0..25 {
                        row[24 + k] += src[k];
                    }
                    sum_rhs += part.right[node];
                }
                *rhs = sum_rhs;
            });

        let side = self.total.grid.side();
        for y in 0..side {
            for x in 0..side {
                let node = y * side + x;
                let upper = self.total.matrix[node];
                for dy in 0..=3 {
                    let dx_start: isize = if dy == 0 { 1 } else { -3 };
                    for dx in dx_start..=3 {
                        let ny = y + dy;
                        let nx = x as isize + dx;
                        if ny < side && (0..side as isize).contains(&nx) {
                            let other = ny * side + nx as usize;
                            let k = (dy as isize * 7 + dx) as usize;
                            self.total.matrix[other][24 - k] = upper[24 + k];
                        }
                    }
                }
            }
        }
        &mut self.total
    }
}

impl System {
    fn new(grid: Grid) -> System {
        System {
            grid,
            matrix: vec![[0.0; 49]; grid.side().pow(2)],
            right: vec![0.0; grid.side().pow(2)],
        }
    }

    #[cfg(test)]
    fn add_pixel(&mut self, offset: [f64; 2], value: f64, weight: f64) {
        let ([y, x], [wy, wx]) = self.grid.weights(offset, spline);
        let side = self.grid.side();
        for iy in 0..4 {
            let row_base = (y + iy) * side + x;
            let wy_i = weight * wy[iy];
            for ix in 0..4 {
                let node = row_base + ix;
                let w = wy_i * wx[ix];
                self.right[node] += w * value;
                let row = &mut self.matrix[node];
                let col_off = 3 - ix;
                for jy in 0..4 {
                    let wy_j = w * wy[jy];
                    let dst = &mut row[(jy + 3 - iy) * 7 + col_off..][..4];
                    dst[0] += wy_j * wx[0];
                    dst[1] += wy_j * wx[1];
                    dst[2] += wy_j * wx[2];
                    dst[3] += wy_j * wx[3];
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

    #[inline(always)]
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

    /// Builds a zero-fill incomplete Cholesky factor `L` (stored as `f32` lower entries and
    /// `f64` reciprocal diagonals) on the 7x7 stencil, using diagonal shifting if needed.
    #[inline(always)]
    fn ic0_factor(&self) -> Option<(Vec<[f32; 24]>, Vec<f64>)> {
        // Static `(k_idx, r_idx)` overlap pairs in the strict lower 7x7 stencil.
        static OVERLAPS: std::sync::OnceLock<Vec<Vec<(usize, usize)>>> = std::sync::OnceLock::new();
        let overlaps = OVERLAPS.get_or_init(|| {
            (0..24)
                .map(|j| {
                    let (dy, dx) = ((j / 7) as isize - 3, (j % 7) as isize - 3);
                    let mut pairs = Vec::new();
                    for k in 0..j {
                        let (ky, kx) = ((k / 7) as isize - 3, (k % 7) as isize - 3);
                        let (ry, rx) = (ky - dy, kx - dx);
                        if (-3..=0).contains(&ry) && (-3..=3).contains(&rx) {
                            let r = ((ry + 3) * 7 + (rx + 3)) as usize;
                            if r < 24 {
                                pairs.push((k, r));
                            }
                        }
                    }
                    pairs
                })
                .collect()
        });
        let side = self.grid.side();
        let n = self.right.len();
        let mut l_f64 = vec![[0.0_f64; 24]; n];
        let mut inv_d = vec![0.0_f64; n];
        let shifts = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0];
        let mut ok = false;
        for shift in shifts {
            ok = true;
            let diag_scale = 1.0 + shift;
            'rows: for y in 0..side {
                for x in 0..side {
                    let i = y * side + x;
                    let a_row = &self.matrix[i];
                    let mut li = [0.0_f64; 24];
                    let mut sum_sq = 0.0;
                    for (j_idx, pairs) in overlaps.iter().enumerate() {
                        let dy = (j_idx / 7) as isize - 3;
                        let dx = (j_idx % 7) as isize - 3;
                        let jy = y as isize + dy;
                        let jx = x as isize + dx;
                        if jy < 0 || jx < 0 || jx >= side as isize {
                            continue;
                        }
                        let j = jy as usize * side + jx as usize;
                        let lj = &l_f64[j];
                        let mut sum = a_row[j_idx];
                        for &(k_idx, r_idx) in pairs {
                            sum -= li[k_idx] * lj[r_idx];
                        }
                        let v = sum * inv_d[j];
                        li[j_idx] = v;
                        sum_sq += v * v;
                    }
                    let diag = a_row[24] * diag_scale - sum_sq;
                    if diag <= 1e-12 * a_row[24] || !diag.is_finite() {
                        ok = false;
                        break 'rows;
                    }
                    l_f64[i] = li;
                    inv_d[i] = 1.0 / diag.sqrt();
                }
            }
            if ok {
                break;
            }
        }
        if !ok {
            return None;
        }
        let l_low = l_f64.into_iter().map(|row| row.map(|v| v as f32)).collect();
        Some((l_low, inv_d))
    }

    /// Applies `(L L^T)^{-1} r` using the padded `around` workspace in place.
    #[inline(always)]
    fn ic0_solve(
        &self,
        l_low: &[[f32; 24]],
        l_inv_d: &[f64],
        r: &[f64],
        around: &mut [f64],
        z: &mut [f64],
    ) {
        let side = self.grid.side();
        let wide = side + 6;
        // Forward sweep: `L w = r`, carrying the 3 prior same-row values in registers.
        for y in 0..side {
            let l_row = &l_low[y * side..(y + 1) * side];
            let r_row = &r[y * side..(y + 1) * side];
            let d_row = &l_inv_d[y * side..(y + 1) * side];
            let y_base = y * wide;
            let dst_row = (y + 3) * wide + 3;
            let (mut p3, mut p2, mut p1) = (0.0, 0.0, 0.0);
            for x in 0..side {
                let l = &l_row[x];
                let mut sum = 0.0;
                for dy in 0..3 {
                    let lr = &l[dy * 7..dy * 7 + 7];
                    let a = &around[y_base + dy * wide + x..][..7];
                    sum += f64::from(lr[0]) * a[0]
                        + f64::from(lr[1]) * a[1]
                        + f64::from(lr[2]) * a[2]
                        + f64::from(lr[3]) * a[3]
                        + f64::from(lr[4]) * a[4]
                        + f64::from(lr[5]) * a[5]
                        + f64::from(lr[6]) * a[6];
                }
                sum += f64::from(l[21]) * p3 + f64::from(l[22]) * p2 + f64::from(l[23]) * p1;
                let wi = (r_row[x] - sum) * d_row[x];
                around[dst_row + x] = wi;
                p3 = p2;
                p2 = p1;
                p1 = wi;
            }
        }
        // Backward scatter sweep: `L^T z = w`, using `L` directly without transposing.
        for y in (0..side).rev() {
            let l_row = &l_low[y * side..(y + 1) * side];
            let d_row = &l_inv_d[y * side..(y + 1) * side];
            let z_row = &mut z[y * side..(y + 1) * side];
            let y_base = y * wide;
            let dst_row = (y + 3) * wide + 3;
            let (mut n1, mut n2, mut n3) = (0.0, 0.0, 0.0);
            for x in (0..side).rev() {
                let zi = (around[dst_row + x] - n1) * d_row[x];
                z_row[x] = zi;
                let l = &l_row[x];
                n1 = n2 + zi * f64::from(l[23]);
                n2 = n3 + zi * f64::from(l[22]);
                n3 = zi * f64::from(l[21]);
                for dy in 0..3 {
                    let lr = &l[dy * 7..dy * 7 + 7];
                    let a = &mut around[y_base + dy * wide + x..][..7];
                    a[0] -= zi * f64::from(lr[0]);
                    a[1] -= zi * f64::from(lr[1]);
                    a[2] -= zi * f64::from(lr[2]);
                    a[3] -= zi * f64::from(lr[3]);
                    a[4] -= zi * f64::from(lr[4]);
                    a[5] -= zi * f64::from(lr[5]);
                    a[6] -= zi * f64::from(lr[6]);
                }
            }
        }
    }

    /// Conjugate gradients with incomplete Cholesky preconditioning, from a first guess.
    fn solve(&self, start: &Array2<f64>) -> Array2<f64> {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            fn wide(system: &System, start: &Array2<f64>) -> Array2<f64> {
                system.solve_inner(start)
            }
            // SAFETY: the processor has these instructions.
            return unsafe { wide(self, start) };
        }
        self.solve_inner(start)
    }

    #[inline(always)]
    fn solve_inner(&self, start: &Array2<f64>) -> Array2<f64> {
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
        let mut r_norm: f64 = rest.iter().zip(&inv_diag).map(|(r, d)| r * r * d).sum();
        let goal = SOLVED
            * self
                .right
                .iter()
                .zip(&inv_diag)
                .map(|(r, d)| r * r * d)
                .sum::<f64>();
        if r_norm <= goal {
            return Array2::from_shape_vec(start.dim(), v).unwrap();
        }
        let ic0 = self.ic0_factor();
        let mut z = vec![0.0; n];
        let apply_precond = |r: &[f64], around: &mut [f64], z: &mut [f64]| {
            if let Some((ref l_low, ref l_inv_d)) = ic0 {
                self.ic0_solve(l_low, l_inv_d, r, around, z);
            } else {
                for i in 0..n {
                    z[i] = r[i] * inv_diag[i];
                }
            }
        };
        apply_precond(&rest, &mut around, &mut z);
        let mut direction = z.clone();
        let mut rz = dot(&rest, &z);
        for _ in 0..MOST_STEPS {
            if r_norm <= goal || rz <= 0.0 || rz.is_nan() {
                break;
            }
            self.multiply_into(&direction, &mut around, &mut image);
            let denom = dot(&direction, &image);
            if denom <= 0.0 || denom.is_nan() {
                break;
            }
            let step = rz / denom;
            r_norm = 0.0;
            for i in 0..n {
                v[i] += step * direction[i];
                let r = rest[i] - step * image[i];
                rest[i] = r;
                r_norm += r * r * inv_diag[i];
            }
            if r_norm <= goal {
                break;
            }
            apply_precond(&rest, &mut around, &mut z);
            let next = dot(&rest, &z);
            let beta = next / rz;
            for i in 0..n {
                direction[i] = z[i] + beta * direction[i];
            }
            rz = next;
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

/// Solves symmetric positive-definite equations in place via row-major Cholesky.
fn solve_symmetric_in_place(a: &mut [f64], b: &mut [f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn wide(a: &mut [f64], b: &mut [f64]) -> bool {
            solve_symmetric_inner(a, b)
        }
        // SAFETY: the processor supports AVX2 and FMA.
        return unsafe { wide(a, b) };
    }
    solve_symmetric_inner(a, b)
}

#[inline(always)]
fn solve_symmetric_inner(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for i in 0..n {
        let (above, rest) = a.split_at_mut(i * n);
        let row_i = &mut rest[..n];
        for j in 0..i {
            let sum = dot4(&row_i[..j], &above[j * n..j * n + j]);
            row_i[j] = (row_i[j] - sum) / above[j * n + j];
        }
        let diag = row_i[i] - dot4(&row_i[..i], &row_i[..i]);
        if diag.is_nan() || diag <= 0.0 {
            return false;
        }
        row_i[i] = diag.sqrt();
    }
    for i in 0..n {
        let sum = dot4(&a[i * n..i * n + i], &b[..i]);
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
    true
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
        let reach = REACH as i32;
        let samples: Vec<([f64; 2], f64)> = (0..2)
            .flat_map(|s| (-reach..=reach).map(move |y| (s, y)))
            .flat_map(|(s, y)| (-reach..=reach).map(move |x| (s, y, x)))
            .map(|(star, y, x)| {
                let offset = [y, x].map(|v| f64::from(v) + 0.4 * f64::from(star));
                (offset, truth(offset) + 0.01 * noise.normal())
            })
            .collect();
        let dummy = [Stamp {
            first: [0, 0],
            data: Array2::zeros((1, 1)),
            variance: Array2::ones((1, 1)),
            center: [0.0, 0.0],
            flux: 1.0,
        }];
        let mut pool = SystemPool::new(grid, dummy.len());
        let system = pool.build(&dummy, |local, _| {
            for &(offset, val) in &samples {
                local.add_pixel(offset, val, 1e4);
            }
        });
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

    #[test]
    fn ic0_solver_is_deterministic_and_solves_tightly() {
        let grid = Grid::new(1.0);
        let mut system = System::new(grid);
        let n = system.right.len();
        let side = grid.side();
        for y in 0..side {
            for x in 0..side {
                let i = y * side + x;
                system.matrix[i][24] = 4.0;
                if x > 0 {
                    system.matrix[i][23] = -0.5;
                }
                if x + 1 < side {
                    system.matrix[i][25] = -0.5;
                }
                if y > 0 {
                    system.matrix[i][17] = -0.5;
                }
                if y + 1 < side {
                    system.matrix[i][31] = -0.5;
                }
                system.right[i] = ((y * 13 + x * 7) % 19) as f64 - 9.0;
            }
        }
        let start = Array2::zeros((side, side));
        let sol = system.solve(&start);
        let sol2 = system.solve(&start);
        assert_eq!(sol, sol2);
        let mut around = vec![0.0; (side + 6) * (side + 6)];
        let mut prod = vec![0.0; n];
        system.multiply_into(sol.as_slice().unwrap(), &mut around, &mut prod);
        let res: f64 = prod
            .iter()
            .zip(&system.right)
            .map(|(a, b)| (b - a).powi(2))
            .sum();
        let rhs: f64 = system.right.iter().map(|b| b * b).sum();
        assert!(res <= 1e-9 * rhs, "residual too large: {res} vs {rhs}");
    }

    #[test]
    fn from_stars_is_independent_of_thread_count() {
        const SIDE: usize = 256;
        let mut noise = Noise(12_345_678_901_234);
        let mut image = Array2::from_shape_fn((SIDE, SIDE), |_| noise.normal());
        let mut stars = Vec::new();
        for iy in 0..6 {
            for ix in 0..6 {
                let at = [
                    22.0 + iy as f64 * 40.0 + (noise.uniform() - 0.5),
                    22.0 + ix as f64 * 40.0 + (noise.uniform() - 0.5),
                ];
                let flux = 5000.0 + 3000.0 * noise.uniform();
                stars.push(Star { at, flux });
                let (cy, cx) = (at[0].round() as isize, at[1].round() as isize);
                for dy in -12..=12 {
                    for dx in -12..=12 {
                        let (y, x) = ((cy + dy) as usize, (cx + dx) as usize);
                        image[[y, x]] += flux * truth([y as f64 - at[0], x as f64 - at[1]]);
                    }
                }
            }
        }
        let image = image.mapv(|v| v as f32);
        let error = Array2::from_elem((SIDE, SIDE), 1.0_f32);
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                Psf::from_stars(image.view(), error.view(), &stars, SHARP, Light::All)
                    .unwrap()
                    .0
            })
        };
        let psf_2 = run(2);
        let psf_6 = run(6);
        assert_eq!(psf_2.nodes, psf_6.nodes);
        let sources = crate::find_sources(image.view(), 1.0, SHARP);
        let clean = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                psf_2
                    .clone()
                    .without_neighbours(image.view(), error.view(), &stars, &sources, Light::All)
                    .0
            })
        };
        assert_eq!(clean(2).nodes, clean(6).nodes);
    }

    #[test]
    fn eval_box_matches_pointwise_inside_and_at_edge() {
        let grid = Grid::new(1.0);
        let psf = Psf {
            grid,
            nodes: Array2::from_shape_fn((grid.side(), grid.side()), |(y, x)| {
                let d = grid.distance((y, x));
                0.25 / (1.0 + d * d).powf(1.8)
                    + 1e-3 * ((y as f64 * 0.3).sin() + (x as f64 * 0.2).cos())
            }),
            middle: [0.0; 2],
        };
        let side = grid.stamp();
        let reach = psf.reach() as f64;
        let mut scratch = EvalScratch::default();
        // Interior center (all pixels inside grid) and shifted centers hitting grid edges.
        for center in [
            [reach + 0.27, reach - 0.31],
            [reach + 1.35, reach - 1.42],
            [2.4, side as f64 - 2.6],
        ] {
            let rows = active_span(center[0], reach, side);
            let cols = active_span(center[1], reach, side);
            let mut got_val = vec![f64::NAN; side * side];
            psf.eval_box(
                center,
                rows.clone(),
                cols.clone(),
                &mut scratch,
                |y, x, v| {
                    got_val[y * side + x] = v;
                },
            );
            let mut got_slope = vec![(f64::NAN, [f64::NAN; 2]); side * side];
            psf.eval_box_and_slope(
                center,
                rows.clone(),
                cols.clone(),
                &mut scratch,
                |y, x, v, s| {
                    got_slope[y * side + x] = (v, s);
                },
            );
            for y in rows {
                for x in cols.clone() {
                    let off = [y as f64 - center[0], x as f64 - center[1]];
                    let exp_v = psf.value(off);
                    let (exp_vs, exp_s) = psf.value_and_slope(off);
                    let idx = y * side + x;
                    assert!((got_val[idx] - exp_v).abs() < 1e-14);
                    assert!((got_slope[idx].0 - exp_vs).abs() < 1e-14);
                    assert!((got_slope[idx].1[0] - exp_s[0]).abs() < 1e-14);
                    assert!((got_slope[idx].1[1] - exp_s[1]).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn build_normal_equations_matches_direct_sums() {
        let side = 15usize;
        let npix = side * side;
        let mut noise = Noise(98_765_432_109_876);
        let sw: Vec<f64> = (0..npix).map(|_| 0.5 + noise.uniform()).collect();
        let sw_v: Vec<f64> = (0..npix).map(|_| noise.normal()).collect();
        // Three overlapping sources (including one zero-flux) plus one disjoint source,
        // with odd widths to cover the 4-lane remainder path.
        let boxes = [
            [1, 9, 2, 11],
            [4, 13, 5, 14],
            [2, 10, 4, 13],
            [11, 15, 0, 5],
        ];
        let flux = [120.0, 0.0, 85.0, 40.0];
        let m = boxes.len();

        for with_shifts in [false, true] {
            let n = if with_shifts { 1 + 3 * m } else { 1 + m };
            let stride = if with_shifts { 3 } else { 1 };
            let mut basis = vec![0.0; m * stride * npix];
            for (i, &[y0, y1, x0, x1]) in boxes.iter().enumerate() {
                for comp in 0..stride {
                    if comp > 0 && flux[i] == 0.0 {
                        continue;
                    }
                    let dst = &mut basis[(i * stride + comp) * npix..][..npix];
                    for y in y0..y1 {
                        for x in x0..x1 {
                            dst[y * side + x] = noise.normal();
                        }
                    }
                }
            }

            let mut a = vec![0.0; n * n];
            let mut b = vec![0.0; n];
            build_normal_equations(
                &basis,
                &sw,
                &sw_v,
                &boxes,
                &flux,
                with_shifts,
                side,
                &mut a,
                &mut b,
            );

            // Assemble dense design matrix columns directly and compare lower triangle and RHS.
            let mut cols: Vec<Vec<f64>> = vec![vec![0.0; npix]; n];
            cols[0] = sw.clone();
            for i in 0..m {
                cols[1 + i] = basis[(i * stride) * npix..][..npix].to_vec();
                if with_shifts && flux[i] != 0.0 {
                    cols[1 + m + 2 * i] = basis[(i * stride + 1) * npix..][..npix].to_vec();
                    cols[2 + m + 2 * i] = basis[(i * stride + 2) * npix..][..npix].to_vec();
                }
            }
            for r in 0..n {
                let exp_b: f64 = cols[r].iter().zip(&sw_v).map(|(x, y)| x * y).sum();
                assert!(
                    (b[r] - exp_b).abs() < 1e-12,
                    "b[{r}] with_shifts={with_shifts}"
                );
                for c in 0..=r {
                    let exp_a: f64 = cols[r].iter().zip(&cols[c]).map(|(x, y)| x * y).sum();
                    assert!(
                        (a[r * n + c] - exp_a).abs() < 1e-12,
                        "a[{r},{c}] with_shifts={with_shifts}: got {} exp {}",
                        a[r * n + c],
                        exp_a
                    );
                }
            }
        }
    }

    #[test]
    fn system_pool_refined_matches_direct_pixel_sums() {
        let grid = Grid::new(1.0);
        let psf = Psf {
            grid,
            nodes: Array2::from_shape_fn((grid.side(), grid.side()), |node| {
                0.2 / (1.0 + grid.distance(node).powi(2)).powf(2.0) + 1e-4
            }),
            middle: [0.0; 2],
        };
        let reach_lim = psf.reach() as f64;
        let side = grid.stamp();
        let mut noise = Noise(55_443_322_110_099);
        // Build enough stamps to span multiple parallel chunks, mixing interior and edge centers.
        let stamps: Vec<Stamp> = (0..20)
            .map(|k| {
                let shift = if k % 4 == 0 {
                    [1.35, -1.25] // hits grid boundary
                } else {
                    [0.4 * noise.uniform() - 0.2, 0.4 * noise.uniform() - 0.2]
                };
                let center = [reach_lim + shift[0], reach_lim + shift[1]];
                let flux = 800.0 + 100.0 * (k as f64);
                let mut data = Array2::from_shape_fn((side, side), |(y, x)| {
                    flux * psf.value([y as f64 - center[0], x as f64 - center[1]])
                        + 2.0 * noise.normal()
                });
                let variance = Array2::from_elem((side, side), 4.0);
                // Inject a NaN and a bright outlier to test masking and clipping.
                data[[side / 2, side / 2 + 1]] = f64::NAN;
                data[[side / 2 - 1, side / 2]] += 500.0;
                Stamp {
                    first: [0, 0],
                    data,
                    variance,
                    center,
                    flux,
                }
            })
            .collect();

        for clip in [false, true] {
            let mut pool = SystemPool::new(grid, stamps.len());
            let fast = pool.build(&stamps, |local, stamp| {
                local.add_stamp_refined(&psf, stamp, clip, reach_lim);
            });
            let mut direct = System::new(grid);
            for stamp in &stamps {
                for ((y, x), &data) in stamp.data.indexed_iter() {
                    if data.is_nan() {
                        continue;
                    }
                    let offset = stamp.offset((y, x));
                    if offset.iter().any(|v| v.abs() > reach_lim) {
                        continue;
                    }
                    let value = data / stamp.flux;
                    let model = psf.value(offset);
                    let error2 =
                        stamp.variance[[y, x]] / stamp.flux.powi(2) + (VARIATION * model).powi(2);
                    if clip
                        && (value - model).powi(2)
                            > OUTLIER * OUTLIER * (error2 + (0.1 * model).powi(2))
                    {
                        continue;
                    }
                    direct.add_pixel(offset, value, 1.0 / error2);
                }
            }
            let max_rhs = direct
                .right
                .iter()
                .zip(&fast.right)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_mat = direct
                .matrix
                .iter()
                .flatten()
                .zip(fast.matrix.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let scale_rhs = direct.right.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            let scale_mat = direct
                .matrix
                .iter()
                .flatten()
                .map(|v| v.abs())
                .fold(1.0_f64, f64::max);
            assert!(max_rhs < 1e-12 * scale_rhs, "clip={clip} max_rhs={max_rhs}");
            assert!(max_mat < 1e-12 * scale_mat, "clip={clip} max_mat={max_mat}");
        }
    }
}
