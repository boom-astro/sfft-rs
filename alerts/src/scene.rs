//! The sky as earlier images show it, on a grid finer than their pixels.
//!
//! Roman's pixels are too large for its PSF, so an image cannot be moved by a part of a
//! pixel without errors that look like new sources. Images with different places of the
//! pixels on the sky together tell what is in between.

use ndarray::{Array2, ArrayView2, ArrayViewMut2, Axis, Zip, s};
use rayon::prelude::*;
use skydiff::Mapping;

/// Fine cells along a pixel.
pub const FINE: usize = 2;
/// The sky is found in tiles of this many pixels, with this many more on every side.
const TILE: usize = 64;
const MARGIN: usize = 6;
/// Positions are linear over this many pixels.
const STEP: usize = 16;
/// How much the sky is held to what a PSF can show, relative to a pixel of one image.
const HOLD: f32 = 1e-3;
const ITERATIONS: usize = 30;
/// A pixel is left out if it is this many times its noise away from what a PSF can make
/// of the other images: up to this many times more or less light than around it.
const CLIP: f32 = 5.0;
const SHARP: f32 = 3.0;
/// And once the sky is known, if it is as far from it, with this error of its light.
const INEXACT: f32 = 0.1;

/// An earlier image with the flux scale of the new one.
pub struct Earlier {
    /// NaN where it has no value.
    pub image: Array2<f32>,
    pub variance: Array2<f32>,
    /// Where its pixels are on the new image, and the other way.
    pub there: Mapping,
    pub back: Mapping,
}

/// The sky at the nodes of the fine grid, blurred by the PSF and the pixels.
pub struct Scene {
    /// Node `[2 y, 2 x]` is at the centre of pixel `[y, x]`.
    pub light: Array2<f32>,
    /// The sum of the weights around each pixel, as of images that all reach it.
    pub weight: Array2<f32>,
    /// How many images there are at each pixel.
    pub depth: Array2<f32>,
    /// The mean square of what the images differ from the sky around each pixel, over
    /// their variance.
    pub misfit: Array2<f32>,
    /// Which images have no value at each pixel, or one that is left out: a bit for each.
    pub holes: Array2<u32>,
}

impl Scene {
    /// Leaves out pixels of the images that disagree with the others. Of only two, the
    /// fainter is right, or the one that is more like the `judge`.
    pub fn new(
        shape: (usize, usize),
        images: &mut [Earlier],
        likeness: &Likeness,
        judge: Option<ArrayView2<f32>>,
    ) -> Scene {
        let dark = dark(images);
        clean(shape, images, dark, judge);
        let images = &*images;
        let mut scene = Scene {
            light: Array2::from_elem((FINE * shape.0, FINE * shape.1), f32::NAN),
            weight: Array2::zeros(shape),
            depth: Array2::zeros(shape),
            misfit: Array2::zeros(shape),
            holes: Array2::zeros(shape),
        };
        let mut tiles = Vec::new();
        for (by, (mut l_band, mut w_band, mut d_band, mut m_band, mut h_band)) in zip_tile_bands(
            scene.light.axis_chunks_iter_mut(Axis(0), FINE * TILE),
            scene.weight.axis_chunks_iter_mut(Axis(0), TILE),
            scene.depth.axis_chunks_iter_mut(Axis(0), TILE),
            scene.misfit.axis_chunks_iter_mut(Axis(0), TILE),
            scene.holes.axis_chunks_iter_mut(Axis(0), TILE),
        )
        .enumerate()
        {
            let y0 = by * TILE;
            let mut x0 = 0;
            while !w_band.is_empty() {
                let w = TILE.min(w_band.ncols());
                let (lt, lr) = l_band.split_at(Axis(1), FINE * w);
                let (wt, wr) = w_band.split_at(Axis(1), w);
                let (dt, dr) = d_band.split_at(Axis(1), w);
                let (mt, mr) = m_band.split_at(Axis(1), w);
                let (ht, hr) = h_band.split_at(Axis(1), w);
                tiles.push((
                    [y0, x0],
                    TileOut {
                        light: lt,
                        weight: wt,
                        depth: dt,
                        misfit: mt,
                        holes: ht,
                    },
                ));
                l_band = lr;
                w_band = wr;
                d_band = dr;
                m_band = mr;
                h_band = hr;
                x0 += w;
            }
        }
        tiles
            .into_par_iter()
            .for_each_init(TileWork::new, |work, (corner, out)| {
                work.solve(corner, images, likeness, dark, out);
            });
        scene
    }
}

fn zip_tile_bands<A, B, C, D, E>(
    a: impl Iterator<Item = A>,
    b: impl Iterator<Item = B>,
    c: impl Iterator<Item = C>,
    d: impl Iterator<Item = D>,
    e: impl Iterator<Item = E>,
) -> impl Iterator<Item = (A, B, C, D, E)> {
    a.zip(b)
        .zip(c)
        .zip(d)
        .zip(e)
        .map(|((((a, b), c), d), e)| (a, b, c, d, e))
}

/// The light of the darkest places, next to the level of the sky: less than zero where
/// stars that nobody can tell apart are part of that level.
fn dark(images: &[Earlier]) -> f32 {
    let of = |e: &Earlier| {
        let some = e.image.iter().zip(&e.variance).step_by(101);
        let some = some.filter(|(v, variance)| v.is_finite() && variance.is_finite());
        let (mut light, mut variance): (Vec<f32>, Vec<f32>) = some.unzip();
        if light.is_empty() {
            return 0.0;
        }
        let (low, middle) = (light.len() / 100, light.len() / 2);
        let low = *light.select_nth_unstable_by(low, f32::total_cmp).1;
        let error = variance
            .select_nth_unstable_by(middle, f32::total_cmp)
            .1
            .sqrt();
        (low + 3.0 * error).min(0.0)
    };
    images.iter().map(of).fold(0.0, f32::min)
}

/// Blanks the pixels that differ from the median of the images.
fn clean(shape: (usize, usize), images: &mut [Earlier], dark: f32, judge: Option<ArrayView2<f32>>) {
    if images.len() < 2 {
        return;
    }
    let moved: Vec<Array2<f32>> = images
        .iter()
        .map(|e| {
            e.back
                .resample(e.image.view(), skydiff::Interpolation::Bilinear)
        })
        .collect();
    let mut median = Array2::from_elem(shape, f32::NAN);
    let rows = median.axis_iter_mut(ndarray::Axis(0)).into_par_iter();
    rows.enumerate()
        .for_each_init(Vec::new, |values, (y, mut row)| {
            for (x, out) in row.iter_mut().enumerate() {
                values.clear();
                values.extend(moved.iter().map(|m| m[[y, x]]).filter(|v| v.is_finite()));
                if let Some(judge) = judge.filter(|_| values.len() == 2) {
                    values.extend(Some(judge[[y, x]]).filter(|v| v.is_finite()));
                }
                if !values.is_empty() {
                    // Of two, the fainter, as defects are bright.
                    let k = (values.len() - 1) / 2;
                    *out = *values.select_nth_unstable_by(k, f32::total_cmp).1;
                }
            }
        });
    drop(moved);
    let median = &median;
    let range = Zip::indexed(median).par_map_collect(|(y, x), _| {
        let ends = |c: usize, n: usize| c.saturating_sub(1)..(c + 2).min(n);
        let near = median.slice(s![ends(y, shape.0), ends(x, shape.1)]);
        let near = near.iter().filter(|v| v.is_finite());
        near.fold([f32::MAX, f32::MIN], |[a, b], v| [a.min(*v), b.max(*v)])
    });
    let cleaned: Vec<Array2<f32>> = images
        .par_iter_mut()
        .map(|e| {
            let columns = e.image.ncols();
            let mut image = std::mem::take(&mut e.image);
            let (e, variance) = (&*e, &e.variance);
            let rows = image.axis_iter_mut(ndarray::Axis(0)).into_par_iter();
            rows.enumerate().for_each(|(y, mut row)| {
                positions(e, y, 0..columns, |x, at| {
                    let near = at.map(|v| v.round());
                    if near[0] < 0.0 || near[1] < 0.0 {
                        return;
                    }
                    let p = [near[0] as usize, near[1] as usize];
                    let Some(&[low, high]) = range.get(p).filter(|r| r[0] <= r[1]) else {
                        return;
                    };
                    let error = CLIP * variance[[y, x]].sqrt();
                    let [low, high] = [low, high].map(|v| (v - dark).max(0.0));
                    let limits = [dark + low / SHARP - error, dark + high * SHARP + error];
                    if row[x] < limits[0] || row[x] > limits[1] {
                        row[x] = f32::NAN;
                    }
                });
            });
            image
        })
        .collect();
    images
        .iter_mut()
        .zip(cleaned)
        .for_each(|(e, image)| e.image = image);
}

/// Calls a function with the pixels of a row and where they are on the new image.
fn positions(
    image: &Earlier,
    y: usize,
    columns: std::ops::Range<usize>,
    mut f: impl FnMut(usize, [f32; 2]),
) {
    let mut start = columns.start;
    let mut first = image.there.at([y as f64, start as f64]);
    while start < columns.end {
        let end = start + STEP;
        let last = image.there.at([y as f64, end as f64]);
        let slope = [0, 1].map(|i| ((last[i] - first[i]) / STEP as f64) as f32);
        for x in start..end.min(columns.end) {
            let step = (x - start) as f32;
            f(x, [0, 1].map(|i| first[i] as f32 + step * slope[i]));
        }
        (start, first) = (end, last);
    }
}

struct TileOut<'a> {
    light: ArrayViewMut2<'a, f32>,
    weight: ArrayViewMut2<'a, f32>,
    depth: ArrayViewMut2<'a, f32>,
    misfit: ArrayViewMut2<'a, f32>,
    holes: ArrayViewMut2<'a, u32>,
}

/// Thread-local reusable buffers for solving tiles with zero per-tile or per-CG heap churn.
struct TileWork {
    squares: Squares,
    c: Vec<f32>,
    u: Vec<f32>,
    ap: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    p: Vec<f32>,
    q: Vec<f32>,
    depth: Vec<f32>,
    samples: Vec<Sample>,
    kept_samples: Vec<Sample>,
    out_samples: Vec<Sample>,
    ends: Vec<usize>,
    holes: Array2<u32>,
}

impl TileWork {
    fn new() -> Self {
        TileWork {
            squares: Squares::new(),
            c: vec![0.0; NODES],
            u: vec![0.0; NODES],
            ap: vec![0.0; NODES],
            r: vec![0.0; NODES],
            z: vec![0.0; NODES],
            p: vec![0.0; NODES],
            q: vec![0.0; NODES],
            depth: vec![0.0; NODES],
            samples: Vec::new(),
            kept_samples: Vec::new(),
            out_samples: Vec::new(),
            ends: Vec::new(),
            holes: Array2::zeros((TILE, TILE)),
        }
    }

    fn solve(
        &mut self,
        corner: [usize; 2],
        images: &[Earlier],
        likeness: &Likeness,
        dark: f32,
        mut out: TileOut<'_>,
    ) {
        let (h, w) = out.weight.dim();
        self.holes.fill(0);
        self.samples.clear();
        self.ends.clear();
        let origin = corner.map(|v| v as f32 - MARGIN as f32);
        for (i, image) in images.iter().enumerate() {
            collect(image, origin, &mut self.samples, |at| {
                left_out(&mut self.holes, image, corner, at, i)
            });
            beyond(image, corner, |at| hole(&mut self.holes, at, i));
            self.ends.push(self.samples.len());
        }
        out.holes.assign(&self.holes.slice(s![..h, ..w]));
        let Some(typical) = self.samples.iter().map(|s| s.weight).reduce(f32::max) else {
            return;
        };
        self.squares.clear();
        for s in &self.samples {
            self.squares.add(s, 1.0);
        }
        self.c.fill(0.0);
        self.u.fill(0.0);
        self.squares.least(
            &mut self.c,
            &mut self.u,
            CgScratch {
                ap: &mut self.ap,
                r: &mut self.r,
                z: &mut self.z,
                p: &mut self.p,
                q: &mut self.q,
            },
            likeness,
            HOLD * typical,
        );
        self.out_samples.clear();
        self.kept_samples.clear();
        for (k, &s) in self.samples.iter().enumerate() {
            let light = s.light(&self.c);
            let error = s.variance + (INEXACT * (light - dark)).powi(2);
            if (s.value - light).powi(2) > CLIP * CLIP * error {
                let i = self.ends.partition_point(|end| *end <= k);
                left_out(&mut self.holes, &images[i], corner, s.at(), i);
                self.out_samples.push(s);
            } else {
                self.kept_samples.push(s);
            }
        }
        if !self.out_samples.is_empty() {
            out.holes.assign(&self.holes.slice(s![..h, ..w]));
            for s in &self.out_samples {
                self.squares.add(s, -1.0);
            }
            self.squares.least(
                &mut self.c,
                &mut self.u,
                CgScratch {
                    ap: &mut self.ap,
                    r: &mut self.r,
                    z: &mut self.z,
                    p: &mut self.p,
                    q: &mut self.q,
                },
                likeness,
                HOLD * typical,
            );
        }
        let first = FINE * MARGIN + 1;
        const W: [f32; 3] = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
        for y in 0..FINE * h {
            for x in 0..FINE * w {
                let g0 = node(first + y - 1, first + x - 1);
                let r0 = W[0] * self.c[g0] + W[1] * self.c[g0 + 1] + W[2] * self.c[g0 + 2];
                let g1 = g0 + STRIDE;
                let r1 = W[0] * self.c[g1] + W[1] * self.c[g1 + 1] + W[2] * self.c[g1 + 2];
                let g2 = g1 + STRIDE;
                let r2 = W[0] * self.c[g2] + W[1] * self.c[g2 + 1] + W[2] * self.c[g2 + 2];
                out.light[[y, x]] = W[0] * r0 + W[1] * r1 + W[2] * r2;
            }
        }
        let around = |of: &[f32], y: usize, x: usize| -> f32 {
            let g = node(first + FINE * y, first + FINE * x);
            let sum = (of[g] + of[g])
                + (of[g + 1] + of[g - 1])
                + (of[g + STRIDE] + of[g - STRIDE])
                + (of[g + STRIDE + 1] + of[g - STRIDE - 1]);
            sum * (0.125 * (FINE * FINE) as f32)
        };
        std::mem::swap(&mut self.depth, &mut self.squares.count);
        self.squares.count.fill(0.0);
        for s in &mut self.kept_samples {
            s.value = (s.value - s.light(&self.c)).powi(2) / s.variance;
            s.count(&mut self.squares.count);
        }
        for y in 0..h {
            for x in 0..w {
                let d = around(&self.depth, y, x);
                out.depth[[y, x]] = d;
                out.weight[[y, x]] = d * typical;
                out.misfit[[y, x]] = around(&self.squares.count, y, x) / d.max(0.1);
            }
        }
    }
}

/// A pixel of an image within a tile.
#[derive(Clone, Copy)]
struct Sample {
    /// The first of the four nodes around it along both axes, and where it is after the
    /// second.
    node: usize,
    part: [f32; 2],
    value: f32,
    variance: f32,
    /// One over the variance of a pixel of blank sky.
    weight: f32,
}

/// The nodes along a tile, with one before and two after for the splines at its edge.
const SIDE: usize = FINE * (TILE + 2 * MARGIN) + 3;
/// Empty nodes around them, so that every node has all its neighbours.
const PAD: usize = 8;
const STRIDE: usize = SIDE + 2 * PAD;
const NODES: usize = STRIDE * (SIDE + 2 * PAD);

/// Rows and columns from a node to the neighbours it shares something with. The
/// neighbours before it have the rest.
const NEAR: [(usize, isize); 25] = {
    let mut near = [(0, 0); 25];
    let mut k = 0;
    while k < 25 {
        let i = k + 3;
        near[k] = (i / 7, (i % 7) as isize - 3);
        k += 1;
    }
    near
};
/// Places in `NEAR` from one row to the next. The node itself comes first.
const ROW: usize = 7;

/// The weights of the four nodes around a position `t` past the second of them.
fn spline(t: f32) -> [f32; 4] {
    let u = 1.0 - t;
    [
        u * u * u / 6.0,
        (4.0 + t * t * (3.0 * t - 6.0)) / 6.0,
        (4.0 + u * u * (3.0 * u - 6.0)) / 6.0,
        t * t * t / 6.0,
    ]
}

struct CgScratch<'a> {
    ap: &'a mut [f32],
    r: &'a mut [f32],
    z: &'a mut [f32],
    p: &'a mut [f32],
    q: &'a mut [f32],
}

/// The sum of squares to make least, as a function of the spline's coefficients.
struct Squares {
    /// For each row of nodes, a row for each of `NEAR`.
    pairs: Vec<f32>,
    target: Vec<f32>,
    count: Vec<f32>,
}

fn node(y: usize, x: usize) -> usize {
    (y + PAD) * STRIDE + PAD + x
}

/// Notes that a pixel of image `i` is left out, at all pixels of a tile that it is the
/// nearest one to: none, one or two of them where the image is turned.
fn left_out(holes: &mut Array2<u32>, image: &Earlier, corner: [usize; 2], at: [f32; 2], i: usize) {
    let own = |at: [f32; 2]| {
        let on = [0, 1].map(|k| corner[k] as f64 + f64::from(at[k]));
        image.back.at(on).map(f64::round)
    };
    let gone = own(at);
    let near = at.map(f32::round);
    for step in 0..9_u8 {
        let pixel = [
            near[0] + f32::from(step / 3) - 1.0,
            near[1] + f32::from(step % 3) - 1.0,
        ];
        if own(pixel) == gone {
            hole(holes, pixel, i);
        }
    }
}

/// Notes that image `i` has no value at the pixel around a position on a tile.
fn hole(holes: &mut Array2<u32>, at: [f32; 2], i: usize) {
    let [y, x] = at.map(|v| v.round());
    if y >= 0.0
        && x >= 0.0
        && let Some(holes) = holes.get_mut([y as usize, x as usize])
    {
        *holes |= 1_u32.checked_shl(i as u32).unwrap_or(0);
    }
}

/// Calls a function with the pixels of a tile that an image does not reach.
fn beyond(image: &Earlier, corner: [usize; 2], mut f: impl FnMut([f32; 2])) {
    let (ny, nx) = image.image.dim();
    let on = |at: [f64; 2]| {
        let q = image.back.at([0, 1].map(|i| corner[i] as f64 + at[i]));
        let on = |v: f64, n: usize| v > -0.5 && v < n as f64 - 0.5;
        on(q[0], ny) && on(q[1], nx)
    };
    let last = (TILE - 1) as f64;
    let corners = [[0.0, 0.0], [0.0, last], [last, 0.0], [last, last]];
    if corners.into_iter().all(on) {
        return;
    }
    for at in (0..TILE * TILE).map(|i| [i / TILE, i % TILE]) {
        if !on(at.map(|v| v as f64)) {
            f(at.map(|v| v as f32));
        }
    }
}

/// Finds the pixels of an image that are on a tile, and calls `none` with the places of
/// those without a value.
fn collect(
    from: &Earlier,
    origin: [f32; 2],
    samples: &mut Vec<Sample>,
    mut none: impl FnMut([f32; 2]),
) {
    let size = (TILE + 2 * MARGIN) as f64;
    let (ny, nx) = from.image.dim();
    let ends = [[0.0, 0.0], [0.0, size], [size, 0.0], [size, size]];
    let ends = ends.map(|e| from.back.at([0, 1].map(|i| f64::from(origin[i]) + e[i])));
    if !ends.iter().flatten().all(|v| v.is_finite()) {
        return;
    }
    let span = |i: usize, n: usize| {
        let low = ends.iter().map(|e| e[i]).fold(f64::MAX, f64::min) - 1.0;
        let high = ends.iter().map(|e| e[i]).fold(f64::MIN, f64::max) + 2.0;
        let clamp = |v: f64| v.clamp(0.0, n as f64) as usize;
        clamp(low)..clamp(high)
    };
    let (rows, columns) = (span(0, ny), span(1, nx));
    let part = from.variance.slice(s![rows.clone(), columns.clone()]);
    let mut values: Vec<f32> = part.iter().step_by(37).copied().collect();
    values.retain(|v| v.is_finite() && *v > 0.0);
    if values.is_empty() {
        return;
    }
    let k = values.len() / 2;
    let weight = 1.0 / *values.select_nth_unstable_by(k, f32::total_cmp).1;
    let last = (SIDE - 4) as f32;
    for y in rows {
        let (image, variance) = (from.image.row(y), from.variance.row(y));
        positions(from, y, columns.clone(), |x, at| {
            let g = [0, 1].map(|i| (at[i] - origin[i]) * FINE as f32);
            if !image[x].is_finite() {
                none([0, 1].map(|i| at[i] - origin[i] - MARGIN as f32));
            } else if g.iter().all(|g| *g >= 0.0 && *g <= last) {
                samples.push(Sample {
                    node: node(g[0] as usize, g[1] as usize),
                    part: g.map(f32::fract),
                    value: image[x],
                    variance: variance[x],
                    weight,
                });
            }
        });
    }
}

impl Sample {
    /// Where it is on the pixels of the tile.
    fn at(&self) -> [f32; 2] {
        let node = [self.node / STRIDE, self.node % STRIDE];
        [0, 1].map(|i| ((node[i] - PAD) as f32 + self.part[i]) / FINE as f32 - MARGIN as f32)
    }

    fn light(&self, c: &[f32]) -> f32 {
        let (wy, wx) = (spline(self.part[0]), spline(self.part[1]));
        let row = |j: usize| -> f32 {
            let c = &c[self.node + j * STRIDE..][..4];
            c.iter().zip(&wx).map(|(c, w)| c * w).sum()
        };
        (0..4).map(|j| wy[j] * row(j)).sum()
    }

    /// Spreads its value over the nodes around.
    fn count(&self, out: &mut [f32]) {
        let (wy, wx) = (spline(self.part[0]), spline(self.part[1]));
        for (j, wy) in wy.iter().enumerate() {
            let out = &mut out[self.node + j * STRIDE..][..4];
            out.iter_mut()
                .zip(&wx)
                .for_each(|(out, wx)| *out += self.value * wy * wx);
        }
    }
}

impl Squares {
    fn new() -> Squares {
        Squares {
            pairs: vec![0.0; NEAR.len() * NODES],
            target: vec![0.0; NODES],
            count: vec![0.0; NODES],
        }
    }

    fn clear(&mut self) {
        self.pairs.fill(0.0);
        self.target.fill(0.0);
        self.count.fill(0.0);
    }

    /// Adds a sample this many times, writing contiguous `(dy, dx)` offset slices.
    fn add(&mut self, s: &Sample, times: f32) {
        let (wy, wx) = (spline(s.part[0]), spline(s.part[1]));
        let (row0, col0) = (s.node / STRIDE, s.node % STRIDE);
        let tw = times * s.weight;
        let tv = tw * s.value;

        for (j, &wyj) in wy.iter().enumerate() {
            let c_row = times * wyj;
            let t_row = tv * wyj;
            let base = s.node + j * STRIDE;
            let cnt = &mut self.count[base..base + 4];
            let tgt = &mut self.target[base..base + 4];
            for k in 0..4 {
                cnt[k] += c_row * wx[k];
                tgt[k] += t_row * wx[k];
            }
        }

        // Group horizontal products by dx = l - k so pair updates are contiguous along x.
        let wx_d0 = [wx[0] * wx[0], wx[1] * wx[1], wx[2] * wx[2], wx[3] * wx[3]];
        let wx_d1 = [wx[0] * wx[1], wx[1] * wx[2], wx[2] * wx[3]];
        let wx_d2 = [wx[0] * wx[2], wx[1] * wx[3]];
        let wx_d3 = wx[0] * wx[3];

        for j in 0..4 {
            let row_base = (row0 + j) * NEAR.len() * STRIDE + col0;
            // Same row (dy = 0): offsets 0, 1, 2, 3 (dx = 0, 1, 2, 3).
            let w0 = tw * wy[j] * wy[j];
            {
                let p0 = &mut self.pairs[row_base..row_base + 4];
                for k in 0..4 {
                    p0[k] += w0 * wx_d0[k];
                }
                let p1 = &mut self.pairs[row_base + STRIDE..row_base + STRIDE + 3];
                for k in 0..3 {
                    p1[k] += w0 * wx_d1[k];
                }
                let p2 = &mut self.pairs[row_base + 2 * STRIDE..row_base + 2 * STRIDE + 2];
                p2[0] += w0 * wx_d2[0];
                p2[1] += w0 * wx_d2[1];
                self.pairs[row_base + 3 * STRIDE] += w0 * wx_d3;
            }
            // Subsequent rows (dy = 1..4-j): offset = dy * ROW + dx = dy * 7 + (l - k).
            for dy in 1..4 - j {
                let w = tw * wy[j] * wy[j + dy];
                let off_c = row_base + dy * ROW * STRIDE; // dx = 0
                // dx = -3: k = 3, l = 0
                self.pairs[off_c - 3 * STRIDE + 3] += w * wx_d3;
                // dx = -2: k = 2, 3; l = 0, 1
                let pm2 = &mut self.pairs[off_c - 2 * STRIDE + 2..off_c - 2 * STRIDE + 4];
                pm2[0] += w * wx_d2[0];
                pm2[1] += w * wx_d2[1];
                // dx = -1: k = 1, 2, 3; l = 0, 1, 2
                let pm1 = &mut self.pairs[off_c - STRIDE + 1..off_c - STRIDE + 4];
                for k in 0..3 {
                    pm1[k] += w * wx_d1[k];
                }
                // dx = 0: k = 0, 1, 2, 3
                let p0 = &mut self.pairs[off_c..off_c + 4];
                for k in 0..4 {
                    p0[k] += w * wx_d0[k];
                }
                // dx = +1: k = 0, 1, 2; l = 1, 2, 3
                let pp1 = &mut self.pairs[off_c + STRIDE..off_c + STRIDE + 3];
                for k in 0..3 {
                    pp1[k] += w * wx_d1[k];
                }
                // dx = +2: k = 0, 1; l = 2, 3
                let pp2 = &mut self.pairs[off_c + 2 * STRIDE..off_c + 2 * STRIDE + 2];
                pp2[0] += w * wx_d2[0];
                pp2[1] += w * wx_d2[1];
                // dx = +3: k = 0, l = 3
                self.pairs[off_c + 3 * STRIDE] += w * wx_d3;
            }
        }
    }

    #[inline(always)]
    fn times(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        for y in PAD..PAD + SIDE {
            let here_base = y * STRIDE + PAD;
            let here: [f32; SIDE] = *x[here_base..].first_chunk::<SIDE>().expect("a row");
            let mut sum = [0.0f32; SIDE];
            // Diagonal (k = 0) updates only this row.
            {
                let pairs = &self.pairs[(y * NEAR.len()) * STRIDE + PAD..][..SIDE];
                for i in 0..SIDE {
                    sum[i] = pairs[i] * here[i];
                }
            }
            // Off-diagonals accumulate both symmetric directions from a single load of `pairs`.
            for (k, (rows, columns)) in NEAR.into_iter().enumerate().skip(1) {
                let pairs = &self.pairs[(y * NEAR.len() + k) * STRIDE + PAD..][..SIDE];
                let there = ((y + rows) * STRIDE + PAD).wrapping_add_signed(columns);
                let x_row = &x[there..][..SIDE];
                let out_row = &mut out[there..][..SIDE];
                for i in 0..SIDE {
                    let p = pairs[i];
                    sum[i] += p * x_row[i];
                    out_row[i] += p * here[i];
                }
            }
            let out_here = &mut out[here_base..][..SIDE];
            for i in 0..SIDE {
                out_here[i] += sum[i];
            }
        }
    }

    /// The coefficients of the least sum. They start from what `c` has, the likeness
    /// times `u`.
    fn least(
        &self,
        c: &mut [f32],
        u: &mut [f32],
        scratch: CgScratch<'_>,
        likeness: &Likeness,
        hold: f32,
    ) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            fn wide(
                of: &Squares,
                c: &mut [f32],
                u: &mut [f32],
                scratch: CgScratch<'_>,
                likeness: &Likeness,
                hold: f32,
            ) {
                of.descend(c, u, scratch, likeness, hold);
            }
            // SAFETY: the processor has these instructions.
            return unsafe { wide(self, c, u, scratch, likeness, hold) };
        }
        self.descend(c, u, scratch, likeness, hold);
    }

    /// By conjugate gradients in steps that look like the sky.
    #[inline(always)]
    fn descend(
        &self,
        c: &mut [f32],
        u: &mut [f32],
        scratch: CgScratch<'_>,
        likeness: &Likeness,
        hold: f32,
    ) {
        let CgScratch { ap, r, z, p, q } = scratch;
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            let parts = a.chunks(256).zip(b.chunks(256));
            let sum = |(a, b): (&[f32], &[f32])| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            parts.map(|part| f64::from(sum(part))).sum()
        };
        self.times(c, ap);
        for i in 0..NODES {
            let api = ap[i] + hold * u[i];
            ap[i] = api;
            r[i] = self.target[i] - api;
        }
        z.fill(0.0);
        likeness.times(r, z);
        // `p` is the likeness times `q`.
        p.copy_from_slice(z);
        q.copy_from_slice(r);
        let mut size = dot(r, z);
        let small = 1e-8 * size;
        for _ in 0..ITERATIONS {
            if size <= small {
                break;
            }
            self.times(p, ap);
            let mut pap = 0.0f64;
            for ((ap_c, q_c), p_c) in ap.chunks_mut(256).zip(q.chunks(256)).zip(p.chunks(256)) {
                let mut acc = 0.0f32;
                for i in 0..ap_c.len() {
                    let api = ap_c[i] + hold * q_c[i];
                    ap_c[i] = api;
                    acc += p_c[i] * api;
                }
                pap += f64::from(acc);
            }
            let step = (size / pap) as f32;
            let neg_step = -step;
            for i in 0..NODES {
                c[i] += step * p[i];
                u[i] += step * q[i];
                r[i] += neg_step * ap[i];
            }
            likeness.times(r, z);
            let next = dot(r, z);
            let part = (next / size) as f32;
            for i in 0..NODES {
                p[i] = z[i] + part * p[i];
                q[i] = r[i] + part * q[i];
            }
            size = next;
        }
    }
}

/// How alike the light of nodes is, by the rows or columns between them, when the sky is
/// points of light behind a PSF. It is that of the rows times that of the columns.
pub struct Likeness([f32; 2 * REACH + 1]);

const REACH: usize = 7;

impl Likeness {
    /// `psf` gives the light at each pixel of a source this far from the centre of its
    /// pixel, on a square with that pixel in the middle.
    pub fn new(psf: impl Fn([f64; 2]) -> Array2<f64>) -> Likeness {
        const WIDTH: f64 = 3.0;
        let part = |i: usize| i as f64 / FINE as f64;
        let side = FINE * psf([0.0; 2]).nrows();
        let mut fine = Array2::<f64>::zeros((side, side));
        for i in 0..FINE {
            for j in 0..FINE {
                // A source before the centre shows what is after it.
                for ((y, x), v) in psf([-part(i), -part(j)]).indexed_iter() {
                    fine[[FINE * y + i, FINE * x + j]] = *v;
                }
            }
        }
        let sum = |d: usize| -> f64 {
            let along = |a: ndarray::ArrayView2<f64>, b: ndarray::ArrayView2<f64>| -> f64 {
                a.iter().zip(&b).map(|(a, b)| a * b).sum()
            };
            along(fine.slice(s![d.., ..]), fine.slice(s![..side - d, ..]))
                + along(fine.slice(s![.., d..]), fine.slice(s![.., ..side - d]))
        };
        let all = sum(0);
        Likeness(std::array::from_fn(|i| {
            let d = i.abs_diff(REACH);
            // Ends smoothly.
            let end = (-0.5 * (d as f64 / WIDTH).powi(2)).exp();
            (sum(d) / all * end) as f32
        }))
    }

    #[inline(always)]
    fn times(&self, x: &[f32], out: &mut [f32]) {
        // Symmetric 15-tap separable convolution applied row by row.
        let t0 = self.0[REACH];
        let t1 = self.0[REACH + 1];
        let t2 = self.0[REACH + 2];
        let t3 = self.0[REACH + 3];
        let t4 = self.0[REACH + 4];
        let t5 = self.0[REACH + 5];
        let t6 = self.0[REACH + 6];
        let t7 = self.0[REACH + 7];
        let mut buf = [0.0f32; SIDE + 2 * REACH];
        for y in 0..SIDE {
            let cy = y + PAD;
            let r0 = &x[cy * STRIDE + PAD..][..SIDE];
            let rm1 = &x[(cy - 1) * STRIDE + PAD..][..SIDE];
            let rp1 = &x[(cy + 1) * STRIDE + PAD..][..SIDE];
            let rm2 = &x[(cy - 2) * STRIDE + PAD..][..SIDE];
            let rp2 = &x[(cy + 2) * STRIDE + PAD..][..SIDE];
            let rm3 = &x[(cy - 3) * STRIDE + PAD..][..SIDE];
            let rp3 = &x[(cy + 3) * STRIDE + PAD..][..SIDE];
            let rm4 = &x[(cy - 4) * STRIDE + PAD..][..SIDE];
            let rp4 = &x[(cy + 4) * STRIDE + PAD..][..SIDE];
            let rm5 = &x[(cy - 5) * STRIDE + PAD..][..SIDE];
            let rp5 = &x[(cy + 5) * STRIDE + PAD..][..SIDE];
            let rm6 = &x[(cy - 6) * STRIDE + PAD..][..SIDE];
            let rp6 = &x[(cy + 6) * STRIDE + PAD..][..SIDE];
            let rm7 = &x[(cy - 7) * STRIDE + PAD..][..SIDE];
            let rp7 = &x[(cy + 7) * STRIDE + PAD..][..SIDE];
            let mid = &mut buf[REACH..REACH + SIDE];
            for i in 0..SIDE {
                mid[i] = t0 * r0[i]
                    + t1 * (rm1[i] + rp1[i])
                    + t2 * (rm2[i] + rp2[i])
                    + t3 * (rm3[i] + rp3[i])
                    + t4 * (rm4[i] + rp4[i])
                    + t5 * (rm5[i] + rp5[i])
                    + t6 * (rm6[i] + rp6[i])
                    + t7 * (rm7[i] + rp7[i]);
            }
            let out_row = &mut out[cy * STRIDE + PAD..][..SIDE];
            for (i, dst) in out_row.iter_mut().enumerate() {
                let c = i + REACH;
                *dst = t0 * buf[c]
                    + t1 * (buf[c - 1] + buf[c + 1])
                    + t2 * (buf[c - 2] + buf[c + 2])
                    + t3 * (buf[c - 3] + buf[c + 3])
                    + t4 * (buf[c - 4] + buf[c + 4])
                    + t5 * (buf[c - 5] + buf[c + 5])
                    + t6 * (buf[c - 6] + buf[c + 6])
                    + t7 * (buf[c - 7] + buf[c + 7]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squares_times_and_likeness_match_direct_sums() {
        let mut sq = Squares::new();
        let samples = [
            Sample {
                node: node(10, 12),
                part: [0.3, 0.7],
                value: 12.5,
                variance: 4.0,
                weight: 0.25,
            },
            Sample {
                node: node(11, 13),
                part: [0.8, 0.2],
                value: -3.0,
                variance: 2.0,
                weight: 0.5,
            },
        ];
        for s in &samples {
            sq.add(s, 1.0);
        }
        let mut x = vec![0.0f32; NODES];
        for y in 0..SIDE {
            for col in 0..SIDE {
                x[node(y, col)] = ((y * 13 + col * 7) % 29) as f32 * 0.1 - 1.0;
            }
        }
        let mut got = vec![0.0f32; NODES];
        sq.times(&x, &mut got);
        // Check `x^T A x == sum_s w_s * (s.light(x))^2`.
        let quad: f64 = x
            .iter()
            .zip(&got)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let expected: f64 = samples
            .iter()
            .map(|s| f64::from(s.weight) * f64::from(s.light(&x)).powi(2))
            .sum();
        assert!((quad - expected).abs() < 1e-5 * expected.abs().max(1.0));

        // Check `Likeness::times` is symmetric: `x^T L y == y^T L x`.
        let mut taps = [0.0f32; 2 * REACH + 1];
        for d in 0..=REACH {
            let v = (-(d as f32 * 0.4).powi(2)).exp();
            taps[REACH + d] = v;
            taps[REACH - d] = v;
        }
        let likeness = Likeness(taps);
        let mut y_vec = vec![0.0f32; NODES];
        for r in 0..SIDE {
            for col in 0..SIDE {
                y_vec[node(r, col)] = ((r * 5 + col * 11) % 23) as f32 * 0.1 - 0.8;
            }
        }
        let (mut lx, mut ly) = (vec![0.0f32; NODES], vec![0.0f32; NODES]);
        likeness.times(&x, &mut lx);
        likeness.times(&y_vec, &mut ly);
        let a: f64 = y_vec
            .iter()
            .zip(&lx)
            .map(|(u, v)| f64::from(*u) * f64::from(*v))
            .sum();
        let b: f64 = x
            .iter()
            .zip(&ly)
            .map(|(u, v)| f64::from(*u) * f64::from(*v))
            .sum();
        assert!((a - b).abs() < 1e-4 * a.abs().max(1.0));
    }

    const WIDTH: f64 = 0.45;

    /// The part of a star's light in a pixel this far from it.
    fn star(at: [f64; 2]) -> f64 {
        // An error function by its integral.
        let part = |d: f64| {
            let steps = 20;
            let sum = (0..steps).map(|i| {
                let v = d - 0.5 + (i as f64 + 0.5) / steps as f64;
                (-0.5 * (v / WIDTH).powi(2)).exp()
            });
            sum.sum::<f64>() / steps as f64 / (WIDTH * std::f64::consts::TAU.sqrt())
        };
        part(at[0]) * part(at[1])
    }

    fn sky(shape: (usize, usize), shift: [f64; 2], stars: &[[f64; 3]]) -> Array2<f32> {
        Array2::from_shape_fn(shape, |(y, x)| {
            let light = stars.iter().map(|[a, b, flux]| {
                let d = [y as f64 - a - shift[0], x as f64 - b - shift[1]];
                if d[0].abs() < 6.0 && d[1].abs() < 6.0 {
                    flux * star(d)
                } else {
                    0.0
                }
            });
            light.sum::<f64>() as f32
        })
    }

    const SHAPE: (usize, usize) = (90, 90);

    fn likeness() -> Likeness {
        Likeness::new(|offset| {
            Array2::from_shape_fn((17, 17), |(y, x)| {
                star([y as f64 - 8.0 - offset[0], x as f64 - 8.0 - offset[1]])
            })
        })
    }

    /// The sky of images with these shifts, next to a level, and the true one.
    fn found(shifts: &[[f64; 2]], level: f32) -> (Scene, Array2<f32>) {
        let shape = SHAPE;
        let stars: Vec<[f64; 3]> = (0..25)
            .map(|i| {
                [
                    10.13 + 14.37 * (i / 5) as f64,
                    11.4 + 14.21 * (i % 5) as f64,
                    1000.0,
                ]
            })
            .collect();
        let mut images: Vec<Earlier> = shifts
            .iter()
            .map(|&s| Earlier {
                image: sky(shape, s, &stars) - level,
                variance: Array2::from_elem(shape, 1.0),
                there: Mapping::new(shape, |at| Some([at[0] - s[0], at[1] - s[1]])),
                back: Mapping::new(shape, |at| Some([at[0] + s[0], at[1] + s[1]])),
            })
            .collect();
        let scene = Scene::new(shape, &mut images, &likeness(), None);
        (scene, sky(shape, [0.0; 2], &stars) - level)
    }

    /// The light in the scene at a source that the new image and only one of two older ones have.
    fn left_of_a_new_source(is_judged: bool) -> f32 {
        let old: Vec<[f64; 3]> = vec![[20.0, 20.0, 1000.0], [70.0, 65.0, 1000.0]];
        let new = [old.clone(), vec![[45.0, 45.0, 1000.0]]].concat();
        let still = || Mapping::new(SHAPE, Some);
        let mut images: Vec<Earlier> = [&old, &new]
            .map(|stars| Earlier {
                image: sky(SHAPE, [0.0; 2], stars),
                variance: Array2::from_elem(SHAPE, 1.0),
                there: still(),
                back: still(),
            })
            .into();
        let new = sky(SHAPE, [0.0; 2], &new);
        let judge = is_judged.then_some(new.view());
        let scene = Scene::new(SHAPE, &mut images, &likeness(), judge);
        scene.light[[90, 90]] / new[[45, 45]]
    }

    #[test]
    fn a_source_in_one_of_two_images_stays_out_of_the_scene_unless_the_new_one_decides() {
        assert!(left_of_a_new_source(false).abs() < 0.02);
        assert!(left_of_a_new_source(true) > 0.9);
    }

    fn worst(shifts: &[[f64; 2]]) -> f32 {
        let (scene, truth) = found(shifts, 0.0);
        let peak = truth.iter().copied().fold(0.0, f32::max);
        let errors = truth.indexed_iter().map(|((y, x), v)| {
            let inside = (8..82).contains(&y) && (8..82).contains(&x);
            if inside {
                (scene.light[[2 * y, 2 * x]] - v).abs() / peak
            } else {
                0.0
            }
        });
        errors.fold(0.0, f32::max)
    }

    #[test]
    fn dithered_images_tell_the_sky_between_their_pixels() {
        let shifts = [[0.3, 0.1], [0.62, 0.4], [0.17, 0.83], [0.9, 0.55]];
        let four = worst(&shifts);
        assert!(four < 0.05, "{four}");
        assert!(worst(&shifts[..1]) > 2.0 * four);
    }

    #[test]
    fn a_turned_image_that_is_left_out_has_no_pixel_left() {
        let turned = |sign: f64| {
            let (s, c) = (sign * 0.6_f64).sin_cos();
            Mapping::new((TILE, TILE), move |[y, x]| {
                Some([c * y - s * x, s * y + c * x])
            })
        };
        let image = Earlier {
            image: Array2::zeros((TILE, TILE)),
            variance: Array2::zeros((TILE, TILE)),
            there: turned(-1.0),
            back: turned(1.0),
        };
        let mut holes = Array2::zeros((TILE, TILE));
        let side = TILE as i32;
        for (y, x) in (-side..2 * side).flat_map(|y| (-side..2 * side).map(move |x| (y, x))) {
            let at = image.there.at([y.into(), x.into()]).map(|v| v as f32);
            left_out(&mut holes, &image, [0, 0], at, 3);
        }
        assert!(holes.iter().all(|v| *v == 1 << 3));
    }

    #[test]
    fn places_darker_than_the_level_of_the_sky_are_kept() {
        let shifts = [[0.3, 0.1], [0.62, 0.4], [0.17, 0.83], [0.9, 0.55]];
        let (scene, truth) = found(&shifts, 200.0);
        for y in 8..82 {
            for x in 8..82 {
                assert!(scene.depth[[y, x]] > 3.0, "{y} {x}");
                let error = scene.light[[2 * y, 2 * x]] - truth[[y, x]];
                assert!(error.abs() < 20.0, "{y} {x} {error}");
            }
        }
    }
}
