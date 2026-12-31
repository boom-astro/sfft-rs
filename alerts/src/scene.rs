//! The sky as earlier images show it, on a grid finer than their pixels.
//!
//! Roman's pixels are too large for its PSF, so an image cannot be moved by a part of a
//! pixel without errors that look like new sources. Images with different places of the
//! pixels on the sky together tell what is in between.

use ndarray::{Array2, ArrayView2, Zip, s};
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
        let tiles = (shape.0.div_ceil(TILE), shape.1.div_ceil(TILE));
        let images = &*images;
        let solved: Vec<Tile> = (0..tiles.0 * tiles.1)
            .into_par_iter()
            .map(|i| {
                Tile::solve(
                    [i / tiles.1 * TILE, i % tiles.1 * TILE],
                    images,
                    likeness,
                    dark,
                )
            })
            .collect();
        let mut scene = Scene {
            light: Array2::from_elem((FINE * shape.0, FINE * shape.1), f32::NAN),
            weight: Array2::zeros(shape),
            depth: Array2::zeros(shape),
            misfit: Array2::zeros(shape),
            holes: Array2::zeros(shape),
        };
        for (i, tile) in solved.iter().enumerate() {
            let (y, x) = (i / tiles.1 * TILE, i % tiles.1 * TILE);
            let (h, w) = (TILE.min(shape.0 - y), TILE.min(shape.1 - x));
            let fine = s![FINE * y..FINE * (y + h), FINE * x..FINE * (x + w)];
            let part = tile.light.slice(s![..FINE * h, ..FINE * w]);
            scene.light.slice_mut(fine).assign(&part);
            let coarse = s![y..y + h, x..x + w];
            let part = tile.weight.slice(s![..h, ..w]);
            scene.weight.slice_mut(coarse).assign(&part);
            let part = tile.depth.slice(s![..h, ..w]);
            scene.depth.slice_mut(coarse).assign(&part);
            let part = tile.misfit.slice(s![..h, ..w]);
            scene.misfit.slice_mut(coarse).assign(&part);
            let part = tile.holes.slice(s![..h, ..w]);
            scene.holes.slice_mut(coarse).assign(&part);
        }
        scene
    }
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

struct Tile {
    light: Array2<f32>,
    weight: Array2<f32>,
    depth: Array2<f32>,
    misfit: Array2<f32>,
    holes: Array2<u32>,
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

impl Tile {
    fn solve(corner: [usize; 2], images: &[Earlier], likeness: &Likeness, dark: f32) -> Tile {
        let mut tile = Tile {
            light: Array2::from_elem((FINE * TILE, FINE * TILE), f32::NAN),
            weight: Array2::zeros((TILE, TILE)),
            depth: Array2::zeros((TILE, TILE)),
            misfit: Array2::zeros((TILE, TILE)),
            holes: Array2::zeros((TILE, TILE)),
        };
        let origin = corner.map(|v| v as f32 - MARGIN as f32);
        let mut samples = Vec::new();
        let mut ends = Vec::new();
        for (i, image) in images.iter().enumerate() {
            collect(image, origin, &mut samples, |at| {
                left_out(&mut tile.holes, image, corner, at, i)
            });
            beyond(image, corner, |at| hole(&mut tile.holes, at, i));
            ends.push(samples.len());
        }
        let Some(typical) = samples.iter().map(|s| s.weight).reduce(f32::max) else {
            return tile;
        };
        let mut squares = Squares::new();
        samples.iter().for_each(|s| squares.add(s, 1.0));
        let (mut c, mut u) = (vec![0.0; NODES], vec![0.0; NODES]);
        squares.least(&mut c, &mut u, likeness, HOLD * typical);
        let far = |s: &Sample| {
            let light = s.light(&c);
            let error = s.variance + (INEXACT * (light - dark)).powi(2);
            (s.value - light).powi(2) > CLIP * CLIP * error
        };
        for (k, sample) in samples.iter().enumerate().filter(|(_, s)| far(s)) {
            let i = ends.partition_point(|end| *end <= k);
            left_out(&mut tile.holes, &images[i], corner, sample.at(), i);
        }
        let (out, mut samples): (Vec<Sample>, Vec<Sample>) = samples.into_iter().partition(far);
        if !out.is_empty() {
            out.iter().for_each(|s| squares.add(s, -1.0));
            squares.least(&mut c, &mut u, likeness, HOLD * typical);
        }
        let first = FINE * MARGIN + 1;
        for ((y, x), out) in tile.light.indexed_iter_mut() {
            // The spline at its nodes.
            const W: [f32; 3] = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
            let row = |g: usize| (0..3).map(|k| W[k] * c[g + k]).sum::<f32>();
            let row = |j: usize| W[j] * row(node(first + y + j - 1, first + x - 1));
            *out = (0..3).map(row).sum();
        }
        // Each pixel of an image spreads its weight over the fine cells of a pixel.
        let around = |of: &[f32], y: usize, x: usize| -> f32 {
            let g = node(first + FINE * y, first + FINE * x);
            let around = [0, 1, STRIDE, STRIDE + 1].map(|d| of[g + d] + of[g - d]);
            around.iter().sum::<f32>() / 8.0 * (FINE * FINE) as f32
        };
        let depth = std::mem::replace(&mut squares.count, vec![0.0; NODES]);
        for s in &mut samples {
            s.value = (s.value - s.light(&c)).powi(2) / s.variance;
            s.count(&mut squares.count);
        }
        for ((y, x), out) in tile.depth.indexed_iter_mut() {
            *out = around(&depth, y, x);
            tile.weight[[y, x]] = *out * typical;
            tile.misfit[[y, x]] = around(&squares.count, y, x) / out.max(0.1);
        }
        tile
    }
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

    /// Adds a sample this many times.
    fn add(&mut self, s: &Sample, times: f32) {
        let (wy, wx) = (spline(s.part[0]), spline(s.part[1]));
        for j in 0..4 {
            for k in 0..4 {
                let here = s.node + j * STRIDE + k;
                let part = times * wy[j] * wx[k];
                self.count[here] += part;
                let part = part * s.weight;
                self.target[here] += part * s.value;
                let (row, column) = (here / STRIDE, here % STRIDE);
                let pairs = &mut self.pairs[row * NEAR.len() * STRIDE + column..];
                // Each pair of a row counts once.
                for l in k..4 {
                    pairs[(l - k) * STRIDE] += part * wy[j] * wx[l];
                }
                for (i, wy) in wy[j + 1..].iter().enumerate() {
                    for (l, wx) in wx.iter().enumerate() {
                        pairs[((i + 1) * ROW + l - k) * STRIDE] += part * wy * wx;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn times(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        for y in PAD..PAD + SIDE {
            let row = |of: &[f32], at: usize| *of[at..].first_chunk::<SIDE>().expect("a row");
            let here = row(x, y * STRIDE + PAD);
            let mut sum = [0.0; SIDE];
            for (k, (rows, columns)) in NEAR.into_iter().enumerate() {
                let pairs = &self.pairs[(y * NEAR.len() + k) * STRIDE + PAD..][..SIDE];
                let there = ((y + rows) * STRIDE + PAD).wrapping_add_signed(columns);
                let (x, out) = (&x[there..][..SIDE], &mut out[there..][..SIDE]);
                for i in 0..SIDE {
                    sum[i] += pairs[i] * x[i];
                }
                if k != 0 {
                    for i in 0..SIDE {
                        out[i] += pairs[i] * here[i];
                    }
                }
            }
            let out = &mut out[y * STRIDE + PAD..][..SIDE];
            out.iter_mut().zip(&sum).for_each(|(out, sum)| *out += sum);
        }
    }

    /// The coefficients of the least sum. They start from what `c` has, the likeness
    /// times `u`.
    fn least(&self, c: &mut [f32], u: &mut [f32], likeness: &Likeness, hold: f32) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn wide(of: &Squares, c: &mut [f32], u: &mut [f32], likeness: &Likeness, hold: f32) {
                of.descend(c, u, likeness, hold);
            }
            // SAFETY: the processor has these instructions.
            return unsafe { wide(self, c, u, likeness, hold) };
        }
        self.descend(c, u, likeness, hold);
    }

    /// By conjugate gradients in steps that look like the sky.
    #[inline(always)]
    fn descend(&self, c: &mut [f32], u: &mut [f32], likeness: &Likeness, hold: f32) {
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            let parts = a.chunks(256).zip(b.chunks(256));
            let sum = |(a, b): (&[f32], &[f32])| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            parts.map(|part| f64::from(sum(part))).sum()
        };
        let add = |a: &mut [f32], step: f32, b: &[f32]| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += step * b);
        };
        let mut ap = vec![0.0; NODES];
        self.times(c, &mut ap);
        add(&mut ap, hold, u);
        let mut r = self.target.clone();
        add(&mut r, -1.0, &ap);
        let mut z = vec![0.0; NODES];
        likeness.times(&r, &mut z);
        // `p` is the likeness times `q`.
        let (mut p, mut q) = (z.clone(), r.clone());
        let mut size = dot(&r, &z);
        let small = 1e-8 * size;
        for _ in 0..ITERATIONS {
            if size <= small {
                break;
            }
            self.times(&p, &mut ap);
            add(&mut ap, hold, &q);
            let step = (size / dot(&p, &ap)) as f32;
            add(c, step, &p);
            add(u, step, &q);
            add(&mut r, -step, &ap);
            likeness.times(&r, &mut z);
            let next = dot(&r, &z);
            let part = (next / size) as f32;
            for ((p, z), (q, r)) in p.iter_mut().zip(&z).zip(q.iter_mut().zip(&r)) {
                *p = z + part * *p;
                *q = r + part * *q;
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
        let mut rows = vec![0.0; NODES];
        for y in 0..SIDE {
            let out = &mut rows[node(y, 0)..node(y, SIDE)];
            for (i, tap) in self.0.iter().enumerate() {
                let x = &x[(y + PAD + i - REACH) * STRIDE + PAD..][..SIDE];
                out.iter_mut().zip(x).for_each(|(out, x)| *out += tap * x);
            }
        }
        out.fill(0.0);
        for y in 0..SIDE {
            let out = &mut out[node(y, 0)..node(y, SIDE)];
            for (i, tap) in self.0.iter().enumerate() {
                let x = &rows[node(y, 0) + i - REACH..][..SIDE];
                out.iter_mut().zip(x).for_each(|(out, x)| *out += tap * x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let judge = Some(new.view()).filter(|_| is_judged);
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
