//! The sky as earlier images show it, on a grid finer than their pixels.
//!
//! Roman's pixels are too large for its PSF, so an image cannot be moved by a part of a
//! pixel without errors that look like new sources. Images with different places of the
//! pixels on the sky together tell what is in between.

use ndarray::{Array2, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use skydiff::Mapping;
use skydiff::cuda::{Gpu, SceneOutput, SceneParams, SceneSample, SceneTile};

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
/// The most images that the bits of `Scene::holes` can tell apart.
pub const MOST_IMAGES: usize = 32;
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
    /// The pixels that count by their own variance; the others all count the same, as their
    /// errors follow their light.
    pub struck: Option<Array2<bool>>,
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
        let mut gpu = gpu_device().and_then(|d| Gpu::new(d).ok());
        Scene::build(shape, images, likeness, judge, gpu.as_mut())
    }

    fn build(
        shape: (usize, usize),
        images: &mut [Earlier],
        likeness: &Likeness,
        judge: Option<ArrayView2<f32>>,
        gpu: Option<&mut Gpu>,
    ) -> Scene {
        let dark = dark(images);
        clean(shape, images, dark, judge);
        let images = &*images;
        let mut light_buf = vec![0.0f32; (FINE * shape.0) * (FINE * shape.1)];
        light_buf
            .par_chunks_mut(4096)
            .for_each(|c| c.fill(f32::NAN));
        let mut scene = Scene {
            light: Array2::from_shape_vec((FINE * shape.0, FINE * shape.1), light_buf)
                .expect("light buffer matches shape"),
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
        let done = match gpu {
            Some(gpu) => solve_tiles_gpu(gpu, &mut tiles, images, likeness, dark),
            None => 0,
        };
        if done < tiles.len() {
            tiles
                .into_par_iter()
                .skip(done)
                .for_each_init(TileWork::new, |work, (corner, out)| {
                    work.solve(corner, images, likeness, dark, out);
                });
        }
        scene
    }
}

/// Number of tiles solved per GPU batch (128 tiles ≈ 512 MB VRAM, 2,048 CG blocks).
const GPU_BATCH: usize = 128;
const ROW_BUCKETS: usize = SIDE - 3;
const LIGHT_TILE: usize = (FINE * TILE) * (FINE * TILE);
const PIX_TILE: usize = TILE * TILE;

/// Returns the GPU device index to use, or `None` if disabled via `SKYDIFF_DEVICE=cpu` or unavailable.
fn gpu_device() -> Option<usize> {
    let count = skydiff::cuda::device_count();
    if count == 0 {
        return None;
    }
    match std::env::var("SKYDIFF_DEVICE") {
        Ok(v) if v.eq_ignore_ascii_case("cpu") => None,
        Ok(v) => match v.parse::<usize>() {
            Ok(idx) if idx < count => Some(idx),
            _ => Some(0),
        },
        Err(_) => Some(0),
    }
}

struct PreparedTile {
    samples: Vec<Sample>,
    ends: Vec<usize>,
    holes: Array2<u32>,
    row_offsets: [i32; ROW_BUCKETS + 1],
    typical: Option<f32>,
}

const ZERO_SCENE_SAMPLE: SceneSample = SceneSample {
    y: 0,
    x: 0,
    img_idx: 0,
    pad: 0,
    part_y: 0.0,
    part_x: 0.0,
    value: 0.0,
    variance: 0.0,
    weight: 0.0,
    share: 0.0,
};

#[derive(Default)]
struct GpuBatchBuf {
    prepared: Vec<PreparedTile>,
    all_samples: Vec<SceneSample>,
    all_row_offsets: Vec<i32>,
    gpu_tiles: Vec<SceneTile>,
    slot_of: Vec<Option<usize>>,
}

/// Collects and row-buckets all tiles in a batch in parallel on CPU into reusable `buf`.
fn prepare_gpu_batch(
    chunk: &[([usize; 2], TileOut<'_>)],
    images: &[Earlier],
    buf: &mut GpuBatchBuf,
) {
    buf.prepared = chunk
        .par_iter()
        .map_init(Vec::<f32>::new, |weight_buf, (corner, _)| {
            let mut samples = Vec::new();
            let mut ends = Vec::with_capacity(images.len());
            let mut holes = Array2::zeros((TILE, TILE));
            let origin = corner.map(|v| v as f32 - MARGIN as f32);
            for (i, image) in images.iter().enumerate() {
                collect(image, origin, &mut samples, weight_buf, |at| {
                    left_out(&mut holes, image, *corner, at, i)
                });
                beyond(image, *corner, |at| hole(&mut holes, at, i));
                ends.push(samples.len());
            }
            let typical = samples.iter().map(|s| s.weight).reduce(f32::max);
            let mut row_offsets = [0i32; ROW_BUCKETS + 1];
            if typical.is_some() {
                let mut counts = [0i32; ROW_BUCKETS];
                for s in &samples {
                    counts[usize::from(s.y)] += 1;
                }
                for r in 0..ROW_BUCKETS {
                    row_offsets[r + 1] = row_offsets[r] + counts[r];
                }
            }
            PreparedTile {
                samples,
                ends,
                holes,
                row_offsets,
                typical,
            }
        })
        .collect();

    buf.all_row_offsets.clear();
    buf.gpu_tiles.clear();
    buf.slot_of.clear();
    let mut total_samples = 0usize;

    for (bi, prep) in buf.prepared.iter().enumerate() {
        if let Some(typical) = prep.typical {
            let (h, w) = chunk[bi].1.weight.dim();
            let sample_offset = total_samples as i32;
            let sample_count = prep.samples.len() as i32;
            total_samples += prep.samples.len();
            buf.all_row_offsets.extend_from_slice(&prep.row_offsets);
            buf.slot_of.push(Some(buf.gpu_tiles.len()));
            buf.gpu_tiles.push(SceneTile {
                sample_offset,
                sample_count,
                h: h as i32,
                w: w as i32,
                hold: HOLD * typical,
                typical,
            });
        } else {
            buf.slot_of.push(None);
        }
    }

    // Bucket-sort every active tile's samples directly into `all_samples` in parallel.
    buf.all_samples.resize(total_samples, ZERO_SCENE_SAMPLE);
    let mut active_dsts: Vec<(usize, &mut [SceneSample])> = Vec::with_capacity(buf.gpu_tiles.len());
    let mut rest = buf.all_samples.as_mut_slice();
    for (bi, prep) in buf.prepared.iter().enumerate() {
        if prep.typical.is_some() {
            let (dst, tail) = rest.split_at_mut(prep.samples.len());
            active_dsts.push((bi, dst));
            rest = tail;
        }
    }
    let prepared_ref = &buf.prepared;
    active_dsts.into_par_iter().for_each(|(bi, dst)| {
        let prep = &prepared_ref[bi];
        let mut cursor =
            std::array::from_fn::<usize, ROW_BUCKETS, _>(|r| prep.row_offsets[r] as usize);
        let mut img_idx = 0usize;
        for (k, s) in prep.samples.iter().enumerate() {
            while prep.ends[img_idx] <= k {
                img_idx += 1;
            }
            let r = usize::from(s.y);
            let pos = cursor[r];
            cursor[r] = pos + 1;
            dst[pos] = SceneSample {
                y: s.y as u8,
                x: s.x as u8,
                img_idx: img_idx as u8,
                pad: 0,
                part_y: s.part[0],
                part_x: s.part[1],
                value: s.value,
                variance: s.variance,
                weight: s.weight,
                share: s.share,
            };
        }
    });
}

/// Solves tiles on the GPU in double-buffered batches, overlapping CPU collection/bucketing of
/// batch `b + 1` with GPU execution of batch `b`. Returns how many tiles completed successfully.
fn solve_tiles_gpu(
    gpu: &mut Gpu,
    tiles: &mut [([usize; 2], TileOut<'_>)],
    images: &[Earlier],
    likeness: &Likeness,
    dark: f32,
) -> usize {
    if tiles.is_empty() {
        return 0;
    }
    let params = SceneParams {
        likeness: likeness.0,
        dark,
        clip: CLIP,
        inexact: INEXACT,
        iterations: ITERATIONS,
    };
    let mut cur = GpuBatchBuf::default();
    let mut next = GpuBatchBuf::default();
    let mut out_light: Vec<f32> = Vec::new();
    let mut out_depth: Vec<f32> = Vec::new();
    let mut out_weight: Vec<f32> = Vec::new();
    let mut out_misfit: Vec<f32> = Vec::new();
    let mut outlier_flags: Vec<u8> = Vec::new();

    let mut chunks: Vec<&mut [([usize; 2], TileOut<'_>)]> = tiles.chunks_mut(GPU_BATCH).collect();
    prepare_gpu_batch(chunks[0], images, &mut cur);

    let mut done = 0usize;
    let n_chunks = chunks.len();
    for b in 0..n_chunks {
        let (head, tail) = chunks.split_at_mut(b + 1);
        let chunk = &mut head[b];
        let next_chunk = tail.first().map(|c| &**c);

        let nt = cur.gpu_tiles.len();
        if nt > 0 {
            out_light.resize(nt * LIGHT_TILE, 0.0);
            out_depth.resize(nt * PIX_TILE, 0.0);
            out_weight.resize(nt * PIX_TILE, 0.0);
            out_misfit.resize(nt * PIX_TILE, 0.0);
            outlier_flags.resize(cur.all_samples.len(), 0);
        }

        let gpu_ok = std::thread::scope(|s| {
            let gpu_handle = s.spawn(|| -> bool {
                if nt == 0 {
                    return true;
                }
                let mut output = SceneOutput {
                    light: &mut out_light,
                    depth: &mut out_depth,
                    weight: &mut out_weight,
                    misfit: &mut out_misfit,
                    outlier_flags: &mut outlier_flags,
                };
                gpu.solve_scene_batch(
                    &cur.all_samples,
                    &cur.all_row_offsets,
                    &cur.gpu_tiles,
                    &params,
                    &mut output,
                )
                .is_ok()
            });
            if let Some(nc) = next_chunk {
                prepare_gpu_batch(nc, images, &mut next);
            }
            gpu_handle.join().unwrap_or(false)
        });
        if !gpu_ok {
            return done;
        }

        let out_light_ref = &out_light;
        let out_depth_ref = &out_depth;
        let out_weight_ref = &out_weight;
        let out_misfit_ref = &out_misfit;
        let outlier_flags_ref = &outlier_flags;
        let all_samples_ref = &cur.all_samples;
        let gpu_tiles_ref = &cur.gpu_tiles;
        let slot_of_ref = &cur.slot_of;

        chunk
            .par_iter_mut()
            .zip(cur.prepared.par_iter_mut())
            .enumerate()
            .for_each(|(bi, ((corner, out), prep))| {
                let (h, w) = out.weight.dim();
                if let Some(slot) = slot_of_ref[bi] {
                    let l_base = slot * LIGHT_TILE;
                    for y in 0..FINE * h {
                        let mut row = out.light.row_mut(y);
                        let dst = row.as_slice_mut().expect("contiguous light row");
                        let src = &out_light_ref[l_base + y * (FINE * TILE)..][..FINE * w];
                        dst.copy_from_slice(src);
                    }
                    let p_base = slot * PIX_TILE;
                    for y in 0..h {
                        let mut d_row = out.depth.row_mut(y);
                        d_row
                            .as_slice_mut()
                            .expect("contiguous depth row")
                            .copy_from_slice(&out_depth_ref[p_base + y * TILE..][..w]);
                        let mut w_row = out.weight.row_mut(y);
                        w_row
                            .as_slice_mut()
                            .expect("contiguous weight row")
                            .copy_from_slice(&out_weight_ref[p_base + y * TILE..][..w]);
                        let mut m_row = out.misfit.row_mut(y);
                        m_row
                            .as_slice_mut()
                            .expect("contiguous misfit row")
                            .copy_from_slice(&out_misfit_ref[p_base + y * TILE..][..w]);
                    }
                    let off = gpu_tiles_ref[slot].sample_offset as usize;
                    let cnt = gpu_tiles_ref[slot].sample_count as usize;
                    let flags = &outlier_flags_ref[off..off + cnt];
                    if flags.iter().any(|&f| f != 0) {
                        let tile_samples = &all_samples_ref[off..off + cnt];
                        for (&flag, s) in flags.iter().zip(tile_samples) {
                            if flag != 0 {
                                let img_idx = usize::from(s.img_idx);
                                let at = [
                                    (f32::from(s.y) + s.part_y) / FINE as f32 - MARGIN as f32,
                                    (f32::from(s.x) + s.part_x) / FINE as f32 - MARGIN as f32,
                                ];
                                left_out(&mut prep.holes, &images[img_idx], *corner, at, img_idx);
                            }
                        }
                    }
                }
                out.holes.assign(&prep.holes.slice(s![..h, ..w]));
            });

        done += chunk.len();
        std::mem::swap(&mut cur, &mut next);
    }
    done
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

/// Lower median of up to 33 finite values using a small stack buffer.
#[inline]
fn fast_lower_median(buf: &mut [f32; 33], n: usize) -> f32 {
    let k = (n - 1) / 2;
    for i in 1..n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    buf[k]
}

/// Blanks the pixels that differ from the median of the images.
fn clean(shape: (usize, usize), images: &mut [Earlier], dark: f32, judge: Option<ArrayView2<f32>>) {
    if images.len() < 2 {
        return;
    }
    assert!(images.len() <= MOST_IMAGES);
    let (ny, nx) = shape;
    let moved: Vec<Array2<f32>> = images
        .iter()
        .map(|e| {
            e.back
                .resample(e.image.view(), skydiff::Interpolation::Bilinear)
        })
        .collect();
    let mut median = Array2::from_elem(shape, f32::NAN);
    let moved_slices: Vec<&[f32]> = moved
        .iter()
        .map(|m| m.as_slice().expect("contiguous moved"))
        .collect();
    median
        .axis_iter_mut(ndarray::Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(y, mut row)| {
            let out = row.as_slice_mut().expect("contiguous median row");
            let m_rows: Vec<&[f32]> = moved_slices
                .iter()
                .map(|m| &m[y * nx..(y + 1) * nx])
                .collect();
            let mut stack = [0.0f32; 33];
            for (x, dst) in out.iter_mut().enumerate() {
                let mut n = 0usize;
                for mr in &m_rows {
                    let v = mr[x];
                    if v.is_finite() {
                        stack[n] = v;
                        n += 1;
                    }
                }
                if n == 2
                    && let Some(j) = judge
                {
                    let jv = j[[y, x]];
                    if jv.is_finite() {
                        stack[2] = jv;
                        n = 3;
                    }
                }
                if n > 0 {
                    // Of two, the fainter, as defects are bright.
                    *dst = fast_lower_median(&mut stack, n);
                }
            }
        });
    drop(moved);

    // Separable 3x3 min/max over finite median pixels.
    let med_slice = median.as_slice().expect("contiguous median");
    let mut h_range = vec![[f32::MAX, f32::MIN]; ny * nx];
    h_range
        .par_chunks_exact_mut(nx)
        .enumerate()
        .for_each(|(y, dst)| {
            let src = &med_slice[y * nx..(y + 1) * nx];
            let pair = |v: f32| {
                if v.is_finite() {
                    (v, v)
                } else {
                    (f32::MAX, f32::MIN)
                }
            };
            let mut prev = (f32::MAX, f32::MIN);
            let mut curr = pair(src[0]);
            for x in 0..nx {
                let next = if x + 1 < nx {
                    pair(src[x + 1])
                } else {
                    (f32::MAX, f32::MIN)
                };
                dst[x] = [
                    prev.0.min(curr.0).min(next.0),
                    prev.1.max(curr.1).max(next.1),
                ];
                prev = curr;
                curr = next;
            }
        });
    drop(median);
    let mut range = vec![[f32::MAX, f32::MIN]; ny * nx];
    range
        .par_chunks_exact_mut(nx)
        .enumerate()
        .for_each(|(y, dst)| {
            let r0 = &h_range[y.saturating_sub(1) * nx..(y.saturating_sub(1) + 1) * nx];
            let r1 = &h_range[y * nx..(y + 1) * nx];
            let y2 = (y + 1).min(ny - 1);
            let r2 = &h_range[y2 * nx..(y2 + 1) * nx];
            for x in 0..nx {
                dst[x] = [
                    r0[x][0].min(r1[x][0]).min(r2[x][0]),
                    r0[x][1].max(r1[x][1]).max(r2[x][1]),
                ];
            }
        });
    drop(h_range);

    let range_ref = &range;
    images.par_iter_mut().for_each(|e| {
        let columns = e.image.ncols();
        let (image, variance, there) = (&mut e.image, &e.variance, &e.there);
        let var_slice = variance.as_slice().expect("contiguous variance");
        image
            .axis_iter_mut(ndarray::Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(y, mut row)| {
                let row = row.as_slice_mut().expect("contiguous image row");
                let var_row = &var_slice[y * columns..(y + 1) * columns];
                positions_map(there, y, 0..columns, |x, at| {
                    let ny_f = at[0].round();
                    let nx_f = at[1].round();
                    if ny_f < 0.0 || nx_f < 0.0 {
                        return;
                    }
                    let (py, px) = (ny_f as usize, nx_f as usize);
                    if py >= ny || px >= nx {
                        return;
                    }
                    let [low, high] = range_ref[py * nx + px];
                    if low > high {
                        return;
                    }
                    let error = CLIP * var_row[x].sqrt();
                    let low = (low - dark).max(0.0);
                    let high = (high - dark).max(0.0);
                    let lo = dark + low / SHARP - error;
                    let hi = dark + high * SHARP + error;
                    let v = row[x];
                    if v < lo || v > hi {
                        row[x] = f32::NAN;
                    }
                });
            });
    });
}

/// Calls a function with the pixels of a row and where they are on the new image.
#[inline(always)]
fn positions_map(
    there: &Mapping,
    y: usize,
    columns: std::ops::Range<usize>,
    mut f: impl FnMut(usize, [f32; 2]),
) {
    let mut start = columns.start;
    let mut first = there.at([y as f64, start as f64]);
    while start < columns.end {
        let end = start + STEP;
        let last = there.at([y as f64, end as f64]);
        let sy = ((last[0] - first[0]) / STEP as f64) as f32;
        let sx = ((last[1] - first[1]) / STEP as f64) as f32;
        let (f0, f1) = (first[0] as f32, first[1] as f32);
        for x in start..end.min(columns.end) {
            let step = (x - start) as f32;
            f(x, [f0 + step * sy, f1 + step * sx]);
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

/// Thread-local reusable buffers for solving tiles.
struct TileWork {
    squares: Squares,
    c: Vec<f32>,
    u: Vec<f32>,
    ap: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    p: Vec<f32>,
    q: Vec<f32>,
    misfit: Vec<f32>,
    samples: Vec<Sample>,
    kept_samples: Vec<Sample>,
    out_samples: Vec<Sample>,
    ends: Vec<usize>,
    weight_buf: Vec<f32>,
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
            misfit: vec![0.0; NODES],
            samples: Vec::new(),
            kept_samples: Vec::new(),
            out_samples: Vec::new(),
            ends: Vec::new(),
            weight_buf: Vec::new(),
            holes: Array2::zeros((TILE, TILE)),
        }
    }

    fn solve(
        &mut self,
        corner: [usize; 2],
        images: &[Earlier],
        likeness: &Likeness,
        dark: f32,
        out: TileOut<'_>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            fn wide(
                work: &mut TileWork,
                corner: [usize; 2],
                images: &[Earlier],
                likeness: &Likeness,
                dark: f32,
                out: TileOut<'_>,
            ) {
                work.solve_inner(corner, images, likeness, dark, out);
            }
            // SAFETY: the processor supports AVX2 and FMA.
            unsafe { wide(self, corner, images, likeness, dark, out) };
            return;
        }
        self.solve_inner(corner, images, likeness, dark, out);
    }

    #[inline(always)]
    fn solve_inner(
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
            collect(
                image,
                origin,
                &mut self.samples,
                &mut self.weight_buf,
                |at| left_out(&mut self.holes, image, corner, at, i),
            );
            beyond(image, corner, |at| hole(&mut self.holes, at, i));
            self.ends.push(self.samples.len());
        }
        out.holes.assign(&self.holes.slice(s![..h, ..w]));
        let Some(typical) = self.samples.iter().map(|s| s.weight).reduce(f32::max) else {
            return;
        };
        self.squares.clear();
        self.squares.add_all(&self.samples, 1.0);
        self.c.fill(0.0);
        self.u.fill(0.0);
        self.squares.descend(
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
            true,
        );
        self.out_samples.clear();
        self.kept_samples.clear();
        self.misfit.fill(0.0);
        self.filter_outliers(dark, images, corner);
        if !self.out_samples.is_empty() {
            out.holes.assign(&self.holes.slice(s![..h, ..w]));
            self.squares.add_all(&self.out_samples, -1.0);
            self.squares.descend(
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
                false,
            );
            self.misfit.fill(0.0);
            self.accumulate_misfit();
        }
        let first = FINE * MARGIN + 1;
        const W: [f32; 3] = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
        let out_h = FINE * h;
        let out_w = FINE * w;
        let mut hbuf = [[0.0f32; FINE * TILE]; 3];
        let fill_horiz = |row_idx: usize, dst: &mut [f32]| {
            let g0 = node(first + row_idx - 1, first - 1);
            let src = &self.c[g0..g0 + out_w + 2];
            for x in 0..out_w {
                dst[x] = W[0] * src[x] + W[1] * src[x + 1] + W[2] * src[x + 2];
            }
        };
        if out_h > 0 && out_w > 0 {
            fill_horiz(0, &mut hbuf[0][..out_w]);
            fill_horiz(1, &mut hbuf[1][..out_w]);
            for y in 0..out_h {
                fill_horiz(y + 2, &mut hbuf[(y + 2) % 3][..out_w]);
                let r0 = &hbuf[y % 3][..out_w];
                let r1 = &hbuf[(y + 1) % 3][..out_w];
                let r2 = &hbuf[(y + 2) % 3][..out_w];
                let mut out_row = out.light.row_mut(y);
                let dst = out_row.as_slice_mut().expect("contiguous light row");
                for x in 0..out_w {
                    dst[x] = W[0] * r0[x] + W[1] * r1[x] + W[2] * r2[x];
                }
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
        for y in 0..h {
            for x in 0..w {
                let d = around(&self.squares.count, y, x);
                out.depth[[y, x]] = d;
                out.weight[[y, x]] = around(&self.squares.shares, y, x) * typical;
                out.misfit[[y, x]] = around(&self.misfit, y, x) / d.max(0.1);
            }
        }
    }

    /// Checks each sample against the fitted sky and records outliers; while no outlier has
    /// appeared, also spreads each kept sample's normalized squared residual into `misfit`.
    #[inline(always)]
    fn filter_outliers(&mut self, dark: f32, images: &[Earlier], corner: [usize; 2]) {
        let mut img_idx = 0usize;
        let mut track_misfit = true;
        assert!(self.c.len() >= NODES && self.misfit.len() >= NODES);
        for (k, &s) in self.samples.iter().enumerate() {
            debug_assert!(usize::from(s.y) <= SIDE - 4 && usize::from(s.x) <= SIDE - 4);
            let (wy, wx) = (spline(s.part[0]), spline(s.part[1]));
            let light = s.eval_light(&self.c, &wy, &wx);
            let diff = s.value - light;
            let diff2 = diff * diff;
            let error = s.variance + (INEXACT * (light - dark)).powi(2);
            if diff2 > CLIP * CLIP * error {
                while self.ends[img_idx] <= k {
                    img_idx += 1;
                }
                left_out(&mut self.holes, &images[img_idx], corner, s.at(), img_idx);
                self.out_samples.push(s);
                track_misfit = false;
            } else {
                self.kept_samples.push(s);
                if track_misfit {
                    let norm = diff2 / s.variance;
                    let base = s.node_idx();
                    for (j, &wyj) in wy.iter().enumerate() {
                        let v = norm * wyj;
                        let dst = &mut self.misfit[base + j * STRIDE..][..4];
                        dst[0] += v * wx[0];
                        dst[1] += v * wx[1];
                        dst[2] += v * wx[2];
                        dst[3] += v * wx[3];
                    }
                }
            }
        }
    }

    /// Spreads each kept sample's normalized squared residual over its surrounding nodes.
    #[inline(always)]
    fn accumulate_misfit(&mut self) {
        assert!(self.c.len() >= NODES && self.misfit.len() >= NODES);
        for s in &self.kept_samples {
            debug_assert!(usize::from(s.y) <= SIDE - 4 && usize::from(s.x) <= SIDE - 4);
            let (wy, wx) = (spline(s.part[0]), spline(s.part[1]));
            let diff = s.value - s.eval_light(&self.c, &wy, &wx);
            let norm = (diff * diff) / s.variance;
            let base = s.node_idx();
            for (j, &wyj) in wy.iter().enumerate() {
                let v = norm * wyj;
                let dst = &mut self.misfit[base + j * STRIDE..][..4];
                dst[0] += v * wx[0];
                dst[1] += v * wx[1];
                dst[2] += v * wx[2];
                dst[3] += v * wx[3];
            }
        }
    }
}

/// A pixel of an image within a tile.
#[derive(Clone, Copy)]
struct Sample {
    /// Active grid coordinates `[0..SIDE)` of the first of the four surrounding nodes.
    y: u16,
    x: u16,
    part: [f32; 2],
    value: f32,
    variance: f32,
    /// One over the variance of a pixel of blank sky, times `share`.
    weight: f32,
    /// How much it counts next to such a pixel.
    share: f32,
}

/// The nodes along a tile, with one before and two after for the splines at its edge.
const SIDE: usize = FINE * (TILE + 2 * MARGIN) + 3;
/// Empty nodes around them, so that every node has all its neighbours.
const PAD: usize = 8;
const STRIDE: usize = SIDE + 2 * PAD;
const NODES: usize = STRIDE * (SIDE + 2 * PAD);
/// Row stride for `Squares::pairs`, with 4 leading zeros and padded to a multiple of 8 for SIMD.
const PAIR_PAD: usize = 4;
const PAIR_STRIDE: usize = (SIDE + 2 * PAIR_PAD).next_multiple_of(8);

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
    /// For each active row `0..SIDE`, 25 upper stencil planes of length `PAIR_STRIDE`
    /// with active columns at `PAIR_PAD..PAIR_PAD + SIDE`.
    pairs: Vec<f32>,
    target: Vec<f32>,
    count: Vec<f32>,
    shares: Vec<f32>,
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
    values: &mut Vec<f32>,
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
    values.clear();
    values.extend(
        part.iter()
            .step_by(37)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0),
    );
    if values.is_empty() {
        return;
    }
    let k = values.len() / 2;
    let weight = 1.0 / *values.select_nth_unstable_by(k, f32::total_cmp).1;
    let last = (SIDE - 4) as f32;
    let img_slice = from.image.as_slice().expect("contiguous earlier image");
    let var_slice = from
        .variance
        .as_slice()
        .expect("contiguous earlier variance");
    let (o0, o1) = (origin[0], origin[1]);
    let fine = FINE as f32;
    let margin = MARGIN as f32;
    for y in rows {
        let img_row = &img_slice[y * nx..(y + 1) * nx];
        let var_row = &var_slice[y * nx..(y + 1) * nx];
        let struck = from.struck.as_ref().map(|struck| struck.row(y));
        positions_map(&from.there, y, columns.clone(), |x, at| {
            let v = img_row[x];
            if !v.is_finite() {
                none([at[0] - o0 - margin, at[1] - o1 - margin]);
            } else {
                let gy = (at[0] - o0) * fine;
                let gx = (at[1] - o1) * fine;
                if gy >= 0.0 && gy <= last && gx >= 0.0 && gx <= last {
                    let yi = gy as usize;
                    let xi = gx as usize;
                    let share = match &struck {
                        Some(struck) if struck[x] => (1.0 / (weight * var_row[x])).min(1.0),
                        _ => 1.0,
                    };
                    samples.push(Sample {
                        y: yi as u16,
                        x: xi as u16,
                        part: [gy - yi as f32, gx - xi as f32],
                        value: v,
                        variance: var_row[x],
                        weight: weight * share,
                        share,
                    });
                }
            }
        });
    }
}

impl Sample {
    #[inline(always)]
    fn node_idx(&self) -> usize {
        (usize::from(self.y) + PAD) * STRIDE + PAD + usize::from(self.x)
    }

    /// Where it is on the pixels of the tile.
    fn at(&self) -> [f32; 2] {
        [
            (f32::from(self.y) + self.part[0]) / FINE as f32 - MARGIN as f32,
            (f32::from(self.x) + self.part[1]) / FINE as f32 - MARGIN as f32,
        ]
    }

    #[inline(always)]
    fn eval_light(&self, c: &[f32], wy: &[f32; 4], wx: &[f32; 4]) -> f32 {
        let base = self.node_idx();
        let mut total = 0.0f32;
        for (j, &wyj) in wy.iter().enumerate() {
            let row = &c[base + j * STRIDE..][..4];
            total += wyj * (row[0] * wx[0] + row[1] * wx[1] + row[2] * wx[2] + row[3] * wx[3]);
        }
        total
    }

    #[cfg(test)]
    fn light(&self, c: &[f32]) -> f32 {
        let (wy, wx) = (spline(self.part[0]), spline(self.part[1]));
        self.eval_light(c, &wy, &wx)
    }
}

impl Squares {
    fn new() -> Squares {
        Squares {
            pairs: vec![0.0; SIDE * NEAR.len() * PAIR_STRIDE],
            target: vec![0.0; NODES],
            count: vec![0.0; NODES],
            shares: vec![0.0; NODES],
        }
    }

    fn clear(&mut self) {
        self.pairs.fill(0.0);
        self.target.fill(0.0);
        self.count.fill(0.0);
        self.shares.fill(0.0);
    }

    #[inline(always)]
    fn add_all(&mut self, samples: &[Sample], times: f32) {
        assert!(
            self.pairs.len() >= SIDE * NEAR.len() * PAIR_STRIDE
                && self.count.len() >= NODES
                && self.shares.len() >= NODES
                && self.target.len() >= NODES
        );
        for s in samples {
            self.add_one(s, times);
        }
    }

    #[cfg(test)]
    fn add(&mut self, s: &Sample, times: f32) {
        self.add_one(s, times);
    }

    /// Adds a sample using uniform 4-wide SIMD updates on each `(dy, dx)` stencil plane.
    #[inline(always)]
    fn add_one(&mut self, s: &Sample, times: f32) {
        let (y0, x0) = (usize::from(s.y), usize::from(s.x));
        debug_assert!(y0 <= SIDE - 4 && x0 <= SIDE - 4);
        let (wy, wx) = (spline(s.part[0]), spline(s.part[1]));
        let col = PAIR_PAD + x0;
        let node0 = (y0 + PAD) * STRIDE + PAD + x0;
        let tw = times * s.weight;
        let tv = tw * s.value;

        for (j, &wyj) in wy.iter().enumerate() {
            let c_row = times * wyj;
            let s_row = c_row * s.share;
            let t_row = tv * wyj;
            let base = node0 + j * STRIDE;
            let cnt = &mut self.count[base..base + 4];
            let shr = &mut self.shares[base..base + 4];
            let tgt = &mut self.target[base..base + 4];
            for k in 0..4 {
                cnt[k] += c_row * wx[k];
                shr[k] += s_row * wx[k];
                tgt[k] += t_row * wx[k];
            }
        }

        // Pad shorter horizontal product vectors with zero so all 5 middle planes use `[col..col+4]`.
        let wx_d0 = [wx[0] * wx[0], wx[1] * wx[1], wx[2] * wx[2], wx[3] * wx[3]];
        let wx_p1 = [wx[0] * wx[1], wx[1] * wx[2], wx[2] * wx[3], 0.0];
        let wx_m1 = [0.0, wx[0] * wx[1], wx[1] * wx[2], wx[2] * wx[3]];
        let wx_p2 = [wx[0] * wx[2], wx[1] * wx[3], 0.0, 0.0];
        let wx_m2 = [0.0, 0.0, wx[0] * wx[2], wx[1] * wx[3]];
        let wx_d3 = wx[0] * wx[3];

        #[inline(always)]
        fn fmadd4(dst: &mut [f32], w: f32, src: &[f32; 4]) {
            dst[0] += w * src[0];
            dst[1] += w * src[1];
            dst[2] += w * src[2];
            dst[3] += w * src[3];
        }

        for j in 0..4 {
            let rp = &mut self.pairs
                [(y0 + j) * NEAR.len() * PAIR_STRIDE..(y0 + j + 1) * NEAR.len() * PAIR_STRIDE];
            let w0 = tw * wy[j] * wy[j];
            fmadd4(&mut rp[col..col + 4], w0, &wx_d0);
            fmadd4(
                &mut rp[PAIR_STRIDE + col..PAIR_STRIDE + col + 4],
                w0,
                &wx_p1,
            );
            fmadd4(
                &mut rp[2 * PAIR_STRIDE + col..2 * PAIR_STRIDE + col + 4],
                w0,
                &wx_p2,
            );
            rp[3 * PAIR_STRIDE + col] += w0 * wx_d3;

            for dy in 1..4 - j {
                let w = tw * wy[j] * wy[j + dy];
                let off_c = dy * ROW * PAIR_STRIDE + col;
                rp[off_c - 3 * PAIR_STRIDE + 3] += w * wx_d3;
                fmadd4(
                    &mut rp[off_c - 2 * PAIR_STRIDE..off_c - 2 * PAIR_STRIDE + 4],
                    w,
                    &wx_m2,
                );
                fmadd4(
                    &mut rp[off_c - PAIR_STRIDE..off_c - PAIR_STRIDE + 4],
                    w,
                    &wx_m1,
                );
                fmadd4(&mut rp[off_c..off_c + 4], w, &wx_d0);
                fmadd4(
                    &mut rp[off_c + PAIR_STRIDE..off_c + PAIR_STRIDE + 4],
                    w,
                    &wx_p1,
                );
                fmadd4(
                    &mut rp[off_c + 2 * PAIR_STRIDE..off_c + 2 * PAIR_STRIDE + 4],
                    w,
                    &wx_p2,
                );
                rp[off_c + 3 * PAIR_STRIDE] += w * wx_d3;
            }
        }
    }

    /// Computes `out = A * x + hold * q` on active rows using fused per-`dy` 7-tap passes
    /// and a 4-row ring buffer, returning `dot(x, out)`.
    #[inline(always)]
    fn times_and_dot(&self, x: &[f32], q: &[f32], hold: f32, out: &mut [f32]) -> f64 {
        assert!(
            self.pairs.len() >= SIDE * NEAR.len() * PAIR_STRIDE
                && x.len() >= NODES
                && q.len() >= NODES
                && out.len() >= NODES
        );
        let mut ring = [[0.0f32; SIDE]; 4];
        let mut here_pad = [0.0f32; SIDE + 2 * PAIR_PAD];
        let mut pap = 0.0f64;
        for y in 0..SIDE {
            let cy = y + PAD;
            let here_base = cy * STRIDE + PAD;
            here_pad[PAIR_PAD..PAIR_PAD + SIDE].copy_from_slice(&x[here_base..here_base + SIDE]);
            let mut sum = ring[y & 3];
            ring[y & 3] = [0.0; SIDE];
            let rp = &self.pairs[y * NEAR.len() * PAIR_STRIDE..(y + 1) * NEAR.len() * PAIR_STRIDE];

            // Same row (dy = 0): fuse diagonal and dx = ±1, ±2, ±3 in one pass.
            {
                let p0 = &rp[PAIR_PAD..PAIR_PAD + SIDE];
                let p1_f = &rp[PAIR_STRIDE + PAIR_PAD..PAIR_STRIDE + PAIR_PAD + SIDE];
                let p2_f = &rp[2 * PAIR_STRIDE + PAIR_PAD..2 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let p3_f = &rp[3 * PAIR_STRIDE + PAIR_PAD..3 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let p1_b = &rp[PAIR_STRIDE + PAIR_PAD - 1..PAIR_STRIDE + PAIR_PAD - 1 + SIDE];
                let p2_b =
                    &rp[2 * PAIR_STRIDE + PAIR_PAD - 2..2 * PAIR_STRIDE + PAIR_PAD - 2 + SIDE];
                let p3_b =
                    &rp[3 * PAIR_STRIDE + PAIR_PAD - 3..3 * PAIR_STRIDE + PAIR_PAD - 3 + SIDE];
                let h0 = &here_pad[PAIR_PAD..PAIR_PAD + SIDE];
                let hp1 = &here_pad[PAIR_PAD + 1..PAIR_PAD + 1 + SIDE];
                let hp2 = &here_pad[PAIR_PAD + 2..PAIR_PAD + 2 + SIDE];
                let hp3 = &here_pad[PAIR_PAD + 3..PAIR_PAD + 3 + SIDE];
                let hm1 = &here_pad[PAIR_PAD - 1..PAIR_PAD - 1 + SIDE];
                let hm2 = &here_pad[PAIR_PAD - 2..PAIR_PAD - 2 + SIDE];
                let hm3 = &here_pad[PAIR_PAD - 3..PAIR_PAD - 3 + SIDE];
                for i in 0..SIDE {
                    sum[i] += p0[i] * h0[i]
                        + p1_f[i] * hp1[i]
                        + p2_f[i] * hp2[i]
                        + p3_f[i] * hp3[i]
                        + p1_b[i] * hm1[i]
                        + p2_b[i] * hm2[i]
                        + p3_b[i] * hm3[i];
                }
            }

            // Future rows (dy = 1, 2, 3): fuse all 7 dx offsets for forward gather and transpose.
            let h0 = &here_pad[PAIR_PAD..PAIR_PAD + SIDE];
            let hp1 = &here_pad[PAIR_PAD + 1..PAIR_PAD + 1 + SIDE];
            let hp2 = &here_pad[PAIR_PAD + 2..PAIR_PAD + 2 + SIDE];
            let hp3 = &here_pad[PAIR_PAD + 3..PAIR_PAD + 3 + SIDE];
            let hm1 = &here_pad[PAIR_PAD - 1..PAIR_PAD - 1 + SIDE];
            let hm2 = &here_pad[PAIR_PAD - 2..PAIR_PAD - 2 + SIDE];
            let hm3 = &here_pad[PAIR_PAD - 3..PAIR_PAD - 3 + SIDE];
            for dy in 1..=3usize {
                let k0 = dy * ROW - 3;
                let b0 = k0 * PAIR_STRIDE;
                let pm3 = &rp[b0 + PAIR_PAD..b0 + PAIR_PAD + SIDE];
                let pm2 = &rp[b0 + PAIR_STRIDE + PAIR_PAD..b0 + PAIR_STRIDE + PAIR_PAD + SIDE];
                let pm1 =
                    &rp[b0 + 2 * PAIR_STRIDE + PAIR_PAD..b0 + 2 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let pz0 =
                    &rp[b0 + 3 * PAIR_STRIDE + PAIR_PAD..b0 + 3 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let pp1 =
                    &rp[b0 + 4 * PAIR_STRIDE + PAIR_PAD..b0 + 4 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let pp2 =
                    &rp[b0 + 5 * PAIR_STRIDE + PAIR_PAD..b0 + 5 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let pp3 =
                    &rp[b0 + 6 * PAIR_STRIDE + PAIR_PAD..b0 + 6 * PAIR_STRIDE + PAIR_PAD + SIDE];
                let xb = (cy + dy) * STRIDE + PAD;
                let xm3 = &x[xb - 3..xb - 3 + SIDE];
                let xm2 = &x[xb - 2..xb - 2 + SIDE];
                let xm1 = &x[xb - 1..xb - 1 + SIDE];
                let xz0 = &x[xb..xb + SIDE];
                let xp1 = &x[xb + 1..xb + 1 + SIDE];
                let xp2 = &x[xb + 2..xb + 2 + SIDE];
                let xp3 = &x[xb + 3..xb + 3 + SIDE];
                for i in 0..SIDE {
                    sum[i] += pm3[i] * xm3[i]
                        + pm2[i] * xm2[i]
                        + pm1[i] * xm1[i]
                        + pz0[i] * xz0[i]
                        + pp1[i] * xp1[i]
                        + pp2[i] * xp2[i]
                        + pp3[i] * xp3[i];
                }
                let tm3 = &rp[b0 + PAIR_PAD + 3..b0 + PAIR_PAD + 3 + SIDE];
                let tm2 =
                    &rp[b0 + PAIR_STRIDE + PAIR_PAD + 2..b0 + PAIR_STRIDE + PAIR_PAD + 2 + SIDE];
                let tm1 = &rp[b0 + 2 * PAIR_STRIDE + PAIR_PAD + 1
                    ..b0 + 2 * PAIR_STRIDE + PAIR_PAD + 1 + SIDE];
                let tp1 = &rp[b0 + 4 * PAIR_STRIDE + PAIR_PAD - 1
                    ..b0 + 4 * PAIR_STRIDE + PAIR_PAD - 1 + SIDE];
                let tp2 = &rp[b0 + 5 * PAIR_STRIDE + PAIR_PAD - 2
                    ..b0 + 5 * PAIR_STRIDE + PAIR_PAD - 2 + SIDE];
                let tp3 = &rp[b0 + 6 * PAIR_STRIDE + PAIR_PAD - 3
                    ..b0 + 6 * PAIR_STRIDE + PAIR_PAD - 3 + SIDE];
                let dst = &mut ring[(y + dy) & 3];
                for j in 0..SIDE {
                    dst[j] += tm3[j] * hp3[j]
                        + tm2[j] * hp2[j]
                        + tm1[j] * hp1[j]
                        + pz0[j] * h0[j]
                        + tp1[j] * hm1[j]
                        + tp2[j] * hm2[j]
                        + tp3[j] * hm3[j];
                }
            }

            let out_row = &mut out[here_base..][..SIDE];
            let q_row = &q[here_base..][..SIDE];
            let mut acc = [0.0f32; 8];
            let mut i = 0;
            while i + 8 <= SIDE {
                for (l, a) in acc.iter_mut().enumerate() {
                    let idx = i + l;
                    let api = sum[idx] + hold * q_row[idx];
                    out_row[idx] = api;
                    *a += h0[idx] * api;
                }
                i += 8;
            }
            let mut row_dot =
                ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            while i < SIDE {
                let api = sum[i] + hold * q_row[i];
                out_row[i] = api;
                row_dot += h0[i] * api;
                i += 1;
            }
            pap += f64::from(row_dot);
        }
        pap
    }

    #[cfg(test)]
    fn times(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        let zeros = vec![0.0f32; NODES];
        self.times_and_dot(x, &zeros, 0.0, out);
    }

    /// Finds the coefficients of the least sum by conjugate gradients, starting from `c`
    /// (`likeness` times `u`).
    #[inline(always)]
    fn descend(
        &self,
        c: &mut [f32],
        u: &mut [f32],
        scratch: CgScratch<'_>,
        likeness: &Likeness,
        hold: f32,
        start_zero: bool,
    ) {
        let CgScratch { ap, r, z, p, q } = scratch;
        assert!(
            c.len() >= NODES
                && u.len() >= NODES
                && ap.len() >= NODES
                && r.len() >= NODES
                && z.len() >= NODES
                && p.len() >= NODES
                && q.len() >= NODES
                && self.target.len() >= NODES
        );
        if start_zero {
            for y in 0..SIDE {
                let base = (y + PAD) * STRIDE + PAD;
                r[base..base + SIDE].copy_from_slice(&self.target[base..base + SIDE]);
            }
        } else {
            self.times_and_dot(c, u, hold, ap);
            for y in 0..SIDE {
                let base = (y + PAD) * STRIDE + PAD;
                let r_row = &mut r[base..base + SIDE];
                let t_row = &self.target[base..base + SIDE];
                let ap_row = &ap[base..base + SIDE];
                for i in 0..SIDE {
                    r_row[i] = t_row[i] - ap_row[i];
                }
            }
        }
        let mut size = likeness.times_and_dot(r, z);
        // `p` is the likeness times `q`.
        for y in 0..SIDE {
            let base = (y + PAD) * STRIDE + PAD;
            p[base..base + SIDE].copy_from_slice(&z[base..base + SIDE]);
            q[base..base + SIDE].copy_from_slice(&r[base..base + SIDE]);
        }
        let small = 1e-8 * size;
        for _ in 0..ITERATIONS {
            if size <= small {
                break;
            }
            let pap = self.times_and_dot(p, q, hold, ap);
            let step = (size / pap) as f32;
            let neg_step = -step;
            for y in 0..SIDE {
                let base = (y + PAD) * STRIDE + PAD;
                let c_row = &mut c[base..base + SIDE];
                let u_row = &mut u[base..base + SIDE];
                let r_row = &mut r[base..base + SIDE];
                let p_row = &p[base..base + SIDE];
                let q_row = &q[base..base + SIDE];
                let ap_row = &ap[base..base + SIDE];
                for i in 0..SIDE {
                    c_row[i] += step * p_row[i];
                    u_row[i] += step * q_row[i];
                    r_row[i] += neg_step * ap_row[i];
                }
            }
            let next = likeness.times_and_dot(r, z);
            let part = (next / size) as f32;
            for y in 0..SIDE {
                let base = (y + PAD) * STRIDE + PAD;
                let p_row = &mut p[base..base + SIDE];
                let q_row = &mut q[base..base + SIDE];
                let z_row = &z[base..base + SIDE];
                let r_row = &r[base..base + SIDE];
                for i in 0..SIDE {
                    p_row[i] = z_row[i] + part * p_row[i];
                    q_row[i] = r_row[i] + part * q_row[i];
                }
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

    /// Applies the symmetric 15-tap separable filter row by row and returns `dot(x, out)`.
    #[inline(always)]
    fn times_and_dot(&self, x: &[f32], out: &mut [f32]) -> f64 {
        assert!(x.len() >= NODES && out.len() >= NODES);
        let t0 = self.0[REACH];
        let t1 = self.0[REACH + 1];
        let t2 = self.0[REACH + 2];
        let t3 = self.0[REACH + 3];
        let t4 = self.0[REACH + 4];
        let t5 = self.0[REACH + 5];
        let t6 = self.0[REACH + 6];
        let t7 = self.0[REACH + 7];
        let mut buf = [0.0f32; SIDE + 2 * REACH];
        let mut total_dot = 0.0f64;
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
            let b0 = &buf[REACH..][..SIDE];
            let bm1 = &buf[REACH - 1..][..SIDE];
            let bp1 = &buf[REACH + 1..][..SIDE];
            let bm2 = &buf[REACH - 2..][..SIDE];
            let bp2 = &buf[REACH + 2..][..SIDE];
            let bm3 = &buf[REACH - 3..][..SIDE];
            let bp3 = &buf[REACH + 3..][..SIDE];
            let bm4 = &buf[REACH - 4..][..SIDE];
            let bp4 = &buf[REACH + 4..][..SIDE];
            let bm5 = &buf[REACH - 5..][..SIDE];
            let bp5 = &buf[REACH + 5..][..SIDE];
            let bm6 = &buf[REACH - 6..][..SIDE];
            let bp6 = &buf[REACH + 6..][..SIDE];
            let bm7 = &buf[REACH - 7..][..SIDE];
            let bp7 = &buf[REACH + 7..][..SIDE];
            let mut acc = [0.0f32; 8];
            let mut i = 0;
            while i + 8 <= SIDE {
                for (l, a) in acc.iter_mut().enumerate() {
                    let idx = i + l;
                    let v = t0 * b0[idx]
                        + t1 * (bm1[idx] + bp1[idx])
                        + t2 * (bm2[idx] + bp2[idx])
                        + t3 * (bm3[idx] + bp3[idx])
                        + t4 * (bm4[idx] + bp4[idx])
                        + t5 * (bm5[idx] + bp5[idx])
                        + t6 * (bm6[idx] + bp6[idx])
                        + t7 * (bm7[idx] + bp7[idx]);
                    out_row[idx] = v;
                    *a += r0[idx] * v;
                }
                i += 8;
            }
            let mut row_dot =
                ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            while i < SIDE {
                let v = t0 * b0[i]
                    + t1 * (bm1[i] + bp1[i])
                    + t2 * (bm2[i] + bp2[i])
                    + t3 * (bm3[i] + bp3[i])
                    + t4 * (bm4[i] + bp4[i])
                    + t5 * (bm5[i] + bp5[i])
                    + t6 * (bm6[i] + bp6[i])
                    + t7 * (bm7[i] + bp7[i]);
                out_row[i] = v;
                row_dot += r0[i] * v;
                i += 1;
            }
            total_dot += f64::from(row_dot);
        }
        total_dot
    }

    #[cfg(test)]
    fn times(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        self.times_and_dot(x, out);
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
                y: 10,
                x: 12,
                part: [0.3, 0.7],
                value: 12.5,
                variance: 4.0,
                weight: 0.25,
                share: 1.0,
            },
            Sample {
                y: 11,
                x: 13,
                part: [0.8, 0.2],
                value: -3.0,
                variance: 2.0,
                weight: 0.5,
                share: 1.0,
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
                struck: None,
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
                struck: None,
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
    fn a_pixel_that_a_cosmic_ray_spoiled_counts_by_its_own_error() {
        let (at, value, error) = ([45, 45], -35.0, 8.0);
        let left = |is_marked: bool| {
            let still = || Mapping::new(SHAPE, Some);
            let mut images: Vec<Earlier> = (0..8)
                .map(|i| {
                    let mut image = Array2::zeros(SHAPE);
                    let mut variance = Array2::from_elem(SHAPE, 1.0);
                    let mut struck = Array2::from_elem(SHAPE, false);
                    if i == 3 {
                        (image[at], variance[at]) = (value, error * error);
                        struck[at] = is_marked;
                    }
                    Earlier {
                        image,
                        variance,
                        struck: Some(struck),
                        there: still(),
                        back: still(),
                    }
                })
                .collect();
            let scene = Scene::new(SHAPE, &mut images, &likeness(), None);
            (scene.light[[90, 90]], scene.weight[at], scene.depth[at])
        };
        let (light, weight, depth) = left(true);
        assert!(
            light.abs() < 0.1 && (6.5..7.9).contains(&weight) && depth > 7.9,
            "{light} {weight} {depth}"
        );
        assert!(left(false).0 < -2.0);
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
            struck: None,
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

    #[test]
    fn scene_is_identical_across_thread_counts() {
        let shifts = [[0.3, 0.1], [0.62, 0.4], [0.17, 0.83], [0.9, 0.55]];
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| found(&shifts, 0.0).0)
        };
        let s1 = run(1);
        let s4 = run(4);
        assert_eq!(s1.holes, s4.holes);
        for (a, b) in s1.light.iter().zip(&s4.light) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in s1.weight.iter().zip(&s4.weight) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in s1.depth.iter().zip(&s4.depth) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in s1.misfit.iter().zip(&s4.misfit) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn gpu_scene_matches_cpu_and_is_repeatable() {
        if skydiff::cuda::device_count() == 0 {
            return;
        }
        let shape = (140, 140);
        let shifts = [
            [0.3, 0.1],
            [0.62, 0.4],
            [0.17, 0.83],
            [0.9, 0.55],
            [0.45, 0.25],
            [0.75, 0.72],
        ];
        let stars: Vec<[f64; 3]> = (0..36)
            .map(|i| {
                [
                    12.13 + 21.37 * (i / 6) as f64,
                    13.4 + 21.21 * (i % 6) as f64,
                    1000.0,
                ]
            })
            .collect();
        let make_images = || -> Vec<Earlier> {
            shifts
                .iter()
                .enumerate()
                .map(|(idx, &s)| {
                    let mut image = sky(shape, s, &stars) - 50.0;
                    let mut variance = Array2::from_elem(shape, 1.0);
                    let mut struck = Array2::from_elem(shape, false);
                    if idx == 2 {
                        // Bright cosmic ray outlier (triggers 2nd CG pass + hole flagging).
                        image[[45, 50]] += 500.0;
                        image[[105, 110]] += 600.0;
                    }
                    if idx == 4 {
                        // Struck pixel with elevated variance (tests `s.share < 1.0`).
                        image[[70, 75]] -= 25.0;
                        variance[[70, 75]] = 64.0;
                        struck[[70, 75]] = true;
                    }
                    if idx == 1 {
                        // NaN pixel (tests `collect` hole path).
                        image[[30, 80]] = f32::NAN;
                    }
                    Earlier {
                        image,
                        variance,
                        struck: Some(struck),
                        there: Mapping::new(shape, |at| Some([at[0] - s[0], at[1] - s[1]])),
                        back: Mapping::new(shape, |at| Some([at[0] + s[0], at[1] + s[1]])),
                    }
                })
                .collect()
        };
        let like = likeness();
        let cpu = Scene::build(shape, &mut make_images(), &like, None, None);
        let mut gpu = Gpu::new(0).unwrap();
        let g1 = Scene::build(shape, &mut make_images(), &like, None, Some(&mut gpu));
        let g2 = Scene::build(shape, &mut make_images(), &like, None, Some(&mut gpu));

        // GPU runs must be bit-identical.
        assert_eq!(g1.holes, g2.holes);
        for (a, b) in g1.light.iter().zip(&g2.light) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in g1.weight.iter().zip(&g2.weight) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in g1.depth.iter().zip(&g2.depth) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in g1.misfit.iter().zip(&g2.misfit) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // GPU must agree closely with CPU across all outputs.
        assert_eq!(cpu.holes, g1.holes);
        let max_diff = |a: &Array2<f32>, b: &Array2<f32>| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| {
                    if x.is_nan() && y.is_nan() {
                        0.0
                    } else {
                        (x - y).abs()
                    }
                })
                .fold(0.0, f32::max)
        };
        let dl = max_diff(&cpu.light, &g1.light);
        let dd = max_diff(&cpu.depth, &g1.depth);
        let dw = max_diff(&cpu.weight, &g1.weight);
        let dm = max_diff(&cpu.misfit, &g1.misfit);
        assert!(dl < 5e-3, "light max diff {dl}");
        assert!(dd < 1e-4, "depth max diff {dd}");
        assert!(dw < 1e-4, "weight max diff {dw}");
        assert!(dm < 1e-2, "misfit max diff {dm}");
    }
}
