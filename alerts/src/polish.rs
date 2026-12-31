//! What a PSF measured from a few stars, the same everywhere, misses of other sources.

use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::sample::chosen;

/// Each pixel of a source changes those up to this far from it, by parts that change across
/// the image as a polynomial of the second degree.
const HALF: usize = 2;
const ACROSS: usize = 2 * HALF + 1;
const TAPS: usize = ACROSS * ACROSS;
const SHAPES: usize = 6;
const UNKNOWNS: usize = TAPS * SHAPES;
const N: usize = UNKNOWNS + 1;
/// Number of upper-triangular tap pairs `(t1 <= t2)` and degree-<=4 monomials (padded to 16).
const PAIRS: usize = TAPS * (TAPS + 1) / 2;
const MONOS: usize = 16;
/// Map `(s1, s2)` of degree-<=2 basis `[1, x, y, x^2, xy, y^2]` to degree-<=4 monomial index.
const MONO_IDX: [[usize; SHAPES]; SHAPES] = [
    [0, 1, 2, 3, 4, 5],
    [1, 3, 4, 6, 7, 8],
    [2, 4, 5, 7, 8, 9],
    [3, 6, 7, 10, 11, 12],
    [4, 7, 8, 11, 12, 13],
    [5, 8, 9, 12, 13, 14],
];
/// About the most pixels that are fitted.
const MOST: usize = 150_000;
/// They are fitted with this error of their light on top of their noise, and left out
/// beyond this many times both.
const INEXACT: f32 = 0.02;
const CLIP: f32 = 4.0;
const ROUNDS: usize = 4;
/// How large the parts are expected to be.
const USUAL: f64 = 0.05;

/// Pre-extracted per-pixel data reused across IRLS rounds.
struct Sample {
    taps: [f32; TAPS],
    px: f64,
    py: f64,
    left: f32,
    clip_err2: f32,
    weight: f64,
}

/// What to add to light with the PSF to have what is in the image.
pub struct Missed {
    parts: Vec<f64>,
}

impl Missed {
    /// Makes `left`, which the light of stars leaves of an image, least in the pixels with
    /// more of that light than their error. The light must have no noise, which would make
    /// this a blur.
    pub fn fit(
        stars: &Array2<f32>,
        left: ArrayView2<f32>,
        variance: ArrayView2<f32>,
    ) -> Option<Missed> {
        let (ny, nx) = stars.dim();
        let row_pixels: Vec<Vec<(usize, usize)>> = (HALF..ny.saturating_sub(HALF))
            .into_par_iter()
            .map(|y| {
                let s_row = stars.row(y);
                let l_row = left.row(y);
                let v_row = variance.row(y);
                let mut out = Vec::new();
                for x in HALF..nx.saturating_sub(HALF) {
                    let lit = s_row[x];
                    if l_row[x].is_finite() && lit > 0.0 && lit * lit > v_row[x] {
                        out.push((y, x));
                    }
                }
                out
            })
            .collect();
        let total_px: usize = row_pixels.iter().map(Vec::len).sum();
        let mut pixels = Vec::with_capacity(total_px);
        for r in row_pixels {
            pixels.extend(r);
        }
        pixels.retain(|&p| chosen(p, MOST, total_px));

        let inv_ny = 2.0 / ny as f64;
        let inv_nx = 2.0 / nx as f64;
        let src = stars.as_slice().expect("stars is contiguous");
        let clip2 = CLIP * CLIP;
        let samples: Vec<Sample> = pixels
            .par_iter()
            .map(|&(y, x)| {
                let x0 = x - HALF;
                let r0 = &src[(y - 2) * nx + x0..][..ACROSS];
                let r1 = &src[(y - 1) * nx + x0..][..ACROSS];
                let r2 = &src[y * nx + x0..][..ACROSS];
                let r3 = &src[(y + 1) * nx + x0..][..ACROSS];
                let r4 = &src[(y + 2) * nx + x0..][..ACROSS];
                let taps = [
                    r0[0], r0[1], r0[2], r0[3], r0[4], r1[0], r1[1], r1[2], r1[3], r1[4], r2[0],
                    r2[1], r2[2], r2[3], r2[4], r3[0], r3[1], r3[2], r3[3], r3[4], r4[0], r4[1],
                    r4[2], r4[3], r4[4],
                ];
                let err2 = variance[[y, x]] + (INEXACT * r2[HALF]).powi(2);
                Sample {
                    taps,
                    px: x as f64 * inv_nx - 1.0,
                    py: y as f64 * inv_ny - 1.0,
                    left: left[[y, x]],
                    clip_err2: clip2 * err2,
                    weight: f64::from(err2).recip(),
                }
            })
            .collect();

        let mut parts = vec![0.0; UNKNOWNS];
        let mut used: Vec<usize> = Vec::with_capacity(samples.len());
        for round in 0..ROUNDS {
            used.clear();
            if round == 0 {
                // `parts` starts at zero, so `value(&parts, ...)` is identically 0.
                for (idx, s) in samples.iter().enumerate() {
                    if s.left * s.left < s.clip_err2 {
                        used.push(idx);
                    }
                }
            } else {
                used.par_extend((0..samples.len()).into_par_iter().filter(|&idx| {
                    let s = &samples[idx];
                    let rest = s.left - sample_value(&parts, s);
                    rest * rest < s.clip_err2
                }));
            }
            parts = solve(sums(&samples, &used))?;
        }
        Some(Missed { parts })
    }

    pub fn add_to(&self, light: &mut Array2<f32>) {
        let (ny, nx) = light.dim();
        if ny < ACROSS || nx < ACROSS {
            return;
        }
        let chunks: &[[f64; SHAPES]] = self.parts.as_chunks::<SHAPES>().0;
        let inv_ny = 2.0 / ny as f64;
        let inv_nx = 2.0 / nx as f64;

        // Snapshot only the 2-row boundary halos between bands so bands can update in place.
        const BAND: usize = 128;
        let n_bands = ny.div_ceil(BAND);
        let src = light.as_slice().expect("light is contiguous");
        let halos: Vec<(Vec<f32>, Vec<f32>)> = (0..n_bands)
            .map(|b| {
                let y0 = b * BAND;
                let y1 = (y0 + BAND).min(ny);
                let top_start = y0.saturating_sub(HALF);
                let top = src[top_start * nx..y0 * nx].to_vec();
                let bot_end = (y1 + HALF).min(ny);
                let bot = src[y1 * nx..bot_end * nx].to_vec();
                (top, bot)
            })
            .collect();

        light
            .axis_chunks_iter_mut(Axis(0), BAND)
            .into_par_iter()
            .enumerate()
            .for_each(|(b, mut band)| {
                let y0 = b * BAND;
                let band_h = band.nrows();
                let (ref top, ref bot) = halos[b];
                let mut ring = [vec![0.0f32; nx], vec![0.0f32; nx], vec![0.0f32; nx]];
                if y0 >= HALF {
                    ring[0].copy_from_slice(&top[0..nx]);
                    ring[1].copy_from_slice(&top[nx..2 * nx]);
                } else if y0 == 1 {
                    ring[1].copy_from_slice(&top[0..nx]);
                }
                let band_slice = band.as_slice_mut().expect("band is contiguous");
                for i in 0..band_h {
                    let y = y0 + i;
                    let slot = (i + 2) % 3;
                    ring[slot].copy_from_slice(&band_slice[i * nx..(i + 1) * nx]);
                    if y < HALF || y + HALF >= ny {
                        continue;
                    }
                    let py = y as f64 * inv_ny - 1.0;
                    let py2 = py * py;
                    // Pre-collapse y-dependence per tap: k(x) = a0 + a1 * x + a2 * x^2
                    let mut a0 = [0.0f64; TAPS];
                    let mut a1 = [0.0f64; TAPS];
                    let mut a2 = [0.0f64; TAPS];
                    for t in 0..TAPS {
                        let c = &chunks[t];
                        a0[t] = c[0] + c[2] * py + c[5] * py2;
                        a1[t] = c[1] + c[4] * py;
                        a2[t] = c[3];
                    }
                    let r0 = &ring[i % 3];
                    let r1 = &ring[(i + 1) % 3];
                    let r2 = &ring[slot];
                    let (curr_and_before, after) = band_slice.split_at_mut((i + 1) * nx);
                    let out_row = &mut curr_and_before[i * nx..];
                    let r3 = if i + 1 < band_h {
                        &after[0..nx]
                    } else {
                        &bot[0..nx]
                    };
                    let r4 = if i + 2 < band_h {
                        &after[nx..2 * nx]
                    } else {
                        let k = i + 2 - band_h;
                        &bot[k * nx..(k + 1) * nx]
                    };
                    add_to_row(out_row, [r0, r1, r2, r3, r4], &a0, &a1, &a2, inv_nx);
                }
            });
    }
}

fn add_to_row(
    out_row: &mut [f32],
    rows: [&[f32]; ACROSS],
    a0: &[f64; TAPS],
    a1: &[f64; TAPS],
    a2: &[f64; TAPS],
    inv_nx: f64,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn wide(
            out_row: &mut [f32],
            rows: [&[f32]; ACROSS],
            a0: &[f64; TAPS],
            a1: &[f64; TAPS],
            a2: &[f64; TAPS],
            inv_nx: f64,
        ) {
            add_to_row_inner(out_row, rows, a0, a1, a2, inv_nx);
        }
        // SAFETY: the processor has these instructions.
        return unsafe { wide(out_row, rows, a0, a1, a2, inv_nx) };
    }
    add_to_row_inner(out_row, rows, a0, a1, a2, inv_nx);
}

#[inline(always)]
fn add_to_row_inner(
    out_row: &mut [f32],
    [r0, r1, r2, r3, r4]: [&[f32]; ACROSS],
    a0: &[f64; TAPS],
    a1: &[f64; TAPS],
    a2: &[f64; TAPS],
    inv_nx: f64,
) {
    let nx = out_row.len();
    for (x, dst) in out_row.iter_mut().enumerate().take(nx - HALF).skip(HALF) {
        let x0 = x - HALF;
        let t_vals = [
            r0[x0],
            r0[x0 + 1],
            r0[x0 + 2],
            r0[x0 + 3],
            r0[x0 + 4],
            r1[x0],
            r1[x0 + 1],
            r1[x0 + 2],
            r1[x0 + 3],
            r1[x0 + 4],
            r2[x0],
            r2[x0 + 1],
            r2[x0 + 2],
            r2[x0 + 3],
            r2[x0 + 4],
            r3[x0],
            r3[x0 + 1],
            r3[x0 + 2],
            r3[x0 + 3],
            r3[x0 + 4],
            r4[x0],
            r4[x0 + 1],
            r4[x0 + 2],
            r4[x0 + 3],
            r4[x0 + 4],
        ];
        let px = x as f64 * inv_nx - 1.0;
        let px2 = px * px;
        let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
        for t in 0..TAPS {
            let v = f64::from(t_vals[t]);
            s0 += v * a0[t];
            s1 += v * a1[t];
            s2 += v * a2[t];
        }
        *dst += (s0 + s1 * px + s2 * px2) as f32;
    }
}

#[inline]
fn sample_value(parts: &[f64], s: &Sample) -> f32 {
    let (x, y) = (s.px, s.py);
    let shapes = [1.0, x, y, x * x, x * y, y * y];
    let mut sum = 0.0;
    for (c, &tap) in parts.as_chunks::<SHAPES>().0.iter().zip(&s.taps) {
        let poly = c[0] * shapes[0]
            + c[1] * shapes[1]
            + c[2] * shapes[2]
            + c[3] * shapes[3]
            + c[4] * shapes[4]
            + c[5] * shapes[5];
        sum += f64::from(tap) * poly;
    }
    sum as f32
}

struct ChunkAccum {
    mono: Vec<[f64; MONOS]>,
    rhs: [[f64; SHAPES]; TAPS],
}

/// Accumulates batched degree-<=4 monomial sums for a fixed chunk of samples.
fn accumulate_chunk(samples: &[Sample], indices: &[usize]) -> ChunkAccum {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn wide(samples: &[Sample], indices: &[usize]) -> ChunkAccum {
            accumulate_chunk_inner(samples, indices)
        }
        // SAFETY: the processor has these instructions.
        return unsafe { wide(samples, indices) };
    }
    accumulate_chunk_inner(samples, indices)
}

#[inline(always)]
fn accumulate_chunk_inner(samples: &[Sample], indices: &[usize]) -> ChunkAccum {
    const BATCH: usize = 32;
    let mut mono = vec![[0.0f64; MONOS]; PAIRS];
    let mut rhs = [[0.0f64; SHAPES]; TAPS];
    let mut taps_b = [[0.0f64; TAPS]; BATCH];
    let mut wm_b = [[0.0f64; MONOS]; BATCH];

    for batch in indices.chunks(BATCH) {
        let nb = batch.len();
        for (b, &idx) in batch.iter().enumerate() {
            let s = &samples[idx];
            for (dst, &tap) in taps_b[b].iter_mut().zip(&s.taps) {
                *dst = f64::from(tap);
            }
            let (x, y, w) = (s.px, s.py, s.weight);
            let x2 = x * x;
            let xy = x * y;
            let y2 = y * y;
            let x3 = x2 * x;
            let x2y = x2 * y;
            let xy2 = x * y2;
            let y3 = y2 * y;
            let m = [
                w,
                w * x,
                w * y,
                w * x2,
                w * xy,
                w * y2,
                w * x3,
                w * x2y,
                w * xy2,
                w * y3,
                w * (x2 * x2),
                w * (x3 * y),
                w * (x2 * y2),
                w * (x * y3),
                w * (y2 * y2),
                0.0,
            ];
            wm_b[b] = m;
            let wl = f64::from(s.left);
            let rhs_m = [
                m[0] * wl,
                m[1] * wl,
                m[2] * wl,
                m[3] * wl,
                m[4] * wl,
                m[5] * wl,
            ];
            for t in 0..TAPS {
                let tv = taps_b[b][t];
                for s_i in 0..SHAPES {
                    rhs[t][s_i] += tv * rhs_m[s_i];
                }
            }
        }
        // Keep each tap-pair's 16-f64 monomial accumulator in registers across the batch.
        let mut p_idx = 0usize;
        for t1 in 0..TAPS {
            for t2 in t1..TAPS {
                let mut acc = mono[p_idx];
                for b in 0..nb {
                    let c = taps_b[b][t1] * taps_b[b][t2];
                    let wm = &wm_b[b];
                    for k in 0..MONOS {
                        acc[k] += c * wm[k];
                    }
                }
                mono[p_idx] = acc;
                p_idx += 1;
            }
        }
    }
    ChunkAccum { mono, rhs }
}

/// The sums that the best parts solve, with the right side last.
fn sums(samples: &[Sample], indices: &[usize]) -> Vec<f64> {
    let chunks: Vec<ChunkAccum> = indices
        .par_chunks(4096)
        .map(|chunk| accumulate_chunk(samples, chunk))
        .collect();
    let mut total_mono = vec![[0.0f64; MONOS]; PAIRS];
    let mut total_rhs = [[0.0f64; SHAPES]; TAPS];
    // Reduce chunks in deterministic order so results are independent of thread count.
    for chunk in chunks {
        for (dst, src) in total_mono.iter_mut().zip(&chunk.mono) {
            for k in 0..MONOS {
                dst[k] += src[k];
            }
        }
        for (dst_row, src_row) in total_rhs.iter_mut().zip(&chunk.rhs) {
            for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                *dst += src;
            }
        }
    }

    let mut sum = vec![0.0_f64; N * N];
    let mut p_idx = 0usize;
    for (t1, rhs_row) in total_rhs.iter().enumerate() {
        let base1 = t1 * SHAPES;
        for t2 in t1..TAPS {
            let base2 = t2 * SHAPES;
            let m = &total_mono[p_idx];
            if t1 == t2 {
                for s1 in 0..SHAPES {
                    let row = (base1 + s1) * N;
                    for s2 in s1..SHAPES {
                        sum[row + base2 + s2] = m[MONO_IDX[s1][s2]];
                    }
                }
            } else {
                for s1 in 0..SHAPES {
                    let row = (base1 + s1) * N;
                    for s2 in 0..SHAPES {
                        sum[row + base2 + s2] = m[MONO_IDX[s1][s2]];
                    }
                }
            }
            p_idx += 1;
        }
        for (s, &v) in rhs_row.iter().enumerate() {
            sum[(base1 + s) * N + N - 1] = v;
        }
    }
    (0..UNKNOWNS).for_each(|i| sum[i * N + i] += USUAL.powi(-2));
    sum
}

/// Solves the sums by Cholesky's method.
fn solve(mut a: Vec<f64>) -> Option<Vec<f64>> {
    for i in 0..UNKNOWNS {
        for k in 0..i {
            let (above, rest) = a.split_at_mut(i * N);
            let part = above[k * N + i];
            let above = &above[k * N + i..(k + 1) * N];
            let here = &mut rest[i..N];
            here.iter_mut().zip(above).for_each(|(v, u)| *v -= part * u);
        }
        let pivot = a[i * N + i];
        if pivot.is_nan() || pivot <= 0.0 {
            return None;
        }
        let root = pivot.sqrt();
        a[i * N + i..(i + 1) * N]
            .iter_mut()
            .for_each(|v| *v /= root);
    }
    let mut x = vec![0.0; UNKNOWNS];
    for i in (0..UNKNOWNS).rev() {
        let rest: f64 = (i + 1..UNKNOWNS).map(|j| a[i * N + j] * x[j]).sum();
        x[i] = (a[i * N + N - 1] - rest) / a[i * N + i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stars_wider_on_one_side_are_matched() {
        const SIDE: usize = 300;
        let field = |wider: f32| {
            Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
                let from = |v: usize| (v % 20) as f32 - 10.0;
                let r2 = from(y).powi(2) + from(x).powi(2);
                let width = 1.0 + wider * x as f32 / SIDE as f32;
                1e4 * (-r2 / (2.0 * width * width)).exp() / (width * width)
            })
        };
        let (mut stars, truth) = (field(0.0), field(0.05));
        let variance = truth.mapv(|v| 100.0 + v);
        let far = |stars: &Array2<f32>| {
            let off = (stars - &truth).mapv(f32::abs);
            off.iter().copied().fold(0.0, f32::max)
        };
        let before = far(&stars);
        let left = &truth - &stars;
        let missed = Missed::fit(&stars, left.view(), variance.view()).unwrap();
        missed.add_to(&mut stars);
        assert!(far(&stars) < 0.15 * before, "{} {before}", far(&stars));
    }

    #[test]
    fn monomial_sums_and_inplace_add_match_reference_and_are_thread_deterministic() {
        const SIDE: usize = 270; // Crosses multiple 128-row bands in `add_to`.
        let stars = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
            let dy = (y % 18) as f32 - 9.0;
            let dx = (x % 18) as f32 - 9.0;
            let r2 = dy * dy + dx * dx;
            5000.0 * (-r2 / 3.0).exp()
        });
        let left = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
            0.03 * stars[[y, x]] * (x as f32 / SIDE as f32 - 0.5)
                + 0.02 * stars[[y, x]] * (y as f32 / SIDE as f32 - 0.5)
        });
        let variance = stars.mapv(|v| 50.0 + v);

        // Verify monomial `sums` against a direct 151x151 normal-equation accumulation.
        let mut samples = Vec::new();
        let inv = 2.0 / SIDE as f64;
        for y in (HALF..SIDE - HALF).step_by(7) {
            for x in (HALF..SIDE - HALF).step_by(7) {
                let taps =
                    std::array::from_fn(|i| stars[[y + i / ACROSS - HALF, x + i % ACROSS - HALF]]);
                let err2 = variance[[y, x]] + (INEXACT * stars[[y, x]]).powi(2);
                samples.push(Sample {
                    taps,
                    px: x as f64 * inv - 1.0,
                    py: y as f64 * inv - 1.0,
                    left: left[[y, x]],
                    clip_err2: CLIP * CLIP * err2,
                    weight: f64::from(err2).recip(),
                });
            }
        }
        let indices: Vec<usize> = (0..samples.len()).collect();
        let got = sums(&samples, &indices);
        let mut expected = vec![0.0_f64; N * N];
        for s in &samples {
            let shapes = [1.0, s.px, s.py, s.px * s.px, s.px * s.py, s.py * s.py];
            let mut row = [0.0_f64; N];
            for (t, &tap) in s.taps.iter().enumerate() {
                for k in 0..SHAPES {
                    row[t * SHAPES + k] = f64::from(tap) * shapes[k];
                }
            }
            row[N - 1] = f64::from(s.left);
            for i in 0..UNKNOWNS {
                let part = s.weight * row[i];
                for j in i..N {
                    expected[i * N + j] += part * row[j];
                }
            }
        }
        for i in 0..UNKNOWNS {
            expected[i * N + i] += USUAL.powi(-2);
        }
        let mut max_rel = 0.0_f64;
        for i in 0..UNKNOWNS {
            for j in i..N {
                let g = got[i * N + j];
                let e = expected[i * N + j];
                let scale = if j < UNKNOWNS {
                    (expected[i * N + i] * expected[j * N + j]).sqrt().max(1.0)
                } else {
                    e.abs().max(expected[i * N + i].sqrt()).max(1.0)
                };
                let rel = (g - e).abs() / scale;
                max_rel = max_rel.max(rel);
            }
        }
        assert!(max_rel < 1e-13, "max_rel={max_rel}");

        // Verify thread-count determinism across 2 vs 6 Rayon threads.
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| Missed::fit(&stars, left.view(), variance.view()).unwrap())
        };
        let a = run(2);
        let b = run(6);
        assert_eq!(a.parts.len(), b.parts.len());
        for (x, y) in a.parts.iter().zip(&b.parts) {
            assert_eq!(x.to_bits(), y.to_bits());
        }

        // Verify band-tiled in-place `add_to` matches direct evaluation across band seams.
        let mut inplace = stars.clone();
        a.add_to(&mut inplace);
        let mut direct = stars.clone();
        for y in HALF..SIDE - HALF {
            for x in HALF..SIDE - HALF {
                let px = x as f64 * inv - 1.0;
                let py = y as f64 * inv - 1.0;
                let shapes = [1.0, px, py, px * px, px * py, py * py];
                let mut delta = 0.0_f64;
                for t in 0..TAPS {
                    let tap = f64::from(stars[[y + t / ACROSS - HALF, x + t % ACROSS - HALF]]);
                    let c = &a.parts[t * SHAPES..(t + 1) * SHAPES];
                    let poly: f64 = c.iter().zip(&shapes).map(|(u, v)| u * v).sum();
                    delta += tap * poly;
                }
                direct[[y, x]] += delta as f32;
            }
        }
        for (((y, x), &g), &e) in inplace.indexed_iter().zip(direct.iter()) {
            assert!(
                (g - e).abs() <= 1e-4 * e.abs().max(1.0),
                "at ({y}, {x}): got={g}, expected={e}"
            );
        }
    }
}
