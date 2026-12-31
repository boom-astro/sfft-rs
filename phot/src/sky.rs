use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

const CLIP: f64 = 3.0;
const CLIPS: usize = 10;
/// The most that the sky's noise is above that of its electrons.
const ABOVE: f64 = 1.1;

/// The brightness of the sky and its noise, measured in cells of the image.
pub struct Sky {
    /// Side of a cell, in pixels.
    cell: usize,
    /// With two more cells on every side, which continue the slope at the edge.
    level: Array2<f64>,
    noise: Array2<f64>,
}

impl Sky {
    /// From the pixels of an image that are not NaN.
    pub fn measure(image: ArrayView2<f32>, side: usize) -> Sky {
        let (ny, nx) = image.dim();
        let cells = (ny.div_ceil(side), nx.div_ceil(side));
        let measured: Vec<(f64, f64)> = (0..cells.0 * cells.1)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(side * side),
                |values, i| {
                    let (y, x) = (i / cells.1 * side, i % cells.1 * side);
                    let cell =
                        image.slice(ndarray::s![y..(y + side).min(ny), x..(x + side).min(nx)]);
                    values.clear();
                    values.extend(cell.iter().filter(|v| !v.is_nan()).map(|&v| f64::from(v)));
                    if values.len() * 2 < cell.len() {
                        return (f64::NAN, f64::NAN);
                    }
                    let Clipped { mean, median, std } = clipped(values);
                    // The mode of a skewed distribution, as SExtractor estimates it.
                    let skewed = (mean - median).abs() >= 0.3 * std;
                    (
                        if skewed {
                            median
                        } else {
                            2.5 * median - 1.5 * mean
                        },
                        std,
                    )
                },
            )
            .collect();
        let grid = |f: fn(&(f64, f64)) -> f64| {
            Array2::from_shape_vec(cells, measured.iter().map(f).collect()).unwrap()
        };
        Sky {
            cell: side,
            level: extend(&smooth(grid(|m| m.0))),
            noise: smooth(grid(|m| m.1)),
        }
    }

    /// Subtracts the sky from the image it was measured in.
    pub fn subtract(&self, image: &mut Array2<f32>) {
        let along: Vec<_> = (0..image.ncols()).map(|x| cubic(x, self.cell)).collect();
        let cols = self.level.ncols();
        image
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each_init(
                || vec![0.0; cols],
                |line, (y, mut row)| {
                    let wy = cubic(y, self.cell);
                    let r0 = self.level.row(wy[0].0);
                    let r1 = self.level.row(wy[1].0);
                    let r2 = self.level.row(wy[2].0);
                    let r3 = self.level.row(wy[3].0);
                    let (w0, w1, w2, w3) = (wy[0].1, wy[1].1, wy[2].1, wy[3].1);
                    for j in 0..cols {
                        line[j] = w0 * r0[j] + w1 * r1[j] + w2 * r2[j] + w3 * r3[j];
                    }
                    for (v, wx) in row.iter_mut().zip(&along) {
                        let sky = wx[0].1 * line[wx[0].0]
                            + wx[1].1 * line[wx[1].0]
                            + wx[2].1 * line[wx[2].0]
                            + wx[3].1 * line[wx[3].0];
                        *v = (f64::from(*v) - sky) as f32;
                    }
                },
            );
    }

    /// Limits the noise to what the electrons of the sky explain, at `gain` of them per
    /// unit and with `read` more from reading a pixel. Faint stars that nobody sees
    /// scatter a crowded sky more, but a subtraction takes them away. A sky below its
    /// scatter was subtracted before, and its electrons are not known.
    pub fn limit_noise(&mut self, gain: f64, read: f64) {
        for ((y, x), noise) in self.noise.indexed_iter_mut() {
            // The level has two more cells on every side.
            let level = self.level[[y + 2, x + 2]];
            if level > *noise {
                *noise = noise.min(ABOVE * (gain * level + read * read).sqrt() / gain);
            }
        }
    }

    /// The error of every pixel of an image without its sky: that of the sky, and of
    /// the sources' light at this many electrons per unit.
    pub fn error(&self, image: &Array2<f32>, gain: f64) -> Array2<f32> {
        Zip::indexed(image).par_map_collect(|(y, x), &v| {
            let sky = self.noise[[y / self.cell, x / self.cell]];
            (sky * sky + f64::from(v).max(0.0) / gain).sqrt() as f32
        })
    }

    /// The typical noise of a sky pixel in a part of the image.
    pub fn noise(&self, origin: [usize; 2], shape: (usize, usize)) -> f64 {
        let cells = |start: usize, n: usize| start / self.cell..(start + n).div_ceil(self.cell);
        let part = self.noise.slice(ndarray::s![
            cells(origin[0], shape.0),
            cells(origin[1], shape.1)
        ]);
        median(&mut part.iter().copied().collect::<Vec<_>>())
    }
}

struct Clipped {
    mean: f64,
    median: f64,
    std: f64,
}

/// The mean, median and scatter of values within three times their scatter.
fn clipped(values: &mut Vec<f64>) -> Clipped {
    let mut out = Clipped {
        mean: f64::NAN,
        median: f64::NAN,
        std: f64::NAN,
    };
    for _ in 0..=CLIPS {
        let n = values.len() as f64;
        out.mean = values.iter().sum::<f64>() / n;
        out.std = (values.iter().map(|v| (v - out.mean).powi(2)).sum::<f64>() / n).sqrt();
        out.median = median(values);
        let before = values.len();
        values.retain(|v| (v - out.median).abs() <= CLIP * out.std);
        if values.len() == before {
            break;
        }
    }
    out
}

pub fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let (n, half) = (values.len(), values.len() / 2);
    let (below, &mut upper, _) = values.select_nth_unstable_by(half, f64::total_cmp);
    if n % 2 == 1 {
        return upper;
    }
    (below.iter().copied().fold(f64::MIN, f64::max) + upper) / 2.0
}

/// The median of each cell and its eight neighbours.
fn smooth(mut grid: Array2<f64>) -> Array2<f64> {
    fill(&mut grid);
    // Continued beyond the edges, so that a slope leaves the outer cells as they are.
    let extended = extend(&grid);
    Array2::from_shape_fn(grid.dim(), |(y, x)| {
        let around = extended.slice(ndarray::s![y + 1..y + 4, x + 1..x + 4]);
        median(&mut around.iter().copied().collect::<Vec<_>>())
    })
}

/// Gives cells without a measurement the median of the nearest ones.
fn fill(grid: &mut Array2<f64>) {
    let measured = grid.clone();
    let (ny, nx) = grid.dim();
    for ((y, x), value) in grid.indexed_iter_mut().filter(|(_, v)| v.is_nan()) {
        *value = (1..ny.max(nx))
            .map(|reach| {
                let near = |i: usize, n: usize| i.saturating_sub(reach)..(i + reach + 1).min(n);
                let around = measured.slice(ndarray::s![near(y, ny), near(x, nx)]);
                median(
                    &mut around
                        .iter()
                        .copied()
                        .filter(|v| !v.is_nan())
                        .collect::<Vec<_>>(),
                )
            })
            .find(|v| !v.is_nan())
            .unwrap_or(0.0);
    }
}

/// The grid with two more cells on every side, which continue its slope.
fn extend(grid: &Array2<f64>) -> Array2<f64> {
    let (ny, nx) = grid.dim();
    // The cells and weights that give a cell's value.
    let from = |i: usize, n: usize| match i as f64 - 2.0 {
        i if i < 0.0 => [(0, 1.0 - i), (1.min(n - 1), i)],
        i if i < n as f64 => [(i as usize, 1.0), (0, 0.0)],
        i => {
            let beyond = i - (n - 1) as f64;
            [(n - 1, 1.0 + beyond), (n.saturating_sub(2), -beyond)]
        }
    };
    Array2::from_shape_fn((ny + 4, nx + 4), |(y, x)| {
        let along = |y: usize| {
            from(x, nx)
                .iter()
                .map(|&(x, w)| w * grid[[y, x]])
                .sum::<f64>()
        };
        from(y, ny).iter().map(|&(y, w)| w * along(y)).sum()
    })
}

/// The four cells around a pixel, as numbered in the extended grid, and their
/// weights in a cubic between their centres.
fn cubic(pixel: usize, cell: usize) -> [(usize, f64); 4] {
    let position = (pixel as f64 + 0.5) / cell as f64 + 1.5;
    let first = position.floor();
    let t = position - first;
    let weights = [
        t * (-0.5 + t * (1.0 - 0.5 * t)),
        1.0 + t * t * (-2.5 + 1.5 * t),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        t * t * (-0.5 + 0.5 * t),
    ];
    std::array::from_fn(|i| (first as usize + i - 1, weights[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slope_with_sources_and_missing_cells_is_removed() {
        let slope = |y: usize, x: usize| 5.0 + 0.002 * y as f64 - 0.001 * x as f64;
        let mut image = Array2::from_shape_fn((300, 420), |(y, x)| {
            // Scatter without a pattern that lines up with the cells.
            let noise = ((y * 7919 + x * 104_729) % 1000) as f64 / 1000.0 - 0.5;
            let source = if (y % 40).max(x % 40) < 3 { 50.0 } else { 0.0 };
            (slope(y, x) + 0.1 * noise + source) as f32
        });
        image
            .slice_mut(ndarray::s![64..128, 128..192])
            .fill(f32::NAN);
        let sky = Sky::measure(image.view(), 64);
        let noise = sky.noise([0, 0], (300, 420));
        assert!((noise - 0.1 / 12_f64.sqrt()).abs() < 0.03, "noise {noise}");
        sky.subtract(&mut image);
        for (y, x) in [(150, 210), (40, 300), (10, 10), (290, 410)] {
            let left: Vec<f64> = image
                .slice(ndarray::s![y - 8..y + 8, x - 8..x + 8])
                .iter()
                .map(|&v| f64::from(v))
                .filter(|v| v.abs() < 1.0)
                .collect();
            let mean = left.iter().sum::<f64>() / left.len() as f64;
            assert!(mean.abs() < 0.015, "{mean} left at {y}, {x}");
        }
    }

    #[test]
    fn unseen_stars_do_not_count_as_noise() {
        // Four electrons per unit, so that the noise of the sky is 10.
        let (gain, sky) = (4.0, 400.0);
        let mut image = Array2::from_shape_fn((256, 256), |(y, x)| {
            let noise = ((y * 7919 + x * 104_729) % 1000) as f32 / 1000.0 - 0.5;
            sky + 10.0 * 12_f32.sqrt() * noise
        });
        let mut quiet = Sky::measure(image.view(), 128);
        let before = quiet.noise([0, 0], (256, 256));
        quiet.limit_noise(gain, 0.0);
        assert_eq!(quiet.noise([0, 0], (256, 256)), before);
        let mut without_sky = Sky::measure(image.mapv(|v| v - sky).view(), 128);
        without_sky.limit_noise(gain, 0.0);
        let after = without_sky.noise([0, 0], (256, 256));
        assert!((after / before - 1.0).abs() < 1e-3, "{after}, {before}");
        for i in 0..6000 {
            let (y, x) = (i * 7919 % 255, i * 104_729 % 253);
            let mut star = image.slice_mut(ndarray::s![y..y + 2, x..x + 2]);
            star += (i % 7) as f32 * 8.0;
        }
        let mut crowded = Sky::measure(image.view(), 128);
        let before = crowded.noise([0, 0], (256, 256));
        crowded.limit_noise(gain, 0.0);
        let after = crowded.noise([0, 0], (256, 256));
        assert!(
            before > 15.0 && (10.0..12.0).contains(&after),
            "{before}, {after}"
        );
    }

    #[test]
    fn medians_of_odd_and_even_counts() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), 2.5);
        assert!(median(&mut []).is_nan());
    }
}
