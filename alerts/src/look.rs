use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// The FWHM in pixels that RAPID gives to DAOFIND, and the diameter of its aperture.
const FWHM: f64 = 2.0;
const DIAMETER: f64 = 3.0;
/// DAOFIND's kernel reaches this many pixels from its middle.
const REACH: isize = 2;
const SIDE: usize = 2 * REACH as usize + 1;
type Box5 = [[f64; SIDE]; SIDE];

/// How a source looks, by the measures of DAOFIND and SExtractor that brokers cut on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Look {
    pub sharpness: f64,
    pub roundness: [f64; 2],
    /// The second moments `[xx, yy, xy]` under a window as wide as the PSF, in pixels.
    pub moments: [f64; 3],
    /// The flux in an aperture and its error, as if all light were in it.
    pub aperture: [f64; 2],
}

impl Look {
    /// `value` gives a pixel and its variance at a step from the one that a source is in,
    /// with the source above zero, and `offset` is where in its pixel it is.
    pub fn new(
        value: &dyn Fn([isize; 2]) -> Option<(f64, f64)>,
        offset: [f64; 2],
        star: &dyn Fn([isize; 2]) -> f64,
        scale: f64,
    ) -> Option<Look> {
        let light = |step| value(step).map_or(0.0, |(v, _)| v);
        // Cache the 11x11 patch read by DAOFIND (center in -1..=1, shape in -2..=2, kernel in -2..=2).
        const PAD: isize = 5;
        const PATCH: usize = 2 * PAD as usize + 1;
        let patch: [[f64; PATCH]; PATCH] = std::array::from_fn(|y| {
            std::array::from_fn(|x| light([y as isize - PAD, x as isize - PAD]))
        });
        let cached = |[y, x]: [isize; 2]| patch[(y + PAD) as usize][(x + PAD) as usize];
        let kernel = Kernel::cached();
        let steps = (-1..=1).flat_map(|y| (-1..=1).map(move |x| [y, x]));
        let top = steps.fold(([0; 2], kernel.convolve(&cached, [0; 2])), |best, step| {
            let v = kernel.convolve(&cached, step);
            if v > best.1 { (step, v) } else { best }
        });
        let (sharpness, roundness) = kernel.shape(&cached, top.0);
        let shares = aperture_shares(offset);
        let [flux, error] = apply_aperture(&shares, value)?;
        let [share, _] = apply_aperture(&shares, &|step| Some((star(step), 0.0)))?;
        let look = Look {
            sharpness,
            roundness,
            moments: moments(&light, offset, scale),
            aperture: [flux / share, error / share],
        };
        let known = look.sharpness.is_finite()
            && look.roundness.iter().all(|v| v.is_finite())
            && look.moments.iter().all(|v| v.is_finite())
            && look.aperture.iter().all(|v| v.is_finite());
        known.then_some(look)
    }
}

struct Kernel {
    gauss: Box5,
    inside: [[bool; SIDE]; SIDE],
    weights: Box5,
    count: f64,
}

fn boxed<T>(f: impl Fn(isize, isize) -> T) -> [[T; SIDE]; SIDE] {
    std::array::from_fn(|y| std::array::from_fn(|x| f(y as isize - REACH, x as isize - REACH)))
}

fn sum(values: &Box5) -> f64 {
    values.iter().flatten().sum()
}

impl Kernel {
    fn cached() -> &'static Kernel {
        static KERNEL: OnceLock<Kernel> = OnceLock::new();
        KERNEL.get_or_init(Kernel::new)
    }

    fn new() -> Kernel {
        let sigma = FWHM / (8.0 * 2_f64.ln()).sqrt();
        let gauss = boxed(|y, x| (-0.5 * (y * y + x * x) as f64 / (sigma * sigma)).exp());
        let inside = boxed(|y, x| y * y + x * x <= 4);
        let on = |y: isize, x: isize| {
            let p = [y, x].map(|v| (v + REACH) as usize);
            if inside[p[0]][p[1]] {
                gauss[p[0]][p[1]]
            } else {
                0.0
            }
        };
        let count = inside.iter().flatten().filter(|v| **v).count() as f64;
        let total = sum(&boxed(on));
        let norm = sum(&boxed(|y, x| on(y, x).powi(2))) - total * total / count;
        let weights = boxed(|y, x| {
            if y * y + x * x <= 4 {
                (on(y, x) - total / count) / norm
            } else {
                0.0
            }
        });
        Kernel {
            gauss,
            inside,
            weights,
            count,
        }
    }

    fn convolve(&self, light: &dyn Fn([isize; 2]) -> f64, at: [isize; 2]) -> f64 {
        sum(&boxed(|y, x| {
            self.weights[(y + REACH) as usize][(x + REACH) as usize] * light([at[0] + y, at[1] + x])
        }))
    }

    fn shape(&self, light: &dyn Fn([isize; 2]) -> f64, at: [isize; 2]) -> (f64, [f64; 2]) {
        let near = boxed(|y, x| light([at[0] + y, at[1] + x]));
        let middle = REACH as usize;
        let peak = near[middle][middle];
        let kept = near.iter().flatten().zip(self.inside.iter().flatten());
        let around: f64 = kept.filter(|(_, on)| **on).map(|(v, _)| v).sum::<f64>() - peak;
        let convolved = boxed(|y, x| match (y, x) {
            (0, 0) => 0.0,
            _ => self.convolve(light, [at[0] + y, at[1] + x]),
        });
        let sharpness = (peak - around / (self.count - 1.0)) / self.convolve(light, at);
        // Quarters that lie along x count less, and those along y more.
        let sides = boxed(|y, x| {
            let along_y = (y < 0 && x <= 0) || (y > 0 && x >= 0);
            let v = convolved[(y + REACH) as usize][(x + REACH) as usize];
            if along_y { v } else { -v }
        });
        let all: f64 = convolved.iter().flatten().map(|v| v.abs()).sum();
        let turned = boxed(|y, x| near[(x + REACH) as usize][(y + REACH) as usize]);
        let (along_y, along_x) = (self.height(&near), self.height(&turned));
        let second = 2.0 * (along_x - along_y) / (along_x + along_y);
        (sharpness, [2.0 * sum(&sides) / all, second])
    }

    /// The height of a Gaussian fitted to the sums of the rows.
    fn height(&self, near: &Box5) -> f64 {
        let weight = |i: usize| (REACH + 1 - (i as isize - REACH).abs()) as f64;
        let rows = |of: &Box5| -> [f64; SIDE] {
            std::array::from_fn(|y| (0..SIDE).map(|x| weight(x) * of[y][x]).sum())
        };
        let (data, model) = (rows(near), rows(&self.gauss));
        let total = |f: &dyn Fn(usize) -> f64| (0..SIDE).map(|i| weight(i) * f(i)).sum::<f64>();
        let weights = total(&|_| 1.0);
        let models = total(&|i| model[i]);
        let top = total(&|i| data[i] * model[i]) - total(&|i| data[i]) * models / weights;
        let bottom = total(&|i| model[i] * model[i]) - models * models / weights;
        if top > 0.0 { top / bottom } else { f64::NAN }
    }
}

pub const PARTS: usize = 5;

/// Steps from a source to parts of the pixels around it, with the pixel of each.
pub fn parts(half: isize, offset: [f64; 2]) -> impl Iterator<Item = ([isize; 2], [f64; 2])> {
    let part = |i: usize| (i as f64 + 0.5) / PARTS as f64 - 0.5;
    let pixels = (-half..=half).flat_map(move |y| (-half..=half).map(move |x| [y, x]));
    pixels.flat_map(move |step| {
        (0..PARTS * PARTS).map(move |i| {
            let inner = [part(i / PARTS), part(i % PARTS)];
            (step, [0, 1].map(|k| step[k] as f64 + inner[k] - offset[k]))
        })
    })
}

fn moments(light: &dyn Fn([isize; 2]) -> f64, offset: [f64; 2], scale: f64) -> [f64; 3] {
    let half = (4.0 * scale).ceil() as isize + 1;
    let side = (2 * half + 1) as usize;
    let inv_2s2 = -0.5 / (scale * scale);
    // The Gaussian window separates along y and x, so sum the 5 subpixel weights once per 1D index.
    let weights_1d = |off: f64| -> Vec<[f64; 3]> {
        (0..side)
            .map(|idx| {
                let d = idx as isize - half;
                let (mut w0, mut w1, mut w2) = (0.0, 0.0, 0.0);
                for i in 0..PARTS {
                    let inner = (i as f64 + 0.5) / PARTS as f64 - 0.5;
                    let c = d as f64 + inner - off;
                    let w = (inv_2s2 * c * c).exp();
                    w0 += w;
                    w1 += w * c;
                    w2 += w * c * c;
                }
                [w0, w1, w2]
            })
            .collect()
    };
    let wy = weights_1d(offset[0]);
    let wx = weights_1d(offset[1]);
    let (mut all, mut first, mut second) = (0.0, [0.0; 2], [0.0; 3]);
    for (iy, &[wy0, wy1, wy2]) in wy.iter().enumerate() {
        let sy = iy as isize - half;
        for (ix, &[wx0, wx1, wx2]) in wx.iter().enumerate() {
            let v = light([sy, ix as isize - half]);
            let v_wy0 = v * wy0;
            let v_wy1 = v * wy1;
            all += v_wy0 * wx0;
            first[0] += v_wy0 * wx1;
            first[1] += v_wy1 * wx0;
            second[0] += v_wy0 * wx2;
            second[1] += v * wy2 * wx0;
            second[2] += v_wy1 * wx1;
        }
    }
    let [x, y] = first.map(|v| v / all);
    let [xx, yy, xy] = second.map(|v| v / all);
    [xx - x * x, yy - y * y, xy - x * y]
}

const APERTURE_HALF: isize = 3; // (DIAMETER / 2.0).ceil() as isize + 1
const APERTURE_SIDE: usize = 2 * APERTURE_HALF as usize + 1;

fn aperture_shares(offset: [f64; 2]) -> [[f64; APERTURE_SIDE]; APERTURE_SIDE] {
    let mut shares = [[0.0; APERTURE_SIDE]; APERTURE_SIDE];
    let r2 = (DIAMETER / 2.0) * (DIAMETER / 2.0);
    let part_step = 1.0 / (PARTS * PARTS) as f64;
    for (step, [y, x]) in parts(APERTURE_HALF, offset) {
        if y * y + x * x <= r2 {
            shares[(step[0] + APERTURE_HALF) as usize][(step[1] + APERTURE_HALF) as usize] +=
                part_step;
        }
    }
    shares
}

fn apply_aperture(
    shares: &[[f64; APERTURE_SIDE]; APERTURE_SIDE],
    value: &dyn Fn([isize; 2]) -> Option<(f64, f64)>,
) -> Option<[f64; 2]> {
    let (mut flux, mut variance) = (0.0, 0.0);
    for (y, row) in shares.iter().enumerate() {
        for (x, &share) in row.iter().enumerate() {
            if share > 0.0 {
                let (v, var) = value([y as isize - APERTURE_HALF, x as isize - APERTURE_HALF])?;
                flux += share * v;
                variance += share * share * var;
            }
        }
    }
    Some([flux, variance.sqrt()])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of photutils 3 for the same pixels.
    #[test]
    fn shapes_are_those_of_daofind() {
        let value = |[y, x]: [isize; 2]| {
            let (v, u) = (y as f64 - 0.3, x as f64 + 0.2);
            let light = 100.0 * (-0.5 * (v * v / 0.9 + u * u / 1.6 + 0.4 * v * u)).exp();
            Some((light + f64::from((3 * y + 5 * x).rem_euclid(7) as i32), 4.0))
        };
        let look = Look::new(&value, [0.3, -0.2], &|_| 1.0, 0.8).unwrap();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} {b}");
        near(look.sharpness, SHARPNESS);
        near(look.roundness[0], ROUNDNESS[0]);
        near(look.roundness[1], ROUNDNESS[1]);
    }

    #[test]
    fn a_star_has_the_moments_and_the_flux_of_its_profile() {
        let scale: f64 = 1.3;
        let share = |d: f64| {
            let at = |i: usize| d - 0.5 + (i as f64 + 0.5) / 20.0;
            (0..20)
                .map(|i| (-0.5 * (at(i) / scale).powi(2)).exp())
                .sum::<f64>()
                / 20.0
        };
        let norm = scale * std::f64::consts::TAU.sqrt();
        let offset = [0.2, -0.4];
        let star = |[y, x]: [isize; 2]| {
            let light = share(y as f64 - offset[0]) * share(x as f64 - offset[1]);
            Some((1000.0 * light / (norm * norm), 1.0))
        };
        let look = Look::new(
            &star,
            offset,
            &|step| star(step).map_or(0.0, |v| v.0 / 1000.0),
            scale,
        )
        .unwrap();
        // The window makes the light half as wide in square.
        let half = scale * scale / 2.0;
        assert!((look.moments[0] - half).abs() < 0.1 && (look.moments[1] - half).abs() < 0.1);
        assert!(look.moments[2].abs() < 0.02);
        assert!((look.aperture[0] - 1000.0).abs() < 1e-6);
    }
    const SHARPNESS: f64 = 0.609_237_82;
    const ROUNDNESS: [f64; 2] = [-0.877_836_96, -0.369_846_96];

    #[test]
    fn separable_moments_match_pointwise() {
        let offset = [0.27, -0.34];
        let scale = 1.45;
        let light = |[y, x]: [isize; 2]| {
            let (dy, dx) = (y as f64 - offset[0], x as f64 - offset[1]);
            100.0 * (-0.5 * (dy * dy / 1.1 + dx * dx / 2.3 + 0.3 * dy * dx)).exp()
        };
        let fast = moments(&light, offset, scale);
        let half = (4.0 * scale).ceil() as isize + 1;
        let (mut all, mut first, mut second) = (0.0, [0.0; 2], [0.0; 3]);
        for (step, [y, x]) in parts(half, offset) {
            let v = light(step) * (-0.5 * (y * y + x * x) / (scale * scale)).exp();
            all += v;
            first = [first[0] + v * x, first[1] + v * y];
            second = [
                second[0] + v * x * x,
                second[1] + v * y * y,
                second[2] + v * x * y,
            ];
        }
        let [x, y] = first.map(|v| v / all);
        let [xx, yy, xy] = second.map(|v| v / all);
        let exact = [xx - x * x, yy - y * y, xy - x * y];
        for (a, b) in fast.into_iter().zip(exact) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }
}
