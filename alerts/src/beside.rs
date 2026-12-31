use ndarray::{Array2, Zip};
use phot::Exposure;

/// An image that the same detector took of another part of the sky shortly before or
/// after. What is in the same pixels of both is not on the sky.
pub struct Beside {
    /// Without its sky, in units of the noise.
    image: Array2<f32>,
    before: bool,
}

/// What images beside have in the pixels of a candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fixed {
    /// How far the pixel stands out from those around it, in the image where it does
    /// so the least and the most.
    pub low: f64,
    pub high: f64,
    /// The logarithm of the brightest light in the images before.
    pub light: f64,
}

impl Beside {
    /// `mjd` is when the new image was taken.
    pub fn new(image: &Exposure, mjd: f64) -> Beside {
        let noise = image.noise as f32;
        Beside {
            image: Zip::from(&image.image).par_map_collect(|v| v / noise),
            before: image.mjd < mjd,
        }
    }

    /// The images must all have the shape of the new one.
    pub fn fixed(all: &[Beside], [y, x]: [usize; 2]) -> Fixed {
        let mut fixed = Fixed {
            low: f64::NAN,
            high: f64::NAN,
            light: f64::NAN,
        };
        for beside in all {
            let (ny, nx) = beside.image.dim();
            let y0 = y.saturating_sub(1);
            let y1 = (y + 2).min(ny);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 2).min(nx);
            let mut ring = [0.0_f32; 8];
            let mut n = 0usize;
            let mut max_light = 0.0_f32;
            let mut here = None;
            for b in y0..y1 {
                for a in x0..x1 {
                    let v = beside.image[[b, a]];
                    if !v.is_finite() {
                        continue;
                    }
                    if v > max_light {
                        max_light = v;
                    }
                    if (b, a) == (y, x) {
                        here = Some(v);
                    } else {
                        ring[n] = v;
                        n += 1;
                    }
                }
            }
            if beside.before {
                fixed.light = fixed.light.max(f64::from(1.0 + max_light).log10());
            }
            let Some(here) = here else {
                continue;
            };
            if n == 0 {
                continue;
            }
            let around = *ring[..n].select_nth_unstable_by(n / 2, f32::total_cmp).1;
            let spike = f64::from(here - around);
            fixed.low = fixed.low.min(spike);
            fixed.high = fixed.high.max(spike);
        }
        fixed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hot_pixel_stands_out_in_every_image() {
        let blank = || Array2::<f32>::zeros((9, 9));
        let mut images = [blank(), blank()];
        images[0][[4, 4]] = 30.0;
        images[1][[4, 4]] = 20.0;
        images[1][[6, 6]] = 1e4;
        let [first, second] = images;
        let all = [
            Beside {
                image: first,
                before: false,
            },
            Beside {
                image: second,
                before: true,
            },
        ];
        let hot = Beside::fixed(&all, [4, 4]);
        assert_eq!((hot.low, hot.high), (20.0, 30.0));
        let star = Beside::fixed(&all, [6, 6]);
        assert_eq!((star.low, star.high), (0.0, 1e4));
        assert!((star.light - 4.0).abs() < 1e-3);
        assert!(Beside::fixed(&[], [4, 4]).low.is_nan());
    }
}
