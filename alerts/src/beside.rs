use std::path::Path;

use ndarray::Array2;
use phot::{Image, Sky};

use crate::Error;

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
    pub fn open(path: &Path, mjd: f64) -> Result<Beside, Error> {
        let mut image = Image::open(path, [0.0; 2])?;
        let sky = Sky::measure(image.data.view(), image.camera.sky_cell);
        sky.subtract(&mut image.data);
        let noise = sky.noise([0, 0], image.data.dim()) as f32;
        image.data.mapv_inplace(|v| v / noise);
        Ok(Beside {
            image: image.data,
            before: image.mjd < mjd,
        })
    }

    /// The images must all have the shape of the new one.
    pub fn fixed(all: &[Beside], [y, x]: [usize; 2]) -> Fixed {
        let mut fixed = Fixed {
            low: f64::NAN,
            high: f64::NAN,
            light: f64::NAN,
        };
        for beside in all {
            let near = |y: usize, x: usize| beside.image.get([y, x]).copied();
            let ends = |c: usize| c.saturating_sub(1)..c + 2;
            let around = ends(y).flat_map(|b| ends(x).map(move |a| (b, a)));
            let values = around.filter_map(|(b, a)| Some(((b, a), near(b, a)?)));
            let mut values: Vec<_> = values.filter(|(_, v)| v.is_finite()).collect();
            if beside.before {
                let light = values.iter().map(|(_, v)| *v).fold(0.0, f32::max);
                fixed.light = fixed.light.max(f64::from(1.0 + light).log10());
            }
            let Some(here) = near(y, x).filter(|v| v.is_finite()) else {
                continue;
            };
            values.retain(|(p, _)| *p != (y, x));
            if values.is_empty() {
                continue;
            }
            let middle = values.len() / 2;
            let around = values
                .select_nth_unstable_by(middle, |a, b| a.1.total_cmp(&b.1))
                .1
                .1;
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
