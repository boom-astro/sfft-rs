//! What the spikes of bright stars leave in a difference. They turn with the telescope, so
//! they are only gone if the references had the same roll.

use ndarray::{Array2, Axis, Zip, s};
use phot::{Exposure, Spikes};
use rayon::prelude::*;

use crate::scene::Earlier;
use crate::subtract::MEDIAN;

/// Spikes are left if their pixels around a cell of this many on a side have so many times
/// the variance they should. What is left is alike in so many pixels.
const CELL: usize = 32;
const LEFT: f32 = 1.5;
const ALIKE: f32 = 4.0;
/// How far from a spike its light may be, in pixels.
const BESIDE: usize = 3;

/// The spikes of a new image's stars, in itself and in its references.
pub struct Spiky {
    spikes: Spikes,
    stars: Vec<[f64; 2]>,
    /// On the new image.
    marked: Array2<bool>,
}

impl Spiky {
    /// Where stars crowd, spikes are everywhere.
    pub fn find(science: &Exposure) -> Option<Spiky> {
        let spikes = science.camera.spikes.filter(|_| !science.crowded)?;
        let stars = spikes.stars(science.image.view(), science.noise);
        let marked = spikes.mark(science.image.view(), science.noise, &stars);
        Some(Spiky {
            spikes,
            stars,
            marked,
        })
    }

    /// Adds those that the same stars have in a reference.
    pub fn add(&mut self, reference: &Exposure, Earlier { there, back, .. }: &Earlier) {
        let (ny, nx) = reference.image.dim();
        let stars = self.stars.iter().map(|star| back.at(*star));
        let on =
            |at: &[f64; 2]| (0.0..ny as f64).contains(&at[0]) && (0.0..nx as f64).contains(&at[1]);
        let stars: Vec<[f64; 2]> = stars.filter(on).collect();
        let marked = self
            .spikes
            .mark(reference.image.view(), reference.noise, &stars);
        for ((y, x), _) in marked.indexed_iter().filter(|(_, on)| **on) {
            let at = there.at([y as f64, x as f64]).map(|v| v.round() as isize);
            // The next ones too, as the pixels of the two are not on top of each other.
            for p in (-1..=1).flat_map(|y| (-1..=1).map(move |x| [at[0] + y, at[1] + x])) {
                if let Some(on) = self.marked.get_mut(p.map(|v| v as usize)) {
                    *on = true;
                }
            }
        }
    }

    /// What they leave in the difference.
    pub fn left(self, image: &Array2<f32>, variance: &Array2<f32>) -> LeftBySpikes {
        LeftBySpikes::measure(self.marked, image, variance)
    }
}

/// The noise that spikes leave.
pub struct LeftBySpikes {
    spikes: Array2<bool>,
    /// How many times more the variance of their pixels is than it should be, per cell.
    more: Array2<f32>,
}

impl LeftBySpikes {
    /// A new source is on too few of the pixels of spikes to count.
    fn measure(spikes: Array2<bool>, image: &Array2<f32>, variance: &Array2<f32>) -> LeftBySpikes {
        let (ny, nx) = image.dim();
        let around = |i: usize, n: usize| {
            (i * CELL).saturating_sub(CELL / 2)..((i + 1) * CELL + CELL / 2).min(n)
        };
        let cell = |(y, x): (usize, usize)| {
            let part = s![around(y, ny), around(x, nx)];
            let mut squares = Vec::new();
            Zip::from(image.slice(part))
                .and(variance.slice(part))
                .and(spikes.slice(part))
                .for_each(|v, variance, on| {
                    if *on && v.is_finite() {
                        squares.push(v * v / variance);
                    }
                });
            if squares.is_empty() {
                return 1.0;
            }
            let middle = squares.len() / 2;
            *squares.select_nth_unstable_by(middle, f32::total_cmp).1 / MEDIAN
        };
        let cells = [ny, nx].map(|n| n.div_ceil(CELL));
        let all: Vec<_> = ndarray::indices(cells).into_iter().collect();
        let all: Vec<f32> = all.into_par_iter().map(cell).collect();
        let more = Array2::from_shape_vec(cells, all).expect("one for each cell");
        LeftBySpikes {
            spikes: widened(spikes, BESIDE),
            more,
        }
    }

    /// Adds it to the variance and to the part of that which is from bright sources. Gives
    /// the pixels where spikes are left.
    pub fn add_to(self, variance: &mut Array2<f32>, doubt: &mut Array2<f32>) -> Array2<bool> {
        let mut spikes = self.spikes;
        Zip::indexed(variance)
            .and(doubt)
            .and(&mut spikes)
            .par_for_each(|(y, x), v, doubt, on| {
                let more = self.more[[y / CELL, x / CELL]];
                *on &= more > LEFT;
                if *on {
                    let own = *v * (1.0 - *doubt);
                    *v *= 1.0 + ALIKE * (more - 1.0);
                    *doubt = 1.0 - own / *v;
                }
            });
        spikes
    }
}

/// With the pixels no more than so many away along either axis.
fn widened(mut mask: Array2<bool>, by: usize) -> Array2<bool> {
    for axis in [Axis(0), Axis(1)] {
        for mut line in mask.lanes_mut(axis) {
            let on: Vec<usize> = (0..line.len()).filter(|i| line[*i]).collect();
            for i in on {
                let end = (i + by + 1).min(line.len());
                line.slice_mut(s![i.saturating_sub(by)..end]).fill(true);
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spikes_are_noise_only_where_they_are_left() {
        let mut spikes = Array2::from_elem((64, 128), false);
        spikes.slice_mut(s![10..14, ..]).fill(true);
        let noise = |(y, x): (usize, usize)| ((y + x) % 3) as f32 * 0.7 - 0.7;
        let mut image = Array2::from_shape_fn((64, 128), noise);
        image.slice_mut(s![10..14, 80..]).fill(4.0);
        image.slice_mut(s![10..13, 5..8]).fill(50.0);
        let mut variance = Array2::ones((64, 128));
        let mut doubt = Array2::zeros((64, 128));
        let left = LeftBySpikes::measure(spikes, &image, &variance);
        let left = left.add_to(&mut variance, &mut doubt);
        for (p, on) in left
            .indexed_iter()
            .filter(|(p, _)| !(64..96).contains(&p.1))
        {
            assert_eq!(*on, (7..17).contains(&p.0) && p.1 >= 96, "{p:?}");
            assert_eq!(*on, variance[p] > 100.0 && doubt[p] > 0.99, "{p:?}");
            assert_eq!(*on, variance[p] > 1.0 || doubt[p] > 0.0, "{p:?}");
        }
    }
}
