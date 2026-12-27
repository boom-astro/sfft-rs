//! Convolutions of large images with short filters, one block of the image at a
//! time (overlap-save), so that no transform is larger than a block.

use std::ops::Mul;

use ndarray::{Array2, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

use crate::Pixel;
use crate::fourier::{Fft2, Spectrum, Work, even_fast_size};

/// Beyond this many pixels a block and its transform leave a core's cache.
const CACHED: usize = 640 * 640;
/// The extra cost of a transform that does.
const UNCACHED_COST: f64 = 1.3;

pub(crate) struct Blocks {
    shape: [usize; 2],
    pub fft: Fft2,
    /// The pixels of the result that one block gives.
    step: [usize; 2],
    /// The pixels of a block before those.
    lead: usize,
}

impl Blocks {
    /// For filters that reach `reach` pixels from their centre, on images that
    /// count as zero beyond their edges.
    pub fn new(shape: [usize; 2], reach: usize) -> Self {
        let threads = rayon::current_num_threads();
        let cost = |grid: [usize; 2], blocks: usize| {
            let pixels = grid[0] * grid[1];
            let slow = if pixels > CACHED { UNCACHED_COST } else { 1.0 };
            blocks.div_ceil(threads) as f64 * pixels as f64 * (pixels as f64).log2() * slow
        };
        let whole = shape.map(|n| even_fast_size(n + reach));
        let mut best = (cost(whole, 1), whole, shape, 0);
        let mut side = even_fast_size(4 * reach + 32);
        while side < whole[0].max(whole[1]) {
            let step = side - 2 * reach;
            let blocks = shape[0].div_ceil(step) * shape[1].div_ceil(step);
            let cost = cost([side; 2], blocks);
            if cost < best.0 {
                best = (cost, [side; 2], [step; 2], reach);
            }
            side = even_fast_size(side + 1);
        }
        let (_, grid, step, lead) = best;
        Blocks {
            shape,
            fft: Fft2::new(grid),
            step,
            lead,
        }
    }

    /// One block that holds the image and `pad` more pixels.
    pub fn whole(shape: [usize; 2], pad: usize) -> Self {
        Blocks {
            shape,
            fft: Fft2::new(shape.map(|n| even_fast_size(n + pad))),
            step: shape,
            lead: 0,
        }
    }

    /// For images that wrap around at their edges.
    pub fn periodic(shape: [usize; 2]) -> Self {
        Blocks {
            shape,
            fft: Fft2::new(shape),
            step: shape,
            lead: 0,
        }
    }

    pub fn is_periodic(&self) -> bool {
        [self.fft.n0, self.fft.n1] == self.shape
    }

    /// The sum of the images, each convolved with the filter whose transform on
    /// the grid of `fft` comes with it.
    pub fn convolve<P, Q, T>(&self, parts: &[(ArrayView2<P>, &[T])]) -> Array2<Q>
    where
        P: Pixel,
        Q: Pixel,
        T: Copy + Sync,
        Complex64: Mul<T, Output = Complex64>,
    {
        if self.step == self.shape && rayon::current_num_threads() > 1 {
            return self.convolve_at_once(parts);
        }
        let mut out = Array2::from_elem((self.shape[0], self.shape[1]), Q::from_value(0.0));
        let mut blocks: Vec<([usize; 2], ArrayViewMut2<Q>)> = Vec::new();
        for (i, mut band) in out.axis_chunks_iter_mut(Axis(0), self.step[0]).enumerate() {
            let mut start = 0;
            while !band.is_empty() {
                let width = self.step[1].min(band.ncols());
                let (block, rest) = band.split_at(Axis(1), width);
                blocks.push(([i * self.step[0], start], block));
                band = rest;
                start += width;
            }
        }
        blocks.into_par_iter().for_each_init(
            || (self.fft.work(), Vec::new(), Vec::new()),
            |(work, sum, part), (start, mut out)| {
                let mut empty = true;
                for (image, filter) in parts {
                    if empty {
                        if self.block(*image, start, sum, work) {
                            sum.iter_mut().zip(*filter).for_each(|(s, f)| *s = *s * *f);
                            empty = false;
                        }
                    } else if self.block(*image, start, part, work) {
                        let products = part.iter().zip(*filter).map(|(v, f)| *v * *f);
                        sum.iter_mut().zip(products).for_each(|(s, v)| *s += v);
                    }
                }
                if empty {
                    return;
                }
                self.fft.inverse_rows(sum, work, |y, row| {
                    if let Some(y) = y.checked_sub(self.lead)
                        && y < out.nrows()
                    {
                        let row = &row[self.lead..self.lead + out.ncols()];
                        out.row_mut(y)
                            .iter_mut()
                            .zip(row)
                            .for_each(|(o, v)| *o = Q::from_value(*v));
                    }
                });
            },
        );
        out
    }

    /// [`convolve`](Self::convolve) for a single block, its transforms shared
    /// among the threads.
    fn convolve_at_once<P, Q, T>(&self, parts: &[(ArrayView2<P>, &[T])]) -> Array2<Q>
    where
        P: Pixel,
        Q: Pixel,
        T: Copy + Sync,
        Complex64: Mul<T, Output = Complex64>,
    {
        let mut sum: Spectrum = Vec::new();
        for (image, filter) in parts {
            let mut part = self.fft.image(*image);
            part.par_iter_mut()
                .zip(*filter)
                .for_each(|(v, f)| *v = *v * *f);
            if sum.is_empty() {
                sum = part;
            } else {
                sum.par_iter_mut().zip(&part).for_each(|(s, v)| *s += v);
            }
        }
        let image = self.fft.image_of(&sum);
        image
            .slice(s![..self.shape[0], ..self.shape[1]])
            .mapv(Q::from_value)
    }

    /// Transforms the block around the pixels from `start` on; false when the
    /// image is zero there.
    fn block<P: Pixel>(
        &self,
        image: ArrayView2<P>,
        start: [usize; 2],
        spectrum: &mut Vec<Complex64>,
        work: &mut Work,
    ) -> bool {
        // The part of the image under the block, and where it begins there.
        let range = |axis: usize| {
            let first = start[axis].saturating_sub(self.lead);
            let last =
                (start[axis] + [self.fft.n0, self.fft.n1][axis] - self.lead).min(self.shape[axis]);
            (first..last, first + self.lead - start[axis])
        };
        let ((rows, top), (columns, left)) = (range(0), range(1));
        let image = image.slice_move(s![rows, columns]);
        if image.iter().all(|v| v.value() == 0.0) {
            return false;
        }
        self.fft.forward_rows(spectrum, work, |y, row| {
            let Some(y) = y.checked_sub(top).filter(|y| *y < image.nrows()) else {
                return false;
            };
            row[..left].fill(0.0);
            row[left + image.ncols()..].fill(0.0);
            row[left..]
                .iter_mut()
                .zip(image.row(y))
                .for_each(|(r, v)| *r = v.value());
            true
        });
        true
    }
}
