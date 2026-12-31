use crate::exposure::Exposure;
use crate::sky::median;

/// The farthest that two images' coordinates may be apart, in pixels.
const FARTHEST: f64 = 14.0;
/// Stars are the same when they are this close, once the images are aligned.
const SAME: f64 = 0.5;
/// Stars whose flux changed by more than this share do not count.
const STEADY: f64 = 0.15;
/// With fewer stars, the brightest sources of an image tell where it is.
const FEW: usize = 20;
/// By chance, no more than this many are found, and this many times the usual number.
const LUCK: [f64; 2] = [5.0, 3.0];
/// This many stars measured in both images place them better than all sources.
const PRECISE: usize = 5;

/// How the stars of one image compare with those of another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tie {
    /// The stars of the first image, or its brightest sources if it has few, that should be
    /// on the second one as well.
    pub expected: usize,
    /// Those with a source there.
    pub found: usize,
    /// How many of the brightest sources would be found in any other place, if those were
    /// compared; many of them can be cosmic rays.
    pub chance: Option<f64>,
    /// Where the second image has them, less where its coordinates place them,
    /// in pixels `[y, x]`.
    pub shift: [f64; 2],
    /// Their flux in the second image over that in the first, and the number of
    /// stars that tell: those fit to be measured in both.
    pub ratio: Option<(f64, usize)>,
}

impl Tie {
    /// Whether two images show the same sky: they share at least `least` stars and `share` of
    /// those that they should, or more of the brightest sources than by chance.
    pub fn is_same_sky(&self, least: usize, share: f64) -> bool {
        let enough = match self.chance {
            Some(chance) => LUCK[0] + LUCK[1] * chance,
            None => share * self.expected as f64,
        };
        self.found >= least && self.found as f64 >= enough
    }

    /// `None` when none of them falls near a source of the second.
    pub fn between(first: &Exposure, second: &Exposure) -> Option<Tie> {
        // An image has no stars this close to its edge.
        let edge = second.psf.reach() as f64 + 1.0;
        let inside = |at: &[f64; 2]| {
            at[0] > edge
                && at[1] > edge
                && at[0] < second.shape.0 as f64 - 1.0 - edge
                && at[1] < second.shape.1 as f64 - 1.0 - edge
        };
        let place = |at| second.wcs.locate(first.wcs.direction(at)).filter(inside);
        let stars = first.stars.iter();
        let stars = stars.filter_map(|star| Some((place(star.at)?, star.flux)));
        let stars: Vec<([f64; 2], f64)> = stars.collect();
        let few = first.stars.len() < FEW;
        let placed: Vec<[f64; 2]> = if few {
            first.landmarks.iter().filter_map(|at| place(*at)).collect()
        } else {
            stars.iter().map(|star| star.0).collect()
        };
        // Sort second.sources by row so each placed star only checks sources within FARTHEST.
        let mut sorted_sources = second.sources.clone();
        sorted_sources.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        let farthest2 = FARTHEST * FARTHEST;
        let same2 = SAME * SAME;
        let mut votes: Vec<[f64; 2]> = Vec::new();
        for &at in &placed {
            let lo = sorted_sources.partition_point(|s| s[0] < at[0] - FARTHEST);
            for s in &sorted_sources[lo..] {
                let dy = s[0] - at[0];
                if dy >= FARTHEST {
                    break;
                }
                let dx = s[1] - at[1];
                if dy * dy + dx * dx < farthest2 {
                    votes.push([dy, dx]);
                }
            }
        }
        let mut shift = best_shift(&mut votes)?;
        let middle = |pts: &[[f64; 2]]| {
            [0, 1].map(|i| median(&mut pts.iter().map(|v| v[i]).collect::<Vec<_>>()))
        };
        let near_votes = |sh: [f64; 2]| -> Vec<[f64; 2]> {
            let start = votes.partition_point(|v| v[0] <= sh[0] - SAME);
            let mut out = Vec::new();
            for &v in &votes[start..] {
                let dy = v[0] - sh[0];
                if dy >= SAME {
                    break;
                }
                let dx = v[1] - sh[1];
                if dy * dy + dx * dx < same2 {
                    out.push(v);
                }
            }
            out
        };
        for _ in 0..3 {
            let pts = near_votes(shift);
            shift = middle(&pts);
        }
        let found = near_votes(shift).len();

        let (shifts, mut ratios): (Vec<[f64; 2]>, Vec<f64>) = stars
            .iter()
            .flat_map(|(at, flux)| {
                second
                    .stars
                    .iter()
                    .map(move |star| (difference(star.at, *at), star.flux / flux))
            })
            .filter(|(v, _)| distance(*v, shift) < SAME)
            .unzip();
        if shifts.len() >= PRECISE {
            shift = middle(&shifts);
        }
        let typical = median(&mut ratios);
        ratios.retain(|r| (r / typical).ln().abs() < STEADY);
        Some(Tie {
            expected: placed.len(),
            found,
            chance: few.then(|| votes.len() as f64 * (SAME / FARTHEST).powi(2)),
            shift,
            ratio: (!ratios.is_empty()).then(|| (median(&mut ratios), ratios.len())),
        })
    }
}

fn difference(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let [y, x] = difference(a, b);
    y.hypot(x)
}

/// Sorts `votes` by `(dy, dx)` and picks the shift with the most votes within
/// `SAME`; ties go to the shift closest to zero, then smallest `(dy, dx)`.
fn best_shift(votes: &mut [[f64; 2]]) -> Option<[f64; 2]> {
    if votes.is_empty() {
        return None;
    }
    votes.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let same2 = SAME * SAME;
    let mut best_count = 0usize;
    let mut best = votes[0];
    let mut best_norm2 = f64::INFINITY;
    let mut lo = 0usize;
    for &v in votes.iter() {
        while votes[lo][0] <= v[0] - SAME {
            lo += 1;
        }
        let mut count = 0usize;
        for &u in &votes[lo..] {
            let dy = u[0] - v[0];
            if dy >= SAME {
                break;
            }
            let dx = u[1] - v[1];
            if dy * dy + dx * dx < same2 {
                count += 1;
            }
        }
        let norm2 = v[0] * v[0] + v[1] * v[1];
        if count > best_count || (count == best_count && norm2 < best_norm2) {
            best_count = count;
            best = v;
            best_norm2 = norm2;
        }
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_vote_clusters_pick_smallest_shift() {
        let mut a = vec![[3.0, 0.0], [3.1, 0.0], [0.2, -0.1], [0.3, -0.1]];
        let mut b = vec![[0.3, -0.1], [3.1, 0.0], [0.2, -0.1], [3.0, 0.0]];
        assert_eq!(best_shift(&mut a), Some([0.2, -0.1]));
        assert_eq!(best_shift(&mut b), Some([0.2, -0.1]));
    }
}
