use crate::exposure::Exposure;
use crate::psf::solve3;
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
/// This many also tell how the shift changes across the image.
const SLOPED: usize = 30;
/// Stars this many times farther from the others than usual are not the same.
const APART: f64 = 4.5;

/// A position, and by how much a star there is off.
type Seen = ([f64; 2], [f64; 2]);

/// How far the sky is from where an image's coordinates place it, in pixels `[y, x]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Shift {
    middle: [f64; 2],
    /// At the middle, and the change per pixel along y and x.
    parts: [[f64; 3]; 2],
    /// The covariance of the three parts, from the scatter of the stars.
    spread: [[f64; 3]; 3],
}

impl Shift {
    /// The same everywhere.
    pub fn even([y, x]: [f64; 2]) -> Shift {
        Shift {
            middle: [0.0; 2],
            parts: [[y, 0.0, 0.0], [x, 0.0, 0.0]],
            spread: [[0.0; 3]; 3],
        }
    }

    /// The one closest to these at their positions, without those far from most others.
    fn through(mut seen: Vec<Seen>, middle: [f64; 2]) -> Option<Shift> {
        loop {
            if seen.len() < SLOPED {
                return None;
            }
            let (mut a, mut b) = ([[0.0; 3]; 3], [[0.0; 3]; 2]);
            for (at, v) in &seen {
                let terms = [1.0, at[0] - middle[0], at[1] - middle[1]];
                for i in 0..3 {
                    (0..3).for_each(|j| a[i][j] += terms[i] * terms[j]);
                    (0..2).for_each(|k| b[k][i] += terms[i] * v[k]);
                }
            }
            let parts = [solve3(a, b[0])?, solve3(a, b[1])?];
            let mut shift = Shift {
                middle,
                parts,
                spread: [[0.0; 3]; 3],
            };
            let far = |(at, v): &Seen| distance(*v, shift.at(*at));
            let typical = median(&mut seen.iter().map(far).collect::<Vec<_>>());
            let all = seen.len();
            seen.retain(|one| far(one) <= APART * typical);
            if seen.len() == all {
                let one = |i: usize| [0, 1, 2].map(|j| if i == j { typical.powi(2) } else { 0.0 });
                shift.spread = [solve3(a, one(0))?, solve3(a, one(1))?, solve3(a, one(2))?];
                return Some(shift);
            }
        }
    }

    /// Whether stars told how it changes across the image.
    pub fn is_sloped(&self) -> bool {
        self.parts
            .iter()
            .any(|[_, dy, dx]| *dy != 0.0 || *dx != 0.0)
    }

    pub fn at(&self, at: [f64; 2]) -> [f64; 2] {
        let from = difference(at, self.middle);
        self.parts
            .map(|[v, dy, dx]| v + dy * from[0] + dx * from[1])
    }

    /// Where the sky is that the coordinates place here.
    pub fn there(&self, at: [f64; 2]) -> [f64; 2] {
        let shift = self.at(at);
        [at[0] + shift[0], at[1] + shift[1]]
    }

    /// Where the coordinates place the sky that is here.
    pub fn back(&self, at: [f64; 2]) -> [f64; 2] {
        let [[_, a, b], [_, c, d]] = self.parts;
        let (a, d) = (1.0 + a, 1.0 + d);
        let [y, x] = difference(difference(at, self.middle), self.parts.map(|part| part[0]));
        let area = a * d - b * c;
        [
            self.middle[0] + (d * y - b * x) / area,
            self.middle[1] + (a * x - c * y) / area,
        ]
    }

    /// How far off this can be, in pixels: it grows away from the stars.
    pub fn error(&self, at: [f64; 2]) -> f64 {
        let from = difference(at, self.middle);
        let terms = [1.0, from[0], from[1]];
        let of = |row: &[f64; 3]| row.iter().zip(terms).map(|(a, b)| a * b).sum::<f64>();
        let variance: f64 = self
            .spread
            .iter()
            .zip(terms)
            .map(|(row, t)| t * of(row))
            .sum();
        variance.max(0.0).sqrt()
    }
}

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
    /// Where the second image has them, less where its coordinates place them.
    pub shift: Shift,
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
        let even = near_votes(shift).len();

        let same = |shift: Shift| -> (Vec<Seen>, Vec<f64>) {
            let pairs = stars.iter().flat_map(|(at, flux)| {
                let there = second.stars.iter();
                there.map(move |star| ((*at, difference(star.at, *at)), star.flux / flux))
            });
            let pairs = pairs.filter(|((at, v), _)| distance(*v, shift.at(*at)) < SAME);
            pairs.unzip()
        };
        let (mut seen, mut ratios) = same(Shift::even(shift));
        if seen.len() >= PRECISE {
            shift = middle(&seen.iter().map(|one| one.1).collect::<Vec<_>>());
        }
        let mut shift = Shift::even(shift);
        let size = [second.shape.0, second.shape.1].map(|n| (n as f64 - 1.0) / 2.0);
        for _ in 0..3 {
            let Some(better) = Shift::through(seen.clone(), size) else {
                break;
            };
            shift = better;
            (seen, ratios) = same(shift);
        }
        let here = |at: &[f64; 2]| {
            let there = shift.there(*at);
            let first = sorted_sources.partition_point(|s| s[0] <= there[0] - SAME);
            let near = sorted_sources[first..].iter();
            let near = near.take_while(|s| s[0] < there[0] + SAME);
            near.filter(|s| distance(**s, there) < SAME).count()
        };
        let found = if shift.is_sloped() {
            placed.iter().map(here).sum()
        } else {
            even
        };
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
    fn stars_tell_how_a_shift_changes_across_an_image() {
        let truth = Shift {
            middle: [500.0; 2],
            parts: [[0.9, 2e-4, -1e-4], [-0.3, 0.0, 3e-4]],
            spread: [[0.0; 3]; 3],
        };
        let place = |i: usize| [(i % 10) as f64 * 100.0, (i / 10) as f64 * 100.0];
        let seen = |i: usize| {
            let mut v = truth.at(place(i));
            v[0] += if i.is_multiple_of(9) {
                0.4
            } else {
                0.01 * (i as f64).sin()
            };
            (place(i), v)
        };
        let found = Shift::through((0..100).map(seen).collect(), [500.0; 2]).unwrap();
        for at in [[0.0, 0.0], [1000.0, 0.0], [300.0, 900.0]] {
            assert!(distance(found.at(at), truth.at(at)) < 0.01, "{found:?}");
            assert!(distance(found.back(found.there(at)), at) < 1e-9);
            assert!(found.error(at) < 0.01);
        }
        // Stars in a strip of 45 pixels tell little about the other side of the image.
        let strip = (0..100).map(seen).map(|([y, x], v)| ([y, x / 20.0], v));
        let found = Shift::through(strip.collect(), [500.0; 2]).unwrap();
        assert!(found.error([500.0, 20.0]) < 0.02 && found.error([500.0, 1000.0]) > 0.05);
        assert_eq!(
            Shift::through((0..20).map(seen).collect(), [500.0; 2]),
            None
        );
    }

    #[test]
    fn equal_vote_clusters_pick_smallest_shift() {
        let mut a = vec![[3.0, 0.0], [3.1, 0.0], [0.2, -0.1], [0.3, -0.1]];
        let mut b = vec![[0.3, -0.1], [3.1, 0.0], [0.2, -0.1], [3.0, 0.0]];
        assert_eq!(best_shift(&mut a), Some([0.2, -0.1]));
        assert_eq!(best_shift(&mut b), Some([0.2, -0.1]));
    }
}
