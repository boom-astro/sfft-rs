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
        // Every source near a predicted place votes for a shift.
        let votes: Vec<[f64; 2]> = placed
            .iter()
            .flat_map(|at| {
                let shifts = second.sources.iter().map(|s| difference(*s, *at));
                shifts.filter(|shift| distance(*shift, [0.0; 2]) < FARTHEST)
            })
            .collect();
        let near = |shift: [f64; 2]| votes.iter().filter(move |v| distance(**v, shift) < SAME);
        let mut shift = *votes.iter().max_by_key(|v| near(**v).count())?;
        let middle = |votes: &[[f64; 2]]| {
            [0, 1].map(|i| median(&mut votes.iter().map(|v| v[i]).collect::<Vec<_>>()))
        };
        for _ in 0..3 {
            shift = middle(&near(shift).copied().collect::<Vec<_>>());
        }
        let found = near(shift).count();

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
