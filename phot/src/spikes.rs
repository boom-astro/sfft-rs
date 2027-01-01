//! The diffraction spikes of bright stars. They turn with the telescope, so another image
//! has them elsewhere.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::sky::median;

/// A star with spikes has pixels this many times brighter than the noise, in groups of so
/// many.
const BRIGHT: f64 = 100.0;
const LEAST: usize = 20;
/// Medians are taken over this many pixels along a spike.
const STEP: usize = 16;
/// Where the first of them starts, in pixels from the star.
const START: usize = 16;
/// How far to the sides of a spike to look, and which part of that has none of its light.
const ACROSS: isize = 24;
const BESIDE: isize = 16;
/// What stands out by this many times the noise belongs to a spike, or to the light
/// around a star.
const FAINT: f64 = 0.7;
/// Steps without any light after which a spike has ended.
const GAP: usize = 8;
/// A star is this many steps of two pixels or less from the middle of its bright pixels.
const TRIES: isize = 3;
/// Spikes are this many times brighter than the light between them.
const MORE: f64 = 1.5;
/// A spike that fades is no more than this many times brighter than nearer to the star.
const BRIGHTER: f64 = 1.5;
/// A spike goes on behind another source if this many steps after it have light.
const BEHIND: usize = 2;
/// Steps in which the angle of a spike is looked for, in degrees.
const TURN: f64 = 0.5;

/// What the spikes of a telescope look like. Angles are in degrees.
#[derive(Debug, Clone, Copy)]
pub struct Spikes {
    /// From the x axis towards the y axis.
    pub directions: &'static [f64],
    /// How far a spike may be from its direction.
    pub loose: f64,
    /// How far from a spike there is none of its light, and no other spike.
    pub between: f64,
    /// A star shows at least so many.
    pub least: usize,
    /// Whether they only get fainter, so that what is brighter farther out is another source.
    pub fades: bool,
    /// Whether the light around the star is taken with them.
    pub halo: bool,
}

impl Spikes {
    /// The stars that have spikes, in an image without its sky.
    pub fn stars(&self, image: ArrayView2<f32>, noise: f64) -> Vec<[f64; 2]> {
        let stars = bright(image, noise).into_par_iter();
        let stars = stars.filter_map(|star| {
            let near = (-TRIES..=TRIES).flat_map(|y| (-TRIES..=TRIES).map(move |x| [y, x]));
            let near = near.map(|d| [star[0] + 2.0 * d[0] as f64, star[1] + 2.0 * d[1] as f64]);
            let most = |loose: f64| {
                let seen = near
                    .clone()
                    .map(|at| (contrast(image, noise, at, self, loose), at));
                let best = seen.max_by(|a, b| a.0.total_cmp(&b.0));
                best.filter(|(light, _)| *light > 0.0)
            };
            // Turned spikes tell less well where the star is.
            let best = most(0.0).or_else(|| most(self.loose));
            best.map(|(_, at)| at)
        });
        stars.collect()
    }

    /// Where stars have them in an image without its sky.
    pub fn mark(&self, image: ArrayView2<f32>, noise: f64, stars: &[[f64; 2]]) -> Array2<bool> {
        let marks = stars.par_iter().map(|at| {
            let directions = self.directions.iter();
            let angles = directions.map(|d| brightest(image, *at, *d, self.loose));
            let marks = angles.map(|angle| spike(image, noise, *at, angle, self.fades));
            let mut marks = marks.collect::<Vec<_>>().concat();
            if self.halo {
                marks.extend(halo(image, noise, *at));
            }
            marks
        });
        let marks: Vec<Vec<(usize, usize)>> = marks.collect();
        let mut out = Array2::from_elem(image.dim(), false);
        for p in marks.into_iter().flatten() {
            out[p] = true;
        }
        out
    }
}

/// Where there are spikes in an image without its sky.
pub fn find(image: ArrayView2<f32>, noise: f64, spikes: &Spikes) -> Array2<bool> {
    spikes.mark(image, noise, &spikes.stars(image, noise))
}

/// The light along a line from a position, in the middle of twice as far as its start.
fn level(image: ArrayView2<f32>, from: [f64; 2], angle: f64, start: usize) -> f64 {
    let (sin, cos) = angle.to_radians().sin_cos();
    let mut line = Vec::with_capacity(3 * start);
    for r in start..2 * start {
        for a in [-1.0, 0.0, 1.0] {
            let r = r as f64;
            let p = [from[0] + r * sin + a * cos, from[1] + r * cos - a * sin];
            if p[0] >= 0.0 && p[1] >= 0.0 {
                let v = image.get(p.map(|v| (v + 0.5) as usize));
                line.extend(v.filter(|v| !v.is_nan()).map(|v| f64::from(*v)));
            }
        }
    }
    median(&mut line)
}

/// The angles that a spike with a direction may have, the direction itself first.
fn angles(direction: f64, loose: f64) -> impl Iterator<Item = f64> {
    let steps = (loose / TURN) as i32;
    let turns = (1..=steps).flat_map(|i| [-i, i]);
    let turns = std::iter::once(0).chain(turns);
    turns.map(move |i| direction + f64::from(i) * TURN)
}

/// The angle near a direction with the most light.
fn brightest(image: ArrayView2<f32>, from: [f64; 2], direction: f64, loose: f64) -> f64 {
    let light = |angle: f64| -> f64 {
        // Nearer to the star all these angles are on the spike.
        let levels = [2 * START, 4 * START].map(|start| level(image, from, angle, start));
        levels.iter().filter(|v| !v.is_nan()).sum()
    };
    let lit = angles(direction, loose).map(|angle| (light(angle), angle));
    let best = lit.reduce(|best, next| if next.0 > best.0 { next } else { best });
    best.map_or(direction, |best| best.1)
}

/// How much brighter the light around a position is along the spikes than between them, if
/// it is in enough of them, as it is around a star but not in a galaxy.
fn contrast(
    image: ArrayView2<f32>,
    noise: f64,
    from: [f64; 2],
    spikes: &Spikes,
    loose: f64,
) -> f64 {
    let at = |start: usize| {
        let level = |angle: f64| level(image, from, angle, start);
        let (mut more, mut dark) = (0.0, 0);
        for d in spikes.directions {
            let light = angles(*d, loose).map(level).fold(f64::NAN, f64::max);
            let between = level(d - spikes.between).max(level(d + spikes.between));
            if light > FAINT * noise + MORE * between.max(0.0) {
                more += light - between;
                continue;
            }
            dark += 1;
            if dark + spikes.least > spikes.directions.len() {
                return 0.0;
            }
        }
        more
    };
    [START, 2 * START, 4 * START]
        .map(at)
        .into_iter()
        .fold(0.0, f64::max)
}

/// The middles of groups of bright pixels, with the saturated ones inside.
fn bright(image: ArrayView2<f32>, noise: f64) -> Vec<[f64; 2]> {
    let (ny, nx) = image.dim();
    let mut left = image.mapv(|v| f64::from(v) > BRIGHT * noise);
    let mut out = Vec::new();
    for start in ndarray::indices((ny, nx)) {
        if !std::mem::take(&mut left[start]) {
            continue;
        }
        let mut group = vec![start];
        let mut next = 0;
        while let Some(&(y, x)) = group.get(next) {
            next += 1;
            // Two pixels away too, as some between them have no value.
            for y in y.saturating_sub(2)..(y + 3).min(ny) {
                for x in x.saturating_sub(2)..(x + 3).min(nx) {
                    if std::mem::take(&mut left[[y, x]]) {
                        group.push((y, x));
                    }
                }
            }
        }
        if group.len() >= LEAST {
            let middle = |f: fn(&(usize, usize)) -> usize| {
                median(&mut group.iter().map(|p| f(p) as f64).collect::<Vec<_>>())
            };
            out.push([middle(|p| p.0), middle(|p| p.1)]);
        }
    }
    out
}

/// The pixels of a spike of the star at a position; none if it has no spike there.
fn spike(
    image: ArrayView2<f32>,
    noise: f64,
    from: [f64; 2],
    angle: f64,
    fades: bool,
) -> Vec<(usize, usize)> {
    let (sin, cos) = angle.to_radians().sin_cos();
    let at = |r: f64, a: f64| {
        let p = [from[0] + r * sin + a * cos, from[1] + r * cos - a * sin];
        let on = |i: usize, n: usize| {
            let v = p[i].round();
            (v >= 0.0 && v < n as f64).then_some(v as usize)
        };
        on(0, image.nrows()).zip(on(1, image.ncols()))
    };
    let level = |start: usize, across: isize| {
        let line = (start..start + STEP).filter_map(|along| at(along as f64, across as f64));
        let line = line.map(|p| f64::from(image[p])).filter(|v| !v.is_nan());
        let mut line: Vec<f64> = line.collect();
        (2 * line.len() >= STEP).then(|| median(&mut line))
    };
    let mut out = Vec::new();
    let mut hide = |start: usize, wide: [usize; 2]| {
        for (sign, wide) in [-1.0, 1.0].into_iter().zip(wide) {
            // One more, for the light that the median does not show.
            // Half pixels, so that none is skipped along a slanted spike.
            for across in 0..=2 * wide {
                let line = (2 * start..2 * (start + STEP)).map(|r| r as f64 / 2.0);
                out.extend(line.filter_map(|r| at(r, sign * across as f64 / 2.0)));
            }
        }
    };
    let mut dark = 0;
    let mut before = f64::INFINITY;
    let mut wide = [0; 2];
    // Steps with another source on the spike, and how many have followed.
    let mut under = Vec::new();
    let mut behind = 0;
    for start in (START..).step_by(STEP) {
        let levels: Vec<Option<f64>> = (-ACROSS..=ACROSS).map(|a| level(start, a)).collect();
        let value = |a: isize| levels[(a + ACROSS) as usize];
        let sides = |sign: isize| {
            let side = (BESIDE..=ACROSS).filter_map(|a| value(sign * a));
            median(&mut side.collect::<Vec<_>>())
        };
        // Next to another source, the darker side tells.
        let beside = sides(1).min(sides(-1));
        let middle = [-1, 0, 1].into_iter().filter_map(value);
        let middle = median(&mut middle.collect::<Vec<_>>());
        if middle.is_nan() || beside.is_nan() {
            // Saturated, or beyond the edge.
            if start > START + 4 * STEP {
                break;
            }
            continue;
        }
        let light = middle - beside;
        if light < FAINT * noise {
            under.clear();
            dark += 1;
            if dark >= if fades { 2 } else { GAP } {
                break;
            }
            continue;
        }
        let is_other = fades && light > BRIGHTER * before + noise;
        if is_other {
            if dark == 0 {
                under.push(start);
                behind = 0;
            }
            dark = 0;
            continue;
        }
        dark = 0;
        before = light;
        behind += 1;
        if behind == BEHIND {
            under.drain(..).for_each(|start| hide(start, wide));
        }
        wide = [-1, 1].map(|sign| {
            let is_lit =
                |a: &isize| value(sign * a).is_none_or(|v| v - beside >= FAINT * noise / 2.0);
            (0..BESIDE).take_while(is_lit).count()
        });
        hide(start, wide);
    }
    out
}

/// The pixels around a star up to where the light of its wings ends.
fn halo(image: ArrayView2<f32>, noise: f64, from: [f64; 2]) -> Vec<(usize, usize)> {
    let farthest = image.nrows().max(image.ncols());
    let ring = |r: f64| {
        let n = (6.3 * r) as usize;
        let at = (0..n).map(move |i| {
            let (sin, cos) = (i as f64 / r).sin_cos();
            [from[0] + r * sin, from[1] + r * cos].map(|v| v.round() as usize)
        });
        let values = at.filter_map(|p| image.get(p)).map(|v| f64::from(*v));
        median(&mut values.filter(|v| !v.is_nan()).collect::<Vec<_>>())
    };
    let end = (START..farthest).step_by(4);
    let end = end.map(|r| r as f64).find(|r| ring(*r) < FAINT * noise);
    let end = end.unwrap_or(farthest as f64);
    let range = |i: usize, n: usize| {
        (from[i] - end).max(0.0) as usize..((from[i] + end) as usize + 1).min(n)
    };
    let (rows, columns) = (range(0, image.nrows()), range(1, image.ncols()));
    let all = rows.flat_map(|y| columns.clone().map(move |x| (y, x)));
    all.filter(|(y, x)| (*y as f64 - from[0]).hypot(*x as f64 - from[1]) <= end)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPIKES: Spikes = Spikes {
        directions: &[0.0, 57.0, 115.0, 229.0],
        loose: 0.0,
        between: 20.0,
        least: 3,
        fades: false,
        halo: true,
    };

    fn wide(y: usize, x: usize, at: [f64; 2], size: f64) -> f32 {
        let r = (y as f64 - at[0]).hypot(x as f64 - at[1]);
        (3e3 * (-r / size).exp()) as f32
    }

    /// A star whose spikes are turned by some degrees.
    fn star(at: [f64; 2], turned: f64) -> Array2<f32> {
        Array2::from_shape_fn((400, 400), |(y, x)| {
            let (dy, dx) = (y as f64 - at[0], x as f64 - at[1]);
            let on = |d: &f64| {
                let (sin, cos) = (d + turned).to_radians().sin_cos();
                let (along, across) = (dy * sin + dx * cos, dy * cos - dx * sin);
                along > 0.0 && along < 120.0 && across.abs() < 2.5
            };
            let light = if SPIKES.directions.iter().any(on) {
                5.0
            } else {
                0.0
            };
            wide(y, x, at, 6.0) + light
        })
    }

    #[test]
    fn the_spikes_of_a_star_are_found_as_far_as_they_go() {
        let at = [200.0, 210.0];
        let found = find(star(at, 0.0).view(), 1.0, &SPIKES);
        for direction in SPIKES.directions {
            let (sin, cos) = direction.to_radians().sin_cos();
            let is_found = |r: f64| found[[at[0] + r * sin, at[1] + r * cos].map(|v| v as usize)];
            assert!(
                is_found(3.0) && is_found(60.0) && is_found(100.0),
                "{direction}"
            );
            assert!(!is_found(170.0), "{direction} goes on");
        }
        // Between two of them.
        assert!(!found[[at[0] as usize + 60, at[1] as usize + 85]]);
    }

    #[test]
    fn a_galaxy_has_none() {
        let image = Array2::from_shape_fn((400, 400), |(y, x)| wide(y, x, [190.0, 170.0], 12.0));
        assert!(!find(image.view(), 1.0, &SPIKES).iter().any(|v| *v));
    }

    #[test]
    fn spikes_that_are_a_little_off_are_found_without_the_light_around_the_star() {
        let at = [200.0, 210.0];
        let spikes = Spikes {
            loose: 3.0,
            halo: false,
            ..SPIKES
        };
        let found = find(star(at, 2.5).view(), 1.0, &spikes);
        let on = |r: f64, angle: f64| {
            let (sin, cos) = (angle + 2.5).to_radians().sin_cos();
            found[[at[0] + r * sin, at[1] + r * cos].map(|v| v.round() as usize)]
        };
        for direction in SPIKES.directions {
            assert!(on(60.0, *direction) && on(105.0, *direction), "{direction}");
            assert!(!on(40.0, direction + 25.0), "{direction}");
        }
    }

    #[test]
    fn a_star_without_a_middle_is_found_when_its_spikes_are_a_little_off() {
        let at = [200.0, 210.0];
        let spikes = Spikes {
            loose: 3.0,
            halo: false,
            ..SPIKES
        };
        let image = Array2::from_shape_fn((400, 400), |(y, x)| {
            let (dy, dx) = (y as f64 - at[0], x as f64 - at[1]);
            let r = dy.hypot(dx);
            let on = SPIKES.directions.iter().any(|d| {
                let (sin, cos) = (d + 3.0).to_radians().sin_cos();
                dy * sin + dx * cos > 0.0 && (dy * cos - dx * sin).abs() < 1.5
            });
            match r {
                r if r < 34.0 => f32::NAN,
                r if r < 36.0 => 150.0,
                r if on && r < 120.0 => 5.0,
                _ => 0.0,
            }
        });
        let found = find(image.view(), 1.0, &spikes);
        for direction in SPIKES.directions {
            let (sin, cos) = (direction + 3.0).to_radians().sin_cos();
            let is_found = [60.0, 90.0, 105.0]
                .map(|r| found[[at[0] + r * sin, at[1] + r * cos].map(|v| v.round() as usize)]);
            assert_eq!(is_found, [true; 3], "{direction}");
        }
    }

    #[test]
    fn a_galaxy_on_a_spike_that_goes_on_is_hidden() {
        let at = [200.0, 150.0];
        let galaxy =
            Array2::from_shape_fn((400, 400), |(y, x)| wide(y, x, [200.0, 215.0], 3.0) / 50.0);
        let fading = Spikes {
            fades: true,
            halo: false,
            ..SPIKES
        };
        let found = find((star(at, 0.0) + galaxy).view(), 1.0, &fading);
        assert!([190, 215, 250].iter().all(|x| found[[200, *x]]));
    }

    #[test]
    fn a_galaxy_farther_along_a_spike_is_another_source() {
        let at = [200.0, 150.0];
        let galaxy =
            Array2::from_shape_fn((400, 400), |(y, x)| wide(y, x, [200.0, 300.0], 4.0) / 50.0);
        let fading = Spikes {
            fades: true,
            halo: false,
            ..SPIKES
        };
        let image = star(at, 0.0) + galaxy;
        for (spikes, is_hidden) in [(SPIKES, true), (fading, false)] {
            let found = find(image.view(), 1.0, &spikes);
            assert!(found[[200, 250]]);
            assert_eq!(found[[200, 300]], is_hidden);
        }
    }
}
