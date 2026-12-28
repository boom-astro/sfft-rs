use phot::{Wcs, unit_vector};
use serde::{Deserialize, Serialize};

use crate::Error;

const DEGREE: usize = 5;
/// Positions along each axis that the polynomials are fitted to.
const NODES: usize = 24;
/// The most that they may be off, in pixels.
const EXACT: f64 = 0.02;

/// Where the pixels of a detector are on the sky, as polynomials small enough to
/// keep with every measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plate {
    pub shape: [usize; 2],
    /// The direction of the middle, and those of north and east there.
    axes: [[f64; 3]; 3],
    /// The half-width of the detector in pixels, and in the units of the plane.
    half: [f64; 2],
    to_plane: [Vec<f64>; 2],
    to_pixel: [Vec<f64>; 2],
}

impl Plate {
    pub fn new(wcs: &Wcs, shape: (usize, usize)) -> Result<Plate, Error> {
        let (ny, nx) = shape;
        let middle = [ny, nx].map(|n| (n as f64 - 1.0) / 2.0);
        let [ra, dec] = wcs.sky(middle).map(f64::to_radians);
        let axes = [
            unit_vector(wcs.sky(middle)),
            [-dec.sin() * ra.cos(), -dec.sin() * ra.sin(), dec.cos()],
            [-ra.sin(), ra.cos(), 0.0],
        ];
        let mut plate = Plate {
            shape: [ny, nx],
            axes,
            half: [middle[0].max(middle[1]), 1.0],
            to_plane: [Vec::new(), Vec::new()],
            to_pixel: [Vec::new(), Vec::new()],
        };
        let node = |i: usize| 2.0 * i as f64 / (NODES - 1) as f64 - 1.0;
        let nodes = (0..NODES * NODES).map(|i| [node(i / NODES), node(i % NODES)]);
        let pixels: Vec<[f64; 2]> = nodes
            .map(|v| [middle[0] * (1.0 + v[0]), middle[1] * (1.0 + v[1])])
            .collect();
        let missing = || Error::Input("the sky coordinates have no plane".into());
        let plane = pixels
            .iter()
            .map(|at| plate.project(unit_vector(wcs.sky(*at))));
        let plane: Vec<[f64; 2]> = plane.collect::<Option<_>>().ok_or_else(missing)?;
        plate.half[1] = plane.iter().flatten().fold(0.0, |a, v| v.abs().max(a));
        let [pixel, angle] = plate.half;
        let from: Vec<[f64; 2]> = pixels
            .iter()
            .map(|at| [(at[0] - middle[0]) / pixel, (at[1] - middle[1]) / pixel])
            .collect();
        let to: Vec<[f64; 2]> = plane.iter().map(|v| v.map(|v| v / angle)).collect();
        for i in 0..2 {
            let values = |of: &[[f64; 2]]| of.iter().map(|v| v[i]).collect::<Vec<_>>();
            plate.to_plane[i] = fit(&from, &values(&to)).ok_or_else(missing)?;
            plate.to_pixel[i] = fit(&to, &values(&from)).ok_or_else(missing)?;
        }
        for at in &pixels {
            let back = plate.pixel(wcs.sky(*at));
            let off = back.map_or(f64::MAX, |b| (b[0] - at[0]).hypot(b[1] - at[1]));
            if off > EXACT {
                let why = format!("the sky coordinates are {off:.3} pixels from a polynomial");
                return Err(Error::Input(why));
            }
        }
        Ok(plate)
    }

    /// Degrees per pixel, in the middle.
    pub fn scale(&self) -> f64 {
        (self.half[1] / self.half[0]).to_degrees()
    }

    pub fn middle_sky(&self) -> [f64; 2] {
        self.sky(self.middle())
    }

    fn middle(&self) -> [f64; 2] {
        self.shape.map(|n| (n as f64 - 1.0) / 2.0)
    }

    /// The offsets north and east of a direction in the plane that touches the sky at
    /// the middle.
    fn project(&self, v: [f64; 3]) -> Option<[f64; 2]> {
        let along = |a: [f64; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
        let depth = along(self.axes[0]);
        (depth > 0.5).then(|| [along(self.axes[1]) / depth, along(self.axes[2]) / depth])
    }

    /// Right ascension and declination, in degrees, of a position `[y, x]`.
    pub fn sky(&self, at: [f64; 2]) -> [f64; 2] {
        let middle = self.middle();
        let v = [0, 1].map(|i| (at[i] - middle[i]) / self.half[0]);
        let [north, east] = [0, 1].map(|i| value(&self.to_plane[i], v) * self.half[1]);
        let [x, y, z] = std::array::from_fn(|i| {
            self.axes[0][i] + north * self.axes[1][i] + east * self.axes[2][i]
        });
        let ra = f64::atan2(y, x).to_degrees().rem_euclid(360.0);
        [ra, z.atan2(x.hypot(y)).to_degrees()]
    }

    /// The position `[y, x]` of a right ascension and declination; `None` off the
    /// detector.
    pub fn pixel(&self, sky: [f64; 2]) -> Option<[f64; 2]> {
        let plane = self.project(unit_vector(sky))?;
        let v = plane.map(|v| v / self.half[1]);
        if v.iter().any(|v| v.abs() > 1.1) {
            return None;
        }
        let middle = self.middle();
        let at = [0, 1].map(|i| middle[i] + value(&self.to_pixel[i], v) * self.half[0]);
        let on = |i: usize| at[i] > -0.6 && at[i] < self.shape[i] as f64 - 0.4;
        (on(0) && on(1)).then_some(at)
    }
}

fn terms([y, x]: [f64; 2]) -> impl Iterator<Item = f64> {
    (0..=DEGREE)
        .flat_map(move |i| (0..=DEGREE - i).map(move |j| y.powi(i as i32) * x.powi(j as i32)))
}

fn value(coefficients: &[f64], at: [f64; 2]) -> f64 {
    coefficients.iter().zip(terms(at)).map(|(c, t)| c * t).sum()
}

/// The polynomial closest to the values at these positions.
fn fit(at: &[[f64; 2]], values: &[f64]) -> Option<Vec<f64>> {
    let n = (DEGREE + 1) * (DEGREE + 2) / 2;
    let mut system = vec![vec![0.0; n + 1]; n];
    for (at, v) in at.iter().zip(values) {
        let terms: Vec<f64> = terms(*at).collect();
        for i in 0..n {
            for j in 0..n {
                system[i][j] += terms[i] * terms[j];
            }
            system[i][n] += terms[i] * v;
        }
    }
    for i in 0..n {
        let best = (i..n).max_by(|&j, &k| system[j][i].abs().total_cmp(&system[k][i].abs()))?;
        system.swap(i, best);
        let pivot = system[i].clone();
        if pivot[i].abs() < 1e-12 {
            return None;
        }
        for (j, row) in system.iter_mut().enumerate() {
            if j != i {
                let factor = row[i] / pivot[i];
                (i..=n).for_each(|k| row[k] -= factor * pivot[k]);
            }
        }
    }
    Some((0..n).map(|i| system[i][n] / system[i][i]).collect())
}
