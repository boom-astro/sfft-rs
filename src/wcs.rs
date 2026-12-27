use std::collections::HashMap;

use crate::Error;

/// The sky coordinates of an image: a tangent plane, with SIP or TPV
/// distortion.
#[derive(Debug, Clone, PartialEq)]
pub struct Wcs {
    /// `[x, y]` in pixels, the centre of the first pixel at 0.
    reference_pixel: [f64; 2],
    sip: Option<Distortion>,
    /// Degrees per pixel.
    linear: Matrix,
    inverse_linear: Matrix,
    tpv: Option<Distortion>,
    /// The directions of the plane's two axes and of its tangent point.
    axes: [[f64; 3]; 3],
}

type Matrix = [[f64; 2]; 2];

impl Wcs {
    /// Reads the coordinates from the text of a FITS header, in cards of 80
    /// characters or one to a line.
    pub fn from_header(header: &str) -> Result<Wcs, Error> {
        let cards = Cards::new(header);
        let projection = |key: &str, axis: &str| -> Result<String, Error> {
            let ctype = cards.text(key)?;
            match ctype.strip_prefix(axis) {
                Some(rest) => Ok(rest.trim_start_matches('-').to_owned()),
                None => Err(Error::Wcs(format!("{key} is {ctype}, expected {axis}"))),
            }
        };
        let projections = [projection("CTYPE1", "RA")?, projection("CTYPE2", "DEC")?];
        let (sip, tpv) = match projections.each_ref().map(String::as_str) {
            // SCAMP's older headers call TPV distortion TAN.
            ["TAN", "TAN"] if cards.has("PV1_0") => (None, Some(Distortion::tpv(&cards)?)),
            ["TAN", "TAN"] => (None, None),
            ["TAN-SIP", "TAN-SIP"] => (Some(Distortion::sip(&cards)?), None),
            ["TPV", "TPV"] => (None, Some(Distortion::tpv(&cards)?)),
            [a, b] => return Err(Error::Wcs(format!("projection {a}, {b} is not supported"))),
        };

        let linear = cards.linear()?;
        let determinant = linear[0][0] * linear[1][1] - linear[0][1] * linear[1][0];
        if determinant == 0.0 || !determinant.is_finite() {
            return Err(Error::Wcs("the pixel scale matrix is singular".into()));
        }
        let [[a, b], [c, d]] = linear.map(|row| row.map(|v| v / determinant));

        let [ra, dec] = [cards.number("CRVAL1")?, cards.number("CRVAL2")?];
        let pole = cards.number_or("LONPOLE", if dec >= 90.0 { 0.0 } else { 180.0 })?;
        let ((sr, cr), (sd, cd), (sp, cp)) = (
            ra.to_radians().sin_cos(),
            dec.to_radians().sin_cos(),
            pole.to_radians().sin_cos(),
        );
        let (east, north) = ([-sr, cr, 0.0], [-sd * cr, -sd * sr, cd]);
        let mix = |e: f64, n: f64| std::array::from_fn(|i| e * east[i] + n * north[i]);
        Ok(Wcs {
            reference_pixel: [cards.number("CRPIX1")? - 1.0, cards.number("CRPIX2")? - 1.0],
            sip,
            linear,
            inverse_linear: [[d, -b], [-c, a]],
            tpv,
            axes: [mix(-cp, sp), mix(-sp, -cp), [cd * cr, cd * sr, sd]],
        })
    }

    /// Right ascension and declination, in degrees, of a position `[y, x]`.
    pub fn sky(&self, position: [f64; 2]) -> [f64; 2] {
        let [x, y, z] = self.direction(position);
        [
            y.atan2(x).to_degrees().rem_euclid(360.0),
            z.atan2(x.hypot(y)).to_degrees(),
        ]
    }

    /// The position `[y, x]` of a right ascension and declination in degrees;
    /// `None` where the image's coordinates do not reach.
    pub fn pixel(&self, [ra, dec]: [f64; 2]) -> Option<[f64; 2]> {
        let ((sr, cr), (sd, cd)) = (ra.to_radians().sin_cos(), dec.to_radians().sin_cos());
        self.locate([cd * cr, cd * sr, sd])
    }

    /// A vector toward a position, of any length.
    pub(crate) fn direction(&self, [y, x]: [f64; 2]) -> [f64; 3] {
        let offset = [x - self.reference_pixel[0], y - self.reference_pixel[1]];
        let offset = self.sip.as_ref().map_or(offset, |d| d.apply(offset).0);
        let plane = multiply(&self.linear, offset);
        let plane = self.tpv.as_ref().map_or(plane, |d| d.apply(plane).0);
        let [a, b] = plane.map(f64::to_radians);
        std::array::from_fn(|i| a * self.axes[0][i] + b * self.axes[1][i] + self.axes[2][i])
    }

    /// The position a vector points to.
    pub(crate) fn locate(&self, direction: [f64; 3]) -> Option<[f64; 2]> {
        let [a, b, depth] = self
            .axes
            .map(|axis| axis.iter().zip(direction).map(|(a, d)| a * d).sum::<f64>());
        if depth.is_nan() || depth <= 0.0 {
            return None;
        }
        let plane = [a / depth, b / depth].map(f64::to_degrees);
        let plane = match &self.tpv {
            Some(d) => d.invert(plane)?,
            None => plane,
        };
        let offset = multiply(&self.inverse_linear, plane);
        let [x, y] = match &self.sip {
            Some(d) => d.invert(offset)?,
            None => offset,
        };
        Some([y + self.reference_pixel[1], x + self.reference_pixel[0]])
    }
}

fn multiply(m: &Matrix, v: [f64; 2]) -> [f64; 2] {
    m.map(|row| row[0] * v[0] + row[1] * v[1])
}

/// A distorted position, each coordinate a sum of terms in the undistorted one.
#[derive(Debug, Clone, PartialEq)]
struct Distortion([Vec<Term>; 2]);

/// `coefficient * x^i * y^j * r^k`, with `r` the distance from the origin.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Term {
    coefficient: f64,
    powers: [i32; 3],
}

impl Distortion {
    fn sip(cards: &Cards) -> Result<Distortion, Error> {
        let axis = |name: &str, identity: [i32; 3]| -> Result<Vec<Term>, Error> {
            let order = cards.number(&format!("{name}_ORDER"))? as i32;
            let mut terms = vec![Term {
                coefficient: 1.0,
                powers: identity,
            }];
            for i in 0..=order {
                for j in 0..=order - i {
                    terms.push(Term {
                        coefficient: cards.number_or(&format!("{name}_{i}_{j}"), 0.0)?,
                        powers: [i, j, 0],
                    });
                }
            }
            Ok(terms)
        };
        Ok(Distortion([axis("A", [1, 0, 0])?, axis("B", [0, 1, 0])?]).simplified())
    }

    fn tpv(cards: &Cards) -> Result<Distortion, Error> {
        let mut powers = vec![[0, 0, 0]];
        for degree in 1..=7 {
            powers.extend((0..=degree).map(|j| [degree - j, j, 0]));
            if degree % 2 == 1 {
                powers.push([0, 0, degree]);
            }
        }
        let axis = |number: usize| -> Result<Vec<Term>, Error> {
            let term = |(m, powers): (usize, &[i32; 3])| {
                let default = f64::from(u8::from(m == 1));
                let &[i, j, k] = powers;
                Ok(Term {
                    coefficient: cards.number_or(&format!("PV{number}_{m}"), default)?,
                    // The second axis counts its own coordinate first.
                    powers: if number == 1 { [i, j, k] } else { [j, i, k] },
                })
            };
            powers.iter().enumerate().map(term).collect()
        };
        Ok(Distortion([axis(1)?, axis(2)?]).simplified())
    }

    fn simplified(mut self) -> Self {
        for terms in &mut self.0 {
            terms.retain(|t| t.coefficient != 0.0);
        }
        self
    }

    /// The distorted position and its derivatives.
    fn apply(&self, [x, y]: [f64; 2]) -> ([f64; 2], Matrix) {
        let r = x.hypot(y);
        let mut value = [0.0; 2];
        let mut slope = [[0.0; 2]; 2];
        for (axis, terms) in self.0.iter().enumerate() {
            for t in terms {
                let [i, j, k] = t.powers;
                let (px, py, pr) = (x.powi(i), y.powi(j), r.powi(k));
                value[axis] += t.coefficient * px * py * pr;
                if i > 0 {
                    slope[axis][0] += t.coefficient * f64::from(i) * x.powi(i - 1) * py * pr;
                }
                if j > 0 {
                    slope[axis][1] += t.coefficient * f64::from(j) * px * y.powi(j - 1) * pr;
                }
                if k > 0 && r > 0.0 {
                    let along = t.coefficient * f64::from(k) * px * py * r.powi(k - 1) / r;
                    slope[axis][0] += along * x;
                    slope[axis][1] += along * y;
                }
            }
        }
        (value, slope)
    }

    /// The position that is distorted into `target`, by Newton's method.
    fn invert(&self, target: [f64; 2]) -> Option<[f64; 2]> {
        let mut p = target;
        for _ in 0..30 {
            let (value, [[a, b], [c, d]]) = self.apply(p);
            let miss = [target[0] - value[0], target[1] - value[1]];
            let determinant = a * d - b * c;
            let step = [
                (d * miss[0] - b * miss[1]) / determinant,
                (a * miss[1] - c * miss[0]) / determinant,
            ];
            p = [p[0] + step[0], p[1] + step[1]];
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            if step[0].hypot(step[1]) <= 1e-12 * (1.0 + p[0].hypot(p[1])) {
                return Some(p);
            }
        }
        None
    }
}

struct Cards(HashMap<String, String>);

impl Cards {
    fn new(header: &str) -> Cards {
        let cards: Vec<String> = if header.contains('\n') {
            header.lines().map(str::to_owned).collect()
        } else {
            let characters: Vec<char> = header.chars().collect();
            characters.chunks(80).map(|c| c.iter().collect()).collect()
        };
        let parse = |card: &String| {
            let (key, rest) = card.split_once('=')?;
            let rest = rest.trim_start();
            let value = match rest.strip_prefix('\'') {
                Some(text) => text.split('\'').next()?,
                None => rest.split('/').next()?,
            };
            Some((key.trim().to_owned(), value.trim().to_owned()))
        };
        Cards(cards.iter().filter_map(parse).collect())
    }

    fn has(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    fn text(&self, key: &str) -> Result<&str, Error> {
        match self.0.get(key) {
            Some(value) => Ok(value),
            None => Err(Error::Wcs(format!("the header has no {key}"))),
        }
    }

    fn number(&self, key: &str) -> Result<f64, Error> {
        let value = self.text(key)?;
        let number = value.replace(['D', 'd'], "E").parse::<f64>().ok();
        number
            .filter(|v| v.is_finite())
            .ok_or_else(|| Error::Wcs(format!("{key} is {value}, not a number")))
    }

    fn number_or(&self, key: &str, default: f64) -> Result<f64, Error> {
        if self.has(key) {
            self.number(key)
        } else {
            Ok(default)
        }
    }

    /// Degrees per pixel, from a CD matrix or from PC and CDELT.
    fn linear(&self) -> Result<Matrix, Error> {
        const AXES: [[&str; 2]; 2] = [["1_1", "1_2"], ["2_1", "2_2"]];
        let any = |name: &str| {
            AXES.iter()
                .flatten()
                .any(|a| self.has(&format!("{name}{a}")))
        };
        let mut matrix = [[0.0; 2]; 2];
        if any("CD") {
            for (row, axes) in matrix.iter_mut().zip(AXES) {
                for (value, axis) in row.iter_mut().zip(axes) {
                    *value = self.number_or(&format!("CD{axis}"), 0.0)?;
                }
            }
            return Ok(matrix);
        }
        if !any("PC") && self.number_or("CROTA2", 0.0)? != 0.0 {
            return Err(Error::Wcs("CROTA2 is not supported".into()));
        }
        for (i, (row, axes)) in matrix.iter_mut().zip(AXES).enumerate() {
            let scale = self.number(&format!("CDELT{}", i + 1))?;
            for (j, (value, axis)) in row.iter_mut().zip(axes).enumerate() {
                let identity = f64::from(u8::from(i == j));
                *value = scale * self.number_or(&format!("PC{axis}"), identity)?;
            }
        }
        Ok(matrix)
    }
}
