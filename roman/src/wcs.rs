//! The sky coordinates of an image, stored as a chain of transforms (gWCS).

use crate::Error;
use crate::asdf::Node;

/// Steps of the inverse before it is given up.
const MAX_STEPS: usize = 20;
/// Change of position, in pixels, at which the inverse has converged.
const CONVERGED: f64 = 1e-7;

/// The sky coordinates of an image or of a part of it.
#[derive(Debug, Clone)]
pub struct Wcs {
    steps: Vec<Transform>,
    /// The position `[y, x]` of the part's first pixel on the detector.
    origin: [f64; 2],
    /// The detector's centre, where the inverse starts.
    center: [f64; 2],
}

impl Wcs {
    /// From the `wcs` of an image of the given shape.
    pub fn from_node(node: &Node, shape: (usize, usize)) -> Result<Wcs, Error> {
        let steps = node.at("steps")?.list();
        let transforms = steps
            .iter()
            .filter_map(|step| step.get("transform"))
            .filter(|t| !t.kind().is_empty());
        let wcs = Wcs {
            steps: transforms
                .map(Transform::from_node)
                .collect::<Result<_, _>>()?,
            origin: [0.0; 2],
            center: [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0),
        };
        let ends_on_sky = steps
            .last()
            .and_then(|s| s.get("frame"))
            .is_some_and(|f| f.kind() == "celestial_frame");
        let mut width = 2;
        for step in &wcs.steps {
            if step.inputs() != width {
                return Err(Error::Wcs("two of its steps do not fit together".into()));
            }
            width = step.outputs();
        }
        if !ends_on_sky || width != 2 {
            return Err(Error::Wcs("they do not end on the sky".into()));
        }
        Ok(wcs)
    }

    /// The coordinates of a part of the image whose first pixel is `[y, x]`.
    pub fn part(&self, origin: [usize; 2]) -> Wcs {
        Wcs {
            origin: std::array::from_fn(|i| self.origin[i] + origin[i] as f64),
            ..self.clone()
        }
    }

    /// Right ascension and declination, in degrees, of a position `[y, x]`.
    pub fn sky(&self, [y, x]: [f64; 2]) -> [f64; 2] {
        let start = vec![x + self.origin[1], y + self.origin[0]];
        let end = self.steps.iter().fold(start, |v, step| step.apply(&v));
        [end[0].rem_euclid(360.0), end[1]]
    }

    /// The unit vector toward a position `[y, x]`.
    pub fn direction(&self, position: [f64; 2]) -> [f64; 3] {
        unit_vector(self.sky(position))
    }

    /// The position `[y, x]` of a right ascension and declination in degrees;
    /// `None` where the coordinates do not reach.
    pub fn pixel(&self, sky: [f64; 2]) -> Option<[f64; 2]> {
        self.locate(unit_vector(sky))
    }

    /// The position a unit vector points to.
    pub fn locate(&self, target: [f64; 3]) -> Option<[f64; 2]> {
        let mut at: [f64; 2] = std::array::from_fn(|i| self.center[i] - self.origin[i]);
        for _ in 0..MAX_STEPS {
            let here = self.direction(at);
            let along_y = minus(self.direction([at[0] + 1.0, at[1]]), here);
            let along_x = minus(self.direction([at[0], at[1] + 1.0]), here);
            let miss = minus(target, here);
            let (yy, xy, xx) = (
                dot(along_y, along_y),
                dot(along_x, along_y),
                dot(along_x, along_x),
            );
            let (y, x) = (dot(along_y, miss), dot(along_x, miss));
            let determinant = yy * xx - xy * xy;
            let step = [
                (xx * y - xy * x) / determinant,
                (yy * x - xy * y) / determinant,
            ];
            // More than two detectors away, or on the other side of the sky.
            let reach = 4.0 * self.center[0].max(self.center[1]);
            if !step.iter().all(|s| s.abs() < reach) || dot(target, here) <= 0.0 {
                return None;
            }
            at = [at[0] + step[0], at[1] + step[1]];
            if step.iter().all(|s| s.abs() < CONVERGED) {
                return Some(at);
            }
        }
        None
    }

    /// The solid angle, in steradians, of the pixel at a position.
    pub fn pixel_area(&self, [y, x]: [f64; 2]) -> f64 {
        let along_y = minus(self.direction([y + 0.5, x]), self.direction([y - 0.5, x]));
        let along_x = minus(self.direction([y, x + 0.5]), self.direction([y, x - 0.5]));
        let [a, b, c] = cross(along_y, along_x);
        (a * a + b * b + c * c).sqrt()
    }
}

/// The angle in arcseconds between two unit vectors.
pub fn separation(a: [f64; 3], b: [f64; 3]) -> f64 {
    let chord = minus(a, b);
    (2.0 * (dot(chord, chord).sqrt() / 2.0).asin()).to_degrees() * 3600.0
}

pub fn unit_vector([ra, dec]: [f64; 2]) -> [f64; 3] {
    let ((sr, cr), (sd, cd)) = (ra.to_radians().sin_cos(), dec.to_radians().sin_cos());
    [cd * cr, cd * sr, sd]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The transforms that Roman's coordinates are made of; angles are in degrees.
#[derive(Debug, Clone)]
enum Transform {
    /// One after the other.
    Compose(Box<Transform>, Box<Transform>),
    /// Side by side, each on its own inputs.
    Concatenate(Box<Transform>, Box<Transform>),
    /// Two results on the same inputs, one divided by the other.
    Divide(Box<Transform>, Box<Transform>),
    /// Inputs in a new order, some of them repeated or left out.
    Remap(Vec<usize>),
    Shift(f64),
    Scale(f64),
    Constant(f64),
    Identity(usize),
    /// The coefficient of `x^i y^j` in row `i` and column `j`.
    Polynomial(Vec<Vec<f64>>),
    Affine([[f64; 2]; 2], [f64; 2]),
    Rotate([[f64; 3]; 3]),
    ToCartesian,
    ToSpherical,
}

impl Transform {
    fn from_node(node: &Node) -> Result<Transform, Error> {
        let number = |key: &str| node.at(key)?.number();
        let both = || match node.at("forward")?.list() {
            [a, b] => Ok((
                Box::new(Transform::from_node(a)?),
                Box::new(Transform::from_node(b)?),
            )),
            _ => Err(Error::Wcs("a step does not have two parts".into())),
        };
        Ok(match node.kind() {
            "compose" => {
                let (a, b) = both()?;
                if a.outputs() != b.inputs() {
                    return Err(Error::Wcs("two of its steps do not fit together".into()));
                }
                Transform::Compose(a, b)
            }
            "concatenate" => {
                let (a, b) = both()?;
                Transform::Concatenate(a, b)
            }
            "divide" => {
                let (a, b) = both()?;
                Transform::Divide(a, b)
            }
            "remap_axes" => {
                let mapping = node.at("mapping")?.numbers()?;
                Transform::Remap(mapping.into_iter().map(|i| i as usize).collect())
            }
            "shift" => Transform::Shift(number("offset")?),
            "scale" => Transform::Scale(number("factor")?),
            "constant" => Transform::Constant(number("value")?),
            "identity" => {
                Transform::Identity(node.get("n_dims").map_or(Ok(1.0), Node::number)? as usize)
            }
            "polynomial" => {
                if !same_domain(node)? {
                    return Err(Error::Wcs("a polynomial rescales its inputs".into()));
                }
                Transform::Polynomial(matrix(node.at("coefficients")?)?)
            }
            "affine" => {
                let m = matrix(node.at("matrix")?)?;
                let t = data(node.at("translation")?)?.numbers()?;
                match (m.as_slice(), t.as_slice()) {
                    ([a, b], &[tx, ty]) if a.len() == 2 && b.len() == 2 => {
                        Transform::Affine([[a[0], a[1]], [b[0], b[1]]], [tx, ty])
                    }
                    _ => return Err(Error::Wcs("an affine step is not in a plane".into())),
                }
            }
            "rotate_sequence_3d" => {
                if node.at("rotation_type")?.text() != "cartesian" {
                    return Err(Error::Wcs("a rotation acts on angles".into()));
                }
                let angles = node.at("angles")?.numbers()?;
                Transform::Rotate(rotation(&angles, node.at("axes_order")?.text())?)
            }
            "spherical_cartesian" => match node.at("transform_type")?.text() {
                "spherical_to_cartesian" => Transform::ToCartesian,
                _ => Transform::ToSpherical,
            },
            other => return Err(Error::Wcs(format!("step {other:?} is not supported"))),
        })
    }

    fn inputs(&self) -> usize {
        match self {
            Transform::Compose(a, _) | Transform::Divide(a, _) => a.inputs(),
            Transform::Concatenate(a, b) => a.inputs() + b.inputs(),
            Transform::Remap(mapping) => mapping.iter().max().map_or(0, |m| m + 1),
            Transform::Shift(_) | Transform::Scale(_) | Transform::Constant(_) => 1,
            Transform::Identity(n) => *n,
            Transform::Polynomial(_) | Transform::Affine(..) | Transform::ToCartesian => 2,
            Transform::Rotate(_) | Transform::ToSpherical => 3,
        }
    }

    fn outputs(&self) -> usize {
        match self {
            Transform::Compose(_, b) => b.outputs(),
            Transform::Divide(a, _) => a.outputs(),
            Transform::Concatenate(a, b) => a.outputs() + b.outputs(),
            Transform::Remap(mapping) => mapping.len(),
            Transform::Shift(_)
            | Transform::Scale(_)
            | Transform::Constant(_)
            | Transform::Polynomial(_) => 1,
            Transform::Identity(n) => *n,
            Transform::Affine(..) | Transform::ToSpherical => 2,
            Transform::Rotate(_) | Transform::ToCartesian => 3,
        }
    }

    fn apply(&self, v: &[f64]) -> Vec<f64> {
        match self {
            Transform::Compose(a, b) => b.apply(&a.apply(v)),
            Transform::Concatenate(a, b) => {
                let (left, right) = v.split_at(a.inputs());
                let mut out = a.apply(left);
                out.extend(b.apply(right));
                out
            }
            Transform::Divide(a, b) => {
                let (a, b) = (a.apply(v), b.apply(v));
                a.iter().zip(b).map(|(a, b)| a / b).collect()
            }
            Transform::Remap(mapping) => mapping.iter().map(|&i| v[i]).collect(),
            Transform::Shift(offset) => vec![v[0] + offset],
            Transform::Scale(factor) => vec![v[0] * factor],
            Transform::Constant(value) => vec![*value],
            Transform::Identity(_) => v.to_vec(),
            Transform::Polynomial(rows) => {
                let horner = |a: f64, c: f64, x: f64| a * x + c;
                vec![rows.iter().rev().fold(0.0, |sum, row| {
                    let in_y = row.iter().rev().fold(0.0, |s, c| horner(s, *c, v[1]));
                    horner(sum, in_y, v[0])
                })]
            }
            Transform::Affine(m, t) => (0..2)
                .map(|i| m[i][0] * v[0] + m[i][1] * v[1] + t[i])
                .collect(),
            Transform::Rotate(m) => m.iter().map(|row| dot(*row, [v[0], v[1], v[2]])).collect(),
            Transform::ToCartesian => unit_vector([v[0], v[1]]).to_vec(),
            Transform::ToSpherical => vec![
                v[1].atan2(v[0]).to_degrees(),
                v[2].atan2(v[0].hypot(v[1])).to_degrees(),
            ],
        }
    }
}

/// Rotations of the axes about x, y or z, in turn.
fn rotation(angles: &[f64], axes: &str) -> Result<[[f64; 3]; 3], Error> {
    let mut out = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if angles.len() != axes.len() {
        return Err(Error::Wcs("a rotation lacks an angle".into()));
    }
    for (angle, axis) in angles.iter().zip(axes.chars()) {
        let (s, c) = angle.to_radians().sin_cos();
        let turn = match axis {
            'x' => [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]],
            'y' => [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]],
            'z' => [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]],
            _ => return Err(Error::Wcs(format!("a rotation is about axis {axis:?}"))),
        };
        out = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| turn[i][k] * out[k][j]).sum())
        });
    }
    Ok(out)
}

/// The values of a small array, which the tree holds itself.
fn data(node: &Node) -> Result<&Node, Error> {
    match node.kind() {
        "ndarray" => node.at("data"),
        _ => Ok(node),
    }
}

fn matrix(node: &Node) -> Result<Vec<Vec<f64>>, Error> {
    data(node)?.list().iter().map(|r| r.numbers()).collect()
}

fn same_domain(node: &Node) -> Result<bool, Error> {
    let (domain, window) = (node.get("domain"), node.get("window"));
    Ok(match (domain, window) {
        (Some(a), Some(b)) => matrix(a)? == matrix(b)?,
        _ => true,
    })
}
