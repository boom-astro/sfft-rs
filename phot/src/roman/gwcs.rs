//! Sky coordinates stored as a chain of transforms (gWCS).

use super::asdf::Node;
use crate::Error;
use crate::coordinates::{dot, minus, unit_vector};

/// Steps of the inverse before it is given up.
const MAX_STEPS: usize = 20;
/// Change of position, in pixels, at which the inverse has converged.
const CONVERGED: f64 = 1e-7;
/// Maximum number of coordinates carried between gWCS transform steps.
const MAX_COORDS: usize = 8;

/// The sky coordinates of an image or of a part of it.
#[derive(Debug, Clone)]
pub struct Gwcs {
    steps: Vec<Transform>,
    /// The position `[y, x]` of the part's first pixel on the detector.
    origin: [f64; 2],
    /// The detector's centre, where the inverse starts.
    center: [f64; 2],
}

impl Gwcs {
    /// From the `wcs` of an image of the given shape.
    pub fn from_node(node: &Node, shape: (usize, usize)) -> Result<Gwcs, Error> {
        let steps = node.at("steps")?.list();
        let transforms = steps
            .iter()
            .filter_map(|step| step.get("transform"))
            .filter(|t| !t.kind().is_empty());
        let wcs = Gwcs {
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
            if step.max_width() > MAX_COORDS {
                return Err(Error::Wcs(format!(
                    "a step uses more than {MAX_COORDS} coordinates"
                )));
            }
            width = step.outputs();
        }
        if !ends_on_sky || width != 2 {
            return Err(Error::Wcs("they do not end on the sky".into()));
        }
        Ok(wcs)
    }

    /// The coordinates of a part of the image whose first pixel is `[y, x]`.
    pub fn part(&self, origin: [usize; 2]) -> Gwcs {
        Gwcs {
            origin: std::array::from_fn(|i| self.origin[i] + origin[i] as f64),
            ..self.clone()
        }
    }

    /// Right ascension and declination, in degrees, of a position `[y, x]`.
    pub fn sky(&self, [y, x]: [f64; 2]) -> [f64; 2] {
        let mut cur = Small::from_slice(&[x + self.origin[1], y + self.origin[0]]);
        for step in &self.steps {
            cur = step.apply(cur.as_slice());
        }
        [cur.data[0].rem_euclid(360.0), cur.data[1]]
    }

    /// The position a unit vector points to.
    pub fn locate(&self, target: [f64; 3]) -> Option<[f64; 2]> {
        let mut at: [f64; 2] = std::array::from_fn(|i| self.center[i] - self.origin[i]);
        let direction = |at| unit_vector(self.sky(at));
        for _ in 0..MAX_STEPS {
            let here = direction(at);
            let along_y = minus(direction([at[0] + 1.0, at[1]]), here);
            let along_x = minus(direction([at[0], at[1] + 1.0]), here);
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
    /// The coefficient of `x^i y^j` in row `i` and column `j`, stored flat.
    Polynomial {
        coeffs: Vec<f64>,
        rows: usize,
        cols: usize,
    },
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
                let mat = matrix(node.at("coefficients")?)?;
                let rows = mat.len();
                let cols = mat.first().map_or(0, Vec::len);
                if !mat.iter().all(|r| r.len() == cols) {
                    return Err(Error::Wcs("a polynomial matrix is ragged".into()));
                }
                let coeffs: Vec<f64> = mat.into_iter().flatten().collect();
                Transform::Polynomial { coeffs, rows, cols }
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
            Transform::Polynomial { .. } | Transform::Affine(..) | Transform::ToCartesian => 2,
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
            | Transform::Polynomial { .. } => 1,
            Transform::Identity(n) => *n,
            Transform::Affine(..) | Transform::ToSpherical => 2,
            Transform::Rotate(_) | Transform::ToCartesian => 3,
        }
    }

    fn max_width(&self) -> usize {
        let own = self.inputs().max(self.outputs());
        match self {
            Transform::Compose(a, b) | Transform::Concatenate(a, b) | Transform::Divide(a, b) => {
                own.max(a.max_width()).max(b.max_width())
            }
            _ => own,
        }
    }

    #[inline]
    fn apply(&self, v: &[f64]) -> Small {
        match self {
            Transform::Compose(a, b) => {
                let mid = a.apply(v);
                b.apply(mid.as_slice())
            }
            Transform::Concatenate(a, b) => {
                let (left, right) = v.split_at(a.inputs());
                let mut out = a.apply(left);
                let rhs = b.apply(right);
                out.extend_slice(rhs.as_slice());
                out
            }
            Transform::Divide(a, b) => {
                let mut out = a.apply(v);
                let den = b.apply(v);
                for i in 0..out.len {
                    out.data[i] /= den.data[i];
                }
                out
            }
            Transform::Remap(mapping) => {
                let mut out = Small::new();
                for &i in mapping {
                    out.push(v[i]);
                }
                out
            }
            Transform::Shift(offset) => Small::from_1(v[0] + offset),
            Transform::Scale(factor) => Small::from_1(v[0] * factor),
            Transform::Constant(value) => Small::from_1(*value),
            Transform::Identity(_) => Small::from_slice(v),
            Transform::Polynomial { coeffs, rows, cols } => {
                let (x, y) = (v[0], v[1]);
                let mut sum = 0.0;
                for r in (0..*rows).rev() {
                    let row = &coeffs[r * cols..(r + 1) * cols];
                    let mut in_y = 0.0;
                    for &c in row.iter().rev() {
                        in_y = in_y * y + c;
                    }
                    sum = sum * x + in_y;
                }
                Small::from_1(sum)
            }
            Transform::Affine(m, t) => Small::from_2(
                m[0][0] * v[0] + m[0][1] * v[1] + t[0],
                m[1][0] * v[0] + m[1][1] * v[1] + t[1],
            ),
            Transform::Rotate(m) => {
                let p = [v[0], v[1], v[2]];
                Small::from_3(dot(m[0], p), dot(m[1], p), dot(m[2], p))
            }
            Transform::ToCartesian => {
                let u = unit_vector([v[0], v[1]]);
                Small::from_3(u[0], u[1], u[2])
            }
            Transform::ToSpherical => Small::from_2(
                v[1].atan2(v[0]).to_degrees(),
                v[2].atan2(v[0].hypot(v[1])).to_degrees(),
            ),
        }
    }
}

/// Stack-allocated coordinate buffer for transform steps (checked against `MAX_COORDS`).
#[derive(Clone, Copy)]
struct Small {
    data: [f64; MAX_COORDS],
    len: usize,
}

impl Small {
    #[inline(always)]
    fn new() -> Self {
        Small {
            data: [0.0; MAX_COORDS],
            len: 0,
        }
    }

    #[inline(always)]
    fn from_1(a: f64) -> Self {
        let mut data = [0.0; MAX_COORDS];
        data[0] = a;
        Small { data, len: 1 }
    }

    #[inline(always)]
    fn from_2(a: f64, b: f64) -> Self {
        let mut data = [0.0; MAX_COORDS];
        data[0] = a;
        data[1] = b;
        Small { data, len: 2 }
    }

    #[inline(always)]
    fn from_3(a: f64, b: f64, c: f64) -> Self {
        let mut data = [0.0; MAX_COORDS];
        data[0] = a;
        data[1] = b;
        data[2] = c;
        Small { data, len: 3 }
    }

    #[inline(always)]
    fn from_slice(s: &[f64]) -> Self {
        let mut out = Small::new();
        out.extend_slice(s);
        out
    }

    #[inline(always)]
    fn push(&mut self, v: f64) {
        self.data[self.len] = v;
        self.len += 1;
    }

    #[inline(always)]
    fn extend_slice(&mut self, s: &[f64]) {
        self.data[self.len..self.len + s.len()].copy_from_slice(s);
        self.len += s.len();
    }

    #[inline(always)]
    fn as_slice(&self) -> &[f64] {
        &self.data[..self.len]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_step_exceeds_max_coords() {
        let wide = Transform::Compose(
            Box::new(Transform::Remap(vec![0; MAX_COORDS + 1])),
            Box::new(Transform::Remap(vec![0, 1])),
        );
        assert_eq!(wide.inputs(), 1);
        assert_eq!(wide.outputs(), 2);
        assert_eq!(wide.max_width(), MAX_COORDS + 1);
    }
}
