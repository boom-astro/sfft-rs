//! Sky coordinates stored as a chain of transforms (gWCS).

use std::sync::Arc;

use super::asdf::Node;
use crate::Error;
use crate::coordinates::{dot, minus, unit_vector};

/// Steps of the inverse before it is given up.
const MAX_STEPS: usize = 20;
/// Change of position, in pixels, at which the inverse has converged.
const CONVERGED: f64 = 1e-7;
/// Maximum number of coordinates carried between gWCS transform steps.
const MAX_COORDS: usize = 8;
/// Stack register file size for compiled gWCS evaluation.
const INLINE_REGS: usize = 32;
/// Side length of the coarse detector seed grid for [`Gwcs::locate`].
const SEED_SIDE: usize = 5;

/// The sky coordinates of an image or of a part of it.
#[derive(Debug, Clone)]
pub struct Gwcs {
    compiled: Arc<Compiled>,
    /// The position `[y, x]` of the part's first pixel on the detector.
    origin: [f64; 2],
    /// The detector's centre, where the inverse falls back to.
    center: [f64; 2],
}

#[derive(Debug)]
struct Compiled {
    ops: Vec<Op>,
    poly_coeffs: Vec<f64>,
    n_regs: usize,
    final_out: usize,
    /// When the chain ends with `ToSpherical`, its 3D Cartesian source register and op count
    /// before it, so `direction()` skips the `ToSpherical -> unit_vector` trig round-trip.
    cartesian_end: Option<(usize, usize)>,
    seeds: Vec<Seed>,
}

#[derive(Debug, Clone, Copy)]
struct Seed {
    det: [f64; 2],
    dir: [f64; 3],
    inv_j: [[f64; 3]; 2],
}

/// Flat bytecode instruction operating on a small stack register array.
#[derive(Debug, Clone)]
enum Op {
    Copy {
        src: usize,
        dst: usize,
        len: usize,
    },
    Remap {
        src: usize,
        dst: usize,
        mapping: [u8; MAX_COORDS],
        len: u8,
    },
    Divide {
        num: usize,
        den: usize,
        dst: usize,
        len: usize,
    },
    Shift {
        src: usize,
        dst: usize,
        offset: f64,
    },
    Scale {
        src: usize,
        dst: usize,
        factor: f64,
    },
    Constant {
        dst: usize,
        value: f64,
    },
    Polynomial {
        src: usize,
        dst: usize,
        coeff_off: usize,
        rows: usize,
        cols: usize,
    },
    Affine {
        src: usize,
        dst: usize,
        m: [[f64; 2]; 2],
        t: [f64; 2],
    },
    Rotate {
        src: usize,
        dst: usize,
        m: [[f64; 3]; 3],
    },
    ToCartesian {
        src: usize,
        dst: usize,
    },
    ToSpherical {
        src: usize,
        dst: usize,
    },
}

impl Compiled {
    fn from_steps(steps: &[Transform], shape: (usize, usize)) -> Compiled {
        let mut ops = Vec::new();
        let mut poly_coeffs = Vec::new();
        let mut next_free = 2usize;
        let mut max_regs = 2usize;
        let mut cur_off = 0usize;

        for step in steps {
            let out_w = step.outputs();
            let out_off = if out_w <= step.inputs() {
                cur_off
            } else {
                let off = next_free;
                next_free += out_w;
                max_regs = max_regs.max(next_free);
                off
            };
            compile_transform(
                step,
                cur_off,
                out_off,
                &mut next_free,
                &mut max_regs,
                &mut ops,
                &mut poly_coeffs,
            );
            cur_off = out_off;
            next_free = cur_off + out_w;
        }

        let cartesian_end = match ops.last() {
            Some(&Op::ToSpherical { src, dst }) if dst == cur_off => Some((src, ops.len() - 1)),
            _ => None,
        };

        let mut compiled = Compiled {
            ops,
            poly_coeffs,
            n_regs: max_regs.max(cur_off + 2),
            final_out: cur_off,
            cartesian_end,
            seeds: Vec::new(),
        };

        // Precompute a coarse 5x5 detector grid of unit directions and local inverse Jacobians.
        if shape.0 > 0 && shape.1 > 0 {
            let mut seeds = Vec::with_capacity(SEED_SIDE * SEED_SIDE);
            let span = |n: usize, i: usize| {
                if n <= 1 {
                    0.0
                } else {
                    (i as f64) * (n - 1) as f64 / (SEED_SIDE - 1) as f64
                }
            };
            for iy in 0..SEED_SIDE {
                let y = span(shape.0, iy);
                for ix in 0..SEED_SIDE {
                    let x = span(shape.1, ix);
                    let dir = compiled.direction_det([y, x]);
                    let along_y = minus(compiled.direction_det([y + 1.0, x]), dir);
                    let along_x = minus(compiled.direction_det([y, x + 1.0]), dir);
                    if let Some(inv_j) = invert_tangent(along_y, along_x) {
                        seeds.push(Seed {
                            det: [y, x],
                            dir,
                            inv_j,
                        });
                    }
                }
            }
            compiled.seeds = seeds;
        }
        compiled
    }

    #[inline(always)]
    fn exec_ops(&self, ops: &[Op], regs: &mut [f64]) {
        let mut tmp = [0.0f64; MAX_COORDS];
        for op in ops {
            match *op {
                Op::Copy { src, dst, len } => {
                    if src != dst {
                        tmp[..len].copy_from_slice(&regs[src..src + len]);
                        regs[dst..dst + len].copy_from_slice(&tmp[..len]);
                    }
                }
                Op::Remap {
                    src,
                    dst,
                    mapping,
                    len,
                } => {
                    let n = usize::from(len);
                    for k in 0..n {
                        tmp[k] = regs[src + usize::from(mapping[k])];
                    }
                    regs[dst..dst + n].copy_from_slice(&tmp[..n]);
                }
                Op::Divide { num, den, dst, len } => {
                    for i in 0..len {
                        regs[dst + i] = regs[num + i] / regs[den + i];
                    }
                }
                Op::Shift { src, dst, offset } => {
                    regs[dst] = regs[src] + offset;
                }
                Op::Scale { src, dst, factor } => {
                    regs[dst] = regs[src] * factor;
                }
                Op::Constant { dst, value } => {
                    regs[dst] = value;
                }
                Op::Polynomial {
                    src,
                    dst,
                    coeff_off,
                    rows,
                    cols,
                } => {
                    let (x, y) = (regs[src], regs[src + 1]);
                    let coeffs = &self.poly_coeffs[coeff_off..coeff_off + rows * cols];
                    let mut sum = 0.0;
                    for r in (0..rows).rev() {
                        let row = &coeffs[r * cols..(r + 1) * cols];
                        let mut in_y = 0.0;
                        for &c in row.iter().rev() {
                            in_y = in_y * y + c;
                        }
                        sum = sum * x + in_y;
                    }
                    regs[dst] = sum;
                }
                Op::Affine { src, dst, m, t } => {
                    let (x, y) = (regs[src], regs[src + 1]);
                    regs[dst] = m[0][0] * x + m[0][1] * y + t[0];
                    regs[dst + 1] = m[1][0] * x + m[1][1] * y + t[1];
                }
                Op::Rotate { src, dst, m } => {
                    let p = [regs[src], regs[src + 1], regs[src + 2]];
                    regs[dst] = dot(m[0], p);
                    regs[dst + 1] = dot(m[1], p);
                    regs[dst + 2] = dot(m[2], p);
                }
                Op::ToCartesian { src, dst } => {
                    let u = unit_vector([regs[src], regs[src + 1]]);
                    regs[dst] = u[0];
                    regs[dst + 1] = u[1];
                    regs[dst + 2] = u[2];
                }
                Op::ToSpherical { src, dst } => {
                    let (vx, vy, vz) = (regs[src], regs[src + 1], regs[src + 2]);
                    regs[dst] = vy.atan2(vx).to_degrees();
                    regs[dst + 1] = vz.atan2(vx.hypot(vy)).to_degrees();
                }
            }
        }
    }

    #[inline]
    fn sky_det(&self, [y, x]: [f64; 2]) -> [f64; 2] {
        if self.n_regs <= INLINE_REGS {
            let mut regs = [0.0f64; INLINE_REGS];
            regs[0] = x;
            regs[1] = y;
            self.exec_ops(&self.ops, &mut regs);
            [
                regs[self.final_out].rem_euclid(360.0),
                regs[self.final_out + 1],
            ]
        } else {
            let mut regs = vec![0.0f64; self.n_regs];
            regs[0] = x;
            regs[1] = y;
            self.exec_ops(&self.ops, &mut regs);
            [
                regs[self.final_out].rem_euclid(360.0),
                regs[self.final_out + 1],
            ]
        }
    }

    /// Unit sky vector in detector coordinates, bypassing trailing `ToSpherical` when present.
    #[inline]
    fn direction_det(&self, [y, x]: [f64; 2]) -> [f64; 3] {
        if let Some((src, n_ops)) = self.cartesian_end {
            let (vx, vy, vz) = if self.n_regs <= INLINE_REGS {
                let mut regs = [0.0f64; INLINE_REGS];
                regs[0] = x;
                regs[1] = y;
                self.exec_ops(&self.ops[..n_ops], &mut regs);
                (regs[src], regs[src + 1], regs[src + 2])
            } else {
                let mut regs = vec![0.0f64; self.n_regs];
                regs[0] = x;
                regs[1] = y;
                self.exec_ops(&self.ops[..n_ops], &mut regs);
                (regs[src], regs[src + 1], regs[src + 2])
            };
            let inv_norm = (vx * vx + vy * vy + vz * vz).sqrt().recip();
            [vx * inv_norm, vy * inv_norm, vz * inv_norm]
        } else {
            unit_vector(self.sky_det([y, x]))
        }
    }
}

fn compile_transform(
    t: &Transform,
    in_off: usize,
    out_off: usize,
    next_free: &mut usize,
    max_regs: &mut usize,
    ops: &mut Vec<Op>,
    poly_coeffs: &mut Vec<f64>,
) {
    match t {
        Transform::Compose(a, b) => {
            let mid = *next_free;
            *next_free += a.outputs();
            *max_regs = (*max_regs).max(*next_free);
            compile_transform(a, in_off, mid, next_free, max_regs, ops, poly_coeffs);
            compile_transform(b, mid, out_off, next_free, max_regs, ops, poly_coeffs);
            *next_free = mid;
        }
        Transform::Concatenate(a, b) => {
            let (ai, ao, bo) = (a.inputs(), a.outputs(), b.outputs());
            if in_off == out_off && ao == ai {
                compile_transform(a, in_off, out_off, next_free, max_regs, ops, poly_coeffs);
                compile_transform(
                    b,
                    in_off + ai,
                    out_off + ao,
                    next_free,
                    max_regs,
                    ops,
                    poly_coeffs,
                );
            } else {
                let tmp = *next_free;
                *next_free += ao + bo;
                *max_regs = (*max_regs).max(*next_free);
                compile_transform(a, in_off, tmp, next_free, max_regs, ops, poly_coeffs);
                compile_transform(
                    b,
                    in_off + ai,
                    tmp + ao,
                    next_free,
                    max_regs,
                    ops,
                    poly_coeffs,
                );
                ops.push(Op::Copy {
                    src: tmp,
                    dst: out_off,
                    len: ao + bo,
                });
                *next_free = tmp;
            }
        }
        Transform::Divide(a, b) => {
            let n = a.outputs();
            let num = *next_free;
            let den = num + n;
            *next_free += 2 * n;
            *max_regs = (*max_regs).max(*next_free);
            compile_transform(a, in_off, num, next_free, max_regs, ops, poly_coeffs);
            compile_transform(b, in_off, den, next_free, max_regs, ops, poly_coeffs);
            ops.push(Op::Divide {
                num,
                den,
                dst: out_off,
                len: n,
            });
            *next_free = num;
        }
        Transform::Remap(mapping) => {
            let mut inline = [0u8; MAX_COORDS];
            for (dst, &idx) in inline.iter_mut().zip(mapping) {
                *dst = idx as u8;
            }
            ops.push(Op::Remap {
                src: in_off,
                dst: out_off,
                mapping: inline,
                len: mapping.len() as u8,
            });
        }
        Transform::Shift(offset) => {
            ops.push(Op::Shift {
                src: in_off,
                dst: out_off,
                offset: *offset,
            });
        }
        Transform::Scale(factor) => {
            ops.push(Op::Scale {
                src: in_off,
                dst: out_off,
                factor: *factor,
            });
        }
        Transform::Constant(value) => {
            ops.push(Op::Constant {
                dst: out_off,
                value: *value,
            });
        }
        Transform::Identity(n) => {
            if in_off != out_off {
                ops.push(Op::Copy {
                    src: in_off,
                    dst: out_off,
                    len: *n,
                });
            }
        }
        Transform::Polynomial { coeffs, rows, cols } => {
            let coeff_off = poly_coeffs.len();
            poly_coeffs.extend_from_slice(coeffs);
            ops.push(Op::Polynomial {
                src: in_off,
                dst: out_off,
                coeff_off,
                rows: *rows,
                cols: *cols,
            });
        }
        Transform::Affine(m, tr) => {
            ops.push(Op::Affine {
                src: in_off,
                dst: out_off,
                m: *m,
                t: *tr,
            });
        }
        Transform::Rotate(m) => {
            ops.push(Op::Rotate {
                src: in_off,
                dst: out_off,
                m: *m,
            });
        }
        Transform::ToCartesian => {
            ops.push(Op::ToCartesian {
                src: in_off,
                dst: out_off,
            });
        }
        Transform::ToSpherical => {
            ops.push(Op::ToSpherical {
                src: in_off,
                dst: out_off,
            });
        }
    }
}

/// 2x3 pseudoinverse mapping a 3D sky residual `miss` to `[dy, dx]` pixel steps.
#[inline]
fn invert_tangent(along_y: [f64; 3], along_x: [f64; 3]) -> Option<[[f64; 3]; 2]> {
    let yy = dot(along_y, along_y);
    let xy = dot(along_x, along_y);
    let xx = dot(along_x, along_x);
    let det = yy * xx - xy * xy;
    if !(det.is_finite() && det > 0.0) {
        return None;
    }
    let inv_det = det.recip();
    let row0 = [
        (xx * along_y[0] - xy * along_x[0]) * inv_det,
        (xx * along_y[1] - xy * along_x[1]) * inv_det,
        (xx * along_y[2] - xy * along_x[2]) * inv_det,
    ];
    let row1 = [
        (yy * along_x[0] - xy * along_y[0]) * inv_det,
        (yy * along_x[1] - xy * along_y[1]) * inv_det,
        (yy * along_x[2] - xy * along_y[2]) * inv_det,
    ];
    Some([row0, row1])
}

impl Gwcs {
    /// From the `wcs` of an image of the given shape.
    pub fn from_node(node: &Node, shape: (usize, usize)) -> Result<Gwcs, Error> {
        let steps = node.at("steps")?.list();
        let transforms = steps
            .iter()
            .filter_map(|step| step.get("transform"))
            .filter(|t| !t.kind().is_empty());
        let parsed: Vec<Transform> = transforms
            .map(Transform::from_node)
            .collect::<Result<_, _>>()?;
        let ends_on_sky = steps
            .last()
            .and_then(|s| s.get("frame"))
            .is_some_and(|f| f.kind() == "celestial_frame");
        let mut width = 2;
        for step in &parsed {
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
        Ok(Gwcs {
            compiled: Arc::new(Compiled::from_steps(&parsed, shape)),
            origin: [0.0; 2],
            center: [shape.0, shape.1].map(|n| (n as f64 - 1.0) / 2.0),
        })
    }

    /// The coordinates of a part of the image whose first pixel is `[y, x]`.
    pub fn part(&self, origin: [usize; 2]) -> Gwcs {
        Gwcs {
            compiled: Arc::clone(&self.compiled),
            origin: std::array::from_fn(|i| self.origin[i] + origin[i] as f64),
            center: self.center,
        }
    }

    /// Right ascension and declination, in degrees, of a position `[y, x]`.
    pub fn sky(&self, [y, x]: [f64; 2]) -> [f64; 2] {
        self.compiled
            .sky_det([y + self.origin[0], x + self.origin[1]])
    }

    /// Unit vector on the sky of a position `[y, x]`.
    #[inline]
    fn direction(&self, [y, x]: [f64; 2]) -> [f64; 3] {
        self.compiled
            .direction_det([y + self.origin[0], x + self.origin[1]])
    }

    /// The position a unit vector points to.
    pub fn locate(&self, target: [f64; 3]) -> Option<[f64; 2]> {
        let reach = 4.0 * self.center[0].max(self.center[1]);
        let mut at: [f64; 2] = std::array::from_fn(|i| self.center[i] - self.origin[i]);
        let mut cached: Option<([[f64; 3]; 2], f64)> = None;

        // Seed from the nearest coarse detector grid point with one linear tangent step.
        if let Some(best) = self
            .compiled
            .seeds
            .iter()
            .max_by(|a, b| dot(target, a.dir).total_cmp(&dot(target, b.dir)))
            && dot(target, best.dir) > 0.5
        {
            let miss = minus(target, best.dir);
            let step = [dot(best.inv_j[0], miss), dot(best.inv_j[1], miss)];
            if step[0].abs() < reach && step[1].abs() < reach {
                at = [
                    best.det[0] + step[0] - self.origin[0],
                    best.det[1] + step[1] - self.origin[1],
                ];
                // Reuse the local seed Jacobian directly; auto-refreshes if contraction slows.
                cached = Some((best.inv_j, f64::INFINITY));
            }
        }

        for _ in 0..MAX_STEPS {
            let here = self.direction(at);
            if dot(target, here) <= 0.0 {
                return None;
            }
            let miss = minus(target, here);
            let (step, used_cached) = if let Some((inv_j, prev_max)) = cached {
                let step = [dot(inv_j[0], miss), dot(inv_j[1], miss)];
                let cur_max = step[0].abs().max(step[1].abs());
                if cur_max < CONVERGED {
                    return Some([at[0] + step[0], at[1] + step[1]]);
                }
                // Refresh Jacobian if the frozen-Jacobian contraction slows down.
                if cur_max < 0.25 * prev_max && cur_max < reach {
                    cached = Some((inv_j, cur_max));
                    (step, true)
                } else {
                    cached = None;
                    let along_y = minus(self.direction([at[0] + 1.0, at[1]]), here);
                    let along_x = minus(self.direction([at[0], at[1] + 1.0]), here);
                    let inv_j = invert_tangent(along_y, along_x)?;
                    let step = [dot(inv_j[0], miss), dot(inv_j[1], miss)];
                    let s_max = step[0].abs().max(step[1].abs());
                    if s_max < 20.0 {
                        cached = Some((inv_j, s_max));
                    }
                    (step, false)
                }
            } else {
                let along_y = minus(self.direction([at[0] + 1.0, at[1]]), here);
                let along_x = minus(self.direction([at[0], at[1] + 1.0]), here);
                let inv_j = invert_tangent(along_y, along_x)?;
                let step = [dot(inv_j[0], miss), dot(inv_j[1], miss)];
                let s_max = step[0].abs().max(step[1].abs());
                if s_max < 20.0 {
                    cached = Some((inv_j, s_max));
                }
                (step, false)
            };
            // More than two detectors away, or on the other side of the sky.
            if !step.iter().all(|s| s.abs() < reach) {
                if used_cached {
                    cached = None;
                    continue;
                }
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

    #[test]
    fn compiled_gwcs_roundtrips_sky_and_locate_with_distortion() {
        // Synthetic nonlinear Roman-like chain: shift -> poly distortion -> ToCartesian -> Rotate -> ToSpherical.
        let poly_x = Transform::Polynomial {
            coeffs: vec![0.0, 2.0e-9, 0.0, 3.05e-5, 1.5e-10, 0.0, 5.0e-10, 0.0, 0.0],
            rows: 3,
            cols: 3,
        };
        let poly_y = Transform::Polynomial {
            coeffs: vec![0.0, 3.05e-5, -4.0e-10, 1.2e-9, 2.0e-10, 0.0, 0.0, 0.0, 0.0],
            rows: 3,
            cols: 3,
        };
        let distort = Transform::Compose(
            Box::new(Transform::Remap(vec![0, 1, 0, 1])),
            Box::new(Transform::Concatenate(Box::new(poly_x), Box::new(poly_y))),
        );
        let steps = vec![
            Transform::Concatenate(
                Box::new(Transform::Shift(-2044.0)),
                Box::new(Transform::Shift(-2044.0)),
            ),
            distort,
            Transform::ToCartesian,
            Transform::Rotate(rotation(&[35.0, -22.0, 110.0], "zyx").unwrap()),
            Transform::ToSpherical,
        ];
        let shape = (4088, 4088);
        let wcs = Gwcs {
            compiled: Arc::new(Compiled::from_steps(&steps, shape)),
            origin: [0.0; 2],
            center: [2043.5, 2043.5],
        };
        assert!(wcs.compiled.cartesian_end.is_some());
        for pos in [
            [0.0, 0.0],
            [123.4, 3901.2],
            [2043.5, 2043.5],
            [4087.0, 4087.0],
            [-200.0, 4300.0],
        ] {
            let sky = wcs.sky(pos);
            let dir_sky = unit_vector(sky);
            let dir_fast = wcs.direction(pos);
            for k in 0..3 {
                assert!((dir_sky[k] - dir_fast[k]).abs() < 1e-14);
            }
            let back = wcs.locate(dir_sky).unwrap();
            assert!(
                (back[0] - pos[0]).abs() < 1e-6 && (back[1] - pos[1]).abs() < 1e-6,
                "pos={pos:?} back={back:?}"
            );
        }
        // Verify sub-image `part()` preserves roundtrip.
        let sub = wcs.part([1000, 1500]);
        let sky = sub.sky([42.3, 88.7]);
        let back = sub.locate(unit_vector(sky)).unwrap();
        assert!((back[0] - 42.3).abs() < 1e-6 && (back[1] - 88.7).abs() < 1e-6);
    }
}
