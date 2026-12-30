use crate::roman::Gwcs;

/// The sky coordinates of an image, as its file stores them.
#[derive(Debug, Clone)]
pub enum Wcs {
    Fits(Box<skydiff::Wcs>),
    Roman(Gwcs),
}

impl Wcs {
    /// Right ascension and declination, in degrees, of a position `[y, x]`.
    pub fn sky(&self, at: [f64; 2]) -> [f64; 2] {
        match self {
            Wcs::Fits(wcs) => wcs.sky(at),
            Wcs::Roman(wcs) => wcs.sky(at),
        }
    }

    /// The unit vector toward a position `[y, x]`.
    pub fn direction(&self, at: [f64; 2]) -> [f64; 3] {
        unit_vector(self.sky(at))
    }

    /// The position `[y, x]` of a right ascension and declination in degrees;
    /// `None` where the coordinates do not reach.
    pub fn pixel(&self, sky: [f64; 2]) -> Option<[f64; 2]> {
        self.locate(unit_vector(sky))
    }

    /// The position a unit vector points to.
    pub fn locate(&self, target: [f64; 3]) -> Option<[f64; 2]> {
        match self {
            Wcs::Fits(wcs) => wcs.locate(target),
            Wcs::Roman(wcs) => wcs.locate(target),
        }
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

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
