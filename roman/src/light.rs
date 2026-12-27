use crate::Error;

/// The share of a star's light within `NORM_RADIUS` pixels, from STPSF. It differs
/// by less than 0.005 from one detector to another.
const SHARES: [(&str, f64); 8] = [
    ("F062", 0.9514),
    ("F087", 0.9403),
    ("F106", 0.9294),
    ("F129", 0.9170),
    ("F146", 0.9137),
    ("F158", 0.9018),
    ("F184", 0.8846),
    ("F213", 0.8704),
];

pub fn within(band: &str) -> Result<f64, Error> {
    SHARES
        .iter()
        .find(|(name, _)| *name == band)
        .map(|(_, share)| *share)
        .ok_or_else(|| Error::Psf(format!("{band:?} is not a Roman filter")))
}
