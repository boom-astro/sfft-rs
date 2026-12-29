use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::{Error, Packed};

const BLOCK: usize = 2880;

impl Packed {
    /// Writes the [`maps`](Packed::maps) to a FITS file: the fluxes, then their errors.
    pub fn write_fits(&self, path: &Path) -> Result<(), Error> {
        let (header, maps) = (self.header()?, self.maps()?);
        let text = |v: &str| format!("'{v}'");
        let mut cards = vec![
            ("BUNIT".into(), text("nJy")),
            ("OBJECT".into(), text(&header.name)),
            ("FILTER".into(), text(&header.band)),
            ("DETECTOR".into(), header.detector.to_string()),
            ("MJD-AVG".into(), format!("{:.8}", header.mjd)),
        ];
        cards.extend(header.plate.cards());
        let mut out = File::create(path)?;
        for (name, map) in [(None, &maps.flux), (Some("ERROR"), &maps.error)] {
            out.write_all(&part(name, &cards, map.dim(), map.iter()))?;
        }
        Ok(())
    }
}

/// An image as a part of a FITS file: the first, or one that has a name.
pub fn part<'a, K: AsRef<str>>(
    name: Option<&str>,
    cards: &[(K, String)],
    (ny, nx): (usize, usize),
    image: impl IntoIterator<Item = &'a f32>,
) -> Vec<u8> {
    let card = |key: &str, value: &str| {
        let value = if value.starts_with('\'') {
            format!("{key:<8}= {value:<20}")
        } else {
            format!("{key:<8}= {value:>20}")
        };
        format!("{value:<80}")
    };
    let mut head = match name {
        None => card("SIMPLE", "T"),
        Some(_) => card("XTENSION", "'IMAGE   '"),
    };
    head += &card("BITPIX", "-32");
    head += &card("NAXIS", "2");
    head += &card("NAXIS1", &nx.to_string());
    head += &card("NAXIS2", &ny.to_string());
    if let Some(name) = name {
        head += &card("PCOUNT", "0");
        head += &card("GCOUNT", "1");
        head += &card("EXTNAME", &format!("'{name:<8}'"));
    }
    for (key, value) in cards {
        head += &card(key.as_ref(), value);
    }
    head += &format!("{:<80}", "END");
    let mut part = head.into_bytes();
    part.resize(part.len().next_multiple_of(BLOCK), b' ');
    part.reserve((4 * nx * ny).next_multiple_of(BLOCK));
    part.extend(image.into_iter().flat_map(|v| v.to_be_bytes()));
    part.resize(part.len().next_multiple_of(BLOCK), 0);
    part
}
