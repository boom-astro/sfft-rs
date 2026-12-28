use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use flate2::read::GzDecoder;
use ndarray::{Array2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;

use crate::Error;

const BLOCK: usize = 2880;
const CARD: usize = 80;

/// The keywords and values of a FITS header.
#[derive(Debug, Clone, PartialEq)]
pub struct Header(HashMap<String, String>);

impl Header {
    /// From the text of a header, in cards of 80 characters or one to a line.
    pub fn new(text: &str) -> Header {
        let cards: Vec<String> = if text.contains('\n') {
            text.lines().map(str::to_owned).collect()
        } else {
            let characters: Vec<char> = text.chars().collect();
            characters
                .chunks(CARD)
                .map(|c| c.iter().collect())
                .collect()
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
        Header(cards.iter().filter_map(parse).collect())
    }

    pub fn has(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    pub fn text(&self, key: &str) -> Result<&str, Error> {
        match self.0.get(key) {
            Some(value) => Ok(value),
            None => Err(Error::Header(format!("it has no {key}"))),
        }
    }

    pub fn number(&self, key: &str) -> Result<f64, Error> {
        let value = self.text(key)?;
        let number = value.replace(['D', 'd'], "E").parse::<f64>().ok();
        number
            .filter(|v| v.is_finite())
            .ok_or_else(|| Error::Header(format!("{key} is {value}, not a number")))
    }

    pub fn number_or(&self, key: &str, default: f64) -> Result<f64, Error> {
        if self.has(key) {
            self.number(key)
        } else {
            Ok(default)
        }
    }

    fn count(&self, key: &str) -> Result<usize, Error> {
        let value = self.text(key)?;
        value
            .parse()
            .map_err(|_| Error::Header(format!("{key} is {value}, not a count")))
    }

    fn count_or(&self, key: &str, default: usize) -> Result<usize, Error> {
        if self.has(key) {
            self.count(key)
        } else {
            Ok(default)
        }
    }

    fn is_compressed(&self) -> bool {
        self.0.get("ZIMAGE").is_some_and(|v| v == "T")
    }

    /// The rows and columns of the image that it describes, if it does.
    pub fn shape(&self) -> Option<(usize, usize)> {
        let is_table = self.0.get("XTENSION").is_some_and(|x| x != "IMAGE");
        let axes = match (self.is_compressed(), is_table) {
            (true, _) => ["ZNAXIS", "ZNAXIS1", "ZNAXIS2"],
            (false, false) => ["NAXIS", "NAXIS1", "NAXIS2"],
            (false, true) => return None,
        };
        let [n, x, y] = axes.map(|key| self.count(key).ok());
        (n == Some(2)).then_some((y?, x?))
    }

    /// The bytes that follow it.
    fn size(&self) -> Result<u64, Error> {
        let axes = self.count("NAXIS")?;
        if axes == 0 {
            return Ok(0);
        }
        let sizes = (1..=axes).map(|i| self.count(&format!("NAXIS{i}")));
        let elements = sizes.product::<Result<usize, Error>>()? + self.count_or("PCOUNT", 0)?;
        let bits = self.number("BITPIX")?.abs() as u64;
        Ok(bits / 8 * self.count_or("GCOUNT", 1)? as u64 * elements as u64)
    }
}

/// A FITS file. Its images can be compressed in tiles, with the algorithms Rice,
/// PLIO and gzip.
#[derive(Debug)]
pub struct Fits {
    file: File,
    headers: Vec<Header>,
    /// The first byte after each header.
    starts: Vec<u64>,
}

impl Fits {
    /// Reads the headers of a file.
    pub fn open(path: &Path) -> Result<Fits, Error> {
        let mut file = File::open(path).map_err(failed)?;
        let length = file.metadata().map_err(failed)?.len();
        let mut start = Vec::new();
        (&file).take(6).read_to_end(&mut start).map_err(failed)?;
        if start != b"SIMPLE" {
            return Err(Error::Fits("it is not one".into()));
        }
        let (mut headers, mut starts) = (Vec::new(), Vec::new());
        let mut at = 0;
        while at < length {
            file.seek(SeekFrom::Start(at)).map_err(failed)?;
            let mut text = String::new();
            let mut block = [0; BLOCK];
            loop {
                file.read_exact(&mut block).map_err(failed)?;
                at += BLOCK as u64;
                let is_end = |card: &[u8]| card.starts_with(b"END") && card[3] == b' ';
                let end = block.chunks(CARD).position(is_end);
                let used = end.map_or(BLOCK, |card| card * CARD);
                text.extend(block[..used].iter().map(|b| char::from(*b)));
                if end.is_some() {
                    break;
                }
            }
            let header = Header::new(&text);
            starts.push(at);
            at += header.size()?.next_multiple_of(BLOCK as u64);
            headers.push(header);
        }
        Ok(Fits {
            file,
            headers,
            starts,
        })
    }

    /// The headers of the file's parts, in their order.
    pub fn headers(&self) -> &[Header] {
        &self.headers
    }

    /// The image in a part of the file, NaN where a pixel is blank.
    pub fn image(&mut self, part: usize) -> Result<Array2<f32>, Error> {
        let header = &self.headers[part];
        let shape = header
            .shape()
            .ok_or_else(|| Error::Fits(format!("part {part} is not an image")))?;
        let mut data = vec![0; header.size()? as usize];
        self.file
            .seek(SeekFrom::Start(self.starts[part]))
            .and_then(|_| self.file.read_exact(&mut data))
            .map_err(failed)?;
        let mut image = Array2::zeros(shape);
        if header.is_compressed() {
            Tiles::new(header, &data)?.fill(&mut image)?;
        } else {
            let scale = Scale::new(header, "BLANK")?;
            let bits = header.number("BITPIX")? as i32;
            let row = shape.1 * bits.unsigned_abs() as usize / 8;
            let rows = image.as_slice_mut().unwrap().par_chunks_mut(shape.1.max(1));
            rows.zip(data.par_chunks(row.max(1)))
                .try_for_each(|(out, bytes)| scale.apply(&numbers(bytes, bits)?, out))?;
        }
        Ok(image)
    }
}

fn failed(error: std::io::Error) -> Error {
    Error::Fits(error.to_string())
}

fn broken(what: &str) -> Error {
    Error::Fits(format!("{what} is damaged"))
}

/// The numbers in bytes as FITS stores them.
fn numbers(bytes: &[u8], bits: i32) -> Result<Vec<f64>, Error> {
    macro_rules! read {
        ($type:ty) => {{
            let (numbers, _) = bytes.as_chunks();
            numbers
                .iter()
                .map(|b| <$type>::from_be_bytes(*b) as f64)
                .collect()
        }};
    }
    Ok(match bits {
        8 => bytes.iter().map(|b| f64::from(*b)).collect(),
        16 => read!(i16),
        32 => read!(i32),
        64 => read!(i64),
        -32 => read!(f32),
        -64 => read!(f64),
        _ => return Err(Error::Fits(format!("it has pixels of {bits} bits"))),
    })
}

/// How stored numbers become pixel values.
struct Scale {
    scale: f64,
    zero: f64,
    blank: Option<f64>,
}

impl Scale {
    fn new(header: &Header, blank: &str) -> Result<Scale, Error> {
        Ok(Scale {
            scale: header.number_or("BSCALE", 1.0)?,
            zero: header.number_or("BZERO", 0.0)?,
            blank: header.number(blank).ok(),
        })
    }

    fn apply(&self, stored: &[f64], out: &mut [f32]) -> Result<(), Error> {
        if stored.len() < out.len() {
            return Err(broken("an image"));
        }
        for (out, v) in out.iter_mut().zip(stored) {
            *out = if Some(*v) == self.blank {
                f32::NAN
            } else {
                (v * self.scale + self.zero) as f32
            };
        }
        Ok(())
    }
}

/// Numbers that were added to a tile's pixels before they were rounded.
const DITHERS: usize = 10_000;
/// The rounded value that stands for exactly zero.
const ZERO: f64 = -2_147_483_646.0;

/// An image compressed tile by tile, in the rows of a table.
struct Tiles<'a> {
    shape: (usize, usize),
    /// Rows and columns of a tile.
    tile: (usize, usize),
    algorithm: &'a str,
    /// Bits of a pixel of the image.
    bits: i32,
    /// Pixels in a block and bytes in a pixel, for Rice.
    rice: (usize, usize),
    scale: Scale,
    /// Whether and how the pixels were dithered, and the first tile's place in the
    /// list of dithers.
    dithers: Option<(Vec<f32>, usize)>,
    keeps_zeros: bool,
    rows: std::slice::ChunksExact<'a, u8>,
    heap: &'a [u8],
    compressed: Column,
    /// A tile that cannot be rounded is stored in one of these.
    zipped: Option<Column>,
    plain: Option<Column>,
    scales: Option<Column>,
    zeros: Option<Column>,
    blanks: Option<Column>,
}

/// Where a column is in a row, and its type.
#[derive(Clone, Copy)]
struct Column {
    start: usize,
    kind: char,
}

impl<'a> Tiles<'a> {
    fn new(header: &'a Header, data: &'a [u8]) -> Result<Tiles<'a>, Error> {
        let shape = header.shape().ok_or_else(|| broken("an image"))?;
        let width = header.count("NAXIS1")?;
        let height = header.count("NAXIS2")?;
        let heap = header.count_or("THEAP", width * height)?;
        if width == 0 || heap > data.len() || width * height > heap {
            return Err(broken("a table"));
        }
        let columns = columns(header)?;
        let column = |name: &str| columns.get(name).copied();
        let option = |name: &str, default: usize| {
            (1..)
                .map_while(|i| header.text(&format!("ZNAME{i}")).ok().map(|n| (i, n)))
                .find(|(_, n)| *n == name)
                .map_or(Ok(default), |(i, _)| header.count(&format!("ZVAL{i}")))
        };
        let dither = header.text("ZQUANTIZ").unwrap_or("");
        let dithers = if dither.starts_with("SUBTRACTIVE_DITHER") {
            Some((dithers(), header.count_or("ZDITHER0", 1)?.saturating_sub(1)))
        } else {
            None
        };
        Ok(Tiles {
            shape,
            tile: (
                header.count_or("ZTILE2", 1)?.max(1),
                header.count_or("ZTILE1", shape.1)?.max(1),
            ),
            algorithm: header.text("ZCMPTYPE")?,
            bits: header.number("ZBITPIX")? as i32,
            rice: (option("BLOCKSIZE", 32)?.max(1), option("BYTEPIX", 4)?),
            scale: Scale::new(header, "ZBLANK")?,
            keeps_zeros: dither == "SUBTRACTIVE_DITHER_2",
            dithers,
            rows: data[..width * height].chunks_exact(width),
            heap: &data[heap..],
            compressed: column("COMPRESSED_DATA").ok_or_else(|| broken("a table"))?,
            zipped: column("GZIP_COMPRESSED_DATA"),
            plain: column("UNCOMPRESSED_DATA"),
            scales: column("ZSCALE"),
            zeros: column("ZZERO"),
            blanks: column("ZBLANK"),
        })
    }

    fn fill(&self, image: &mut Array2<f32>) -> Result<(), Error> {
        let across = self.shape.1.div_ceil(self.tile.1);
        if self.rows.len() < across * self.shape.0.div_ceil(self.tile.0) {
            return Err(broken("a table"));
        }
        image
            .axis_chunks_iter_mut(Axis(0), self.tile.0)
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, mut rows)| {
                (0..across).try_for_each(|j| {
                    let first = j * self.tile.1;
                    let end = (first + self.tile.1).min(self.shape.1);
                    self.read(i * across + j, rows.slice_mut(s![.., first..end]))
                })
            })
    }

    fn read(&self, tile: usize, mut out: ArrayViewMut2<f32>) -> Result<(), Error> {
        let row = self
            .rows
            .clone()
            .nth(tile)
            .ok_or_else(|| broken("a table"))?;
        let mut values = vec![0.0; out.len()];
        let n = values.len();
        let packed = self.array(row, self.compressed)?;
        if packed.is_empty() {
            let zipped = self.zipped.map(|c| self.array(row, c)).transpose()?;
            let bytes = match zipped.filter(|bytes| !bytes.is_empty()) {
                Some(bytes) => unzipped(bytes)?,
                None => match self.plain {
                    Some(plain) => self.array(row, plain)?.to_vec(),
                    None => return Err(broken("a tile")),
                },
            };
            self.scale
                .apply(&numbers(&bytes, self.bits)?, &mut values)?;
        } else {
            let scale = self.scales.map(|c| number(row, c)).transpose()?;
            // Rounded pixels are stored as integers.
            let bits = if scale.is_some() { 32 } else { self.bits };
            let stored = match self.algorithm {
                "RICE_1" | "RICE_ONE" => rice(packed, n, self.rice)?,
                "PLIO_1" => plio(packed, n)?,
                "GZIP_1" => numbers(&unzipped(packed)?, bits)?,
                "GZIP_2" => {
                    let bytes = unzipped(packed)?;
                    let size = bits.unsigned_abs() as usize / 8;
                    let count = bytes.len() / size.max(1);
                    let ordered = (0..count * size).map(|i| bytes[i / size + i % size * count]);
                    numbers(&ordered.collect::<Vec<u8>>(), bits)?
                }
                other => return Err(Error::Fits(format!("{other} compression is not supported"))),
            };
            match scale {
                Some(scale) => self.unrounded(row, tile, &stored, scale, &mut values)?,
                None => self.scale.apply(&stored, &mut values)?,
            }
        }
        out.iter_mut().zip(values).for_each(|(out, v)| *out = v);
        Ok(())
    }

    fn unrounded(
        &self,
        row: &[u8],
        tile: usize,
        stored: &[f64],
        scale: f64,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let or = |column: Option<Column>| column.map(|c| number(row, c)).transpose();
        let scale = Scale {
            scale,
            zero: or(self.zeros)?.unwrap_or(0.0),
            blank: or(self.blanks)?.or(self.scale.blank),
        };
        let Some((dithers, first)) = &self.dithers else {
            return scale.apply(stored, out);
        };
        if stored.len() < out.len() {
            return Err(broken("a tile"));
        }
        let mut seed = (first + tile) % DITHERS;
        let mut next = (dithers[seed] * 500.0) as usize;
        for (out, &v) in out.iter_mut().zip(stored) {
            *out = if Some(v) == scale.blank {
                f32::NAN
            } else if self.keeps_zeros && v == ZERO {
                0.0
            } else {
                ((v - f64::from(dithers[next]) + 0.5) * scale.scale + scale.zero) as f32
            };
            next += 1;
            if next == DITHERS {
                seed = (seed + 1) % DITHERS;
                next = (dithers[seed] * 500.0) as usize;
            }
        }
        Ok(())
    }

    /// The bytes of a column whose length varies from row to row.
    fn array(&self, row: &[u8], column: Column) -> Result<&'a [u8], Error> {
        let bits = if column.kind == 'Q' { 64 } else { 32 };
        let place = numbers(&row[column.start..column.start + bits / 4], bits as i32)?;
        let (n, first) = (place[0] as usize, place[1] as usize);
        self.heap
            .get(first..)
            .and_then(|rest| rest.get(..n * self.element(column)))
            .ok_or_else(|| broken("a tile"))
    }

    /// The bytes of an element of a column of arrays.
    fn element(&self, column: Column) -> usize {
        match self.algorithm {
            "PLIO_1" if column.start == self.compressed.start => 2,
            _ if self.plain.is_some_and(|p| p.start == column.start) => {
                self.bits.unsigned_abs() as usize / 8
            }
            _ => 1,
        }
    }
}

/// The columns of a table by their names.
fn columns(header: &Header) -> Result<HashMap<String, Column>, Error> {
    let mut start = 0;
    let mut out = HashMap::new();
    for i in 1..=header.count("TFIELDS")? {
        let form = header.text(&format!("TFORM{i}"))?;
        let digits = form.len() - form.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let repeat: usize = form[..digits].parse().unwrap_or(1);
        let kind = form[digits..].chars().next().unwrap_or(' ');
        let size = match kind {
            'L' | 'B' | 'A' => 1,
            'I' => 2,
            'J' | 'E' => 4,
            'K' | 'D' | 'C' | 'P' => 8,
            'M' | 'Q' => 16,
            _ => {
                return Err(Error::Fits(format!(
                    "a column of type {form} is not supported"
                )));
            }
        };
        let name = header.text(&format!("TTYPE{i}"))?;
        out.insert(name.to_owned(), Column { start, kind });
        start += repeat * size;
    }
    if start > header.count("NAXIS1")? {
        return Err(broken("a table"));
    }
    Ok(out)
}

fn number(row: &[u8], Column { start, kind }: Column) -> Result<f64, Error> {
    let (bits, bytes) = match kind {
        'I' => (16, 2),
        'J' => (32, 4),
        'K' => (64, 8),
        'E' => (-32, 4),
        'D' => (-64, 8),
        _ => return Err(broken("a table")),
    };
    Ok(numbers(&row[start..start + bytes], bits)?[0])
}

fn unzipped(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    GzDecoder::new(bytes)
        .read_to_end(&mut out)
        .map_err(failed)?;
    Ok(out)
}

/// The random numbers that the FITS standard defines for dithering.
fn dithers() -> Vec<f32> {
    let mut seed = 1_u64;
    let next = || {
        seed = seed * 16_807 % 2_147_483_647;
        (seed as f64 / 2_147_483_647.0) as f32
    };
    std::iter::repeat_with(next).take(DITHERS).collect()
}

/// Bits of a byte string, the highest of each byte first.
struct Bits<'a> {
    bytes: std::slice::Iter<'a, u8>,
    held: u64,
    count: u32,
}

impl Bits<'_> {
    fn fill(&mut self) -> Result<(), Error> {
        let byte = self.bytes.next().ok_or_else(|| broken("a tile"))?;
        self.held = self.held << 8 | u64::from(*byte);
        self.count += 8;
        Ok(())
    }

    fn take(&mut self, n: u32) -> Result<u32, Error> {
        while self.count < n {
            self.fill()?;
        }
        self.count -= n;
        let value = self.held >> self.count;
        self.held &= (1 << self.count) - 1;
        Ok(value as u32)
    }

    /// The number of zeros before the next one, which is taken as well.
    fn zeros(&mut self) -> Result<u32, Error> {
        let mut n = 0;
        while self.held == 0 {
            n += self.count;
            self.count = 0;
            self.fill()?;
        }
        let zeros = self.count - (u64::BITS - self.held.leading_zeros());
        self.count -= zeros + 1;
        self.held &= (1 << self.count) - 1;
        Ok(n + zeros)
    }
}

/// `n` integers from the Rice algorithm, which stores the change from one pixel to
/// the next in blocks, each with its own number of bits.
fn rice(bytes: &[u8], n: usize, (block, size): (usize, usize)) -> Result<Vec<f64>, Error> {
    // The bits that tell a block's number of bits, and the most it can be.
    let (code, most) = match size {
        1 => (3, 6),
        2 => (4, 14),
        4 => (5, 25),
        _ => return Err(Error::Fits(format!("Rice compression of {size} bytes"))),
    };
    let width = 8 * size as u32;
    let mut bits = Bits {
        bytes: bytes.iter(),
        held: 0,
        count: 0,
    };
    let mut last = bits.take(width)?;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let low = bits.take(code)?;
        for _ in 0..block.min(n - out.len()) {
            let change = match low {
                0 => 0,
                low if low > most => bits.take(width)?,
                low => bits.zeros()? << (low - 1) | bits.take(low - 1)?,
            };
            // Even numbers are changes upwards, odd ones downwards.
            last = last.wrapping_add(change >> 1 ^ (change & 1).wrapping_neg());
            out.push(match size {
                1 => f64::from(last as u8),
                2 => f64::from(last as i16),
                _ => f64::from(last as i32),
            });
        }
    }
    Ok(out)
}

/// `n` integers from IRAF's code for masks: instructions of 4 bits with 12 of data
/// that change a value or repeat it.
fn plio(bytes: &[u8], n: usize) -> Result<Vec<f64>, Error> {
    let words: Vec<i32> = bytes
        .as_chunks()
        .0
        .iter()
        .map(|b| i32::from(i16::from_be_bytes(*b)))
        .collect();
    let (first, end) = match words[..] {
        [_, _, length, ..] if length > 0 => (3, length),
        [_, first, _, low, high, ..] => (first, (high << 15) + low),
        _ => return Err(broken("a mask")),
    };
    let list = words
        .get(first as usize..end as usize)
        .ok_or_else(|| broken("a mask"))?;
    let mut list = list.iter();
    let (mut out, mut value) = (Vec::with_capacity(n), 1);
    while let Some(word) = list.next() {
        let data = word & 4095;
        // Zeros to write, and how often to write the value.
        let (zeros, values) = match word >> 12 {
            0 => (data, 0),
            1 => {
                let high = list.next().ok_or_else(|| broken("a mask"))?;
                value = (high << 12) + data;
                (0, 0)
            }
            2 => {
                value += data;
                (0, 0)
            }
            3 => {
                value -= data;
                (0, 0)
            }
            4 => (0, data),
            5 => (data - 1, 1),
            6 => {
                value += data;
                (0, 1)
            }
            7 => {
                value -= data;
                (0, 1)
            }
            _ => return Err(broken("a mask")),
        };
        out.resize(out.len() + zeros.max(0) as usize, 0.0);
        out.resize(out.len() + values as usize, f64::from(value));
    }
    out.resize(n, 0.0);
    Ok(out)
}
