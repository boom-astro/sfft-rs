//! Reads ASDF files: a YAML tree followed by blocks of binary data.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::rc::Rc;

use ndarray::Array2;
use rayon::prelude::*;
use saphyr_parser::{Event, Parser, Tag};

use crate::Error;

const BLOCK: &[u8] = b"\xd3BLK";
/// The tree is read in pieces of this many bytes, until its end is found.
const PIECE: u64 = 1 << 20;

/// A value of the tree with its tag, such as `core/ndarray-1.1.0`.
#[derive(Debug)]
pub struct Node {
    pub tag: String,
    value: Value,
}

#[derive(Debug)]
enum Value {
    Scalar(String),
    List(Vec<Rc<Node>>),
    Map(Vec<(String, Rc<Node>)>),
}

impl Node {
    pub fn get(&self, key: &str) -> Option<&Node> {
        match &self.value {
            Value::Map(entries) => entries
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_ref()),
            _ => None,
        }
    }

    /// The value at a path of keys, such as `meta.photometry`.
    pub fn at(&self, path: &str) -> Result<&Node, Error> {
        path.split('.')
            .try_fold(self, |node, key| node.get(key))
            .ok_or_else(|| Error::Asdf(format!("{path} is missing")))
    }

    pub fn list(&self) -> &[Rc<Node>] {
        match &self.value {
            Value::List(items) => items,
            _ => &[],
        }
    }

    pub fn text(&self) -> &str {
        match &self.value {
            Value::Scalar(text) => text,
            _ => "",
        }
    }

    pub fn number(&self) -> Result<f64, Error> {
        self.text()
            .parse()
            .map_err(|_| Error::Asdf(format!("{:?} is not a number", self.text())))
    }

    pub fn numbers(&self) -> Result<Vec<f64>, Error> {
        self.list().iter().map(|n| n.number()).collect()
    }

    /// The tag's last part without its version: `shift` for
    /// `tag:stsci.edu:asdf/transform/shift-1.4.0`.
    pub fn kind(&self) -> &str {
        let name = self.tag.rsplit('/').next().unwrap_or("");
        name.rsplit_once('-').map_or(name, |(name, _)| name)
    }
}

/// An ASDF file, whose images are read when they are asked for.
pub struct File<R = fs::File> {
    input: RefCell<R>,
    tree: Rc<Node>,
    blocks: Vec<Block>,
}

/// Where a block's data lie in the file.
struct Block {
    compression: [u8; 4],
    start: u64,
    stored: usize,
    size: usize,
}

type Reader<T> = fn(&[u8]) -> T;

/// A number stored in little-endian bytes.
pub trait Element: Copy + Default + Send + Sync {
    /// The bytes that one of the stored type takes, and how to read it.
    fn reader(datatype: &str) -> Option<(usize, Reader<Self>)>;
}

impl Element for f32 {
    fn reader(datatype: &str) -> Option<(usize, Reader<f32>)> {
        match datatype {
            "float16" => Some((2, |b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())),
            "float32" => Some((4, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
            _ => None,
        }
    }
}

impl Element for u32 {
    fn reader(datatype: &str) -> Option<(usize, Reader<u32>)> {
        match datatype {
            "uint32" => Some((4, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
            _ => None,
        }
    }
}

impl File {
    pub fn open(path: &Path) -> Result<File, Error> {
        File::read(fs::File::open(path)?)
    }
}

impl<R: Read + Seek> File<R> {
    pub fn read(mut input: R) -> Result<File<R>, Error> {
        let mut start = Vec::new();
        // The tree ends with a line of three dots.
        let end = loop {
            let read = input.by_ref().take(PIECE).read_to_end(&mut start)?;
            if !start.starts_with(b"#ASDF") {
                return Err(Error::Asdf("it does not start with #ASDF".into()));
            }
            let from = start.len().saturating_sub(read + 4);
            if let Some(i) = find(&start[from..], b"\n...") {
                break from + i + 4;
            }
            if read == 0 {
                return Err(Error::Asdf("its tree has no end".into()));
            }
        };
        let text = std::str::from_utf8(&start[..end])
            .map_err(|_| Error::Asdf("its tree is not UTF-8".into()))?;
        let tree = parse(text)?;
        let gap = start[end..].iter().take_while(|b| b"\r\n".contains(b));
        let blocks = blocks(&mut input, (end + gap.count()) as u64)?;
        Ok(File {
            input: RefCell::new(input),
            tree,
            blocks,
        })
    }

    pub fn tree(&self) -> &Node {
        &self.tree
    }

    /// An image stored in one of the file's blocks.
    pub fn image<T: Element>(&self, node: &Node) -> Result<Array2<T>, Error> {
        let bad = |what: &str| Error::Asdf(format!("an image {what}"));
        let shape = node.at("shape")?.numbers()?;
        let &[ny, nx] = shape.as_slice() else {
            return Err(bad("does not have two axes"));
        };
        let (ny, nx) = (ny as usize, nx as usize);
        if node.at("byteorder")?.text() != "little"
            || node.get("strides").is_some()
            || node.get("offset").is_some()
        {
            return Err(bad("is not stored as consecutive little-endian rows"));
        }
        let (size, read) = T::reader(node.at("datatype")?.text())
            .ok_or_else(|| bad(&format!("holds {}", node.get("datatype").unwrap().text())))?;
        let i = node.at("source")?.number()? as usize;
        let block = self
            .blocks
            .get(i)
            .ok_or_else(|| Error::Asdf(format!("block {i} is missing")))?;
        if ny.checked_mul(nx).and_then(|n| n.checked_mul(size)) != Some(block.size) {
            return Err(bad("does not fill its block"));
        }
        let mut stored = vec![0; block.stored];
        {
            let mut input = self.input.borrow_mut();
            input.seek(SeekFrom::Start(block.start))?;
            input.read_exact(&mut stored)?;
        }
        let mut values = vec![T::default(); ny * nx];
        let convert = |bytes: &[u8], values: &mut [T]| {
            for (value, bytes) in values.iter_mut().zip(bytes.chunks_exact(size)) {
                *value = read(bytes);
            }
        };
        match &block.compression {
            [0, 0, 0, 0] if block.stored == block.size => convert(&stored, &mut values),
            b"lz4\0" => unpack(&stored, size, &mut values, convert)?,
            other => {
                return Err(Error::Asdf(format!(
                    "compression {:?} is not supported",
                    String::from_utf8_lossy(other)
                )));
            }
        }
        Ok(Array2::from_shape_vec((ny, nx), values).expect("the length was checked"))
    }
}

/// ASDF's LZ4 blocks are a series of chunks: a big-endian compressed length, the
/// little-endian length of the content, and an LZ4 block.
fn unpack<T: Element>(
    mut stored: &[u8],
    size: usize,
    values: &mut [T],
    convert: impl Fn(&[u8], &mut [T]) + Sync,
) -> Result<(), Error> {
    let bad = || Error::Asdf("an LZ4 block is damaged".into());
    let mut chunks = Vec::new();
    let mut rest = values;
    while !stored.is_empty() {
        let length = u32::from_be_bytes(*stored.first_chunk().ok_or_else(bad)?) as usize;
        let chunk = stored.get(4..4 + length).ok_or_else(bad)?;
        let content = u32::from_le_bytes(*chunk.first_chunk().ok_or_else(bad)?) as usize;
        if !content.is_multiple_of(size) {
            return Err(Error::Asdf("an LZ4 chunk ends within a value".into()));
        }
        let (values, after) = rest.split_at_mut_checked(content / size).ok_or_else(bad)?;
        chunks.push((&chunk[4..], content, values));
        rest = after;
        stored = &stored[4 + length..];
    }
    if !rest.is_empty() {
        return Err(bad());
    }
    chunks
        .into_par_iter()
        .try_for_each(|(chunk, length, values)| {
            let content = lz4_flex::block::decompress(chunk, length).map_err(|_| bad())?;
            if content.len() != length {
                return Err(bad());
            }
            convert(&content, values);
            Ok(())
        })
}

/// The file's blocks, which follow one another from a position on.
fn blocks(input: &mut (impl Read + Seek), mut at: u64) -> Result<Vec<Block>, Error> {
    let end = input.seek(SeekFrom::End(0))?;
    let mut out = Vec::new();
    let mut header = [0; 54];
    while at + header.len() as u64 <= end {
        input.seek(SeekFrom::Start(at))?;
        input.read_exact(&mut header)?;
        if !header.starts_with(BLOCK) {
            break;
        }
        let long = |i: usize| u64::from_be_bytes(header[i..i + 8].try_into().unwrap());
        let start = at + 6 + u64::from(u16::from_be_bytes([header[4], header[5]]));
        let (allocated, stored, size) = (long(14), long(22), long(30));
        let within = |length: u64| start.checked_add(length).filter(|&to| to <= end);
        if within(stored).is_none() {
            return Err(Error::Asdf("the file is cut short".into()));
        }
        out.push(Block {
            compression: header[10..14].try_into().unwrap(),
            start,
            stored: stored as usize,
            size: size as usize,
        });
        let Some(next) = within(allocated) else { break };
        at = next;
    }
    Ok(out)
}

fn find(bytes: &[u8], pattern: &[u8]) -> Option<usize> {
    bytes.windows(pattern.len()).position(|w| w == pattern)
}

fn parse(text: &str) -> Result<Rc<Node>, Error> {
    let bad = |what: String| Error::Asdf(format!("its tree {what}"));
    let mut anchors: HashMap<usize, Rc<Node>> = HashMap::new();
    // Lists and maps being read; a map holds its keys and values in turn.
    let mut open: Vec<(usize, String, bool, Vec<Rc<Node>>)> = Vec::new();
    for event in Parser::new_from_str(text) {
        let (event, _) = event.map_err(|e| bad(format!("is not valid YAML: {e}")))?;
        let (anchor, node) = match event {
            Event::Scalar(text, _, anchor, tag) => {
                let value = Value::Scalar(text.into_owned());
                let tag = name(tag.as_deref());
                (anchor, Rc::new(Node { tag, value }))
            }
            Event::Alias(anchor) => {
                let node = anchors
                    .get(&anchor)
                    .ok_or_else(|| bad("refers to itself".into()))?;
                (0, node.clone())
            }
            Event::SequenceStart(anchor, tag) => {
                open.push((anchor, name(tag.as_deref()), false, Vec::new()));
                continue;
            }
            Event::MappingStart(anchor, tag) => {
                open.push((anchor, name(tag.as_deref()), true, Vec::new()));
                continue;
            }
            Event::SequenceEnd | Event::MappingEnd => {
                let (anchor, tag, is_map, items) = open.pop().expect("the parser pairs these");
                let value = if is_map {
                    let (pairs, _) = items.as_chunks();
                    Value::Map(
                        pairs
                            .iter()
                            .map(|[key, value]| (key.text().to_string(), value.clone()))
                            .collect(),
                    )
                } else {
                    Value::List(items)
                };
                (anchor, Rc::new(Node { tag, value }))
            }
            _ => continue,
        };
        if anchor > 0 {
            anchors.insert(anchor, node.clone());
        }
        match open.last_mut() {
            Some((.., items)) => items.push(node),
            None => return Ok(node),
        }
    }
    Err(bad("is empty".into()))
}

fn name(tag: Option<&Tag>) -> String {
    tag.map_or(String::new(), |t| format!("{}{}", t.handle, t.suffix))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn block(compression: &[u8; 4], stored: &[u8], size: usize) -> Vec<u8> {
        let mut out = BLOCK.to_vec();
        out.extend(48_u16.to_be_bytes());
        out.extend([0; 4]);
        out.extend(compression);
        for n in [stored.len(), stored.len(), size] {
            out.extend((n as u64).to_be_bytes());
        }
        out.extend([0; 16]);
        out.extend(stored);
        out
    }

    fn file(tree: &str, blocks: &[Vec<u8>]) -> Result<File<Cursor<Vec<u8>>>, Error> {
        let mut bytes = b"#ASDF 1.0.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n---\n".to_vec();
        bytes.extend(tree.as_bytes());
        bytes.extend(b"\n...\n");
        bytes.extend(blocks.concat());
        File::read(Cursor::new(bytes))
    }

    #[test]
    fn tags_anchors_and_paths_are_read() {
        let f = file(
            "a: &one !transform/shift-1.4.0 {offset: 2.5}\nb: [*one, !<tag:x.edu:gwcs/step-1.3.0> {}]",
            &[],
        )
        .unwrap();
        let b = f.tree().at("b").unwrap().list();
        assert_eq!(b[0].kind(), "shift");
        assert_eq!(b[0].at("offset").unwrap().number().unwrap(), 2.5);
        assert_eq!(b[1].kind(), "step");
        assert!(f.tree().at("a.nothing").is_err());
    }

    #[test]
    fn images_are_read_from_plain_and_compressed_blocks() {
        let tree = "x: {source: 0, datatype: float16, byteorder: little, shape: [2, 3]}\n\
                    y: {source: 1, datatype: uint32, byteorder: little, shape: [2, 3]}";
        let halves: Vec<u8> = (0..6)
            .flat_map(|i| half::f16::from_f32(i as f32 / 2.0).to_le_bytes())
            .collect();
        let flags: Vec<u8> = (0..6_u32).flat_map(|i| (i << 20).to_le_bytes()).collect();
        let mut stored = Vec::new();
        for part in flags.chunks(16) {
            let packed = lz4_flex::block::compress_prepend_size(part);
            stored.extend((packed.len() as u32).to_be_bytes());
            stored.extend(packed);
        }
        let blocks = [block(&[0; 4], &halves, 12), block(b"lz4\0", &stored, 24)];
        let f = file(tree, &blocks).unwrap();
        let x: Array2<f32> = f.image(f.tree().at("x").unwrap()).unwrap();
        let y: Array2<u32> = f.image(f.tree().at("y").unwrap()).unwrap();
        assert_eq!(x[[1, 2]], 2.5);
        assert_eq!(y[[1, 0]], 3 << 20);
        assert!(f.image::<u32>(f.tree().at("x").unwrap()).is_err());

        let short = [
            blocks[0].clone(),
            block(b"lz4\0", &stored[..stored.len() - 1], 24),
        ];
        let f = file(tree, &short).unwrap();
        assert!(f.image::<u32>(f.tree().at("y").unwrap()).is_err());
    }
}
