//! Binary FBX writer: a port of Blender 5.2 `io_scene_fbx/encode_bin.py`.
//!
//! Arrays longer than 128 bytes are zlib compressed at level 1 (`zlib.compress(data, 1)`). The
//! compressed bytes come from flate2 (miniz_oxide), not from the zlib of CPython; the values are the
//! same, the compressed bytes can differ.

use crate::parse::{Elem, HEAD_MAGIC, Prop};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use std::io::Write;

const TIME_ID: &[u8] = b"1970-01-01 10:00:00:000";
const FILE_ID: &[u8] = b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1";
const FOOT_ID: &[u8] = b"\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e";
const FOOT_END: &[u8] = b"\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b";

/// `_ELEMS_ID_ALWAYS_BLOCK_SENTINEL`.
fn always_sentinel(id: &[u8]) -> bool {
    id == b"AnimationStack" || id == b"AnimationLayer"
}

/// `_add_array_helper`: (length, encoding, comp_len) and the data; zlib when the data is longer than
/// 128 bytes.
fn array_bytes(raw: Vec<u8>, length: usize) -> Vec<u8> {
    let (enc, data) = if raw.len() <= 128 {
        (0u32, raw)
    } else {
        let mut z = ZlibEncoder::new(Vec::new(), Compression::new(1));
        z.write_all(&raw).unwrap();
        (1u32, z.finish().unwrap())
    };
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend((length as u32).to_le_bytes());
    out.extend(enc.to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

/// The bytes of one property after its type code.
fn prop_bytes(p: &Prop) -> Vec<u8> {
    fn arr<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        array_bytes(v.iter().flat_map(|&x| f(x)).collect(), v.len())
    }
    match p {
        Prop::Bool(b) => vec![*b as u8],
        Prop::Char(c) => vec![*c],
        Prop::I8(v) => v.to_le_bytes().to_vec(),
        Prop::I16(v) => v.to_le_bytes().to_vec(),
        Prop::I32(v) => v.to_le_bytes().to_vec(),
        Prop::I64(v) => v.to_le_bytes().to_vec(),
        Prop::F32(v) => v.to_le_bytes().to_vec(),
        Prop::F64(v) => v.to_le_bytes().to_vec(),
        Prop::Bytes(b) | Prop::Str(b) => {
            let mut out = (b.len() as u32).to_le_bytes().to_vec();
            out.extend_from_slice(b);
            out
        }
        Prop::ArrBool(v) => arr(v, |x| (x as u8).to_le_bytes()),
        Prop::ArrByte(v) => arr(v, |x| [x]),
        Prop::ArrI32(v) => arr(v, i32::to_le_bytes),
        Prop::ArrI64(v) => arr(v, i64::to_le_bytes),
        Prop::ArrF32(v) => arr(v, f32::to_le_bytes),
        Prop::ArrF64(v) => arr(v, f64::to_le_bytes),
    }
}

struct Writer {
    out: Vec<u8>,
    wide: bool,
}

impl Writer {
    fn meta_size(&self) -> usize {
        if self.wide { 24 } else { 12 }
    }
    fn sentinel(&self) -> usize {
        self.meta_size() + 1
    }

    /// `_calc_offsets` and `_write` in one pass: the element is written with a placeholder end
    /// offset, then the offset is set (the same bytes as the two-pass add-on code).
    fn elem(&mut self, e: &Elem, is_last: bool) {
        assert!(e.id.len() < 256);
        let start = self.out.len();
        let props: Vec<(u8, Vec<u8>)> = e.props.iter().map(|p| (p.code(), prop_bytes(p))).collect();
        let props_len: usize = props.iter().map(|(_, d)| 1 + d.len()).sum();
        let ms = self.meta_size();
        self.out.resize(start + ms, 0);
        self.out.push(e.id.len() as u8);
        self.out.extend_from_slice(&e.id);
        for (c, d) in &props {
            self.out.push(*c);
            self.out.extend_from_slice(d);
        }
        self.children(e, is_last);
        let end = self.out.len();
        let meta: Vec<u8> = if self.wide {
            [end as u64, props.len() as u64, props_len as u64].iter().flat_map(|x| x.to_le_bytes()).collect()
        } else {
            [end as u32, props.len() as u32, props_len as u32].iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        self.out[start..start + ms].copy_from_slice(&meta);
    }

    /// `_write_children`.
    fn children(&mut self, e: &Elem, is_last: bool) {
        if !e.elems.is_empty() {
            let n = e.elems.len();
            for (i, c) in e.elems.iter().enumerate() {
                assert!(!c.id.is_empty());
                self.elem(c, i + 1 == n);
            }
            let s = self.sentinel();
            self.out.extend(std::iter::repeat_n(0u8, s));
        } else if (e.props.is_empty() && !is_last) || always_sentinel(&e.id) {
            let s = self.sentinel();
            self.out.extend(std::iter::repeat_n(0u8, s));
        }
    }
}

/// `_write_timedate_hack`: fixed FileId and CreationTime.
fn timedate_hack(root: &mut Elem) {
    let mut ok = 0;
    for e in root.elems.iter_mut() {
        if e.id == b"FileId" {
            e.props = vec![Prop::Bytes(FILE_ID.to_vec())];
            ok += 1;
        } else if e.id == b"CreationTime" {
            e.props = vec![Prop::Str(TIME_ID.to_vec())];
            ok += 1;
        }
        if ok == 2 {
            break;
        }
    }
}

/// `encode_bin.write`: the file bytes of the root element (id b"").
pub fn write(root: &Elem, version: u32) -> Vec<u8> {
    assert!(root.id.is_empty());
    let mut root = root.clone();
    let mut w = Writer { out: Vec::new(), wide: version >= 7500 };
    w.out.extend_from_slice(HEAD_MAGIC);
    w.out.extend(version.to_le_bytes());
    timedate_hack(&mut root);
    w.children(&root, false);
    w.out.extend_from_slice(FOOT_ID);
    w.out.extend([0u8; 4]);
    // Pad to 16 bytes (at least 1 byte; 16 when already aligned).
    let ofs = w.out.len();
    let mut pad = ((ofs + 15) & !15) - ofs;
    if pad == 0 {
        pad = 16;
    }
    w.out.extend(std::iter::repeat_n(0u8, pad));
    w.out.extend(version.to_le_bytes());
    w.out.extend([0u8; 120]);
    w.out.extend_from_slice(FOOT_END);
    w.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse;

    #[test]
    fn round_trip() {
        for version in [7400, 7500] {
            let mut root = Elem::new(b"");
            let mut a = Elem::new(b"Objects");
            let mut g = Elem::new(b"Geometry");
            g.props = vec![Prop::I64(42), Prop::Str(b"Cube\x00\x01Geometry".to_vec()), Prop::Str(b"Mesh".to_vec())];
            let mut v = Elem::new(b"Vertices");
            v.props = vec![Prop::ArrF64((0..300).map(|x| x as f64 * 0.5).collect())];
            g.elems.push(v);
            let mut s = Elem::new(b"Small");
            s.props = vec![Prop::ArrI32(vec![1, -2, 3])];
            g.elems.push(s);
            a.elems.push(g);
            a.elems.push(Elem::new(b"Empty"));
            root.elems.push(a);
            let bytes = write(&root, version);
            let (back, ver) = parse(&bytes).unwrap();
            assert_eq!(ver, version);
            assert_eq!(back, root);
        }
    }
}
