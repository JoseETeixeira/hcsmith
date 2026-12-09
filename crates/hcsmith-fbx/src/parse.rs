//! Binary FBX reader: a port of Blender 5.2 `io_scene_fbx/parse_fbx.py` (FBX 7100 to 7700, zlib
//! arrays). The element tree is the `FBXElem` named tuple of the add-on: an id, the properties
//! with their type codes, and the child elements.

use flate2::read::ZlibDecoder;
use std::io::Read;

pub const HEAD_MAGIC: &[u8] = b"Kaydara FBX Binary\x20\x20\x00\x1a\x00";

/// One property of an element. The type code is the FBX data type (`data_types.py`).
#[derive(Clone, Debug, PartialEq)]
pub enum Prop {
    /// `B`: 1 bit bool.
    Bool(bool),
    /// `C`: char (one byte).
    Char(u8),
    /// `Z`: signed byte.
    I8(i8),
    /// `Y`: 16 bit int.
    I16(i16),
    /// `I`: 32 bit int.
    I32(i32),
    /// `L`: 64 bit int.
    I64(i64),
    /// `F`: 32 bit float.
    F32(f32),
    /// `D`: 64 bit float.
    F64(f64),
    /// `R`: binary data.
    Bytes(Vec<u8>),
    /// `S`: string data (bytes, not always UTF-8).
    Str(Vec<u8>),
    /// `b`: bool array (Python `array('b')`, signed bytes).
    ArrBool(Vec<i8>),
    /// `c`: byte array (Python `array('B')`).
    ArrByte(Vec<u8>),
    /// `i`: int32 array.
    ArrI32(Vec<i32>),
    /// `l`: int64 array.
    ArrI64(Vec<i64>),
    /// `f`: float32 array.
    ArrF32(Vec<f32>),
    /// `d`: float64 array.
    ArrF64(Vec<f64>),
}

impl Prop {
    /// The FBX type code (`data_types.BOOL` ...).
    pub fn code(&self) -> u8 {
        match self {
            Prop::Bool(_) => b'B',
            Prop::Char(_) => b'C',
            Prop::I8(_) => b'Z',
            Prop::I16(_) => b'Y',
            Prop::I32(_) => b'I',
            Prop::I64(_) => b'L',
            Prop::F32(_) => b'F',
            Prop::F64(_) => b'D',
            Prop::Bytes(_) => b'R',
            Prop::Str(_) => b'S',
            Prop::ArrBool(_) => b'b',
            Prop::ArrByte(_) => b'c',
            Prop::ArrI32(_) => b'i',
            Prop::ArrI64(_) => b'l',
            Prop::ArrF32(_) => b'f',
            Prop::ArrF64(_) => b'd',
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Prop::I8(v) => Some(v as i64),
            Prop::I16(v) => Some(v as i64),
            Prop::I32(v) => Some(v as i64),
            Prop::I64(v) => Some(v),
            Prop::Bool(v) => Some(v as i64),
            _ => None,
        }
    }
    /// A number as Python sees it (int or float).
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Prop::F32(v) => Some(v as f64),
            Prop::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Prop::Str(s) | Prop::Bytes(s) => Some(s),
            _ => None,
        }
    }
    /// An array as float64 values (`parray_as_ndarray` then a cast).
    pub fn f64_array(&self) -> Option<Vec<f64>> {
        Some(match self {
            Prop::ArrF64(v) => v.clone(),
            Prop::ArrF32(v) => v.iter().map(|&x| x as f64).collect(),
            Prop::ArrI32(v) => v.iter().map(|&x| x as f64).collect(),
            Prop::ArrI64(v) => v.iter().map(|&x| x as f64).collect(),
            Prop::ArrBool(v) => v.iter().map(|&x| x as f64).collect(),
            Prop::ArrByte(v) => v.iter().map(|&x| x as f64).collect(),
            _ => return None,
        })
    }
    pub fn i64_array(&self) -> Option<Vec<i64>> {
        Some(match self {
            Prop::ArrI32(v) => v.iter().map(|&x| x as i64).collect(),
            Prop::ArrI64(v) => v.clone(),
            Prop::ArrBool(v) => v.iter().map(|&x| x as i64).collect(),
            Prop::ArrByte(v) => v.iter().map(|&x| x as i64).collect(),
            _ => return None,
        })
    }
    /// The number of items of an array property (0 for a scalar).
    pub fn array_len(&self) -> usize {
        match self {
            Prop::ArrBool(v) => v.len(),
            Prop::ArrByte(v) => v.len(),
            Prop::ArrI32(v) => v.len(),
            Prop::ArrI64(v) => v.len(),
            Prop::ArrF32(v) => v.len(),
            Prop::ArrF64(v) => v.len(),
            _ => 0,
        }
    }
    pub fn is_array(&self) -> bool {
        matches!(self.code(), b'b' | b'c' | b'i' | b'l' | b'f' | b'd')
    }
}

/// `FBXElem(id, props, props_type, elems)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Elem {
    pub id: Vec<u8>,
    pub props: Vec<Prop>,
    pub elems: Vec<Elem>,
}

impl Elem {
    pub fn new(id: &[u8]) -> Elem {
        Elem { id: id.to_vec(), props: Vec::new(), elems: Vec::new() }
    }
    /// The property type codes (`props_type`).
    pub fn props_type(&self) -> Vec<u8> {
        self.props.iter().map(Prop::code).collect()
    }
    /// `elem_find_first`.
    pub fn find(&self, id: &[u8]) -> Option<&Elem> {
        self.elems.iter().find(|e| e.id == id)
    }
    /// `elem_find_iter`.
    pub fn find_all<'a>(&'a self, id: &'a [u8]) -> impl Iterator<Item = &'a Elem> + 'a {
        self.elems.iter().filter(move |e| e.id == id)
    }
    /// `elem_prop_first`.
    pub fn prop0(&self) -> Option<&Prop> {
        self.props.first()
    }
    /// `elem_prop_first(elem_find_first(self, id))`.
    pub fn child_prop0(&self, id: &[u8]) -> Option<&Prop> {
        self.find(id).and_then(Elem::prop0)
    }
    /// `elem_find_first_string_as_bytes`.
    pub fn child_str(&self, id: &[u8]) -> Option<&[u8]> {
        match self.child_prop0(id) {
            Some(Prop::Str(s)) => Some(s),
            _ => None,
        }
    }
}

/// The 32 or 64 bit element header of the FBX version.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    wide: bool,
    sentinel: usize,
}

type R<T> = Result<T, String>;

impl<'a> Reader<'a> {
    fn read(&mut self, n: usize) -> R<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(format!("unexpected end of file at offset {} (want {n} bytes)", self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.read(1)?[0])
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.read(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.read(8)?.try_into().unwrap()))
    }

    /// `read_elem_start32` / `read_elem_start64`: (end_offset, prop_count, elem_id).
    fn elem_start(&mut self) -> R<(u64, u64, Vec<u8>)> {
        let (end, count) = if self.wide {
            let e = self.u64()?;
            let c = self.u64()?;
            let _len = self.u64()?;
            (e, c)
        } else {
            let e = self.u32()? as u64;
            let c = self.u32()? as u64;
            let _len = self.u32()?;
            (e, c)
        };
        let n = self.u8()? as usize;
        let id = if n > 0 { self.read(n)?.to_vec() } else { Vec::new() };
        Ok((end, count, id))
    }

    /// `unpack_array`: (length, encoding, comp_len), then the data (zlib when encoding is 1).
    fn array(&mut self, stride: usize) -> R<(usize, Vec<u8>)> {
        let length = self.u32()? as usize;
        let encoding = self.u32()?;
        let comp_len = self.u32()? as usize;
        let data = self.read(comp_len)?;
        let raw = if encoding == 1 {
            let mut out = Vec::with_capacity(length * stride);
            ZlibDecoder::new(data).read_to_end(&mut out).map_err(|e| format!("zlib: {e}"))?;
            out
        } else {
            data.to_vec()
        };
        // `_create_array`: assert length * array_stride == len(data).
        if length * stride != raw.len() {
            return Err(format!("array of {length} items of {stride} bytes has {} bytes", raw.len()));
        }
        Ok((length, raw))
    }

    fn prop(&mut self, code: u8) -> R<Prop> {
        fn chunks<const N: usize>(raw: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
            raw.chunks_exact(N).map(|c| c.try_into().unwrap())
        }
        Ok(match code {
            b'Z' => Prop::I8(self.u8()? as i8),
            b'Y' => Prop::I16(i16::from_le_bytes(self.read(2)?.try_into().unwrap())),
            b'B' => Prop::Bool(self.u8()? != 0),
            b'C' => Prop::Char(self.u8()?),
            b'I' => Prop::I32(i32::from_le_bytes(self.read(4)?.try_into().unwrap())),
            b'F' => Prop::F32(f32::from_le_bytes(self.read(4)?.try_into().unwrap())),
            b'D' => Prop::F64(f64::from_le_bytes(self.read(8)?.try_into().unwrap())),
            b'L' => Prop::I64(i64::from_le_bytes(self.read(8)?.try_into().unwrap())),
            b'R' => {
                let n = self.u32()? as usize;
                Prop::Bytes(self.read(n)?.to_vec())
            }
            b'S' => {
                let n = self.u32()? as usize;
                Prop::Str(self.read(n)?.to_vec())
            }
            b'b' => Prop::ArrBool(self.array(1)?.1.into_iter().map(|b| b as i8).collect()),
            b'c' => Prop::ArrByte(self.array(1)?.1),
            b'i' => Prop::ArrI32(chunks::<4>(&self.array(4)?.1).map(i32::from_le_bytes).collect()),
            b'l' => Prop::ArrI64(chunks::<8>(&self.array(8)?.1).map(i64::from_le_bytes).collect()),
            b'f' => Prop::ArrF32(chunks::<4>(&self.array(4)?.1).map(f32::from_le_bytes).collect()),
            b'd' => Prop::ArrF64(chunks::<8>(&self.array(8)?.1).map(f64::from_le_bytes).collect()),
            c => return Err(format!("unknown property type {:?} at offset {}", c as char, self.pos - 1)),
        })
    }

    /// `read_elem`. None for the end of a list (an element with end offset 0).
    fn elem(&mut self) -> R<Option<Elem>> {
        let (end_offset, prop_count, id) = self.elem_start()?;
        if end_offset == 0 {
            return Ok(None);
        }
        let mut props = Vec::with_capacity(prop_count.min(1 << 16) as usize);
        for _ in 0..prop_count {
            let code = self.u8()?;
            props.push(self.prop(code)?);
        }
        let end = end_offset as usize;
        let mut elems = Vec::new();
        if self.pos < end {
            let sub_tree_end = end.checked_sub(self.sentinel).ok_or("bad end offset")?;
            while self.pos < sub_tree_end {
                match self.elem()? {
                    Some(e) => elems.push(e),
                    // parse_fbx.py appends None here; a null record before the sentinel is a broken
                    // file for the add-on too (the sentinel check below fails).
                    None => return Err("failed to read nested block sentinel, expected all bytes to be 0".into()),
                }
            }
            let s = self.read(self.sentinel)?;
            if s.iter().any(|&b| b != 0) {
                return Err("failed to read nested block sentinel, expected all bytes to be 0".into());
            }
        }
        if self.pos != end {
            return Err("scope length not reached, something is wrong".into());
        }
        Ok(Some(Elem { id, props, elems }))
    }
}

/// `parse_version`: the FBX version, or 0 when the data is not a binary FBX.
pub fn parse_version(data: &[u8]) -> u32 {
    if data.len() < HEAD_MAGIC.len() + 4 || &data[..HEAD_MAGIC.len()] != HEAD_MAGIC {
        return 0;
    }
    u32::from_le_bytes(data[HEAD_MAGIC.len()..HEAD_MAGIC.len() + 4].try_into().unwrap())
}

/// `parse`: the root element (id b"", the top level elements as children) and the version.
pub fn parse(data: &[u8]) -> R<(Elem, u32)> {
    if data.len() < HEAD_MAGIC.len() || &data[..HEAD_MAGIC.len()] != HEAD_MAGIC {
        return Err("Invalid header".into());
    }
    let mut r = Reader { buf: data, pos: HEAD_MAGIC.len(), wide: false, sentinel: 13 };
    let version = r.u32()?;
    // init_version: FBX 7500 has 64 bit element headers and a 25 byte sentinel.
    if version >= 7500 {
        r.wide = true;
        r.sentinel = 25;
    }
    let mut root = Elem::new(b"");
    while let Some(e) = r.elem()? {
        root.elems.push(e);
    }
    Ok((root, version))
}

/// Read a file. ASCII FBX gives the add-on error.
pub fn parse_file(path: &std::path::Path) -> R<(Elem, u32)> {
    let data = std::fs::read(path).map_err(|e| format!("Couldn't open file {:?} ({e})", path.display().to_string()))?;
    // import_fbx.load: a file whose first 24 bytes are valid UTF-8 text is ASCII FBX.
    if std::str::from_utf8(&data[..data.len().min(24)]).is_ok() && !data.starts_with(HEAD_MAGIC) {
        return Err(format!("ASCII FBX files are not supported {:?}", path.display().to_string()));
    }
    parse(&data).map_err(|e| format!("Couldn't open file {:?} ({e})", path.display().to_string()))
}

// ---------------------------------------------------------------------------------------------
// fbx2json.py: the element tree as JSON (for the element tree gates)
// ---------------------------------------------------------------------------------------------

fn json_f64(x: f64) -> serde_json::Value {
    serde_json::Number::from_f64(x).map(serde_json::Value::Number).unwrap_or_else(|| serde_json::Value::String(format!("{x}")))
}

/// One property as JSON (`fbx2json.py` `parse_json_rec` values: strings decoded, bytes as a list).
pub fn prop_json(p: &Prop) -> serde_json::Value {
    use serde_json::{Value, json};
    match p {
        Prop::Bool(b) => json!(b),
        Prop::Char(c) => json!((*c as char).to_string()),
        Prop::I8(v) => json!(v),
        Prop::I16(v) => json!(v),
        Prop::I32(v) => json!(v),
        Prop::I64(v) => json!(v),
        Prop::F32(v) => json_f64(*v as f64),
        Prop::F64(v) => json_f64(*v),
        Prop::Bytes(b) => json!(b),
        Prop::Str(s) => json!(String::from_utf8_lossy(s).replace("\x00\x01", "::")),
        Prop::ArrBool(v) => json!(v),
        Prop::ArrByte(v) => json!(v),
        Prop::ArrI32(v) => json!(v),
        Prop::ArrI64(v) => json!(v),
        Prop::ArrF32(v) => Value::Array(v.iter().map(|&x| json_f64(x as f64)).collect()),
        Prop::ArrF64(v) => Value::Array(v.iter().map(|&x| json_f64(x)).collect()),
    }
}

/// `fbx2json.py`: `[id, [props], "types", [children]]` for each element.
pub fn elem_json(e: &Elem) -> serde_json::Value {
    use serde_json::json;
    json!([
        String::from_utf8_lossy(&e.id),
        e.props.iter().map(prop_json).collect::<Vec<_>>(),
        String::from_utf8_lossy(&e.props_type()),
        e.elems.iter().map(elem_json).collect::<Vec<_>>(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_header() {
        assert!(parse(b"not an fbx file at all, no").is_err());
        assert_eq!(parse_version(b"short"), 0);
    }
}
