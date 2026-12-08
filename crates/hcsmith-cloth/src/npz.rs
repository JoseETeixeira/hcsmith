//! Minimal NumPy `.npz` reader and writer (zip of `.npy` files, stored or deflate), for the
//! clothing studio job files. Little-endian numeric arrays only; the array order is kept.

use std::path::Path;

/// One `.npy` array: dtype descriptor (`<f8`, `<i8`, ...), shape and raw little-endian bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Npy {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Npy {
    pub fn from_f64(shape: Vec<usize>, v: &[f64]) -> Npy {
        let mut data = Vec::with_capacity(v.len() * 8);
        for x in v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        Npy { descr: "<f8".into(), shape, data }
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of values per row (product of the shape after the first axis).
    pub fn width(&self) -> usize {
        self.shape.iter().skip(1).product()
    }

    fn item(&self) -> usize {
        self.descr[2..].parse().unwrap_or(0)
    }

    /// Values as f64 (exact for f4, f8 and integers below 2^53).
    pub fn f64s(&self) -> Result<Vec<f64>, String> {
        let k = self.item();
        let c = &self.data;
        let n = self.len();
        let kind = &self.descr[..2];
        let out = match (kind, k) {
            ("<f", 8) => (0..n).map(|i| f64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap())).collect(),
            ("<f", 4) => (0..n).map(|i| f32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap()) as f64).collect(),
            _ => self.i64s()?.into_iter().map(|x| x as f64).collect(),
        };
        Ok(out)
    }

    /// Values as i64 (integer arrays only).
    pub fn i64s(&self) -> Result<Vec<i64>, String> {
        let k = self.item();
        let c = &self.data;
        let n = self.len();
        let kind = &self.descr[..2];
        let out = match (kind, k) {
            ("<i", 8) => (0..n).map(|i| i64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap())).collect(),
            ("<i", 4) => (0..n).map(|i| i32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap()) as i64).collect(),
            ("<u", 8) => (0..n).map(|i| u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()) as i64).collect(),
            ("<u", 4) => (0..n).map(|i| u32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap()) as i64).collect(),
            ("|u", 1) | ("<u", 1) => c[..n].iter().map(|&b| b as i64).collect(),
            ("|i", 1) | ("<i", 1) => c[..n].iter().map(|&b| b as i8 as i64).collect(),
            _ => return Err(format!("npz: dtype '{}' is not an integer type (valid: <i8, <i4, <u8, <u4, |u1, |i1)", self.descr)),
        };
        Ok(out)
    }

    fn parse(raw: &[u8], name: &str) -> Result<Npy, String> {
        let bad = |m: &str| format!("npz: '{name}': {m}");
        if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
            return Err(bad("not a .npy array"));
        }
        let (hlen, start) = match raw[6] {
            1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10),
            2 | 3 => (u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize, 12),
            v => return Err(bad(&format!("unknown .npy version {v}"))),
        };
        let header = std::str::from_utf8(&raw[start..start + hlen]).map_err(|_| bad("header is not text"))?;
        let field = |key: &str| -> Option<&str> {
            let i = header.find(&format!("'{key}'"))? + key.len() + 2;
            Some(header[i..].trim_start().trim_start_matches(':').trim_start())
        };
        let descr = field("descr").and_then(|s| s.strip_prefix('\'')).and_then(|s| s.split('\'').next()).ok_or_else(|| bad("no descr"))?;
        if field("fortran_order").is_some_and(|s| s.starts_with("True")) {
            return Err(bad("Fortran order is not supported"));
        }
        let shape_s = field("shape").and_then(|s| s.strip_prefix('(')).and_then(|s| s.split(')').next()).ok_or_else(|| bad("no shape"))?;
        let shape: Vec<usize> = shape_s.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).map(|x| x.parse::<usize>()).collect::<Result<_, _>>().map_err(|_| bad("bad shape"))?;
        if descr.starts_with('>') {
            return Err(bad("big-endian arrays are not supported"));
        }
        let descr = descr.to_string();
        let n: usize = shape.iter().product();
        let item: usize = descr[2..].parse().map_err(|_| bad("bad dtype"))?;
        let body = &raw[start + hlen..];
        if body.len() < n * item {
            return Err(bad("data is shorter than the shape"));
        }
        Ok(Npy { descr, shape, data: body[..n * item].to_vec() })
    }

    fn encode(&self) -> Vec<u8> {
        let shape = match self.shape.len() {
            1 => format!("({},)", self.shape[0]),
            _ => format!("({})", self.shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
        };
        let mut h = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", self.descr, shape);
        // numpy pads the header with spaces so that the data starts at a multiple of 64 bytes.
        let total = 10 + h.len() + 1;
        h.push_str(&" ".repeat((64 - total % 64) % 64));
        h.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(h.len() as u16).to_le_bytes());
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }
}

fn u16_at(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes([b[i], b[i + 1]]) as usize
}
fn u32_at(b: &[u8], i: usize) -> u64 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// Read all arrays of a `.npz` file in archive order (name without `.npy`).
pub fn read(path: &Path) -> Result<Vec<(String, Npy)>, String> {
    let b = std::fs::read(path).map_err(|e| format!("npz: cannot read '{}': {e}", path.display()))?;
    let bad = |m: &str| format!("npz: '{}': {m}", path.display());
    let eocd = (0..b.len().saturating_sub(21)).rev().find(|&i| u32_at(&b, i) == 0x0605_4b50).ok_or_else(|| bad("not a zip file"))?;
    let mut count = u16_at(&b, eocd + 10) as u64;
    let mut cd = u32_at(&b, eocd + 16);
    if (count == 0xFFFF || cd == 0xFFFF_FFFF) && eocd >= 20 && u32_at(&b, eocd - 20) == 0x0706_4b50 {
        let z = u64_at(&b, eocd - 20 + 8) as usize;
        if u32_at(&b, z) != 0x0606_4b50 {
            return Err(bad("bad zip64 end record"));
        }
        count = u64_at(&b, z + 32);
        cd = u64_at(&b, z + 48);
    }
    let mut p = cd as usize;
    let mut out = vec![];
    for _ in 0..count {
        if u32_at(&b, p) != 0x0201_4b50 {
            return Err(bad("bad central directory"));
        }
        let method = u16_at(&b, p + 10);
        let mut csize = u32_at(&b, p + 20);
        let mut usize_ = u32_at(&b, p + 24);
        let nlen = u16_at(&b, p + 28);
        let elen = u16_at(&b, p + 30);
        let clen = u16_at(&b, p + 32);
        let mut off = u32_at(&b, p + 42);
        let name = String::from_utf8_lossy(&b[p + 46..p + 46 + nlen]).to_string();
        // zip64 extra field: the 0xFFFFFFFF values follow in the order usize, csize, offset.
        let mut e = p + 46 + nlen;
        let eend = e + elen;
        while e + 4 <= eend {
            let id = u16_at(&b, e);
            let sz = u16_at(&b, e + 2);
            if id == 1 {
                let mut q = e + 4;
                if usize_ == 0xFFFF_FFFF {
                    usize_ = u64_at(&b, q);
                    q += 8;
                }
                if csize == 0xFFFF_FFFF {
                    csize = u64_at(&b, q);
                    q += 8;
                }
                if off == 0xFFFF_FFFF {
                    off = u64_at(&b, q);
                }
            }
            e += 4 + sz;
        }
        p = eend + clen;
        let lo = off as usize;
        if u32_at(&b, lo) != 0x0403_4b50 {
            return Err(bad("bad local header"));
        }
        let data_at = lo + 30 + u16_at(&b, lo + 26) + u16_at(&b, lo + 28);
        let comp = &b[data_at..data_at + csize as usize];
        let raw = match method {
            0 => comp.to_vec(),
            8 => inflate(comp).map_err(|e| bad(&format!("deflate error: {e}")))?,
            m => return Err(bad(&format!("zip method {m} is not supported (valid: 0 stored, 8 deflate)"))),
        };
        if raw.len() as u64 != usize_ {
            return Err(bad("size mismatch"));
        }
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.push((key.clone(), Npy::parse(&raw, &key)?));
    }
    Ok(out)
}

/// Raw DEFLATE decoder (RFC 1951; stored, fixed and dynamic Huffman blocks).
pub fn inflate(src: &[u8]) -> std::result::Result<Vec<u8>, String> {
    struct Bits<'a> {
        s: &'a [u8],
        pos: usize,
        bit: u32,
        cnt: u32,
    }
    impl Bits<'_> {
        fn need(&mut self, n: u32) -> std::result::Result<u32, String> {
            let mut v = self.bit as u64;
            while self.cnt < n {
                let b = *self.s.get(self.pos).ok_or("unexpected end of data")? as u64;
                self.pos += 1;
                v |= b << self.cnt;
                self.cnt += 8;
            }
            self.bit = (v >> n) as u32;
            self.cnt -= n;
            Ok((v & ((1u64 << n) - 1)) as u32)
        }
    }
    /// Canonical Huffman table: counts per length and symbols in code order.
    struct Huff {
        count: [u16; 16],
        sym: Vec<u16>,
    }
    fn build(lens: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + count[i - 1];
        }
        let mut sym = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                sym[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { count, sym }
    }
    fn decode(b: &mut Bits, h: &Huff) -> std::result::Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.need(1)? as i32;
            let c = h.count[len] as i32;
            if code - c < first {
                return Ok(h.sym[(index + (code - first)) as usize]);
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        Err("bad Huffman code".into())
    }
    const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    let mut b = Bits { s: src, pos: 0, bit: 0, cnt: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(src.len() * 4);
    loop {
        let last = b.need(1)?;
        match b.need(2)? {
            0 => {
                b.bit = 0;
                b.cnt = 0;
                let p = b.pos;
                if p + 4 > src.len() {
                    return Err("bad stored block".into());
                }
                let len = u16::from_le_bytes([src[p], src[p + 1]]) as usize;
                b.pos = p + 4;
                out.extend_from_slice(src.get(b.pos..b.pos + len).ok_or("bad stored block")?);
                b.pos += len;
            }
            t @ (1 | 2) => {
                let (lit, dist) = if t == 1 {
                    let mut l = [0u8; 288];
                    for (i, x) in l.iter_mut().enumerate() {
                        *x = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                    }
                    (build(&l), build(&[5u8; 30]))
                } else {
                    let nlen = b.need(5)? as usize + 257;
                    let ndist = b.need(5)? as usize + 1;
                    let ncode = b.need(4)? as usize + 4;
                    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORDER.iter().take(ncode) {
                        cl[o] = b.need(3)? as u8;
                    }
                    let ch = build(&cl);
                    let mut lens = vec![0u8; nlen + ndist];
                    let mut i = 0;
                    while i < nlen + ndist {
                        let s = decode(&mut b, &ch)?;
                        let (val, rep) = match s {
                            0..=15 => (s as u8, 1),
                            16 => (*lens.get(i.wrapping_sub(1)).ok_or("repeat with no length")?, 3 + b.need(2)? as usize),
                            17 => (0, 3 + b.need(3)? as usize),
                            _ => (0, 11 + b.need(7)? as usize),
                        };
                        if i + rep > lens.len() {
                            return Err("too many lengths".into());
                        }
                        lens[i..i + rep].iter_mut().for_each(|x| *x = val);
                        i += rep;
                    }
                    (build(&lens[..nlen]), build(&lens[nlen..]))
                };
                loop {
                    let s = decode(&mut b, &lit)? as usize;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let k = s - 257;
                        if k >= 29 {
                            return Err("bad length symbol".into());
                        }
                        let len = LBASE[k] as usize + b.need(LEXT[k] as u32)? as usize;
                        let d = decode(&mut b, &dist)? as usize;
                        if d >= 30 {
                            return Err("bad distance symbol".into());
                        }
                        let dd = DBASE[d] as usize + b.need(DEXT[d] as u32)? as usize;
                        if dd > out.len() {
                            return Err("distance too far back".into());
                        }
                        let st = out.len() - dd;
                        for j in 0..len {
                            let x = out[st + j];
                            out.push(x);
                        }
                    }
                }
            }
            _ => return Err("bad block type".into()),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for &x in data {
        c = t[((c ^ x as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// Write arrays as a `.npz` (stored zip entries, like `numpy.savez`), in the given order.
pub fn write(path: &Path, arrays: &[(String, Npy)]) -> Result<u64, String> {
    let mut out = vec![];
    let mut central = vec![];
    for (name, a) in arrays {
        let raw = a.encode();
        let comp = &raw; // stored (method 0): numpy reads it like savez_compressed output
        let crc = crc32(&raw);
        let fname = format!("{name}.npy");
        let off = out.len() as u32;
        let head = |sig: u32, central: bool| -> Vec<u8> {
            let mut h = vec![];
            h.extend_from_slice(&sig.to_le_bytes());
            if central {
                h.extend_from_slice(&20u16.to_le_bytes());
            }
            h.extend_from_slice(&20u16.to_le_bytes()); // version needed
            h.extend_from_slice(&0u16.to_le_bytes()); // flags
            h.extend_from_slice(&0u16.to_le_bytes()); // stored
            h.extend_from_slice(&0u16.to_le_bytes()); // time
            h.extend_from_slice(&0x21u16.to_le_bytes()); // date 1980-01-01
            h.extend_from_slice(&crc.to_le_bytes());
            h.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            h.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            h.extend_from_slice(&(fname.len() as u16).to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes()); // extra
            if central {
                h.extend_from_slice(&0u16.to_le_bytes()); // comment
                h.extend_from_slice(&0u16.to_le_bytes()); // disk
                h.extend_from_slice(&0u16.to_le_bytes()); // internal attributes
                h.extend_from_slice(&(0o100644u32 << 16).to_le_bytes()); // external attributes
                h.extend_from_slice(&off.to_le_bytes());
            }
            h.extend_from_slice(fname.as_bytes());
            h
        };
        out.extend(head(0x0403_4b50, false));
        out.extend_from_slice(comp);
        central.extend(head(0x0201_4b50, true));
    }
    let cd_off = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    std::fs::write(path, &out).map_err(|e| format!("npz: cannot write '{}': {e}", path.display()))?;
    Ok(out.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npz_round_trip() {
        let dir = std::env::temp_dir().join(format!("hcsmith-npz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.npz");
        let a = Npy::from_f64(vec![2, 3], &[1.0, 2.5, -3.0, 4.0, 5.0, 6.125]);
        let i = Npy { descr: "<i8".into(), shape: vec![2], data: [7i64.to_le_bytes(), (-1i64).to_le_bytes()].concat() };
        write(&p, &[("a".into(), a.clone()), ("i".into(), i.clone())]).unwrap();
        let r = read(&p).unwrap();
        assert_eq!(r[0], ("a".into(), a));
        assert_eq!(r[1].1.i64s().unwrap(), vec![7, -1]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
