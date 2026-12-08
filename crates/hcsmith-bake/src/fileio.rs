//! Small file helpers without new crates: SHA-256 (FIPS 180-4), CRC-32 (zip), and a NumPy `.npz`
//! writer (zip, method "stored"). `numpy.load` reads these files.

/// SHA-256 of bytes, lower-case hex.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// CRC-32 (IEEE, as zip uses it).
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

/// One array for an `.npz` file: name, dtype descr (`<f4`, `<i4`), shape, little-endian bytes.
pub struct NpyArray {
    pub name: String,
    pub descr: &'static str,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl NpyArray {
    pub fn f32(name: &str, shape: Vec<usize>, v: &[f32]) -> NpyArray {
        NpyArray { name: name.into(), descr: "<f4", shape, bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub fn i32(name: &str, shape: Vec<usize>, v: &[i32]) -> NpyArray {
        NpyArray { name: name.into(), descr: "<i4", shape, bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    /// `.npy` version 1.0 bytes.
    pub fn npy(&self) -> Vec<u8> {
        let shape = match self.shape.len() {
            1 => format!("({},)", self.shape[0]),
            _ => format!("({})", self.shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
        };
        let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", self.descr, shape);
        // magic(6) + version(2) + len(2) + header + '\n' must be a multiple of 64.
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.bytes);
        out
    }
}

/// Zip archive (method 0 "stored") of `NAME.npy` entries: the `numpy.savez` layout.
pub fn npz_bytes(arrays: &[NpyArray]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for a in arrays {
        let name = format!("{}.npy", a.name);
        let data = a.npy();
        let crc = crc32(&data);
        let offset = out.len() as u32;
        let local = |buf: &mut Vec<u8>, central_rec: bool| {
            buf.extend_from_slice(if central_rec { &[0x50, 0x4b, 0x01, 0x02] } else { &[0x50, 0x4b, 0x03, 0x04] });
            if central_rec {
                buf.extend_from_slice(&20u16.to_le_bytes()); // version made by
            }
            buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            buf.extend_from_slice(&0u16.to_le_bytes()); // flags
            buf.extend_from_slice(&0u16.to_le_bytes()); // method stored
            buf.extend_from_slice(&0u16.to_le_bytes()); // time
            buf.extend_from_slice(&0x21u16.to_le_bytes()); // date 1980-01-01
            buf.extend_from_slice(&crc.to_le_bytes());
            buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // extra
            if central_rec {
                buf.extend_from_slice(&0u16.to_le_bytes()); // comment
                buf.extend_from_slice(&0u16.to_le_bytes()); // disk
                buf.extend_from_slice(&0u16.to_le_bytes()); // internal attr
                buf.extend_from_slice(&0u32.to_le_bytes()); // external attr
                buf.extend_from_slice(&offset.to_le_bytes());
            }
            buf.extend_from_slice(name.as_bytes());
        };
        local(&mut out, false);
        out.extend_from_slice(&data);
        local(&mut central, true);
    }
    let cd_offset = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
    out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sha_and_crc() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(crc32(b"123456789"), 0xCBF43926);
    }
}

// ---------------------------------------------------------------------------------------------
// DEFLATE decoder (RFC 1951) and a zip / `.npz` reader (methods stored and deflate).

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u32,
    nbits: u32,
}

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.nbits < n {
            let b = *self.d.get(self.pos).ok_or("deflate: unexpected end of data")?;
            self.pos += 1;
            self.bit |= (b as u32) << self.nbits;
            self.nbits += 8;
        }
        Ok(())
    }
    fn get(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = self.bit & ((1u32 << n) - 1);
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }
}

struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Huff {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { counts, symbols }
    }
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("deflate: bad code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Decode a raw DEFLATE stream.
pub fn inflate(data: &[u8], size_hint: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(size_hint);
    let mut b = Bits { d: data, pos: 0, bit: 0, nbits: 0 };
    loop {
        let last = b.get(1)?;
        let ty = b.get(2)?;
        match ty {
            0 => {
                b.bit = 0;
                b.nbits = 0;
                let p = b.pos;
                if p + 4 > data.len() {
                    return Err("deflate: short stored block".into());
                }
                let len = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
                b.pos = p + 4;
                out.extend_from_slice(data.get(b.pos..b.pos + len).ok_or("deflate: short stored block")?);
                b.pos += len;
            }
            1 | 2 => {
                let (lit, dist) = if ty == 1 {
                    let mut l = [0u8; 288];
                    for (i, x) in l.iter_mut().enumerate() {
                        *x = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                    }
                    (Huff::new(&l), Huff::new(&[5u8; 30]))
                } else {
                    let hlit = b.get(5)? as usize + 257;
                    let hdist = b.get(5)? as usize + 1;
                    let hclen = b.get(4)? as usize + 4;
                    const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORD.iter().take(hclen) {
                        cl[o] = b.get(3)? as u8;
                    }
                    let ch = Huff::new(&cl);
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let s = ch.decode(&mut b)?;
                        match s {
                            0..=15 => {
                                lens[i] = s as u8;
                                i += 1;
                            }
                            16 => {
                                let prev = *lens.get(i.wrapping_sub(1)).ok_or("deflate: repeat at start")?;
                                for _ in 0..3 + b.get(2)? {
                                    *lens.get_mut(i).ok_or("deflate: too many lengths")? = prev;
                                    i += 1;
                                }
                            }
                            17 => i += 3 + b.get(3)? as usize,
                            _ => i += 11 + b.get(7)? as usize,
                        }
                    }
                    if i > hlit + hdist {
                        return Err("deflate: too many lengths".into());
                    }
                    (Huff::new(&lens[..hlit]), Huff::new(&lens[hlit..]))
                };
                loop {
                    let s = lit.decode(&mut b)? as usize;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let s = s - 257;
                        if s >= 29 {
                            return Err("deflate: bad length".into());
                        }
                        let len = LBASE[s] as usize + b.get(LEXT[s] as u32)? as usize;
                        let ds = dist.decode(&mut b)? as usize;
                        if ds >= 30 {
                            return Err("deflate: bad distance".into());
                        }
                        let d = DBASE[ds] as usize + b.get(DEXT[ds] as u32)? as usize;
                        if d > out.len() {
                            return Err("deflate: distance too far".into());
                        }
                        let start = out.len() - d;
                        for k in 0..len {
                            let v = out[start + k];
                            out.push(v);
                        }
                    }
                }
            }
            _ => return Err("deflate: bad block type".into()),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

/// Read all entries of a zip file (stored or deflate). Returns (name, bytes).
pub fn unzip(data: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    // End of central directory.
    let eocd = (0..data.len().saturating_sub(21)).rev().find(|&i| data[i..i + 4] == [0x50, 0x4b, 0x05, 0x06]).ok_or("zip: no end record")?;
    let rd16 = |p: usize| u16::from_le_bytes([data[p], data[p + 1]]) as usize;
    let rd32 = |p: usize| u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as usize;
    let n = rd16(eocd + 10);
    let mut p = rd32(eocd + 16);
    let mut out = vec![];
    for _ in 0..n {
        if data.get(p..p + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err("zip: bad central record".into());
        }
        let method = rd16(p + 10);
        let mut csize = rd32(p + 20);
        let mut usize_ = rd32(p + 24);
        let nlen = rd16(p + 28);
        let elen = rd16(p + 30);
        let clen = rd16(p + 32);
        let mut lho = rd32(p + 42);
        let name = String::from_utf8_lossy(&data[p + 46..p + 46 + nlen]).to_string();
        // Zip64 extra field (numpy writes it for large entries).
        let mut e = p + 46 + nlen;
        let eend = e + elen;
        while e + 4 <= eend {
            let id = rd16(e);
            let sz = rd16(e + 2);
            if id == 1 {
                let mut q = e + 4;
                let rd64 = |q: usize| u64::from_le_bytes(data[q..q + 8].try_into().unwrap()) as usize;
                if usize_ == 0xFFFF_FFFF {
                    usize_ = rd64(q);
                    q += 8;
                }
                if csize == 0xFFFF_FFFF {
                    csize = rd64(q);
                    q += 8;
                }
                if lho == 0xFFFF_FFFF {
                    lho = rd64(q);
                }
            }
            e += 4 + sz;
        }
        let lname = rd16(lho + 26);
        let lextra = rd16(lho + 28);
        let start = lho + 30 + lname + lextra;
        let raw = data.get(start..start + csize).ok_or("zip: entry out of range")?;
        let bytes = match method {
            0 => raw.to_vec(),
            8 => inflate(raw, usize_)?,
            m => return Err(format!("zip: method {m} not supported (stored and deflate only)")),
        };
        out.push((name, bytes));
        p += 46 + nlen + elen + clen;
    }
    Ok(out)
}

/// Parse `.npy` bytes: (descr, shape, data bytes).
pub fn parse_npy(b: &[u8]) -> Result<(String, Vec<usize>, &[u8]), String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("npy: bad magic".into());
    }
    let (hlen, off) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let header = std::str::from_utf8(&b[off..off + hlen]).map_err(|_| "npy: header")?;
    let field = |k: &str| -> Option<&str> {
        let i = header.find(&format!("'{k}':"))? + k.len() + 3;
        Some(header[i..].trim_start())
    };
    let descr = field("descr").and_then(|s| s.strip_prefix('\'')).and_then(|s| s.split('\'').next()).ok_or("npy: descr")?.to_string();
    if field("fortran_order").map(|s| s.starts_with("True")).unwrap_or(false) {
        return Err("npy: fortran order not supported".into());
    }
    let shape_s = field("shape").and_then(|s| s.strip_prefix('(')).and_then(|s| s.split(')').next()).ok_or("npy: shape")?;
    let shape = shape_s.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).map(|x| x.parse::<usize>().map_err(|_| "npy: shape")).collect::<Result<Vec<_>, _>>()?;
    Ok((descr, shape, &b[off + hlen..]))
}

/// Arrays of an `.npz` file as f32 (`<f4`, `<f8`) or i64 (`<i4`, `<i8`) values.
pub enum NpzArr {
    F(Vec<usize>, Vec<f32>),
    I(Vec<usize>, Vec<i64>),
}

pub fn read_npz(data: &[u8]) -> Result<Vec<(String, NpzArr)>, String> {
    let mut out = vec![];
    for (name, bytes) in unzip(data)? {
        let (descr, shape, d) = parse_npy(&bytes)?;
        let n: usize = shape.iter().product();
        let key = name.trim_end_matches(".npy").to_string();
        let arr = match descr.as_str() {
            "<f4" => NpzArr::F(shape, d.chunks_exact(4).take(n).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            "<f8" => NpzArr::F(shape, d.chunks_exact(8).take(n).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()),
            "<i4" => NpzArr::I(shape, d.chunks_exact(4).take(n).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            "<i8" => NpzArr::I(shape, d.chunks_exact(8).take(n).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            other => return Err(format!("npz: dtype {other} not supported")),
        };
        out.push((key, arr));
    }
    Ok(out)
}
