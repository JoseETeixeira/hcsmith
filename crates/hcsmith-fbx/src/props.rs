//! Element and property access of `import_fbx.py` (`elem_find_first`, `elem_props_get_*`,
//! `elem_name_ensure_class`, `validate_blend_names`, `blen_read_custom_properties`).

use crate::parse::{Elem, Prop};
use serde_json::{Map, Value, json};

/// `validate_blend_names`: names longer than 63 bytes get a 7 character sha1 suffix.
pub fn validate_blend_names(name: &[u8]) -> String {
    if name.len() > 63 {
        let h = sha1_hex(name);
        let mut n = 55;
        let mut s = format!("{}_{}", String::from_utf8_lossy(&name[..n]), &h[..7]);
        while s.len() > 63 {
            n -= 1;
            s = format!("{}_{}", String::from_utf8_lossy(&name[..n]), &h[..7]);
        }
        s
    } else {
        String::from_utf8_lossy(name).into_owned()
    }
}

/// `elem_split_name_class`: (name, class) of `props[-2]` ("name\x00\x01class").
pub fn split_name_class(e: &Elem) -> (Vec<u8>, Vec<u8>) {
    let n = e.props.len();
    let raw = match n.checked_sub(2).and_then(|i| e.props.get(i)) {
        Some(Prop::Str(s)) => s.clone(),
        _ => Vec::new(),
    };
    match raw.windows(2).position(|w| w == b"\x00\x01") {
        Some(p) => (raw[..p].to_vec(), raw[p + 2..].to_vec()),
        None => (raw, Vec::new()),
    }
}

/// `elem_name_ensure_class`: the validated name.
pub fn elem_name(e: &Elem) -> String {
    validate_blend_names(&split_name_class(e).0)
}

/// `elem_uuid`.
pub fn elem_uuid(e: &Elem) -> i64 {
    e.props.first().and_then(Prop::as_i64).unwrap_or(0)
}

/// `props[2]` of an object element (the sub type: b"Mesh", b"LimbNode", b"Cluster" ...).
pub fn elem_kind(e: &Elem) -> &[u8] {
    e.props.get(2).and_then(Prop::as_bytes).unwrap_or(b"")
}

/// The last property as bytes (`fbx_obj.props[-1]`).
pub fn elem_last(e: &Elem) -> &[u8] {
    e.props.last().and_then(Prop::as_bytes).unwrap_or(b"")
}

/// The `(Properties70, template Properties70)` tuple of `elem_props_find_first`.
#[derive(Clone, Copy, Default)]
pub struct Props<'a>(pub Option<&'a Elem>, pub Option<&'a Elem>);

impl<'a> Props<'a> {
    pub fn new(obj: Option<&'a Elem>, tmpl: Option<&'a Elem>) -> Props<'a> {
        Props(obj.and_then(|o| o.find(b"Properties70")), tmpl.and_then(|t| t.find(b"Properties70")))
    }
    /// Only the object properties (`fbx_props_no_template`).
    pub fn no_template(self) -> Props<'a> {
        Props(self.0, None)
    }
    /// `elem_props_find_first`: the `P` element with this name and no `U` flag.
    pub fn find(&self, id: &[u8]) -> Option<&'a Elem> {
        for e in [self.0, self.1].into_iter().flatten() {
            for p in &e.elems {
                if p.props.first().and_then(Prop::as_bytes) == Some(id) {
                    let flags = p.props.get(3).and_then(Prop::as_bytes).unwrap_or(b"");
                    if !flags.contains(&b'U') {
                        return Some(p);
                    }
                }
            }
        }
        None
    }
    fn nums(&self, id: &[u8], n: usize) -> Option<Vec<f64>> {
        let p = self.find(id)?;
        let v: Vec<f64> = p.props.get(4..4 + n)?.iter().filter_map(Prop::as_f64).collect();
        if v.len() == n { Some(v) } else { None }
    }
    /// `elem_props_get_vector_3d` / `elem_props_get_color_rgb`.
    pub fn vec3(&self, id: &[u8], d: [f64; 3]) -> [f64; 3] {
        self.nums(id, 3).map(|v| [v[0], v[1], v[2]]).unwrap_or(d)
    }
    /// `elem_props_get_number` (None when absent).
    pub fn number_opt(&self, id: &[u8]) -> Option<f64> {
        self.find(id).and_then(|p| p.props.get(4)).and_then(Prop::as_f64)
    }
    pub fn number(&self, id: &[u8], d: f64) -> f64 {
        self.number_opt(id).unwrap_or(d)
    }
    /// `elem_props_get_integer` / `elem_props_get_enum`.
    pub fn integer_opt(&self, id: &[u8]) -> Option<i64> {
        self.find(id).and_then(|p| p.props.get(4)).and_then(Prop::as_i64)
    }
    pub fn integer(&self, id: &[u8], d: i64) -> i64 {
        self.integer_opt(id).unwrap_or(d)
    }
    /// `elem_props_get_bool`.
    pub fn boolean(&self, id: &[u8], d: bool) -> bool {
        self.integer_opt(id).map(|v| v != 0).unwrap_or(d)
    }
    /// `elem_props_get_visibility`.
    pub fn visibility(&self, id: &[u8], d: f64) -> f64 {
        self.number(id, d)
    }
}

/// `blen_read_custom_properties`: the user properties (flag `U`) as JSON.
pub fn custom_properties(obj: &Elem, enum_as_string: bool) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(props) = obj.find(b"Properties70") else { return out };
    for p in &props.elems {
        let flags = p.props.get(3).and_then(Prop::as_bytes).unwrap_or(b"");
        if !flags.contains(&b'U') {
            continue;
        }
        let pname = p.props.first().and_then(Prop::as_bytes).unwrap_or(b"");
        let ptype = p.props.get(1).and_then(Prop::as_bytes).unwrap_or(b"");
        let vals = |n: usize| -> Value { json!(p.props.get(4..4 + n).map(|s| s.iter().filter_map(Prop::as_f64).collect::<Vec<_>>()).unwrap_or_default()) };
        if pname == b"UDP3DSMAX" {
            let s = p.props.get(4).and_then(Prop::as_bytes).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default();
            for item in s.split("\r\n").filter(|x| !x.is_empty()) {
                let kv = item.split_once('=').or_else(|| item.split_once(':'));
                if let Some((k, v)) = kv {
                    out.insert(validate_blend_names(k.trim().as_bytes()), json!(v.trim()));
                }
            }
            continue;
        }
        let name = validate_blend_names(pname);
        let v = match ptype {
            b"Vector" | b"Vector3D" | b"Color" | b"ColorRGB" => vals(3),
            b"Vector4" | b"ColorRGBA" => vals(4),
            b"Vector2D" => vals(2),
            b"Integer" | b"int" => json!(p.props.get(4).and_then(Prop::as_i64)),
            b"KString" => json!(p.props.get(4).and_then(Prop::as_bytes).map(|b| String::from_utf8_lossy(b).into_owned())),
            b"Number" | b"double" | b"Double" | b"Float" | b"float" => json!(p.props.get(4).and_then(Prop::as_f64)),
            b"Bool" | b"bool" => json!(p.props.get(4).and_then(Prop::as_i64).map(|x| x != 0)),
            b"Enum" | b"enum" => {
                let val = p.props.get(4).and_then(Prop::as_i64).unwrap_or(0);
                let items = p.props.get(5).and_then(Prop::as_bytes).unwrap_or(b"");
                if enum_as_string && !items.is_empty() {
                    let it: Vec<String> = String::from_utf8_lossy(items).split('~').map(str::to_string).collect();
                    if val >= 0 && (val as usize) < it.len() {
                        json!(it[val as usize])
                    } else {
                        continue;
                    }
                } else {
                    json!(val)
                }
            }
            _ => continue,
        };
        out.insert(name, v);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// sha1 (hashlib.sha1 of validate_blend_names), small and local.
// ---------------------------------------------------------------------------------------------

fn sha1_hex(data: &[u8]) -> String {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend(bitlen.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1() {
        assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
    }

    #[test]
    fn long_name() {
        let n = validate_blend_names(&[b'a'; 70]);
        assert!(n.len() <= 63 && n.starts_with("aaaa"));
    }
}
