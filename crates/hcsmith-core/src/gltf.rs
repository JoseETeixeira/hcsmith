//! glTF 2.0 / GLB reader and writer that keeps everything it does not touch.
//!
//! The JSON document stays a `serde_json::Value` (key order kept). Accessors are decoded to dense,
//! tightly packed little-endian bytes (`Accessor`), images to their encoded bytes (`Image`). Save
//! writes one new binary buffer with one buffer view per referenced accessor and per image.

use crate::{Error, Result};
use base64::Engine;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

pub const BYTE: u32 = 5120;
pub const UNSIGNED_BYTE: u32 = 5121;
pub const SHORT: u32 = 5122;
pub const UNSIGNED_SHORT: u32 = 5123;
pub const UNSIGNED_INT: u32 = 5125;
pub const FLOAT: u32 = 5126;

const GLB_MAGIC: u32 = 0x4654_6C67;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

/// Extensions that change how vertex data must be read. hcsmith refuses them with a clear error.
pub const REFUSED_EXTENSIONS: &[&str] =
    &["KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression"];

pub fn component_size(ct: u32) -> usize {
    match ct {
        BYTE | UNSIGNED_BYTE => 1,
        SHORT | UNSIGNED_SHORT => 2,
        _ => 4,
    }
}

pub fn type_components(ty: &str) -> usize {
    match ty {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => 0,
    }
}

pub fn type_name(comps: usize) -> &'static str {
    match comps {
        1 => "SCALAR",
        2 => "VEC2",
        3 => "VEC3",
        4 => "VEC4",
        9 => "MAT3",
        16 => "MAT4",
        _ => "SCALAR",
    }
}

/// One decoded accessor: dense, tightly packed, little endian (`count * comps * component_size` bytes).
#[derive(Clone, Debug)]
pub struct Accessor {
    pub component_type: u32,
    pub ty: String,
    pub normalized: bool,
    pub count: usize,
    pub data: Vec<u8>,
    /// min/max from the source file (kept on save when present).
    pub min: Option<Value>,
    pub max: Option<Value>,
    /// Other JSON fields of the accessor (name, extras, extensions).
    pub other: Map<String, Value>,
}

impl Accessor {
    pub fn comps(&self) -> usize {
        type_components(&self.ty)
    }

    /// All values as f32. Normalized integers map to [0,1] or [-1,1] (glTF rules).
    pub fn to_f32(&self) -> Vec<f32> {
        let n = self.count * self.comps();
        let d = &self.data;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let v = match self.component_type {
                FLOAT => f32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]),
                UNSIGNED_BYTE => {
                    let x = d[i] as f32;
                    if self.normalized { x / 255.0 } else { x }
                }
                BYTE => {
                    let x = d[i] as i8 as f32;
                    if self.normalized { (x / 127.0).max(-1.0) } else { x }
                }
                UNSIGNED_SHORT => {
                    let x = u16::from_le_bytes([d[i * 2], d[i * 2 + 1]]) as f32;
                    if self.normalized { x / 65535.0 } else { x }
                }
                SHORT => {
                    let x = i16::from_le_bytes([d[i * 2], d[i * 2 + 1]]) as f32;
                    if self.normalized { (x / 32767.0).max(-1.0) } else { x }
                }
                UNSIGNED_INT => u32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]) as f32,
                _ => 0.0,
            };
            out.push(v);
        }
        out
    }

    /// All values as u32 (for indices and joints). Floats are rounded.
    pub fn to_u32(&self) -> Vec<u32> {
        let n = self.count * self.comps();
        let d = &self.data;
        (0..n)
            .map(|i| match self.component_type {
                UNSIGNED_BYTE => d[i] as u32,
                UNSIGNED_SHORT => u16::from_le_bytes([d[i * 2], d[i * 2 + 1]]) as u32,
                UNSIGNED_INT => u32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]),
                BYTE => d[i] as i8 as i32 as u32,
                SHORT => i16::from_le_bytes([d[i * 2], d[i * 2 + 1]]) as i32 as u32,
                _ => f32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]).round() as u32,
            })
            .collect()
    }

    /// Encode f32 values with a component type (normalized integers are scaled and rounded).
    pub fn from_f32(component_type: u32, comps: usize, normalized: bool, values: &[f32]) -> Accessor {
        let count = if comps == 0 { 0 } else { values.len() / comps };
        let mut data = Vec::with_capacity(values.len() * component_size(component_type));
        for &v in values {
            match component_type {
                FLOAT => data.extend_from_slice(&v.to_le_bytes()),
                UNSIGNED_BYTE => {
                    let x = if normalized { (v.clamp(0.0, 1.0) * 255.0).round() } else { v.round().clamp(0.0, 255.0) };
                    data.push(x as u8)
                }
                BYTE => {
                    let x = if normalized { (v.clamp(-1.0, 1.0) * 127.0).round() } else { v.round().clamp(-128.0, 127.0) };
                    data.push(x as i8 as u8)
                }
                UNSIGNED_SHORT => {
                    let x = if normalized { (v.clamp(0.0, 1.0) * 65535.0).round() } else { v.round().clamp(0.0, 65535.0) };
                    data.extend_from_slice(&(x as u16).to_le_bytes())
                }
                SHORT => {
                    let x =
                        if normalized { (v.clamp(-1.0, 1.0) * 32767.0).round() } else { v.round().clamp(-32768.0, 32767.0) };
                    data.extend_from_slice(&(x as i16).to_le_bytes())
                }
                UNSIGNED_INT => data.extend_from_slice(&(v.round().max(0.0) as u32).to_le_bytes()),
                _ => data.extend_from_slice(&v.to_le_bytes()),
            }
        }
        Accessor {
            component_type,
            ty: type_name(comps).to_string(),
            normalized,
            count,
            data,
            min: None,
            max: None,
            other: Map::new(),
        }
    }

    pub fn from_u32_indices(values: &[u32], vertex_count: usize) -> Accessor {
        let mut a = if vertex_count <= 65535 {
            let mut data = Vec::with_capacity(values.len() * 2);
            for &v in values {
                data.extend_from_slice(&(v as u16).to_le_bytes());
            }
            Accessor {
                component_type: UNSIGNED_SHORT,
                ty: "SCALAR".into(),
                normalized: false,
                count: values.len(),
                data,
                min: None,
                max: None,
                other: Map::new(),
            }
        } else {
            let mut data = Vec::with_capacity(values.len() * 4);
            for &v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            Accessor {
                component_type: UNSIGNED_INT,
                ty: "SCALAR".into(),
                normalized: false,
                count: values.len(),
                data,
                min: None,
                max: None,
                other: Map::new(),
            }
        };
        a.other = Map::new();
        a
    }

    /// Compute min/max (per component) from the data.
    pub fn compute_min_max(&self) -> (Value, Value) {
        let c = self.comps().max(1);
        let raw = if self.component_type == FLOAT || self.normalized { self.raw_numbers() } else { self.raw_numbers() };
        let mut lo = vec![f64::INFINITY; c];
        let mut hi = vec![f64::NEG_INFINITY; c];
        for (i, v) in raw.iter().enumerate() {
            let k = i % c;
            lo[k] = lo[k].min(*v);
            hi[k] = hi[k].max(*v);
        }
        if self.count == 0 {
            lo = vec![0.0; c];
            hi = vec![0.0; c];
        }
        let conv = |v: &Vec<f64>| -> Value {
            Value::Array(
                v.iter()
                    .map(|x| {
                        if self.component_type == FLOAT {
                            json!(*x)
                        } else {
                            json!(*x as i64)
                        }
                    })
                    .collect(),
            )
        };
        (conv(&lo), conv(&hi))
    }

    /// Raw (not normalized) numbers as f64.
    fn raw_numbers(&self) -> Vec<f64> {
        let n = self.count * self.comps();
        let d = &self.data;
        (0..n)
            .map(|i| match self.component_type {
                FLOAT => f32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]) as f64,
                UNSIGNED_BYTE => d[i] as f64,
                BYTE => d[i] as i8 as f64,
                UNSIGNED_SHORT => u16::from_le_bytes([d[i * 2], d[i * 2 + 1]]) as f64,
                SHORT => i16::from_le_bytes([d[i * 2], d[i * 2 + 1]]) as f64,
                _ => u32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]) as f64,
            })
            .collect()
    }
}

/// One image, kept as encoded bytes (PNG, JPEG, WebP, ...).
#[derive(Clone, Debug)]
pub struct Image {
    pub mime: String,
    pub bytes: Vec<u8>,
    /// External URI that could not be read on load (kept as is on save; no bytes).
    pub missing_uri: Option<String>,
}

pub fn sniff_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        "image/jpeg"
    } else if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.len() > 12 && &bytes[4..12] == b"ftypavif" {
        "image/avif"
    } else if bytes.starts_with(b"\xABKTX 20") {
        "image/ktx2"
    } else {
        "application/octet-stream"
    }
}

/// The raw glTF content: document plus decoded accessors and images.
#[derive(Clone, Debug, Default)]
pub struct GltfData {
    /// Root object without "accessors", "bufferViews" and "buffers". "images" entries keep their
    /// other fields; their data is in `images` (same index).
    pub doc: Value,
    pub accessors: Vec<Accessor>,
    pub images: Vec<Image>,
    pub warnings: Vec<String>,
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn decode_data_uri(uri: &str) -> Option<Vec<u8>> {
    let rest = uri.strip_prefix("data:")?;
    let comma = rest.find(',')?;
    let (meta, payload) = rest.split_at(comma);
    let payload = &payload[1..];
    if meta.ends_with(";base64") {
        base64::engine::general_purpose::STANDARD.decode(payload).ok()
    } else {
        Some(payload.as_bytes().to_vec())
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn load_uri(uri: &str, base: &Path) -> Result<Vec<u8>> {
    if uri.starts_with("data:") {
        return decode_data_uri(uri).ok_or_else(|| Error::msg(format!("bad data URI ({} chars)", uri.len())));
    }
    let p = base.join(percent_decode(uri));
    std::fs::read(&p).map_err(|e| Error::msg(format!("cannot read external file {}: {e}", p.display())))
}

pub fn read_path(path: &Path) -> Result<GltfData> {
    let bytes = std::fs::read(path).map_err(|e| Error::msg(format!("cannot read {}: {e}", path.display())))?;
    let base: PathBuf = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    read_bytes(&bytes, &base)
}

/// Parse GLB or glTF JSON bytes. `base` resolves external URIs.
pub fn read_bytes(bytes: &[u8], base: &Path) -> Result<GltfData> {
    let (mut doc, glb_bin): (Value, Option<Vec<u8>>) = if bytes.len() >= 12 && rd_u32(bytes, 0) == GLB_MAGIC {
        let total = rd_u32(bytes, 8) as usize;
        if total > bytes.len() {
            return Err(Error::msg("GLB is truncated (header length > file size)"));
        }
        let mut off = 12;
        let mut json_chunk = None;
        let mut bin_chunk = None;
        while off + 8 <= total {
            let len = rd_u32(bytes, off) as usize;
            let ty = rd_u32(bytes, off + 4);
            let start = off + 8;
            let end = start + len;
            if end > total {
                return Err(Error::msg("GLB chunk runs past the end of the file"));
            }
            if ty == CHUNK_JSON && json_chunk.is_none() {
                json_chunk = Some(&bytes[start..end]);
            } else if ty == CHUNK_BIN && bin_chunk.is_none() {
                bin_chunk = Some(bytes[start..end].to_vec());
            }
            off = end;
        }
        let j = json_chunk.ok_or_else(|| Error::msg("GLB has no JSON chunk"))?;
        (serde_json::from_slice(j).map_err(|e| Error::msg(format!("bad glTF JSON: {e}")))?, bin_chunk)
    } else {
        (serde_json::from_slice(bytes).map_err(|e| Error::msg(format!("not a GLB and not glTF JSON: {e}")))?, None)
    };
    if !doc.is_object() {
        return Err(Error::msg("glTF root is not a JSON object"));
    }
    for key in ["extensionsRequired", "extensionsUsed"] {
        if let Some(list) = doc.get(key).and_then(|v| v.as_array()) {
            for e in list {
                if let Some(s) = e.as_str() {
                    if REFUSED_EXTENSIONS.contains(&s) {
                        return Err(Error::msg(format!(
                            "{s} is not supported (compressed vertex data). Decompress the file first, for example with \
                             `gltf-transform copy` or the `blender` op."
                        )));
                    }
                }
            }
        }
    }
    let mut warnings = Vec::new();
    // Buffers.
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    if let Some(list) = doc.get("buffers").and_then(|v| v.as_array()) {
        for (i, b) in list.iter().enumerate() {
            let data = match b.get("uri").and_then(|u| u.as_str()) {
                Some(uri) => load_uri(uri, base)?,
                None => {
                    if i == 0 {
                        glb_bin.clone().ok_or_else(|| Error::msg("buffer 0 has no uri and the file has no BIN chunk"))?
                    } else {
                        return Err(Error::msg(format!("buffer {i} has no uri")));
                    }
                }
            };
            let want = b.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(data.len() as u64) as usize;
            if data.len() < want {
                return Err(Error::msg(format!("buffer {i} has {} bytes, byteLength says {want}", data.len())));
            }
            buffers.push(data);
        }
    }
    let views: Vec<Value> = doc.get("bufferViews").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let view_slice = |vi: usize| -> Result<(&[u8], Option<usize>)> {
        let v = views.get(vi).ok_or_else(|| Error::msg(format!("bufferView {vi} does not exist")))?;
        let bi = v.get("buffer").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let off = v.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let len = v.get("byteLength").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let stride = v.get("byteStride").and_then(|x| x.as_u64()).map(|s| s as usize);
        let buf = buffers.get(bi).ok_or_else(|| Error::msg(format!("buffer {bi} does not exist")))?;
        if off + len > buf.len() {
            return Err(Error::msg(format!("bufferView {vi} runs past its buffer")));
        }
        Ok((&buf[off..off + len], stride))
    };
    // Accessors.
    let mut accessors = Vec::new();
    if let Some(list) = doc.get("accessors").and_then(|v| v.as_array()) {
        for (ai, a) in list.iter().enumerate() {
            let ct = a.get("componentType").and_then(|v| v.as_u64()).unwrap_or(FLOAT as u64) as u32;
            let ty = a.get("type").and_then(|v| v.as_str()).unwrap_or("SCALAR").to_string();
            let normalized = a.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
            let count = a.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let comps = type_components(&ty);
            let cs = component_size(ct);
            let elem = comps * cs;
            let mut data = vec![0u8; count * elem];
            if let Some(vi) = a.get("bufferView").and_then(|v| v.as_u64()) {
                let (slice, stride) = view_slice(vi as usize)?;
                let off = a.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let stride = stride.unwrap_or(elem);
                // Matrix columns of 1- and 2-byte components are padded to 4 bytes.
                let col_pad = matches!((ty.as_str(), cs), ("MAT2", 1) | ("MAT3", 1) | ("MAT3", 2));
                for i in 0..count {
                    let src = off + i * stride;
                    if col_pad {
                        let rows = if ty == "MAT2" { 2 } else { 3 };
                        let col_bytes = rows * cs;
                        let col_stride = (col_bytes + 3) & !3;
                        for c in 0..rows {
                            let s = src + c * col_stride;
                            if s + col_bytes > slice.len() {
                                return Err(Error::msg(format!("accessor {ai} runs past its bufferView")));
                            }
                            data[i * elem + c * col_bytes..i * elem + (c + 1) * col_bytes]
                                .copy_from_slice(&slice[s..s + col_bytes]);
                        }
                    } else {
                        if src + elem > slice.len() {
                            return Err(Error::msg(format!("accessor {ai} runs past its bufferView")));
                        }
                        data[i * elem..(i + 1) * elem].copy_from_slice(&slice[src..src + elem]);
                    }
                }
            }
            if let Some(sp) = a.get("sparse") {
                let n = sp.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let idx = &sp["indices"];
                let val = &sp["values"];
                let ivi = idx.get("bufferView").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let ioff = idx.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let ict = idx.get("componentType").and_then(|v| v.as_u64()).unwrap_or(UNSIGNED_INT as u64) as u32;
                let vvi = val.get("bufferView").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let voff = val.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let (is, _) = view_slice(ivi)?;
                let (vs, _) = view_slice(vvi)?;
                let ics = component_size(ict);
                for k in 0..n {
                    let o = ioff + k * ics;
                    if o + ics > is.len() || voff + (k + 1) * elem > vs.len() {
                        return Err(Error::msg(format!("sparse data of accessor {ai} runs past its bufferView")));
                    }
                    let target = match ict {
                        UNSIGNED_BYTE => is[o] as usize,
                        UNSIGNED_SHORT => u16::from_le_bytes([is[o], is[o + 1]]) as usize,
                        _ => rd_u32(is, o) as usize,
                    };
                    if target < count {
                        data[target * elem..(target + 1) * elem]
                            .copy_from_slice(&vs[voff + k * elem..voff + (k + 1) * elem]);
                    }
                }
            }
            let mut other = Map::new();
            if let Some(obj) = a.as_object() {
                for (k, v) in obj {
                    if !matches!(
                        k.as_str(),
                        "bufferView" | "byteOffset" | "componentType" | "normalized" | "count" | "type" | "min" | "max" | "sparse"
                    ) {
                        other.insert(k.clone(), v.clone());
                    }
                }
            }
            accessors.push(Accessor {
                component_type: ct,
                ty,
                normalized,
                count,
                data,
                min: a.get("min").cloned(),
                max: a.get("max").cloned(),
                other,
            });
        }
    }
    // Images.
    let mut images = Vec::new();
    if let Some(list) = doc.get_mut("images").and_then(|v| v.as_array_mut()) {
        for (ii, im) in list.iter_mut().enumerate() {
            let mut missing_uri = None;
            let bytes = if let Some(vi) = im.get("bufferView").and_then(|v| v.as_u64()) {
                view_slice(vi as usize)?.0.to_vec()
            } else if let Some(uri) = im.get("uri").and_then(|v| v.as_str()) {
                match load_uri(uri, base) {
                    Ok(b) => b,
                    Err(e) => {
                        warnings.push(format!("image {ii}: {e}; its uri is kept as it is"));
                        missing_uri = Some(uri.to_string());
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            };
            let mime = im
                .get("mimeType")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| sniff_mime(&bytes).to_string());
            let had_mime = im.get("mimeType").is_some();
            if let Some(o) = im.as_object_mut() {
                o.remove("bufferView");
                o.remove("uri");
                o.remove("mimeType");
            }
            let mime = if missing_uri.is_some() && !had_mime { String::new() } else { mime };
            images.push(Image { mime, bytes, missing_uri });
        }
    }
    if let Some(o) = doc.as_object_mut() {
        o.remove("accessors");
        o.remove("bufferViews");
        o.remove("buffers");
    }
    Ok(GltfData { doc, accessors, images, warnings })
}

/// How an accessor is used, for buffer view targets and alignment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Usage {
    Unused,
    Vertex,
    Index,
    Other,
}

fn visit_accessor_refs(doc: &mut Value, f: &mut dyn FnMut(&mut Value, Usage)) {
    if let Some(meshes) = doc.get_mut("meshes").and_then(|v| v.as_array_mut()) {
        for m in meshes {
            if let Some(prims) = m.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                for p in prims {
                    if let Some(attrs) = p.get_mut("attributes").and_then(|v| v.as_object_mut()) {
                        for (_, v) in attrs.iter_mut() {
                            f(v, Usage::Vertex);
                        }
                    }
                    if let Some(v) = p.get_mut("indices") {
                        f(v, Usage::Index);
                    }
                    if let Some(ts) = p.get_mut("targets").and_then(|v| v.as_array_mut()) {
                        for t in ts {
                            if let Some(o) = t.as_object_mut() {
                                for (_, v) in o.iter_mut() {
                                    f(v, Usage::Vertex);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(skins) = doc.get_mut("skins").and_then(|v| v.as_array_mut()) {
        for s in skins {
            if let Some(v) = s.get_mut("inverseBindMatrices") {
                f(v, Usage::Other);
            }
        }
    }
    if let Some(anims) = doc.get_mut("animations").and_then(|v| v.as_array_mut()) {
        for a in anims {
            if let Some(ss) = a.get_mut("samplers").and_then(|v| v.as_array_mut()) {
                for s in ss {
                    if let Some(v) = s.get_mut("input") {
                        f(v, Usage::Other);
                    }
                    if let Some(v) = s.get_mut("output") {
                        f(v, Usage::Other);
                    }
                }
            }
        }
    }
    if let Some(nodes) = doc.get_mut("nodes").and_then(|v| v.as_array_mut()) {
        for n in nodes {
            if let Some(attrs) = n
                .get_mut("extensions")
                .and_then(|e| e.get_mut("EXT_mesh_gpu_instancing"))
                .and_then(|e| e.get_mut("attributes"))
                .and_then(|a| a.as_object_mut())
            {
                for (_, v) in attrs.iter_mut() {
                    f(v, Usage::Other);
                }
            }
        }
    }
}

/// Indices of accessors used as animation sampler inputs or POSITION (they need min/max).
fn accessors_needing_minmax(doc: &Value) -> std::collections::HashSet<usize> {
    let mut s = std::collections::HashSet::new();
    if let Some(meshes) = doc.get("meshes").and_then(|v| v.as_array()) {
        for m in meshes {
            for p in m.get("primitives").and_then(|v| v.as_array()).into_iter().flatten() {
                if let Some(i) = p.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()) {
                    s.insert(i as usize);
                }
                for t in p.get("targets").and_then(|v| v.as_array()).into_iter().flatten() {
                    if let Some(i) = t.get("POSITION").and_then(|v| v.as_u64()) {
                        s.insert(i as usize);
                    }
                }
            }
        }
    }
    if let Some(anims) = doc.get("animations").and_then(|v| v.as_array()) {
        for a in anims {
            for sm in a.get("samplers").and_then(|v| v.as_array()).into_iter().flatten() {
                if let Some(i) = sm.get("input").and_then(|v| v.as_u64()) {
                    s.insert(i as usize);
                }
            }
        }
    }
    s
}

/// Build the final JSON document and binary buffer.
pub fn assemble(data: &GltfData) -> Result<(Value, Vec<u8>)> {
    let mut doc = data.doc.clone();
    let n = data.accessors.len();
    let mut usage = vec![Usage::Unused; n];
    let mut bad_ref = None;
    visit_accessor_refs(&mut doc, &mut |v, u| {
        if let Some(i) = v.as_u64() {
            let i = i as usize;
            if i < n {
                if usage[i] == Usage::Unused || usage[i] == Usage::Other {
                    usage[i] = u;
                }
            } else {
                bad_ref = Some(i);
            }
        }
    });
    if let Some(i) = bad_ref {
        return Err(Error::msg(format!("internal: the document references accessor {i}, but there are {n}")));
    }
    let need_mm = accessors_needing_minmax(&doc);
    let mut remap = vec![usize::MAX; n];
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut accs: Vec<Value> = Vec::new();
    for (i, a) in data.accessors.iter().enumerate() {
        if usage[i] == Usage::Unused {
            continue;
        }
        remap[i] = accs.len();
        let cs = component_size(a.component_type);
        let comps = a.comps();
        let elem = cs * comps;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let start = bin.len();
        let mut view = Map::new();
        view.insert("buffer".into(), json!(0));
        view.insert("byteOffset".into(), json!(start));
        let col_pad = matches!((a.ty.as_str(), cs), ("MAT2", 1) | ("MAT3", 1) | ("MAT3", 2));
        if col_pad {
            let rows = if a.ty == "MAT2" { 2 } else { 3 };
            let col_bytes = rows * cs;
            let col_stride = (col_bytes + 3) & !3;
            for k in 0..a.count {
                for c in 0..rows {
                    let s = k * elem + c * col_bytes;
                    bin.extend_from_slice(&a.data[s..s + col_bytes]);
                    for _ in col_bytes..col_stride {
                        bin.push(0);
                    }
                }
            }
        } else if usage[i] == Usage::Vertex && elem % 4 != 0 {
            let stride = (elem + 3) & !3;
            for k in 0..a.count {
                bin.extend_from_slice(&a.data[k * elem..(k + 1) * elem]);
                for _ in elem..stride {
                    bin.push(0);
                }
            }
            view.insert("byteStride".into(), json!(stride));
        } else {
            bin.extend_from_slice(&a.data);
        }
        let len = bin.len() - start;
        view.insert("byteLength".into(), json!(len.max(if a.count == 0 { 0 } else { 1 })));
        match usage[i] {
            Usage::Vertex => {
                view.insert("target".into(), json!(34962));
            }
            Usage::Index => {
                view.insert("target".into(), json!(34963));
            }
            _ => {}
        }
        let mut acc = Map::new();
        if a.count > 0 {
            acc.insert("bufferView".into(), json!(views.len()));
            views.push(Value::Object(view));
        }
        acc.insert("componentType".into(), json!(a.component_type));
        if a.normalized {
            acc.insert("normalized".into(), json!(true));
        }
        acc.insert("count".into(), json!(a.count));
        acc.insert("type".into(), json!(a.ty));
        let (mut mn, mut mx) = (a.min.clone(), a.max.clone());
        if (mn.is_none() || mx.is_none()) && need_mm.contains(&i) {
            let (l, h) = a.compute_min_max();
            mn = Some(l);
            mx = Some(h);
        }
        if let (Some(l), Some(h)) = (mn, mx) {
            acc.insert("max".into(), h);
            acc.insert("min".into(), l);
        }
        for (k, v) in &a.other {
            acc.insert(k.clone(), v.clone());
        }
        accs.push(Value::Object(acc));
    }
    visit_accessor_refs(&mut doc, &mut |v, _| {
        if let Some(i) = v.as_u64() {
            *v = json!(remap[i as usize]);
        }
    });
    // Images.
    if let Some(list) = doc.get_mut("images").and_then(|v| v.as_array_mut()) {
        for (ii, im) in list.iter_mut().enumerate() {
            let img = data.images.get(ii).ok_or_else(|| Error::msg(format!("internal: image {ii} has no data")))?;
            if let Some(uri) = &img.missing_uri {
                if let Some(o) = im.as_object_mut() {
                    o.insert("uri".into(), json!(uri));
                    if !img.mime.is_empty() {
                        o.insert("mimeType".into(), json!(img.mime));
                    }
                }
                continue;
            }
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let start = bin.len();
            bin.extend_from_slice(&img.bytes);
            let mut o = Map::new();
            if let Some(name) = im.get("name") {
                o.insert("name".into(), name.clone());
            }
            o.insert("mimeType".into(), json!(img.mime));
            o.insert("bufferView".into(), json!(views.len()));
            if let Some(obj) = im.as_object() {
                for (k, v) in obj {
                    if k != "name" {
                        o.insert(k.clone(), v.clone());
                    }
                }
            }
            views.push(json!({"buffer": 0, "byteOffset": start, "byteLength": img.bytes.len()}));
            *im = Value::Object(o);
        }
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let root = doc.as_object_mut().ok_or_else(|| Error::msg("internal: root is not an object"))?;
    // Put the binary arrays after the others, in the usual glTF key position.
    if !accs.is_empty() {
        root.insert("accessors".into(), Value::Array(accs));
    }
    if !views.is_empty() {
        root.insert("bufferViews".into(), Value::Array(views));
    }
    if !bin.is_empty() {
        root.insert("buffers".into(), json!([{"byteLength": bin.len()}]));
    }
    // glTF arrays must not be empty.
    let empty: Vec<String> =
        root.iter().filter(|(_, v)| v.as_array().map(|a| a.is_empty()).unwrap_or(false)).map(|(k, _)| k.clone()).collect();
    for k in empty {
        root.remove(&k);
    }
    if !root.contains_key("asset") {
        root.insert("asset".into(), json!({"version": "2.0", "generator": "hcsmith"}));
    }
    Ok((doc, bin))
}

pub fn write_glb_bytes(data: &GltfData) -> Result<Vec<u8>> {
    let (doc, bin) = assemble(data)?;
    let mut js = serde_json::to_vec(&doc).map_err(|e| Error::msg(e.to_string()))?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + if bin.is_empty() { 0 } else { 8 + bin.len() };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&js);
    if !bin.is_empty() {
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin);
    }
    Ok(out)
}

/// Write `.glb` (binary) or `.gltf` (JSON plus `<stem>.bin` next to it).
pub fn write_path(data: &GltfData, path: &Path) -> Result<()> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| Error::msg(format!("cannot create {}: {e}", parent.display())))?;
        }
    }
    match ext.as_str() {
        "glb" => {
            let bytes = write_glb_bytes(data)?;
            atomic_write(path, &bytes)
        }
        "gltf" => {
            let (mut doc, bin) = assemble(data)?;
            if !bin.is_empty() {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
                let bin_name = format!("{stem}.bin");
                let bin_path = path.with_file_name(&bin_name);
                atomic_write(&bin_path, &bin)?;
                doc["buffers"][0]["uri"] = json!(bin_name);
            }
            let js = serde_json::to_vec_pretty(&doc).map_err(|e| Error::msg(e.to_string()))?;
            atomic_write(path, &js)
        }
        _ => Err(Error::msg(format!("unknown output extension '{ext}'; valid: glb, gltf"))),
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!(
        "{}.tmp-hcsmith",
        path.extension().and_then(|e| e.to_str()).unwrap_or("out")
    ));
    std::fs::write(&tmp, bytes).map_err(|e| Error::msg(format!("cannot write {}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, path).map_err(|e| Error::msg(format!("cannot rename to {}: {e}", path.display())))
}
