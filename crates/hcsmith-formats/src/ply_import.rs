//! Port of the Blender 5.2 PLY importer (`source/blender/io/ply/importer`): the read buffer, the
//! header, the ASCII and binary (little and big endian) rows, and `convert_ply_to_mesh`.

use crate::color::srgb_to_linearrgb_simd;
use crate::textparse::{drop_non_whitespace, drop_whitespace, parse_float, parse_int};
use crate::validate::mesh_validate;
use hcsmith_core::topomesh::{AttrDomain, AttrType, ColorLayer, Domain, GenericAttr, TopoMesh, UvLayer};
use std::io::Read;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlyType {
    None,
    Char,
    UChar,
    Short,
    UShort,
    Int,
    UInt,
    Float,
    Double,
}

const TYPE_SIZE: [usize; 9] = [0, 1, 1, 2, 2, 4, 4, 4, 8];
const NORMALIZER: [f32; 9] = [1.0, 127.0, 255.0, 32767.0, 65535.0, i32::MAX as f32, u32::MAX as f32, 1.0, 1.0];

impl PlyType {
    fn idx(self) -> usize {
        self as usize
    }
    fn size(self) -> usize {
        TYPE_SIZE[self.idx()]
    }
    fn from_word(w: &[u8]) -> PlyType {
        match w {
            b"uchar" | b"uint8" => PlyType::UChar,
            b"char" | b"int8" => PlyType::Char,
            b"ushort" | b"uint16" => PlyType::UShort,
            b"short" | b"int16" => PlyType::Short,
            b"uint" | b"uint32" => PlyType::UInt,
            b"int" | b"int32" => PlyType::Int,
            b"float" | b"float32" => PlyType::Float,
            b"double" | b"float64" => PlyType::Double,
            _ => PlyType::None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlyFormat {
    Ascii,
    BinaryLe,
    BinaryBe,
}

#[derive(Clone, Debug)]
pub struct PlyProperty {
    pub name: String,
    pub ty: PlyType,
    /// `PlyType::None`: not a list property.
    pub count_type: PlyType,
}

#[derive(Clone, Debug, Default)]
pub struct PlyElement {
    pub name: String,
    pub count: i32,
    pub properties: Vec<PlyProperty>,
    pub stride: usize,
}

impl PlyElement {
    fn calc_stride(&mut self) {
        self.stride = 0;
        for p in &self.properties {
            if p.count_type != PlyType::None {
                self.stride = 0;
                return;
            }
            self.stride += p.ty.size();
        }
    }
    fn get_index(&self, name: &str) -> i32 {
        self.properties.iter().position(|p| p.name == name).map(|i| i as i32).unwrap_or(-1)
    }
}

/// `PlyReadBuffer` with the same 64 KiB refill logic (empty lines are skipped only at the start
/// of a refill, as in Blender).
struct ReadBuffer {
    file: Option<std::fs::File>,
    buf: Vec<u8>,
    size: usize,
    pos: usize,
    buf_used: usize,
    last_newline: usize,
    at_eof: bool,
    is_binary: bool,
}

impl ReadBuffer {
    fn new(path: &Path, size: usize) -> ReadBuffer {
        ReadBuffer { file: std::fs::File::open(path).ok(), buf: vec![0; size], size, pos: 0, buf_used: 0, last_newline: 0, at_eof: false, is_binary: false }
    }

    fn read_line(&mut self) -> Result<(usize, usize), String> {
        if self.is_binary {
            return Err("PLY read_line should not be used in binary mode".into());
        }
        if self.pos >= self.last_newline {
            self.refill()?;
        }
        let b = self.pos;
        while self.pos < self.last_newline && self.buf[self.pos] != b'\n' {
            self.pos += 1;
        }
        let mut e = self.pos;
        if e > b && self.buf[e - 1] == b'\r' {
            e -= 1;
        }
        if self.pos < self.buf_used && self.buf[self.pos] == b'\n' {
            self.pos += 1;
        }
        Ok((b, e))
    }

    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<bool, String> {
        let mut size = dst.len();
        let mut o = 0;
        while size > 0 {
            if self.pos + size > self.buf_used && !self.refill()? {
                return Ok(false);
            }
            let to_copy = size.min(self.buf_used);
            dst[o..o + to_copy].copy_from_slice(&self.buf[self.pos..self.pos + to_copy]);
            self.pos += to_copy;
            o += to_copy;
            size -= to_copy;
        }
        Ok(true)
    }

    fn refill(&mut self) -> Result<bool, String> {
        if self.file.is_none() || self.at_eof {
            return Ok(false);
        }
        let keep = self.buf_used - self.pos;
        if keep > 0 {
            self.buf.copy_within(self.pos..self.pos + keep, 0);
        }
        let mut read = keep;
        let f = self.file.as_mut().unwrap();
        while read < self.size {
            match f.read(&mut self.buf[read..self.size]) {
                Ok(0) => break,
                Ok(n) => read += n,
                Err(e) => return Err(e.to_string()),
            }
        }
        self.at_eof = read < self.size;
        self.pos = 0;
        self.buf_used = read;
        if !self.is_binary {
            while self.pos < self.buf_used && self.buf[self.pos] == b'\n' {
                self.pos += 1;
            }
            let mut last_nl = self.buf_used;
            if !self.at_eof {
                while last_nl > 0 {
                    last_nl -= 1;
                    if self.buf[last_nl] == b'\n' {
                        break;
                    }
                }
                if self.buf[last_nl] != b'\n' {
                    return Err("PLY text line did not fit into the read buffer".into());
                }
            }
            self.last_newline = last_nl;
        }
        Ok(true)
    }
}

#[derive(Debug)]
pub struct PlyHeader {
    pub elements: Vec<PlyElement>,
    pub format: PlyFormat,
}

fn parse_keyword(s: &[u8], p: &mut usize, e: usize, kw: &[u8]) -> bool {
    if e - *p < kw.len() || &s[*p..*p + kw.len()] != kw {
        return false;
    }
    *p += kw.len();
    true
}

fn parse_word<'a>(s: &'a [u8], p: &mut usize, e: usize) -> &'a [u8] {
    let b = *p;
    while *p < e && s[*p] > b' ' {
        *p += 1;
    }
    &s[b..*p]
}

fn skip_space(s: &[u8], p: &mut usize, e: usize) {
    while *p < e && s[*p] <= b' ' {
        *p += 1;
    }
}

/// `std::stoi`: leading space, sign, digits; an error when there is no digit.
fn stoi(w: &[u8]) -> Result<i32, String> {
    let t = std::str::from_utf8(w).unwrap_or("");
    let t = t.trim_start();
    let n = t.char_indices().take_while(|(i, c)| c.is_ascii_digit() || (*i == 0 && (*c == '-' || *c == '+'))).count();
    t[..n].parse::<i32>().map_err(|_| "stoi".to_string())
}

fn read_header(f: &mut ReadBuffer) -> Result<PlyHeader, String> {
    let (b, e) = f.read_line()?;
    if &f.buf[b..e] != b"ply" {
        return Err("Invalid PLY header.".into());
    }
    let mut elements: Vec<PlyElement> = Vec::new();
    let mut format = PlyFormat::Ascii;
    loop {
        let (mut p, e) = f.read_line()?;
        let s = &f.buf;
        if parse_keyword(s, &mut p, e, b"format") {
            skip_space(s, &mut p, e);
            if parse_keyword(s, &mut p, e, b"ascii") {
                format = PlyFormat::Ascii;
            } else if parse_keyword(s, &mut p, e, b"binary_big_endian") {
                format = PlyFormat::BinaryBe;
            } else if parse_keyword(s, &mut p, e, b"binary_little_endian") {
                format = PlyFormat::BinaryLe;
            }
        } else if parse_keyword(s, &mut p, e, b"element") {
            let mut el = PlyElement::default();
            skip_space(s, &mut p, e);
            el.name = String::from_utf8_lossy(parse_word(s, &mut p, e)).into_owned();
            skip_space(s, &mut p, e);
            el.count = stoi(parse_word(s, &mut p, e))?;
            elements.push(el);
        } else if parse_keyword(s, &mut p, e, b"property") {
            let mut count_type = PlyType::None;
            skip_space(s, &mut p, e);
            if parse_keyword(s, &mut p, e, b"list") {
                skip_space(s, &mut p, e);
                count_type = PlyType::from_word(parse_word(s, &mut p, e));
            }
            skip_space(s, &mut p, e);
            let ty = PlyType::from_word(parse_word(s, &mut p, e));
            skip_space(s, &mut p, e);
            let name = String::from_utf8_lossy(parse_word(s, &mut p, e)).into_owned();
            match elements.last_mut() {
                Some(el) => el.properties.push(PlyProperty { name, ty, count_type }),
                None => return Err("PLY property before element".into()),
            }
        } else if parse_keyword(s, &mut p, e, b"end_header") {
            break;
        } else if p == e || s[p].is_ascii_digit() || s[p] == b'-' {
            return Err("No end_header.".into());
        }
    }
    f.is_binary = format != PlyFormat::Ascii;
    for el in elements.iter_mut() {
        el.calc_stride();
    }
    Ok(PlyHeader { elements, format })
}

/// `PlyData`.
#[derive(Default, Debug)]
pub struct PlyData {
    pub vertices: Vec<[f32; 3]>,
    pub vertex_normals: Vec<[f32; 3]>,
    pub vertex_colors: Vec<[f32; 4]>,
    pub vertex_custom_attr: Vec<(String, Vec<f32>)>,
    pub edges: Vec<(i32, i32)>,
    pub face_vertices: Vec<u32>,
    pub face_sizes: Vec<u32>,
    pub uv_coordinates: Vec<[f32; 2]>,
}

/// Raw value of a binary item as an f64 (the C++ conversions are done by the caller).
#[derive(Clone, Copy)]
enum Raw {
    I(i64),
    F(f32),
    D(f64),
}

impl Raw {
    fn as_f32(self) -> f32 {
        match self {
            Raw::I(v) => v as f32,
            Raw::F(v) => v,
            Raw::D(v) => v as f32,
        }
    }
    /// `T val = ...` with T = uint32_t (integers wrap, floats truncate).
    fn as_u32(self) -> u32 {
        match self {
            Raw::I(v) => v as u32,
            Raw::F(v) => v as i64 as u32,
            Raw::D(v) => v as i64 as u32,
        }
    }
    /// T = int.
    fn as_i32(self) -> i32 {
        match self {
            Raw::I(v) => v as i32,
            Raw::F(v) => v as i32,
            Raw::D(v) => v as i32,
        }
    }
}

/// `get_binary_value` after the optional endian switch. UINT is read as int32 (as in Blender).
fn get_binary(ty: PlyType, b: &[u8], be: bool) -> Raw {
    let mut a = [0u8; 8];
    let n = ty.size();
    a[..n].copy_from_slice(&b[..n]);
    if be {
        a[..n].reverse();
    }
    match ty {
        PlyType::None => Raw::I(0),
        PlyType::Char => Raw::I(a[0] as i8 as i64),
        PlyType::UChar => Raw::I(a[0] as i64),
        PlyType::Short => Raw::I(i16::from_le_bytes([a[0], a[1]]) as i64),
        PlyType::UShort => Raw::I(u16::from_le_bytes([a[0], a[1]]) as i64),
        PlyType::Int | PlyType::UInt => Raw::I(i32::from_le_bytes([a[0], a[1], a[2], a[3]]) as i64),
        PlyType::Float => Raw::F(f32::from_le_bytes([a[0], a[1], a[2], a[3]])),
        PlyType::Double => Raw::D(f64::from_le_bytes(a)),
    }
}

fn ply_parse_float(s: &[u8], p: usize, end: usize, fallback: f32) -> (usize, f32) {
    parse_float(s, p, end, fallback, true, false)
}

fn ply_parse_int(s: &[u8], p: usize, end: usize, fallback: i32) -> (usize, i32) {
    parse_int(s, p, end, fallback, true)
}

fn parse_row_ascii(f: &mut ReadBuffer, vals: &mut [f32]) -> Result<(), String> {
    let (mut p, end) = f.read_line()?;
    if p == end {
        return Err("Could not read row of ASCII property".into());
    }
    let mut i = 0;
    while p < end && i < vals.len() {
        let (q, v) = ply_parse_float(&f.buf, p, end, 0.0);
        vals[i] = v;
        i += 1;
        p = q;
    }
    Ok(())
}

fn parse_row_binary(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement, scratch: &mut [u8], vals: &mut [f32]) -> Result<(), String> {
    if el.stride == 0 {
        return Err("Vertex/Edge element contains list properties, this is not supported".into());
    }
    if !f.read_bytes(scratch)? {
        return Err("Could not read row of binary property".into());
    }
    let be = h.format == PlyFormat::BinaryBe;
    let mut o = 0;
    for (i, p) in el.properties.iter().enumerate() {
        vals[i] = get_binary(p.ty, &scratch[o..], be).as_f32();
        o += p.ty.size();
    }
    Ok(())
}

fn read_row(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement, scratch: &mut [u8], vals: &mut [f32]) -> Result<(), String> {
    if h.format == PlyFormat::Ascii {
        parse_row_ascii(f, vals)
    } else {
        parse_row_binary(f, h, el, scratch, vals)
    }
}

fn load_vertex_element(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement, d: &mut PlyData) -> Result<(), String> {
    let vi = [el.get_index("x"), el.get_index("y"), el.get_index("z")];
    let ci = [el.get_index("red"), el.get_index("green"), el.get_index("blue")];
    let ni = [el.get_index("nx"), el.get_index("ny"), el.get_index("nz")];
    let ui = [el.get_index("s"), el.get_index("t")];
    let ai = el.get_index("alpha");
    let has_vertex = vi.iter().all(|&i| i >= 0);
    let has_color = ci.iter().all(|&i| i >= 0);
    let has_normal = ni.iter().all(|&i| i >= 0);
    let has_uv = ui.iter().all(|&i| i >= 0);
    let has_alpha = ai >= 0;
    if !has_vertex {
        return Err("Vertex positions are not present in the file".into());
    }
    const STD: [&str; 12] = ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "alpha", "s", "t"];
    let count = el.count.max(0) as usize;
    let mut custom = Vec::new();
    for (i, p) in el.properties.iter().enumerate() {
        if STD.contains(&p.name.as_str()) {
            continue;
        }
        custom.push(i);
        d.vertex_custom_attr.push((p.name.clone(), vec![0.0; count]));
    }
    let first_custom = d.vertex_custom_attr.len() - custom.len();
    let mut norm = [1f32; 4];
    if has_color {
        for k in 0..3 {
            norm[k] = NORMALIZER[el.properties[ci[k] as usize].ty.idx()];
        }
    }
    if has_alpha {
        norm[3] = NORMALIZER[el.properties[ai as usize].ty.idx()];
    }
    let mut vals = vec![0f32; el.properties.len()];
    let mut scratch = vec![0u8; if h.format != PlyFormat::Ascii { el.stride } else { 0 }];
    for i in 0..count {
        read_row(f, h, el, &mut scratch, &mut vals)?;
        d.vertices.push([vals[vi[0] as usize], vals[vi[1] as usize], vals[vi[2] as usize]]);
        if has_color {
            let w = if has_alpha { vals[ai as usize] / norm[3] } else { 1.0 };
            d.vertex_colors.push([vals[ci[0] as usize] / norm[0], vals[ci[1] as usize] / norm[1], vals[ci[2] as usize] / norm[2], w]);
        }
        if has_normal {
            d.vertex_normals.push([vals[ni[0] as usize], vals[ni[1] as usize], vals[ni[2] as usize]]);
        }
        if has_uv {
            d.uv_coordinates.push([vals[ui[0] as usize], vals[ui[1] as usize]]);
        }
        for (k, &pi) in custom.iter().enumerate() {
            d.vertex_custom_attr[first_custom + k].1[i] = vals[pi];
        }
    }
    Ok(())
}

fn read_list_count(f: &mut ReadBuffer, p: &PlyProperty, be: bool) -> Result<u32, String> {
    let mut s = [0u8; 8];
    let n = p.count_type.size();
    f.read_bytes(&mut s[..n])?;
    Ok(get_binary(p.count_type, &s, be).as_u32())
}

fn skip_property(f: &mut ReadBuffer, p: &PlyProperty, be: bool) -> Result<(), String> {
    if p.count_type == PlyType::None {
        let mut s = [0u8; 8];
        f.read_bytes(&mut s[..p.ty.size()])?;
    } else {
        let c = read_list_count(f, p, be)?;
        let mut s = vec![0u8; c as usize * p.ty.size()];
        f.read_bytes(&mut s)?;
    }
    Ok(())
}

fn load_face_element(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement, d: &mut PlyData, warnings: &mut Vec<String>) -> Result<(), String> {
    let mut pi = el.get_index("vertex_indices");
    if pi < 0 {
        pi = el.get_index("vertex_index");
    }
    if pi < 0 && el.properties.len() == 1 {
        pi = 0;
    }
    if pi < 0 {
        return Err("Face element does not contain vertex indices property".into());
    }
    let pi = pi as usize;
    let prop = &el.properties[pi];
    if prop.count_type == PlyType::None {
        return Err("Face element vertex indices property must be a list".into());
    }
    if h.format == PlyFormat::Ascii {
        for i in 0..el.count.max(0) {
            let (mut p, end) = f.read_line()?;
            let s = &f.buf;
            let mut count: i32;
            for j in 0..pi {
                p = drop_whitespace(s, p, end);
                if el.properties[j].count_type == PlyType::None {
                    p = drop_non_whitespace(s, p, end);
                } else {
                    (p, count) = ply_parse_int(s, p, end, 0);
                    for _ in 0..count.max(0) {
                        p = drop_whitespace(s, p, end);
                        p = drop_non_whitespace(s, p, end);
                    }
                }
            }
            (p, count) = ply_parse_int(s, p, end, 0);
            if !(1..=255).contains(&count) {
                return Err("Invalid face size, must be between 1 and 255".into());
            }
            if count < 3 {
                warnings.push(format!("PLY Importer: ignoring face {i} ({count} vertices)"));
                continue;
            }
            for _ in 0..count {
                let idx;
                (p, idx) = ply_parse_int(s, p, end, 0);
                d.face_vertices.push(idx as u32);
            }
            d.face_sizes.push(count as u32);
        }
    } else {
        let be = h.format == PlyFormat::BinaryBe;
        for i in 0..el.count.max(0) {
            for j in 0..pi {
                skip_property(f, &el.properties[j], be)?;
            }
            let count = read_list_count(f, prop, be)?;
            if !(1..=255).contains(&count) {
                return Err("Invalid face size, must be between 1 and 255".into());
            }
            let sz = prop.ty.size();
            let mut s = vec![0u8; count as usize * sz];
            f.read_bytes(&mut s)?;
            if count < 3 {
                warnings.push(format!("PLY Importer: ignoring face {i} ({count} vertices)"));
            } else {
                for k in 0..count as usize {
                    d.face_vertices.push(get_binary(prop.ty, &s[k * sz..], be).as_u32());
                }
                d.face_sizes.push(count);
            }
            for j in pi + 1..el.properties.len() {
                skip_property(f, &el.properties[j], be)?;
            }
        }
    }
    Ok(())
}

fn load_tristrips_element(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement, d: &mut PlyData) -> Result<(), String> {
    if el.count != 1 {
        return Err("Tristrips element should contain one row".into());
    }
    if el.properties.len() != 1 {
        return Err("Tristrips element should contain one property".into());
    }
    let prop = &el.properties[0];
    if prop.count_type == PlyType::None {
        return Err("Tristrips element property must be a list".into());
    }
    let mut strip: Vec<i32> = Vec::new();
    if h.format == PlyFormat::Ascii {
        let (p, end) = f.read_line()?;
        let s = &f.buf;
        let (mut p, count) = ply_parse_int(s, p, end, 0);
        for _ in 0..count.max(0) {
            let idx;
            (p, idx) = ply_parse_int(s, p, end, 0);
            strip.push(idx);
        }
    } else {
        let be = h.format == PlyFormat::BinaryBe;
        let count = read_list_count(f, prop, be)?;
        let sz = prop.ty.size();
        let mut s = vec![0u8; count as usize * sz];
        f.read_bytes(&mut s)?;
        for k in 0..count as usize {
            strip.push(get_binary(prop.ty, &s[k * sz..], be).as_i32());
        }
    }
    let mut start = 0usize;
    for i in 0..strip.len() {
        if strip[i] == -1 {
            start = i + 1;
        } else if i - start >= 2 {
            let (mut a, mut b, c) = (strip[i - 2], strip[i - 1], strip[i]);
            if (i - start) & 1 == 1 {
                std::mem::swap(&mut a, &mut b);
            }
            if a != b && a != c && b != c {
                d.face_vertices.extend([a as u32, b as u32, c as u32]);
                d.face_sizes.push(3);
            }
        }
    }
    Ok(())
}

fn load_edge_element(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement, d: &mut PlyData) -> Result<(), String> {
    let p1 = el.get_index("vertex1");
    let p2 = el.get_index("vertex2");
    if p1 < 0 || p2 < 0 {
        return Err("Edge element does not contain vertex1 and vertex2 properties".into());
    }
    let mut vals = vec![0f32; el.properties.len()];
    let mut scratch = vec![0u8; if h.format != PlyFormat::Ascii { el.stride } else { 0 }];
    for _ in 0..el.count.max(0) {
        read_row(f, h, el, &mut scratch, &mut vals)?;
        d.edges.push((vals[p1 as usize] as i32, vals[p2 as usize] as i32));
    }
    Ok(())
}

fn skip_element(f: &mut ReadBuffer, h: &PlyHeader, el: &PlyElement) -> Result<(), String> {
    if h.format == PlyFormat::Ascii {
        for _ in 0..el.count.max(0) {
            f.read_line()?;
        }
    } else {
        let be = h.format == PlyFormat::BinaryBe;
        for _ in 0..el.count.max(0) {
            for p in &el.properties {
                skip_property(f, p, be)?;
            }
        }
    }
    Ok(())
}

fn import_ply_data(f: &mut ReadBuffer, h: &PlyHeader, warnings: &mut Vec<String>) -> Result<PlyData, String> {
    let mut d = PlyData::default();
    let (mut gv, mut gf, mut gt, mut ge) = (false, false, false, false);
    for el in &h.elements {
        match el.name.as_str() {
            "vertex" => {
                load_vertex_element(f, h, el, &mut d)?;
                gv = true;
            }
            "face" => {
                load_face_element(f, h, el, &mut d, warnings)?;
                gf = true;
            }
            "tristrips" => {
                load_tristrips_element(f, h, el, &mut d)?;
                gt = true;
            }
            "edge" => {
                load_edge_element(f, h, el, &mut d)?;
                ge = true;
            }
            _ => skip_element(f, h, el)?,
        }
        if gv && gf && gt && ge {
            break;
        }
    }
    Ok(d)
}

/// `ePLYVertexColorMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorMode {
    None,
    Srgb,
    Linear,
}

#[derive(Clone, Debug)]
pub struct PlyImportOptions {
    pub forward_axis: i32,
    pub up_axis: i32,
    pub global_scale: f32,
    pub merge_verts: bool,
    pub import_colors: ColorMode,
    pub import_attributes: bool,
}

impl Default for PlyImportOptions {
    fn default() -> Self {
        // forward Y (1), up Z (2): the `bpy.ops.wm.ply_import` defaults.
        PlyImportOptions { forward_axis: 1, up_axis: 2, global_scale: 1.0, merge_verts: false, import_colors: ColorMode::Srgb, import_attributes: true }
    }
}

pub struct PlyImport {
    /// The file base name without the extension (object and mesh name).
    pub name: String,
    pub mesh: TopoMesh,
    pub matrix: [[f32; 4]; 4],
    pub warnings: Vec<String>,
}

fn convert_ply_to_mesh(d: &PlyData, opt: &PlyImportOptions, warnings: &mut Vec<String>) -> TopoMesh {
    let mut m = TopoMesh::new("");
    let nv = d.vertices.len();
    m.positions = d.vertices.clone();
    m.edges = d
        .edges
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| {
            let mut fix = |v: i32, k: u32| {
                if v < 0 || v as usize >= nv {
                    warnings.push(format!("Invalid PLY vertex index in edge {i}/{k}: {v}"));
                    0
                } else {
                    v as u32
                }
            };
            let a = fix(a, 1);
            let b = fix(b, 2);
            [a, b]
        })
        .collect();
    let nf = d.face_sizes.len();
    m.face_offsets = Vec::with_capacity(nf + 1);
    m.face_offsets.push(0);
    m.corner_verts = Vec::with_capacity(d.face_vertices.len());
    let mut off = 0usize;
    for (i, &sz) in d.face_sizes.iter().enumerate() {
        for j in 0..sz as usize {
            let v = d.face_vertices[off + j];
            if v as usize >= nv {
                warnings.push(format!("Invalid PLY vertex index in face {i} loop {j}: {v}"));
                m.corner_verts.push(0);
            } else {
                m.corner_verts.push(v);
            }
        }
        off += sz as usize;
        m.face_offsets.push(off as u32);
    }
    // BKE_mesh_new_nomain: zeroed corner edges.
    m.corner_edges = vec![0; m.corner_verts.len()];
    m.material_index = vec![0; nf];
    m.sharp_face = vec![false; nf];
    let mut names: Vec<String> = vec!["position".into()];
    if !d.vertex_colors.is_empty() && opt.import_colors != ColorMode::None {
        let data = if opt.import_colors == ColorMode::Srgb {
            d.vertex_colors.iter().map(|c| [srgb_to_linearrgb_simd(c[0]), srgb_to_linearrgb_simd(c[1]), srgb_to_linearrgb_simd(c[2]), c[3]]).collect()
        } else {
            d.vertex_colors.clone()
        };
        m.color_layers.push(ColorLayer { name: "Col".into(), domain: Domain::Point, data, byte: false });
        names.push("Col".into());
    }
    if !d.uv_coordinates.is_empty() {
        let uv = d.face_vertices.iter().map(|&v| if (v as usize) < d.uv_coordinates.len() { d.uv_coordinates[v as usize] } else { [0.0, 0.0] }).collect();
        m.uv_layers.push(UvLayer { name: "UVMap".into(), data: uv });
        names.push("UVMap".into());
    }
    let mut set_custom_normals = false;
    if !d.vertex_normals.is_empty() {
        if nf > 0 {
            set_custom_normals = true;
        } else if opt.import_attributes {
            let mut a = GenericAttr::new("normal", AttrDomain::Point, AttrType::FloatVector, nv);
            a.data = d.vertex_normals.iter().flat_map(|n| n.iter().map(|x| x.to_bits())).collect();
            m.attrs.push(a);
            names.push("normal".into());
        }
    } else {
        // bke::mesh_smooth_set(mesh, false)
        m.sharp_face = vec![true; nf];
        m.sharp_edge.clear();
    }
    if opt.import_attributes {
        for (name, data) in &d.vertex_custom_attr {
            // `attributes.add` fails for a name that exists.
            if names.iter().any(|n| n == name) {
                warnings.push(format!("PLY Importer: attribute {name:?} exists, not added"));
                continue;
            }
            let mut a = GenericAttr::new(name, AttrDomain::Point, AttrType::Float, nv);
            a.data = data.iter().map(|x| x.to_bits()).collect();
            m.attrs.push(a);
            names.push(name.clone());
        }
    }
    mesh_validate(&mut m, true);
    if set_custom_normals {
        m.set_custom_normals(&d.vertex_normals, true);
    }
    m.mark_builtin_present_from_values();
    m
}

/// `importer_main` for one file.
pub fn import_ply(path: &Path, opt: &PlyImportOptions) -> Result<PlyImport, String> {
    let base = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let name = match base.rfind('.') {
        Some(i) if i > 0 => base[..i].to_string(),
        _ => base.clone(),
    };
    if opt.merge_verts {
        return Err("PLY Importer: merge_verts is not supported (mesh_merge_by_distance_all is not ported)".into());
    }
    let mut f = ReadBuffer::new(path, 64 * 1024);
    if f.file.is_none() {
        return Err(format!("PLY Importer: {name}: cannot open {}", path.display()));
    }
    let h = read_header(&mut f).map_err(|e| format!("PLY Importer: {name}: {e}"))?;
    let mut warnings = Vec::new();
    let d = import_ply_data(&mut f, &h, &mut warnings).map_err(|e| format!("PLY Importer: failed importing {name}: {e}"))?;
    if d.vertices.is_empty() {
        return Err(format!("PLY Importer: file {name} contains no vertices"));
    }
    let mut mesh = convert_ply_to_mesh(&d, opt, &mut warnings);
    mesh.name = name.clone();
    let matrix = crate::axis::import_object_matrix(opt.forward_axis, opt.up_axis, opt.global_scale);
    Ok(PlyImport { name, mesh, matrix, warnings })
}
