//! `.svg` import: a port of io_curve_svg (Blender 5.2, `scripts/addons_core/io_curve_svg/import_svg.py`)
//! and of the Blender evaluation of the curves that it makes. Lane M4b-B owns this file.
//!
//! Blender makes one curve object for each `path`, `rect`, `circle`, `ellipse`, `line`, `polyline` and
//! `polygon` element (`use` copies a `defs`/`symbol` element again). hcsmith has no curve objects, so each
//! curve becomes the mesh of `Object.to_mesh()` on the evaluated curve:
//! - A filled curve (`dimensions='2D'`, `fill_mode='BOTH'`) becomes the triangles of the fill, with the
//!   `SVGMat` material of the fill colour.
//! - Other curves become wire edges (glTF mode 1, LINES) through the evaluated points.
//!
//! The curve evaluation is the Blender one: vector handles (`calchandleNurb_intern`, HD_VECT), then
//! `curve_to_displist` with `BKE_curve_forward_diff_bezier` and the default resolution 12.
//! The fill is the Blender one too: SVG curves keep the DNA default `fill_solver = 'SWEEP_LINE'`, so
//! `displist_fill_scanfill` (`BLI_scanfill`, ported in `scanfill.rs`) makes the triangles.
//! The SVG matrices use the 32-bit float rules of `mathutils` (see the matrix section). Positions are Blender Z-up,
//! then written as glTF Y-up: (x, y, z) -> (x, z, -y).

pub mod colors;
pub mod scanfill;
pub mod xml;

use crate::formats::{self, Format};
use crate::mesh::{Attribute, MeshData};
use crate::ops::Registry;
use crate::scene::Scene;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::path::Path;

type R<T> = std::result::Result<T, String>;

/// `Curve.resolution_u` default (DNA `resolu = 12`).
pub const RESOLUTION: usize = 12;

// ---------------------------------------------------------------------------------------------
// svg_util.py

/// `svg_util.units`. A unit that is not in the table is an error (a `KeyError` in Blender).
fn unit_scale(u: &str) -> R<f64> {
    Ok(match u {
        "" | "px" | "em" | "ex" | "INVALID" => 1.0,
        "in" => 90.0,
        "mm" => 90.0 / 25.4,
        "cm" => 90.0 / 2.54,
        "pt" => 1.25,
        "pc" => 15.0,
        _ => return Err(format!("svg: unknown unit {u:?}")),
    })
}

pub fn srgb_to_linearrgb(c: f64) -> f64 {
    if c < 0.04045 {
        if c < 0.0 {
            0.0
        } else {
            c * (1.0 / 12.92)
        }
    } else {
        ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

fn check_points_equal(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

fn digits(b: &[u8], mut j: usize) -> usize {
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
    }
    j
}

fn exponent(b: &[u8], j: usize) -> usize {
    if j < b.len() && (b[j] == b'e' || b[j] == b'E') {
        let mut k = j + 1;
        if k < b.len() && (b[k] == b'-' || b[k] == b'+') {
            k += 1;
        }
        let e = digits(b, k);
        if e > k {
            return e;
        }
    }
    j
}

/// `match_number_optional_parts` at `i`: `(-?\d+(\.\d*)?([eE][-+]?\d+)?)|(-?\.\d+([eE][-+]?\d+)?)`. The end.
fn match_number(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i;
    if j < b.len() && b[j] == b'-' {
        j += 1;
    }
    let d = digits(b, j);
    if d > j {
        let mut j = d;
        if j < b.len() && b[j] == b'.' {
            j = digits(b, j + 1);
        }
        return Some(exponent(b, j));
    }
    if j < b.len() && b[j] == b'.' {
        let d = digits(b, j + 1);
        if d > j + 1 {
            return Some(exponent(b, d));
        }
    }
    None
}

/// `svg_util.read_float`: the number text and the index after it.
fn read_float(text: &str, start: usize) -> R<(String, usize)> {
    let b = text.as_bytes();
    let mut i = start;
    while i < b.len() && (is_space(b[i]) || b[i] == b',') {
        i += 1;
    }
    if i == b.len() {
        return Ok(("0".into(), i));
    }
    match match_number(b, i) {
        Some(e) => Ok((text[i..e].to_string(), e)),
        None => {
            let mut e = (i + 10).min(b.len());
            while !text.is_char_boundary(e) {
                e -= 1;
            }
            Err(format!("svg: Invalid float value near {}", &text[i..e]))
        }
    }
}

fn py_float(s: &str) -> R<f64> {
    s.trim().parse::<f64>().map_err(|_| format!("svg: could not convert string to float: {s:?}"))
}

/// `SVGParseCoord` / `svg_util.parse_coord`.
fn parse_coord(coord: &str, size: f64) -> R<f64> {
    let (tok, last) = read_float(coord, 0)?;
    let val = py_float(&tok)?;
    let unit = coord[last..].trim();
    if unit == "%" {
        return Ok(size / 100.0 * val);
    }
    Ok(val * unit_scale(unit)?)
}

/// `svg_util.parse_array_of_floats`: numbers, and 0 for each empty item between commas.
pub fn parse_array_of_floats(text: &str) -> Vec<f64> {
    let b = text.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut p = 0;
    let mut empty_done_at = usize::MAX;
    while p < n {
        let allow_empty = empty_done_at != p;
        let mut m: Option<(usize, f64)> = None;
        if let Some(e) = match_number(b, p) {
            m = Some((e, text[p..e].parse::<f64>().unwrap_or(0.0)));
        } else if p == 0 {
            // ^\s*(?=,)
            let mut k = 0;
            while k < n && is_space(b[k]) {
                k += 1;
            }
            if k < n && b[k] == b',' && (k > 0 || allow_empty) {
                m = Some((k, 0.0));
            }
        }
        if m.is_none() && b[p] == b',' {
            let mut k = p + 1;
            while k < n && is_space(b[k]) {
                k += 1;
            }
            if k == n || b[k] == b',' {
                // ,\s*(?=,)   or   ,\s*$
                m = Some((k, 0.0));
            }
        }
        match m {
            Some((e, v)) => {
                out.push(v);
                if e == p {
                    empty_done_at = p;
                } else {
                    p = e;
                }
            }
            None => p += 1,
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Matrices (mathutils.Matrix, row-major: `m @ v`). mathutils keeps 32-bit floats; a product of two matrices
// (or of a matrix and a vector) adds the 32-bit products in a 64-bit sum (`Matrix_matmul`,
// `column_vector_multiplication`). The port does the same, because `Matrix.Scale(f, 4, axis)` computes
// `1 + (f - 1) * a * a` in 32-bit float: for the SVG px scale (2.8e-4) this changes the scale by about 1e-4.

type M4 = [[f32; 4]; 4];

fn ident() -> M4 {
    let mut m = [[0.0; 4]; 4];
    for (i, r) in m.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    m
}
fn mm(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut dot = 0.0f64;
            for k in 0..4 {
                dot += (a[i][k] * b[k][j]) as f64;
            }
            r[i][j] = dot as f32;
        }
    }
    r
}
/// `Matrix.Translation(Vector((x, y, 0.0)))`.
fn translation(x: f64, y: f64) -> M4 {
    let mut m = ident();
    m[0][3] = x as f32;
    m[1][3] = y as f32;
    m
}
/// `Matrix.Scale(f, 4, Vector((1, 0, 0)))` (axis 0) or `Vector((0, 1, 0))` (axis 1): `1 + (f - 1) * 1` in float.
fn scale_axis(f: f64, axis: usize) -> M4 {
    let mut m = ident();
    let f = f as f32;
    m[axis][axis] = 1.0f32 + (f - 1.0f32) * (1.0f32 * 1.0f32);
    m
}
fn from3(r: [[f64; 3]; 3]) -> M4 {
    let mut m = ident();
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j] as f32;
        }
    }
    m
}
/// `Matrix.Rotation(angle, 4, Vector((0, 0, 1)))`: `angle_wrap_rad` and `axis_angle_normalized_to_mat3` in float.
fn rotation_z(angle: f64) -> M4 {
    let pi = std::f32::consts::PI;
    let a = angle as f32 + pi;
    let mut md = a % (pi * 2.0);
    if md < 0.0 {
        md += pi * 2.0;
    }
    let a = md - pi;
    let (s, c) = (a.sin(), a.cos());
    let ico = 1.0f32 - c;
    let mut m = ident();
    // nor = (0, 0, 1): n_00 = n_11 = n_01 = 0, nsi = (0, 0, s)
    m[0][0] = 0.0 * ico + c;
    m[1][0] = 0.0 * ico + s;
    m[0][1] = 0.0 * ico - s;
    m[1][1] = 0.0 * ico + c;
    m[2][2] = 1.0 * ico + c;
    m
}

/// `SVGTransforms`: one transform function.
fn transform_fn(func: &str, params: &[&str]) -> R<M4> {
    let p = |i: usize| -> R<f64> { params.get(i).ok_or_else(|| format!("svg: {func}(): too few values")).and_then(|s| py_float(s)) };
    Ok(match func {
        "translate" => {
            let tx = p(0)?;
            let ty = if params.len() > 1 { p(1)? } else { 0.0 };
            translation(tx, ty)
        }
        "matrix" => {
            let (a, b, c, d, e, f) = (p(0)?, p(1)?, p(2)?, p(3)?, p(4)?, p(5)?);
            let v = |x: f64| x as f32;
            [[v(a), v(c), 0.0, v(e)], [v(b), v(d), 0.0, v(f)], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        }
        "scale" => {
            let sx = p(0)?;
            let sy = if params.len() > 1 { p(1)? } else { sx };
            mm(&mm(&ident(), &scale_axis(sx, 0)), &scale_axis(sy, 1))
        }
        "skewY" => {
            let ang = p(0)? * PI / 180.0;
            from3([[1.0, 0.0, 0.0], [ang.tan(), 1.0, 0.0], [0.0, 0.0, 1.0]])
        }
        "skewX" => {
            let ang = p(0)? * PI / 180.0;
            from3([[1.0, ang.tan(), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        }
        "rotate" => {
            let ang = p(0)? * PI / 180.0;
            let (mut cx, mut cy) = (0.0, 0.0);
            if params.len() >= 3 {
                cx = p(1)?;
                cy = p(2)?;
            }
            let tm = translation(cx, cy);
            let mut inv = tm;
            inv[0][3] = -inv[0][3];
            inv[1][3] = -inv[1][3];
            mm(&mm(&tm, &rotation_z(ang)), &inv)
        }
        _ => return Err(format!("svg: Unknown transform function: {func}")),
    })
}

/// `SVGParseTransform`: the matches of `\s*([A-z]+)\s*\((.*?)\)`, in order.
fn parse_transform(t: &str) -> R<M4> {
    let b = t.as_bytes();
    let n = b.len();
    let mut m = ident();
    let mut p = 0;
    while p < n {
        let mut j = p;
        while j < n && is_space(b[j]) {
            j += 1;
        }
        let ns = j;
        while j < n && (b'A'..=b'z').contains(&b[j]) {
            j += 1;
        }
        let ne = j;
        while j < n && is_space(b[j]) {
            j += 1;
        }
        if ne > ns && j < n && b[j] == b'(' {
            if let Some(k) = t[j + 1..].find(|c| c == ')' || c == '\n') {
                if b[j + 1 + k] == b')' {
                    let func = &t[ns..ne];
                    let params = t[j + 1..j + 1 + k].replace(',', " ");
                    let params: Vec<&str> = params.split_whitespace().collect();
                    m = mm(&m, &transform_fn(func, &params)?);
                    p = j + 1 + k + 1;
                    continue;
                }
            }
        }
        p += 1;
        while p < n && !t.is_char_boundary(p) {
            p += 1;
        }
    }
    Ok(m)
}

fn rgb_match(color: &str) -> Option<(f64, f64, f64)> {
    // ^\s*rgb\s*\(\s*(\d+)\s*,\s*(\d+)\s*,(\d+)\s*\)\s*$
    let b = color.as_bytes();
    let n = b.len();
    let ws = |mut j: usize| {
        while j < n && is_space(b[j]) {
            j += 1;
        }
        j
    };
    let lit = |j: usize, s: &[u8]| if b[j.min(n)..].starts_with(s) { Some(j + s.len()) } else { None };
    let num = |j: usize| {
        let e = digits(b, j);
        if e > j {
            Some((e, color[j..e].parse::<f64>().ok()?))
        } else {
            None
        }
    };
    let j = lit(ws(0), b"rgb")?;
    let j = lit(ws(j), b"(")?;
    let (j, r) = num(ws(j))?;
    let j = lit(ws(j), b",")?;
    let (j, g) = num(ws(j))?;
    let j = lit(ws(j), b",")?;
    let (j, bl) = num(j)?;
    let j = lit(ws(j), b")")?;
    if ws(j) == n {
        Some((r, g, bl))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// SVGPathData / SVGPathParser

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Cmd(u8),
    Num(String),
}

/// `SVGPathData.__init__`.
fn tokenize(d: &str) -> R<Vec<Tok>> {
    let b = d.as_bytes();
    let n = b.len();
    let mut toks = Vec::new();
    let mut cur = 0u8;
    let mut arg_index: Option<i64> = None;
    let mut i = 0;
    while i < n {
        let c = b[i];
        if c == b' ' || c == b',' || c == b'\t' {
        } else if b"mlhvcsqtaz".contains(&c.to_ascii_lowercase()) {
            toks.push(Tok::Cmd(c));
            cur = c;
            arg_index = Some(1);
        } else if c == b'-' || c == b'.' || c.is_ascii_digit() {
            let ai = arg_index.ok_or("svg: path data starts with a number, not a command")?;
            let (tok, last) = if cur.to_ascii_lowercase() == b'a' && (ai % 7 == 4 || ai % 7 == 5) {
                ((c as char).to_string(), i + 1)
            } else {
                read_float(d, i)?
            };
            arg_index = Some(ai + 1);
            toks.push(Tok::Num(tok));
            i = last - 1;
        }
        i += 1;
    }
    Ok(toks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleType {
    Vector,
    Free,
}
use HandleType::{Free, Vector};

type P2 = (f64, f64);

#[derive(Clone, Debug)]
struct PPoint {
    x: f64,
    y: f64,
    hl: Option<P2>,
    hlt: HandleType,
    hr: Option<P2>,
    hrt: HandleType,
}

#[derive(Clone, Debug, Default)]
struct PSpline {
    points: Vec<PPoint>,
    closed: bool,
}

struct PathParser {
    toks: Vec<Tok>,
    idx: usize,
    point: Option<P2>,
    handle: Option<P2>,
    splines: Vec<PSpline>,
    spline: Option<usize>,
    use_fill: bool,
}

fn flip_handle(x: f64, y: f64, x1: f64, y1: f64) -> P2 {
    (x + (x - x1), y + (y - y1))
}

impl PathParser {
    fn new(d: &str, use_fill: bool) -> R<PathParser> {
        Ok(PathParser { toks: tokenize(d)?, idx: 0, point: None, handle: None, splines: vec![], spline: None, use_fill })
    }
    fn eof(&self) -> bool {
        self.idx >= self.toks.len()
    }
    /// `cur is not None and not cur.isalpha()`.
    fn cur_is_arg(&self) -> bool {
        matches!(self.toks.get(self.idx), Some(Tok::Num(_)))
    }
    fn next_coord(&mut self) -> R<f64> {
        let t = self.toks.get(self.idx).cloned();
        self.idx += 1;
        match t {
            Some(Tok::Num(s)) => py_float(&s),
            Some(Tok::Cmd(c)) => Err(format!("svg: path: could not convert string to float: '{}'", c as char)),
            None => Err("svg: path data ends inside a command".into()),
        }
    }
    fn pt(&self) -> R<P2> {
        self.point.ok_or_else(|| "svg: path: a drawing command comes before the first moveto".to_string())
    }
    fn coord_pair(&mut self, relative: bool, point: Option<P2>) -> R<P2> {
        let mut x = self.next_coord()?;
        let mut y = self.next_coord()?;
        if let (true, Some(p)) = (relative, point) {
            x += p.0;
            y += p.1;
        }
        Ok((x, y))
    }

    fn append_point(&mut self, x: f64, y: f64, mut hl: Option<P2>, mut hlt: HandleType, hr: Option<P2>, hrt: HandleType) {
        let si = match self.spline {
            Some(s) => s,
            None => {
                self.splines.push(PSpline::default());
                self.spline = Some(self.splines.len() - 1);
                self.splines.len() - 1
            }
        };
        let close_now = self.eof() || matches!(self.toks.get(self.idx), Some(Tok::Cmd(b'm' | b'M')));
        let sp = &mut self.splines[si];
        if !sp.points.is_empty() {
            let first = &mut sp.points[0];
            if check_points_equal((first.x, first.y), (x, y)) {
                if hl.is_some() {
                    first.hl = hl;
                    first.hlt = Free;
                }
                if hlt != Vector {
                    first.hlt = hlt;
                }
                if close_now {
                    sp.closed = true;
                }
                return;
            }
            let last = sp.points.last_mut().unwrap();
            if last.hrt == Vector && hlt == Free {
                last.hr = Some((last.x, last.y));
                last.hrt = Free;
            }
            if last.hrt == Free && hlt == Vector {
                hl = Some((x, y));
                hlt = Free;
            }
        }
        sp.points.push(PPoint { x, y, hl, hlt, hr, hrt });
    }

    fn update_handle(&mut self, handle: Option<P2>, ht: Option<HandleType>) -> R<()> {
        let si = self.spline.ok_or("svg: path: no spline for the handle")?;
        let p = self.splines[si].points.last_mut().ok_or("svg: path: empty spline")?;
        if let Some(t) = ht {
            p.hrt = t;
        }
        if let Some(h) = handle {
            p.hr = Some(h);
        }
        Ok(())
    }

    fn move_to(&mut self, code: u8) -> R<()> {
        let rel = code.is_ascii_lowercase();
        let (x, y) = self.coord_pair(rel, self.point)?;
        self.spline = None;
        self.point = Some((x, y));
        while self.cur_is_arg() {
            let (x, y) = self.coord_pair(rel, self.point)?;
            if self.spline.is_none() {
                let p = self.pt()?;
                self.append_point(p.0, p.1, None, Vector, None, Vector);
            }
            self.append_point(x, y, None, Vector, None, Vector);
            self.point = Some((x, y));
        }
        self.handle = None;
        Ok(())
    }

    fn line_to(&mut self, code: u8) -> R<()> {
        let c = code.to_ascii_lowercase();
        while self.cur_is_arg() {
            let (mut x, mut y);
            if c == b'l' {
                (x, y) = self.coord_pair(code == b'l', self.point)?;
            } else if c == b'h' {
                x = self.next_coord()?;
                y = self.pt()?.1;
            } else {
                x = self.pt()?.0;
                y = self.next_coord()?;
            }
            if code == b'h' {
                x += self.pt()?.0;
            } else if code == b'v' {
                y += self.pt()?.1;
            }
            if self.spline.is_none() {
                let p = self.pt()?;
                self.append_point(p.0, p.1, None, Vector, None, Vector);
            }
            self.append_point(x, y, None, Vector, None, Vector);
            self.point = Some((x, y));
        }
        self.handle = None;
        Ok(())
    }

    fn curve_cs(&mut self, code: u8) -> R<()> {
        let c = code.to_ascii_lowercase();
        let rel = code.is_ascii_lowercase();
        while self.cur_is_arg() {
            let (x1, y1);
            let (x2, y2);
            if c == b'c' {
                (x1, y1) = self.coord_pair(rel, self.point)?;
                (x2, y2) = self.coord_pair(rel, self.point)?;
            } else {
                (x1, y1) = match self.handle {
                    Some(h) => {
                        let p = self.pt()?;
                        flip_handle(p.0, p.1, h.0, h.1)
                    }
                    None => self.pt()?,
                };
                (x2, y2) = self.coord_pair(rel, self.point)?;
            }
            let (x, y) = self.coord_pair(rel, self.point)?;
            if self.spline.is_none() {
                let p = self.pt()?;
                self.append_point(p.0, p.1, Some(p), Free, Some((x1, y1)), Free);
            } else {
                self.update_handle(Some((x1, y1)), Some(Free))?;
            }
            self.append_point(x, y, Some((x2, y2)), Free, Some((x, y)), Free);
            self.point = Some((x, y));
            self.handle = Some((x2, y2));
        }
        Ok(())
    }

    fn curve_qt(&mut self, code: u8) -> R<()> {
        let c = code.to_ascii_lowercase();
        let rel = code.is_ascii_lowercase();
        while self.cur_is_arg() {
            let (x1, y1) = if c == b'q' {
                self.coord_pair(rel, self.point)?
            } else {
                match self.handle {
                    Some(h) => {
                        let p = self.pt()?;
                        flip_handle(p.0, p.1, h.0, h.1)
                    }
                    None => self.pt()?,
                }
            };
            let (x, y) = self.coord_pair(rel, self.point)?;
            let p = self.pt()?;
            if !check_points_equal((x, y), p) {
                if self.spline.is_none() {
                    self.append_point(p.0, p.1, Some(p), Free, Some(p), Free);
                }
                self.append_point(x, y, Some((x1, y1)), Free, Some((x, y)), Free);
            }
            self.point = Some((x, y));
            self.handle = Some((x1, y1));
        }
        Ok(())
    }

    /// `_calcArc`, with its `px = px / rx**2` line (rpx stays 0) kept as in Blender.
    #[allow(clippy::too_many_arguments)]
    fn calc_arc(&mut self, rx: f64, ry: f64, ang: f64, fa: f64, fs: f64, x: f64, y: f64) -> R<()> {
        let (cpx, cpy) = self.pt()?;
        let mut rx = rx.abs();
        let mut ry = ry.abs();
        let _px = ((ang.cos() * (cpx - x) + ang.sin() * (cpy - y)) * 0.5).abs().powf(2.0);
        let py = ((ang.cos() * (cpy - y) - ang.sin() * (cpx - x)) * 0.5).abs().powf(2.0);
        let rpx = 0.0;
        let mut rpy = 0.0;
        if ry.abs() > 0.0 {
            rpy = py / ry.powf(2.0);
        }
        let mut pl = rpx + rpy;
        if pl > 1.0 {
            pl = pl.powf(0.5);
            rx *= pl;
            ry *= pl;
        }
        let (mut carx, mut sarx, mut cary, mut sary) = (0.0, 0.0, 0.0, 0.0);
        if rx.abs() > 0.0 {
            carx = ang.cos() / rx;
            sarx = ang.sin() / rx;
        }
        if ry.abs() > 0.0 {
            cary = ang.cos() / ry;
            sary = ang.sin() / ry;
        }
        let x0 = carx * cpx + sarx * cpy;
        let y0 = -sary * cpx + cary * cpy;
        let x1 = carx * x + sarx * y;
        let y1 = -sary * x + cary * y;
        let d = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0);
        let mut sq = if d.abs() > 0.0 { 1.0 / d - 0.25 } else { -0.25 };
        if sq < 0.0 {
            sq = 0.0;
        }
        let mut sf = sq.powf(0.5);
        if fs == fa {
            sf = -sf;
        }
        let xc = 0.5 * (x0 + x1) - sf * (y1 - y0);
        let yc = 0.5 * (y0 + y1) + sf * (x1 - x0);
        let ang_0 = (y0 - yc).atan2(x0 - xc);
        let ang_1 = (y1 - yc).atan2(x1 - xc);
        let mut ang_arc = ang_1 - ang_0;
        if ang_arc < 0.0 && fs == 1.0 {
            ang_arc += 2.0 * PI;
        } else if ang_arc > 0.0 && fs == 0.0 {
            ang_arc -= 2.0 * PI;
        }
        let n_segs = (ang_arc * 2.0 / (PI * 0.5 + 0.001)).abs().ceil() as i64;
        if self.spline.is_none() {
            self.append_point(cpx, cpy, Some((cpx, cpy)), Free, Some((cpx, cpy)), Free);
        }
        let (sa, ca) = ang.sin_cos();
        for i in 0..n_segs {
            let ang0 = ang_0 + i as f64 * ang_arc / n_segs as f64;
            let ang1 = ang_0 + (i + 1) as f64 * ang_arc / n_segs as f64;
            let ang_demi = 0.25 * (ang1 - ang0);
            let t = 2.66666 * ang_demi.sin() * ang_demi.sin() / (ang_demi * 2.0).sin();
            let x1 = xc + ang0.cos() - t * ang0.sin();
            let y1 = yc + ang0.sin() + t * ang0.cos();
            let x2 = xc + ang1.cos();
            let y2 = yc + ang1.sin();
            let x3 = x2 + t * ang1.sin();
            let y3 = y2 - t * ang1.cos();
            let coord1 = ((ca * rx) * x1 + (-sa * ry) * y1, (sa * rx) * x1 + (ca * ry) * y1);
            let coord2 = ((ca * rx) * x3 + (-sa * ry) * y3, (sa * rx) * x3 + (ca * ry) * y3);
            let coord3 = ((ca * rx) * x2 + (-sa * ry) * y2, (sa * rx) * x2 + (ca * ry) * y2);
            self.update_handle(Some(coord1), Some(Free))?;
            self.append_point(coord3.0, coord3.1, Some(coord2), Free, Some(coord3), Free);
        }
        Ok(())
    }

    fn arc_to(&mut self, code: u8) -> R<()> {
        let rel = code.is_ascii_lowercase();
        while self.cur_is_arg() {
            let rx = self.next_coord()?;
            let ry = self.next_coord()?;
            let ang = self.next_coord()? / 180.0 * PI;
            let fa = self.next_coord()?;
            let fs = self.next_coord()?;
            let (x, y) = self.coord_pair(rel, self.point)?;
            self.calc_arc(rx, ry, ang, fa, fs, x, y)?;
            self.point = Some((x, y));
            self.handle = None;
        }
        Ok(())
    }

    fn close(&mut self) {
        if let Some(si) = self.spline {
            self.splines[si].closed = true;
            let cv = &self.splines[si].points[0];
            self.point = Some((cv.x, cv.y));
        }
    }

    fn close_implicitly(&mut self) {
        if let Some(si) = self.spline {
            self.splines[si].closed = true;
        }
    }

    fn parse(&mut self) -> R<()> {
        let mut closed = false;
        while !self.eof() {
            let code = self.toks[self.idx].clone();
            self.idx += 1;
            let c = match code {
                Tok::Cmd(c) => c,
                Tok::Num(s) => return Err(format!("svg: Unknown path command: {s}")),
            };
            closed = c == b'Z' || c == b'z';
            if (c == b'M' || c == b'm') && self.use_fill && !closed {
                self.close_implicitly();
            }
            match c.to_ascii_lowercase() {
                b'm' => self.move_to(c)?,
                b'l' | b'h' | b'v' => self.line_to(c)?,
                b'c' | b's' => self.curve_cs(c)?,
                b'q' | b't' => self.curve_qt(c)?,
                b'a' => self.arc_to(c)?,
                _ => self.close(),
            }
        }
        if self.use_fill && !closed {
            self.close_implicitly();
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Curves (the Blender data that the importer makes)

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BezPoint {
    pub co: [f32; 3],
    pub hl: [f32; 3],
    pub hr: [f32; 3],
    pub h1: HandleType,
    pub h2: HandleType,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spline {
    pub cyclic: bool,
    pub points: Vec<BezPoint>,
}

#[derive(Clone, Debug, Default)]
pub struct CurveObject {
    pub name: String,
    /// `dimensions = '2D'` and `fill_mode = 'BOTH'`.
    pub fill: bool,
    /// The material slot: `Some(None)` is an empty slot (an unknown fill colour).
    pub slot: Option<Option<usize>>,
    pub splines: Vec<Spline>,
}

#[derive(Clone, Debug)]
pub struct SvgMaterial {
    pub name: String,
    /// The key of the material cache: the colour text ("ff0000", "red", "rgb(1,2,3)").
    pub key: String,
    /// Linear (or sRGB if `do_colormanage` is off) diffuse colour.
    pub color: [f32; 3],
}

/// The result of the importer: the curves and the materials, in creation order.
#[derive(Clone, Debug, Default)]
pub struct SvgCurves {
    pub objects: Vec<CurveObject>,
    pub materials: Vec<SvgMaterial>,
}

// ---------------------------------------------------------------------------------------------
// SVGGeometry classes

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Styles {
    use_fill: Option<bool>,
    fill: Option<usize>,
}

#[derive(Clone, Debug)]
enum Kind {
    Loader,
    Svg,
    Defs,
    Symbol,
    G,
    Path(Vec<PSpline>),
    Use,
    Rect([String; 4], (String, String)),
    Ellipse([String; 4]),
    Line([String; 4]),
    Poly(Vec<P2>, bool),
}

#[derive(Clone, Debug)]
struct Geom {
    node: Option<usize>,
    kind: Kind,
    children: Vec<usize>,
    styles: Styles,
    creating: bool,
}

/// Blender ID names: "Curve", "Curve.001", ... (the lowest free number).
#[derive(Default)]
struct Names(HashSet<String>);

impl Names {
    fn unique(&mut self, base: &str) -> String {
        if !self.0.contains(base) {
            self.0.insert(base.to_string());
            return base.to_string();
        }
        let stem = match base.rsplit_once('.') {
            Some((s, n)) if !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) => s,
            _ => base,
        };
        let mut i = 1;
        loop {
            let n = format!("{stem}.{i:03}");
            if !self.0.contains(&n) {
                self.0.insert(n.clone());
                return n;
            }
            i += 1;
        }
    }
    fn rename(&mut self, old: &str, new: &str) -> String {
        if old == new {
            return old.to_string();
        }
        self.0.remove(old);
        self.unique(new)
    }
}

struct Ctx<'a> {
    doc: &'a xml::Doc,
    defines: HashMap<String, usize>,
    rects: Vec<P2>,
    matrix_stack: Vec<M4>,
    matrix: M4,
    materials: HashMap<String, usize>,
    styles: Vec<Option<Styles>>,
    do_colormanage: bool,
    geoms: Vec<Geom>,
    out: SvgCurves,
    object_names: Names,
    material_names: Names,
}

impl<'a> Ctx<'a> {
    fn attr(&self, e: Option<usize>, name: &str) -> &'a str {
        match e {
            Some(e) => self.doc.attr(e, name),
            None => "",
        }
    }
    fn rect(&self) -> P2 {
        *self.rects.last().unwrap()
    }
    fn style(&self) -> Option<Styles> {
        *self.styles.last().unwrap()
    }
    fn push_rect(&mut self, r: P2) {
        self.rects.push(r);
    }
    fn pop_rect(&mut self) {
        self.rects.pop();
    }
    fn push_matrix(&mut self, m: &M4) {
        self.matrix_stack.push(self.matrix);
        self.matrix = mm(&self.matrix, m);
    }
    fn pop_matrix(&mut self) {
        self.matrix = self.matrix_stack.pop().unwrap();
    }
    fn transform_coord(&self, p: P2) -> [f32; 3] {
        let m = &self.matrix;
        let v = [p.0 as f32, p.1 as f32, 0.0f32, 1.0f32];
        let r = |i: usize| {
            let mut dot = 0.0f64;
            for k in 0..4 {
                dot += (m[i][k] * v[k]) as f64;
            }
            dot as f32
        };
        [r(0), r(1), r(2)]
    }

    /// `SVGGetMaterial`.
    fn get_material(&mut self, color: &str) -> R<Option<usize>> {
        let mut color = color.to_string();
        let diff: (f64, f64, f64);
        if let Some(c) = color.strip_prefix('#') {
            let mut c: Vec<char> = c.chars().collect();
            if c.len() == 3 {
                c = vec![c[0], c[0], c[1], c[1], c[2], c[2]];
            }
            color = c.iter().collect();
            let h = |a: usize, b: usize| -> R<f64> {
                let s: String = c[a.min(c.len())..b.min(c.len())].iter().collect();
                i64::from_str_radix(s.trim(), 16).map(|v| v as f64).map_err(|_| format!("svg: invalid literal for int() with base 16: {s:?}"))
            };
            diff = (h(0, 2)?, h(2, 4)?, h(4, 6)?);
        } else if let Some((_, c)) = colors::SVG_COLORS.iter().find(|(n, _)| *n == color) {
            diff = (c.0 as f64, c.1 as f64, c.2 as f64);
        } else if let Some(c) = rgb_match(&color) {
            diff = c;
        } else {
            return Ok(None);
        }
        let mut d = [diff.0 / 255.0, diff.1 / 255.0, diff.2 / 255.0];
        if self.do_colormanage {
            for v in d.iter_mut() {
                *v = srgb_to_linearrgb(*v);
            }
        }
        if let Some(&i) = self.materials.get(&color) {
            return Ok(Some(i));
        }
        let name = self.material_names.unique("SVGMat");
        self.out.materials.push(SvgMaterial { name, key: color.clone(), color: [d[0] as f32, d[1] as f32, d[2] as f32] });
        let i = self.out.materials.len() - 1;
        self.materials.insert(color, i);
        Ok(Some(i))
    }

    /// `SVGParseStyles`.
    fn parse_styles(&mut self, e: usize) -> R<Styles> {
        let mut st = Styles::default();
        let style = self.doc.attr(e, "style");
        if !style.is_empty() {
            for elem in style.split(';') {
                let s: Vec<&str> = elem.split(':').collect();
                if s.len() != 2 {
                    continue;
                }
                let name = s[0].trim().to_lowercase();
                let val = s[1].trim();
                if name == "fill" {
                    let val = val.to_lowercase();
                    if val == "none" {
                        st.use_fill = Some(false);
                    } else {
                        st.use_fill = Some(true);
                        st.fill = self.get_material(&val)?;
                    }
                }
            }
            if st.use_fill.is_none() {
                st.use_fill = Some(true);
                st.fill = self.get_material("#000")?;
            }
            return Ok(st);
        }
        let fill = self.doc.attr(e, "fill");
        if !fill.is_empty() {
            let fill = fill.to_lowercase();
            if fill == "none" {
                st.use_fill = Some(false);
            } else {
                st.use_fill = Some(true);
                st.fill = self.get_material(&fill)?;
            }
        }
        if st.use_fill.is_none() {
            if let Some(cs) = self.style() {
                st = cs;
            }
        }
        if st.use_fill.is_none() {
            st.use_fill = Some(true);
            st.fill = self.get_material("#000")?;
        }
        Ok(st)
    }

    /// `SVGRectFromNode`.
    fn rect_from_node(&self, e: Option<usize>) -> R<P2> {
        let (mut w, mut h) = self.rect();
        let vb = self.attr(e, "viewBox");
        if !vb.is_empty() {
            let v = vb.replace(',', " ");
            let v: Vec<&str> = v.split_whitespace().collect();
            if v.len() < 4 {
                return Err("svg: viewBox needs 4 values".into());
            }
            w = parse_coord(v[2], w)?;
            h = parse_coord(v[3], h)?;
        } else {
            let a = self.attr(e, "width");
            if !a.is_empty() {
                w = parse_coord(a, w)?;
            }
            let a = self.attr(e, "height");
            if !a.is_empty() {
                h = parse_coord(a, h)?;
            }
        }
        Ok((w, h))
    }

    /// `SVGMatrixFromNode`.
    fn matrix_from_node(&self, e: Option<usize>) -> R<M4> {
        let Some(ei) = e else { return Ok(ident()) };
        let tag = self.doc.elems[ei].name.to_lowercase();
        let tags = ["svg:svg", "svg:use", "svg:symbol"];
        if !tags.contains(&tag.as_str()) && !tags.contains(&format!("svg:{tag}").as_str()) {
            return Ok(ident());
        }
        let rect = self.rect();
        let has_user_coordinate = self.rects.len() > 1;
        let a_or = |name: &str, size: f64, d: f64| -> R<f64> {
            let a = self.attr(e, name);
            if a.is_empty() {
                Ok(d)
            } else {
                parse_coord(a, size)
            }
        };
        let x = a_or("x", rect.0, 0.0)?;
        let y = a_or("y", rect.1, 0.0)?;
        let mut w = a_or("width", rect.0, rect.0)?;
        let mut h = a_or("height", rect.1, rect.1)?;
        let mut m = translation(x, y);
        if has_user_coordinate && rect.0 != 0.0 && rect.1 != 0.0 {
            m = mm(&m, &scale_axis(w / rect.0, 0));
            m = mm(&m, &scale_axis(h / rect.1, 1));
        }
        let vb = self.attr(e, "viewBox");
        if !vb.is_empty() {
            let v = vb.replace(',', " ");
            let v: Vec<&str> = v.split_whitespace().collect();
            if v.len() < 4 {
                return Err("svg: viewBox needs 4 values".into());
            }
            let vx = parse_coord(v[0], w)?;
            let vy = parse_coord(v[1], h)?;
            let vw = parse_coord(v[2], w)?;
            let vh = parse_coord(v[3], h)?;
            if vw == 0.0 || vh == 0.0 {
                return Ok(m);
            }
            let scale;
            if has_user_coordinate || (w != 0.0 && h != 0.0) {
                scale = (w / vw).min(h / vh);
            } else {
                scale = 1.0;
                w = vw;
                h = vh;
            }
            let tx = (w - vw * scale) / 2.0;
            let ty = (h - vh * scale) / 2.0;
            m = mm(&m, &translation(tx, ty));
            m = mm(&m, &translation(-vx, -vy));
            m = mm(&m, &scale_axis(scale, 0));
            m = mm(&m, &scale_axis(scale, 1));
        }
        Ok(m)
    }

    // -- parse

    /// `parseAbstractNode`.
    fn parse_node(&mut self, e: usize) -> R<Option<usize>> {
        let mut name = self.doc.elems[e].name.to_lowercase();
        if let Some(n) = name.strip_prefix("svg:") {
            name = n.to_string();
        }
        let kind = match name.as_str() {
            "svg" => Kind::Svg,
            "path" => Kind::Path(vec![]),
            "defs" => Kind::Defs,
            "symbol" => Kind::Symbol,
            "use" => Kind::Use,
            "rect" => Kind::Rect(Default::default(), Default::default()),
            "ellipse" | "circle" => Kind::Ellipse(Default::default()),
            "line" => Kind::Line(Default::default()),
            "polyline" => Kind::Poly(vec![], false),
            "polygon" => Kind::Poly(vec![], true),
            "g" => Kind::G,
            _ => return Ok(None),
        };
        let g = self.new_geom(Some(e), kind);
        self.parse_geom(g, &name)?;
        Ok(Some(g))
    }

    /// `SVGGeometry.__init__`: register the id and the class.
    fn new_geom(&mut self, node: Option<usize>, kind: Kind) -> usize {
        self.geoms.push(Geom { node, kind, children: vec![], styles: Styles::default(), creating: false });
        let g = self.geoms.len() - 1;
        if node.is_some() {
            let id = self.attr(node, "id");
            if !id.is_empty() {
                self.defines.entry(format!("#{id}")).or_insert(g);
            }
            let class = self.attr(node, "class");
            if !class.is_empty() {
                self.defines.entry(class.to_string()).or_insert(g);
            }
        }
        g
    }

    fn parse_geom(&mut self, g: usize, tag: &str) -> R<()> {
        let node = self.geoms[g].node;
        let e = node.unwrap_or(usize::MAX);
        match self.geoms[g].kind.clone() {
            Kind::Loader | Kind::Svg | Kind::Defs | Kind::Symbol | Kind::G => {
                if node.is_some() {
                    self.geoms[g].styles = self.parse_styles(e)?;
                }
                self.styles.push(Some(self.geoms[g].styles));
                let kids: Vec<usize> = match node {
                    Some(e) => self.doc.elems[e].children.clone(),
                    None => self.doc.roots.clone(),
                };
                for k in kids {
                    if let Some(c) = self.parse_node(k)? {
                        self.geoms[g].children.push(c);
                    }
                }
                self.styles.pop();
            }
            Kind::Path(_) => {
                let d = self.doc.attr(e, "d");
                let st = self.parse_styles(e)?;
                self.geoms[g].styles = st;
                let mut pp = PathParser::new(d, st.use_fill == Some(true))?;
                pp.parse()?;
                self.geoms[g].kind = Kind::Path(pp.splines);
            }
            Kind::Use => {}
            Kind::Rect(..) => {
                self.geoms[g].styles = self.parse_styles(e)?;
                let a = |n: &str| {
                    let v = self.doc.attr(e, n);
                    if v.is_empty() { "0".to_string() } else { v.to_string() }
                };
                let rect = [a("x"), a("y"), a("width"), a("height")];
                let radius = (self.doc.attr(e, "rx").to_string(), self.doc.attr(e, "ry").to_string());
                self.geoms[g].kind = Kind::Rect(rect, radius);
            }
            Kind::Ellipse(_) => {
                self.geoms[g].styles = self.parse_styles(e)?;
                let a = |n: &str| {
                    let v = self.doc.attr(e, n);
                    if v.is_empty() { "0".to_string() } else { v.to_string() }
                };
                let v = if tag == "circle" { [a("cx"), a("cy"), a("r"), a("r")] } else { [a("cx"), a("cy"), a("rx"), a("ry")] };
                self.geoms[g].kind = Kind::Ellipse(v);
            }
            Kind::Line(_) => {
                let a = |n: &str| {
                    let v = self.doc.attr(e, n);
                    if v.is_empty() { "0".to_string() } else { v.to_string() }
                };
                self.geoms[g].kind = Kind::Line([a("x1"), a("y1"), a("x2"), a("y2")]);
            }
            Kind::Poly(_, closed) => {
                self.geoms[g].styles = self.parse_styles(e)?;
                let v = parse_array_of_floats(self.doc.attr(e, "points"));
                let pts: Vec<P2> = v.chunks_exact(2).map(|c| (c[0], c[1])).collect();
                self.geoms[g].kind = Kind::Poly(pts, closed);
            }
        }
        Ok(())
    }

    // -- create

    /// `createGeom` (with the DEFS and SYMBOL overrides).
    fn create_geom(&mut self, g: usize, instancing: bool) -> R<()> {
        match self.geoms[g].kind {
            Kind::Defs => return Ok(()),
            Kind::Symbol if !instancing => return Ok(()),
            _ => {}
        }
        if self.geoms[g].creating {
            return Ok(());
        }
        self.geoms[g].creating = true;
        let matrix = match self.geoms[g].kind {
            Kind::Loader => None,
            _ => {
                let t = self.attr(self.geoms[g].node, "transform");
                if t.is_empty() {
                    None
                } else {
                    Some(parse_transform(t)?)
                }
            }
        };
        if let Some(m) = &matrix {
            self.push_matrix(m);
        }
        let r = self.do_create(g, instancing);
        if matrix.is_some() {
            self.pop_matrix();
        }
        self.geoms[g].creating = false;
        r
    }

    fn create_children(&mut self, g: usize, instancing: bool) -> R<()> {
        for c in self.geoms[g].children.clone() {
            self.create_geom(c, instancing)?;
        }
        Ok(())
    }

    fn new_object(&mut self, node: Option<usize>, st: Option<Styles>) -> CurveObject {
        let mut name = self.object_names.unique("Curve");
        let id = self.attr(node, "id");
        if !id.is_empty() {
            name = self.object_names.rename(&name, id);
        }
        let mut ob = CurveObject { name, ..Default::default() };
        if let Some(st) = st {
            if st.use_fill == Some(true) {
                ob.fill = true;
                ob.slot = Some(st.fill);
            }
        }
        ob
    }

    fn do_create(&mut self, g: usize, instancing: bool) -> R<()> {
        let node = self.geoms[g].node;
        let styles = self.geoms[g].styles;
        match self.geoms[g].kind.clone() {
            Kind::Loader | Kind::G | Kind::Defs => self.create_children(g, instancing),
            Kind::Symbol => {
                let m = self.matrix_from_node(node)?;
                self.push_matrix(&m);
                let r = self.create_children(g, false);
                self.pop_matrix();
                r
            }
            Kind::Svg => {
                let rect = self.rect_from_node(node)?;
                let mut matrix = self.matrix_from_node(node)?;
                let mut unit = String::new();
                let raw_height = self.attr(node, "height");
                if !raw_height.is_empty() {
                    let (_tok, last) = read_float(raw_height, 0)?;
                    unit = raw_height[last..].trim().to_string();
                }
                let vb_attr = self.attr(node, "viewBox");
                let viewbox = if vb_attr.is_empty() { vec![] } else { parse_array_of_floats(vb_attr) };
                if viewbox.len() == 4 && ["cm", "mm", "in", "pt", "pc"].contains(&unit.as_str()) {
                    // scene.unit_settings.scale_length = 1.0
                    let unitscale = unit_scale(&unit)? / 90.0 * 1000.0 / 39.3701 / 1.0;
                    matrix = mm(&matrix, &scale_axis(unitscale, 0));
                    matrix = mm(&matrix, &scale_axis(unitscale, 1));
                }
                if !vb_attr.is_empty() {
                    if viewbox.len() < 4 {
                        return Err("svg: viewBox needs 4 values".into());
                    }
                    matrix = mm(&matrix, &translation(0.0, -viewbox[1] - viewbox[3]));
                }
                self.push_matrix(&matrix);
                self.push_rect(rect);
                let r = self.create_children(g, false);
                self.pop_rect();
                self.pop_matrix();
                r
            }
            Kind::Use => {
                let href = self.attr(node, "xlink:href");
                if let Some(&geom) = self.defines.get(href) {
                    let rect = self.rect_from_node(node)?;
                    self.push_rect(rect);
                    let m = self.matrix_from_node(node)?;
                    self.push_matrix(&m);
                    let r = self.create_geom(geom, true);
                    self.pop_matrix();
                    self.pop_rect();
                    r?;
                }
                Ok(())
            }
            Kind::Path(mut splines) => {
                let mut ob = self.new_object(node, Some(styles));
                for sp in splines.iter_mut() {
                    if sp.closed && sp.points.len() >= 2 {
                        let n = sp.points.len();
                        if sp.points[0].hlt == Free && sp.points[n - 1].hrt == Vector {
                            let l = &mut sp.points[n - 1];
                            l.hrt = Free;
                            l.hr = Some((l.x, l.y));
                        }
                        if sp.points[n - 1].hrt == Free && sp.points[0].hlt == Vector {
                            let f = &mut sp.points[0];
                            f.hlt = Free;
                            f.hl = Some((f.x, f.y));
                        }
                    }
                    let mut act: Option<Spline> = None;
                    for p in &sp.points {
                        let co = self.transform_coord((p.x, p.y));
                        let a = act.get_or_insert_with(|| Spline { cyclic: sp.closed, points: vec![] });
                        let mut b = BezPoint { co, hl: co, hr: co, h1: p.hlt, h2: p.hrt };
                        if let Some(h) = p.hl {
                            b.hl = self.transform_coord(h);
                        }
                        if let Some(h) = p.hr {
                            b.hr = self.transform_coord(h);
                        }
                        a.points.push(b);
                    }
                    if let Some(a) = act {
                        ob.splines.push(a);
                    }
                }
                // The importer changes the parsed splines (the handle fix above): keep the change.
                self.geoms[g].kind = Kind::Path(splines);
                self.out.objects.push(ob);
                Ok(())
            }
            Kind::Rect(rs, radius) => {
                let crect = self.rect();
                let mut rect = [0.0; 4];
                for i in 0..4 {
                    rect[i] = parse_coord(&rs[i], if i % 2 == 0 { crect.0 } else { crect.1 })?;
                }
                let (mut rx, mut ry) = (0.0f64, 0.0f64);
                if !radius.0.is_empty() && !radius.1.is_empty() {
                    rx = parse_coord(&radius.0, rect[0])?.min(rect[2] / 2.0);
                    ry = parse_coord(&radius.1, rect[1])?.min(rect[3] / 2.0);
                } else if !radius.0.is_empty() {
                    rx = parse_coord(&radius.0, rect[0])?.min(rect[2] / 2.0);
                    ry = rx.min(rect[3] / 2.0);
                    rx = rx.min(ry);
                    ry = rx;
                } else if !radius.1.is_empty() {
                    ry = parse_coord(&radius.1, rect[1])?.min(rect[3] / 2.0);
                    rx = ry.min(rect[2] / 2.0);
                    rx = rx.min(ry);
                    ry = rx;
                }
                let mut ob = self.new_object(node, Some(styles));
                let (x, y, w, h) = (rect[0], rect[1], rect[2], rect[3]);
                let rounded = rx != 0.0 || ry != 0.0;
                let coords: Vec<(P2, Option<P2>)> = if rounded {
                    vec![
                        ((x + rx, y), None),
                        ((x + w - rx, y), Some((x + w, y))),
                        ((x + w, y + ry), None),
                        ((x + w, y + h - ry), Some((x + w, y + h))),
                        ((x + w - rx, y + h), None),
                        ((x + rx, y + h), Some((x, y + h))),
                        ((x, y + h - ry), None),
                        ((x, y + ry), Some((x, y))),
                    ]
                } else {
                    vec![((x, y), None), ((x + w, y), None), ((x + w, y + h), None), ((x, y + h), None)]
                };
                let mut sp = Spline { cyclic: true, points: vec![] };
                for (c, hnd) in coords {
                    let handle = hnd.map(|h| self.transform_coord(h));
                    let co = self.transform_coord(c);
                    let mut b = BezPoint { co, hl: co, hr: co, h1: Vector, h2: Vector };
                    if rounded {
                        if let Some(hh) = handle {
                            b.h1 = Vector;
                            b.h2 = Free;
                            b.hr = hh;
                        } else {
                            b.h1 = Free;
                            b.h2 = Vector;
                            b.hl = co;
                        }
                    }
                    sp.points.push(b);
                }
                ob.splines.push(sp);
                self.out.objects.push(ob);
                Ok(())
            }
            Kind::Ellipse(v) => {
                let crect = self.rect();
                let cx = parse_coord(&v[0], crect.0)?;
                let cy = parse_coord(&v[1], crect.1)?;
                let rx = parse_coord(&v[2], crect.0)?;
                let ry = parse_coord(&v[3], crect.1)?;
                if rx == 0.0 || ry == 0.0 {
                    return Ok(());
                }
                let mut ob = self.new_object(node, Some(styles));
                let coords = [
                    ((cx - rx, cy), (cx - rx, cy + ry * 0.552), (cx - rx, cy - ry * 0.552)),
                    ((cx, cy - ry), (cx - rx * 0.552, cy - ry), (cx + rx * 0.552, cy - ry)),
                    ((cx + rx, cy), (cx + rx, cy - ry * 0.552), (cx + rx, cy + ry * 0.552)),
                    ((cx, cy + ry), (cx + rx * 0.552, cy + ry), (cx - rx * 0.552, cy + ry)),
                ];
                let mut sp = Spline { cyclic: true, points: vec![] };
                for (c, l, r) in coords {
                    let co = self.transform_coord(c);
                    let hl = self.transform_coord(l);
                    let hr = self.transform_coord(r);
                    sp.points.push(BezPoint { co, hl, hr, h1: Free, h2: Free });
                }
                ob.splines.push(sp);
                self.out.objects.push(ob);
                Ok(())
            }
            Kind::Line(v) => {
                let crect = self.rect();
                let x1 = parse_coord(&v[0], crect.0)?;
                let y1 = parse_coord(&v[1], crect.1)?;
                let x2 = parse_coord(&v[2], crect.0)?;
                let y2 = parse_coord(&v[3], crect.1)?;
                let mut ob = self.new_object(node, None);
                let mut sp = Spline { cyclic: true, points: vec![] };
                for c in [(x1, y1), (x2, y2)] {
                    let co = self.transform_coord(c);
                    sp.points.push(BezPoint { co, hl: co, hr: co, h1: Vector, h2: Vector });
                }
                ob.splines.push(sp);
                self.out.objects.push(ob);
                Ok(())
            }
            Kind::Poly(pts, closed) => {
                let st = if closed { Some(styles) } else { None };
                let mut ob = self.new_object(node, st);
                let mut sp = Spline { cyclic: closed, points: vec![] };
                for &c in &pts {
                    let co = self.transform_coord(c);
                    sp.points.push(BezPoint { co, hl: co, hr: co, h1: Vector, h2: Vector });
                }
                if !sp.points.is_empty() {
                    ob.splines.push(sp);
                }
                self.out.objects.push(ob);
                Ok(())
            }
        }
    }
}

/// `load_svg`: read an SVG document into curves, like `bpy.ops.import_curve.svg`.
pub fn load_svg_curves(text: &str, do_colormanage: bool) -> R<SvgCurves> {
    let doc = xml::parse(text).map_err(|e| format!("svg: Unable to parse XML, ExpatError:{e}"))?;
    // Loader matrix: Scale(1/90*0.3048/12) on X, Scale(-1/90*0.3048/12) on Y.
    let m = mm(&mm(&ident(), &scale_axis(1.0 / 90.0 * 0.3048 / 12.0, 0)), &scale_axis(-1.0 / 90.0 * 0.3048 / 12.0, 1));
    let mut ctx = Ctx {
        doc: &doc,
        defines: HashMap::new(),
        rects: vec![(0.0, 0.0)],
        matrix_stack: vec![],
        matrix: m,
        materials: HashMap::new(),
        styles: vec![None],
        do_colormanage,
        geoms: vec![],
        out: SvgCurves::default(),
        object_names: Names::default(),
        material_names: Names::default(),
    };
    let loader = ctx.new_geom(None, Kind::Loader);
    ctx.parse_geom(loader, "")?;
    ctx.create_geom(loader, false)?;
    Ok(ctx.out)
}

// ---------------------------------------------------------------------------------------------
// Curve evaluation (blenkernel curve.cc, displist.cc)

fn madd(a: [f32; 3], b: [f32; 3], f: f32) -> [f32; 3] {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `BKE_nurb_handles_calc` for FREE and VECTOR handles (`calchandlesNurb_intern`).
pub fn calc_handles(sp: &mut Spline) {
    let n = sp.points.len();
    if n < 2 {
        return;
    }
    for i in 0..n {
        let prev = if i > 0 { Some(i - 1) } else if sp.cyclic { Some(n - 1) } else { None };
        let next = if i + 1 < n { Some(i + 1) } else if sp.cyclic { Some(0) } else { None };
        let b = sp.points[i];
        if b.h1 == Free && b.h2 == Free {
            continue;
        }
        let p2 = b.co;
        let p1 = match prev {
            Some(k) => sp.points[k].co,
            None => {
                let p3 = sp.points[next.unwrap()].co;
                [2.0 * p2[0] - p3[0], 2.0 * p2[1] - p3[1], 2.0 * p2[2] - p3[2]]
            }
        };
        let p3 = match next {
            Some(k) => sp.points[k].co,
            None => [2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1], 2.0 * p2[2] - p1[2]],
        };
        let dvec_a = sub(p2, p1);
        let dvec_b = sub(p3, p2);
        let b = &mut sp.points[i];
        if b.h1 == Vector {
            b.hl = madd(p2, dvec_a, -1.0f32 / 3.0f32);
        }
        if b.h2 == Vector {
            b.hr = madd(p2, dvec_b, 1.0f32 / 3.0f32);
        }
    }
}

/// `BKE_curve_forward_diff_bezier` for one coordinate: writes `it + 1` values from `out[0]`, step `stride`.
pub fn forward_diff_bezier(q0: f32, q1: f32, q2: f32, q3: f32, out: &mut [[f32; 3]], j: usize, it: usize) {
    let mut f = it as f32;
    let rt0 = q0;
    let rt1 = 3.0f32 * (q1 - q0) / f;
    f *= f;
    let rt2 = 3.0f32 * (q0 - 2.0f32 * q1 + q2) / f;
    f *= it as f32;
    let rt3 = (q3 - q0 + 3.0f32 * (q1 - q2)) / f;
    let mut q0 = rt0;
    let mut q1 = rt1 + rt2 + rt3;
    let mut q2 = 2.0f32 * rt2 + 6.0f32 * rt3;
    let q3 = 6.0f32 * rt3;
    for o in out.iter_mut().take(it + 1) {
        o[j] = q0;
        q0 += q1;
        q1 += q2;
        q2 += q3;
    }
}

/// One display list of `curve_to_displist`: the samples and `DL_POLY` (true) or `DL_SEGM` (false).
pub fn tessellate(sp: &Spline, resolution: usize) -> Option<(Vec<[f32; 3]>, bool)> {
    let n = sp.points.len();
    if n <= 1 {
        return None;
    }
    let pts = &sp.points;
    let vect = |a: &BezPoint, b: &BezPoint| a.h2 == Vector && b.h1 == Vector;
    let mut samples_len = 0;
    for i in 1..n {
        samples_len += if vect(&pts[i - 1], &pts[i]) { 1 } else { resolution };
    }
    if sp.cyclic {
        samples_len += if vect(&pts[n - 1], &pts[0]) { 1 } else { resolution };
    } else {
        samples_len += 1;
    }
    let use_cyclic_sample = sp.cyclic && samples_len != 2;
    let mut data = vec![[0.0f32; 3]; samples_len + 1];
    let mut k = 0;
    let seg = |a: &BezPoint, b: &BezPoint, k: &mut usize, data: &mut Vec<[f32; 3]>| {
        if vect(a, b) {
            data[*k] = a.co;
            *k += 1;
        } else {
            for j in 0..3 {
                forward_diff_bezier(a.co[j], a.hr[j], b.hl[j], b.co[j], &mut data[*k..], j, resolution);
            }
            *k += resolution;
        }
    };
    for i in 1..n {
        seg(&pts[i - 1], &pts[i], &mut k, &mut data);
    }
    if sp.cyclic {
        seg(&pts[n - 1], &pts[0], &mut k, &mut data);
    } else {
        data[k] = pts[n - 1].co;
    }
    data.truncate(samples_len);
    Some((data, use_cyclic_sample))
}

/// The evaluated mesh of one curve object, in Blender axes: triangles of the fill and wire edges.
#[derive(Clone, Debug, Default)]
pub struct CurveMesh {
    pub tri_verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub wire_verts: Vec<[f32; 3]>,
    pub edges: Vec<[u32; 2]>,
}

/// `BKE_displist_make_curveTypes` + `mesh_nurbs_displist_to_mesh` for one SVG curve object.
pub fn curve_mesh(ob: &CurveObject, resolution: usize) -> CurveMesh {
    let mut out = CurveMesh::default();
    let mut polys: Vec<Vec<[f32; 3]>> = Vec::new();
    for sp in &ob.splines {
        let mut sp = sp.clone();
        calc_handles(&mut sp);
        let Some((v, is_poly)) = tessellate(&sp, resolution) else { continue };
        if is_poly && ob.fill {
            polys.push(v);
            continue;
        }
        let base = out.wire_verts.len() as u32;
        let n = v.len() as u32;
        out.wire_verts.extend_from_slice(&v);
        for b in 1..n {
            out.edges.push([base + b - 1, base + b]);
        }
        if is_poly {
            out.edges.push([base + n - 1, base]);
        }
    }
    if !polys.is_empty() {
        // `displist_fill_scanfill`, then `mesh_nurbs_displist_to_mesh` (corners index[0], index[2], index[1]).
        let (verts, tris) = scanfill::displist_fill_scanfill(&polys);
        out.tri_verts = verts;
        out.tris = tris.iter().map(|t| [t[0], t[2], t[1]]).collect();
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Scene

fn to_gltf(v: &[f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Import an SVG file into a new scene: one mesh object for each curve object of Blender.
pub fn import_svg_scene(text: &str, do_colormanage: bool) -> R<(Scene, Vec<String>)> {
    let curves = load_svg_curves(text, do_colormanage)?;
    let mut scene = Scene::new();
    let mut warnings = Vec::new();
    let mut mat_index = Vec::new();
    for m in &curves.materials {
        let c = m.color;
        mat_index.push(scene.add_material(json!({
            "name": m.name,
            "pbrMetallicRoughness": {"baseColorFactor": [c[0] as f64, c[1] as f64, c[2] as f64, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "extras": {"svg_fill": m.key},
        })));
    }
    for ob in &curves.objects {
        let cm = curve_mesh(ob, RESOLUTION);
        let mut prims = Vec::new();
        if !cm.tris.is_empty() {
            let pos: Vec<f32> = cm.tri_verts.iter().flat_map(|v| to_gltf(v)).collect();
            // Blender: all fill faces of a 2D curve face +Z (the scanfill projection is (0, 0, -1)).
            let nrm: Vec<f32> = cm.tri_verts.iter().flat_map(|_| to_gltf(&[0.0, 0.0, 1.0])).collect();
            let mut md = MeshData { attrs: vec![Attribute::new("POSITION", 3, pos), Attribute::new("NORMAL", 3, nrm)], targets: vec![], indices: cm.tris.iter().flatten().copied().collect(), mode: 4, material: None };
            if let Some(Some(mi)) = ob.slot {
                md.material = Some(mat_index[mi]);
            }
            prims.push(md);
        }
        if !cm.edges.is_empty() {
            let pos: Vec<f32> = cm.wire_verts.iter().flat_map(|v| to_gltf(v)).collect();
            prims.push(MeshData { attrs: vec![Attribute::new("POSITION", 3, pos)], targets: vec![], indices: cm.edges.iter().flatten().copied().collect(), mode: 1, material: None });
        }
        if prims.is_empty() {
            warnings.push(format!("svg: object {:?} has no geometry (Blender makes an empty curve); not added", ob.name));
            continue;
        }
        scene.add_object(&ob.name, &prims).map_err(|e| e.to_string())?;
    }
    Ok((scene, warnings))
}

fn import_svg(path: &Path, options: &Value) -> R<(Scene, Vec<String>)> {
    let mut do_colormanage = true;
    match options {
        Value::Null => {}
        Value::Object(m) => {
            for (k, v) in m {
                match (k.as_str(), v) {
                    ("do_colormanage", Value::Bool(b)) => do_colormanage = *b,
                    _ => return Err(format!("svg import: unknown option {k:?} (options: do_colormanage: bool, default true = Blender with a display device)")),
                }
            }
        }
        _ => return Err("svg import: options must be an object".into()),
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = xml::decode(&bytes).map_err(|e| format!("svg: Unable to parse XML, ExpatError:{e} for file {:?}", path.display().to_string()))?;
    import_svg_scene(&text, do_colormanage)
}

pub fn register(_reg: &mut Registry) {
    formats::register(Format {
        ext: ".svg",
        doc: "SVG import (port of io_curve_svg, Blender 5.2): path, rect, circle, ellipse, line, polyline, polygon, g, svg, \
              defs, symbol, use. A filled shape becomes the triangles of its fill with an SVGMat material; other shapes \
              become wire edges (LINES). 1 SVG px = 1/90 in. Option: do_colormanage (bool, default true).",
        import: Some(import_svg),
        save: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_and_units() {
        assert_eq!(parse_array_of_floats("1,2 3-4.5e1,,.5"), vec![1.0, 2.0, 3.0, -45.0, 0.0, 0.5]);
        assert_eq!(parse_array_of_floats(",1,"), vec![0.0, 1.0, 0.0]);
        assert!((parse_coord("10mm", 0.0).unwrap() - 10.0 * 90.0 / 25.4).abs() < 1e-12);
        assert_eq!(parse_coord("50%", 200.0).unwrap(), 100.0);
        assert!(parse_coord("1zz", 0.0).is_err());
        let t = tokenize("M10-20a5 5 0 1010 10z").unwrap();
        assert_eq!(t[0], Tok::Cmd(b'M'));
        assert_eq!(t[2], Tok::Num("-20".into()));
        // Arc flags without separators: "0 1010 10" -> 0, 1, 0, 10, 10
        assert_eq!(&t[4..11], &[Tok::Num("5".into()), Tok::Num("5".into()), Tok::Num("0".into()), Tok::Num("1".into()), Tok::Num("0".into()), Tok::Num("10".into()), Tok::Num("10".into())]);
    }

    #[test]
    fn filled_square_with_hole_is_even_odd() {
        let s = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
            <path d="M 0 0 L 90 0 L 90 90 L 0 90 Z M 30 30 L 60 30 L 60 60 L 30 60 Z" fill="#ff0000"/>
            <circle cx="10" cy="10" r="5" style="fill:none"/></svg>"##;
        let c = load_svg_curves(s, true).unwrap();
        assert_eq!(c.objects.len(), 2);
        assert_eq!(c.materials.len(), 2, "the svg element makes the black default first");
        assert_eq!(c.materials[1].color, [1.0, 0.0, 0.0]);
        let m = curve_mesh(&c.objects[0], RESOLUTION);
        // The px scale of Blender: `Matrix.Scale` computes 1 + (f - 1) in 32-bit float.
        let f = 1.0 / 90.0 * 0.3048 / 12.0;
        let sx = (1.0f32 + (f as f32 - 1.0f32)) as f64;
        let sy = -(1.0f32 + ((-f) as f32 - 1.0f32)) as f64;
        let px = sx;
        let area: f64 = m
            .tris
            .iter()
            .map(|t| {
                let (a, b, c) = (m.tri_verts[t[0] as usize], m.tri_verts[t[1] as usize], m.tri_verts[t[2] as usize]);
                0.5 * (((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) as f64).abs()
            })
            .sum();
        let want = (90.0 * 90.0 - 30.0 * 30.0) * sx * sy;
        assert!((area - want).abs() < want * 1e-6, "{area} {want}");
        let w = curve_mesh(&c.objects[1], RESOLUTION);
        assert!(w.tris.is_empty());
        assert_eq!(w.wire_verts.len(), 4 * RESOLUTION);
        assert_eq!(w.edges.len(), 4 * RESOLUTION);
        // The circle is centred on (10, 10) px; Y is negated.
        let cx: f32 = w.wire_verts.iter().map(|v| v[0]).sum::<f32>() / w.wire_verts.len() as f32;
        let cy: f32 = w.wire_verts.iter().map(|v| v[1]).sum::<f32>() / w.wire_verts.len() as f32;
        assert!((cx as f64 - 10.0 * px).abs() < 1e-6 && (cy as f64 + 10.0 * sy).abs() < 1e-6);
    }

    #[test]
    fn use_and_transform() {
        let s = r##"<svg xmlns:xlink="http://www.w3.org/1999/xlink"><defs><rect id="r" width="10" height="10"/></defs>
            <use xlink:href="#r" x="20" transform="scale(2)"/><use xlink:href="#r"/></svg>"##;
        let c = load_svg_curves(s, true).unwrap();
        assert_eq!(c.objects.len(), 2);
        assert_eq!(c.objects[0].name, "r");
        assert_eq!(c.objects[1].name, "r.001");
        let px = 1.0f32 + ((1.0 / 90.0 * 0.3048 / 12.0) as f32 - 1.0f32);
        let p = c.objects[0].splines[0].points[0].co;
        assert!((p[0] - 40.0 * px).abs() < 1e-7, "{p:?}");
    }
}
