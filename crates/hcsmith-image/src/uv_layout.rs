//! `uv_layout` op: port of the bundled add-on io_mesh_uv_layout 1.2.0 (`bpy.ops.uv.export_layout`,
//! export_uv_png.py and export_uv_svg.py of Blender 5.2). Lane M4b-A.
//!
//! The PNG exporter of Blender draws with the GPU into an RGBA8 offscreen buffer and writes it with
//! OpenImageIO. This file draws the same primitives with a software raster:
//!
//! - clear to (0, 0, 0, 0), blend `GPU_BLEND_ALPHA` (gl_state.cc: rgb SRC_ALPHA / ONE_MINUS_SRC_ALPHA,
//!   alpha ONE / ONE_MINUS_SRC_ALPHA), each blend rounds to 8 bits (RGBA8 target);
//! - faces: `FLAT_COLOR` triangles of `tessellate_polygon`, colour (diffuse_color, opacity);
//! - edges: `POLYLINE_UNIFORM_COLOR`, lineWidth 1, lineSmooth 1 (gpu_shader_builtin.cc): each segment
//!   is a quad of half width 1 px (gpu_shader_3D_polyline_vert.glsl) and the fragment alpha is
//!   `clamp(1 - |smoothline|, 0, 1)` (gpu_shader_3D_polyline_frag.glsl), colour black;
//! - the matrix of `get_normalize_uvs_matrix` with the OIIO flip, so the first row is v = 1;
//! - OIIO PNG output de-associates the alpha of the uint8 data (`c = min(255, c * 255 / a)`).
//!
//! Faces come from the mesh in the Blender importer order (`topomesh::from_gltf`), UV map 0 (the
//! active UV map after a glTF import). The fill colour is `Material.diffuse_color` as the glTF
//! importer sets it (`set_viewport_color`): the base colour factor when the material has no base
//! colour texture and the primitive has no vertex colour, else (0.8, 0.8, 0.8).

use hcsmith_core::ops::{Ctx, OpSpec, PType, Registry, opt, req};
use hcsmith_core::scene::Scene;
use hcsmith_core::topomesh::{self, TopoMesh};
use hcsmith_core::{Error, Result};
use serde_json::{Value, json};
use std::sync::Arc;

/// One polygon to draw: UVs (Blender space, v up) and the fill colour.
pub struct Face {
    pub uvs: Vec<[f32; 2]>,
    pub color: [f32; 3],
}

const DEFAULT_COLOR: [f32; 3] = [0.8, 0.8, 0.8];

/// `get_polygon_color` after a glTF import: the diffuse colour of the Blender material of a face.
fn material_color(scene: &Scene, mi: Option<usize>, vertex_color: bool) -> [f32; 3] {
    let Some(mi) = mi else { return DEFAULT_COLOR };
    let Some(m) = scene.materials().get(mi) else { return DEFAULT_COLOR };
    if vertex_color {
        return DEFAULT_COLOR;
    }
    if m.get("extensions").and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness")).is_some() {
        return DEFAULT_COLOR;
    }
    let Some(pbr) = m.get("pbrMetallicRoughness") else { return DEFAULT_COLOR };
    if pbr.get("baseColorTexture").is_some() {
        return DEFAULT_COLOR;
    }
    match pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
        Some(a) if a.len() >= 3 => [0, 1, 2].map(|k| a[k].as_f64().unwrap_or(1.0) as f32),
        _ => [1.0, 1.0, 1.0],
    }
}

/// The faces of one glTF mesh (Blender importer order), or None when it has no UV map.
pub fn mesh_faces(scene: &Scene, mesh: usize) -> Result<Option<Vec<Face>>> {
    let tm: TopoMesh = match scene.source_mesh(mesh) {
        Some(m) => m.clone(),
        None => topomesh::from_gltf(scene, mesh)?.0,
    };
    let Some(uv) = tm.uv_layers.first() else { return Ok(None) };
    // Face -> primitive (for the vertex colour test) when the importer kept every triangle.
    let prims = scene.read_mesh(mesh)?;
    let mut face_prim: Vec<usize> = Vec::new();
    for (pi, p) in prims.iter().enumerate() {
        face_prim.extend(std::iter::repeat_n(pi, p.tri_count()));
    }
    let exact = face_prim.len() == tm.faces_len();
    let mut out = Vec::with_capacity(tm.faces_len());
    for f in 0..tm.faces_len() {
        let slot = tm.material_index.get(f).copied().unwrap_or(0).max(0) as usize;
        let mi = tm.materials.get(slot).copied().flatten();
        let vcol = if exact {
            prims[face_prim[f]].has("COLOR_0")
        } else {
            prims.iter().any(|p| p.material == mi && p.has("COLOR_0"))
        };
        let color = material_color(scene, mi, vcol);
        let uvs = tm.face(f).map(|c| uv.data[c]).collect();
        out.push(Face { uvs, color });
    }
    Ok(Some(out))
}

// ------------------------------------------------------------------------------------------------
// Raster (OpenGL rules: pixel centres, 8-bit sub-pixel snap, top-left fill rule)
// ------------------------------------------------------------------------------------------------

/// RGBA8 framebuffer; row 0 is the first row that `read_color` returns (window y in [0, 1)).
pub struct Fb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 4]>,
}

#[inline]
fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

impl Fb {
    pub fn new(w: usize, h: usize) -> Fb {
        Fb { w, h, px: vec![[0; 4]; w * h] }
    }

    /// `GPU_BLEND_ALPHA` of one fragment.
    #[inline]
    fn blend(&mut self, x: usize, y: usize, c: [f32; 4]) {
        let d = &mut self.px[y * self.w + x];
        let a = c[3];
        let ia = 1.0 - a;
        let k = 1.0f32 / 255.0;
        let r = [c[0] * a + d[0] as f32 * k * ia, c[1] * a + d[1] as f32 * k * ia, c[2] * a + d[2] as f32 * k * ia, a + d[3] as f32 * k * ia];
        *d = r.map(unorm8);
    }

    /// Raster one triangle (window coordinates). `attr` gives a value at each vertex that is
    /// interpolated linearly; `shade` makes the fragment colour from it.
    fn triangle(&mut self, p: [[f32; 2]; 3], attr: [f32; 3], shade: &dyn Fn(f32) -> [f32; 4]) {
        // Sub-pixel snap (8 bits).
        let s = p.map(|q| [(q[0] * 256.0).round() / 256.0, (q[1] * 256.0).round() / 256.0]);
        if s.iter().any(|q| !q[0].is_finite() || !q[1].is_finite()) {
            return;
        }
        let (x0, y0) = (s[0][0] as f64, s[0][1] as f64);
        let (x1, y1) = (s[1][0] as f64, s[1][1] as f64);
        let (x2, y2) = (s[2][0] as f64, s[2][1] as f64);
        let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if area == 0.0 {
            return;
        }
        // Orient counter-clockwise (window y up) for the edge tests.
        let (a, b, c, ab, bb, cb) = if area > 0.0 {
            ((x0, y0), (x1, y1), (x2, y2), attr[0], attr[1], attr[2])
        } else {
            ((x0, y0), (x2, y2), (x1, y1), attr[0], attr[2], attr[1])
        };
        let area = area.abs();
        let lo_x = a.0.min(b.0).min(c.0).floor().max(0.0) as i64;
        let hi_x = (a.0.max(b.0).max(c.0).ceil() as i64).min(self.w as i64 - 1);
        let lo_y = a.1.min(b.1).min(c.1).floor().max(0.0) as i64;
        let hi_y = (a.1.max(b.1).max(c.1).ceil() as i64).min(self.h as i64 - 1);
        if lo_x > hi_x || lo_y > hi_y {
            return;
        }
        // Edge function of (p, q) at r: > 0 inside for a counter-clockwise triangle.
        let edge = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0);
        // Top-left rule in a y-up frame: a "top" edge goes left (dy == 0, dx < 0); a "left" edge goes down.
        let owns = |p: (f64, f64), q: (f64, f64)| {
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            (dy == 0.0 && dx < 0.0) || dy < 0.0
        };
        let (oa, ob, oc) = (owns(b, c), owns(c, a), owns(a, b));
        for y in lo_y..=hi_y {
            let py = y as f64 + 0.5;
            for x in lo_x..=hi_x {
                let px = x as f64 + 0.5;
                let r = (px, py);
                let w0 = edge(b, c, r);
                let w1 = edge(c, a, r);
                let w2 = edge(a, b, r);
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                if (w0 == 0.0 && !oa) || (w1 == 0.0 && !ob) || (w2 == 0.0 && !oc) {
                    continue;
                }
                let v = ((w0 * ab as f64 + w1 * bb as f64 + w2 * cb as f64) / area) as f32;
                let col = shade(v);
                self.blend(x as usize, y as usize, col);
            }
        }
    }
}

/// `draw_image`: fills, then lines. `tile` = (u, v) tile.
pub fn draw(faces: &[Face], w: usize, h: usize, opacity: f32, tile: (i32, i32)) -> Fb {
    let mut fb = Fb::new(w, h);
    // Matrix (export_uv_png.get_normalize_uvs_matrix with OIIO): x_ndc = 2u - 1 - 2 tu,
    // y_ndc = -2v + 1 + 2 tv. Viewport: x_w = (x_ndc + 1) * w / 2.
    let cx = -1.0f32 - (tile.0 as f32 * 2.0);
    let cy = (-1.0f32 - (tile.1 as f32 * 2.0)) * -1.0;
    let (hw, hh) = (w as f32 * 0.5, h as f32 * 0.5);
    let win = |uv: [f32; 2]| -> [f32; 2] {
        let xn = 2.0f32 * uv[0] + cx;
        let yn = -2.0f32 * uv[1] + cy;
        [(xn + 1.0) * hw, (yn + 1.0) * hh]
    };
    // Fills.
    for f in faces {
        let n = f.uvs.len();
        if n < 3 {
            continue;
        }
        let col = [f.color[0], f.color[1], f.color[2], opacity];
        let shade = move |_: f32| col;
        let tris: Vec<[u32; 3]> = if n == 3 { vec![[0, 1, 2]] } else { hcsmith_core::polyfill::polyfill_calc(&f.uvs, 0) };
        for t in tris {
            let p = t.map(|i| win(f.uvs[i as usize]));
            fb.triangle(p, [0.0; 3], &shade);
        }
    }
    // Lines: each segment is two triangles of the strip (p0+n, p0-n, p1+n), (p1-n, p1+n, p0-n).
    let shade = |s: f32| [0.0f32, 0.0, 0.0, (1.0 - s.abs()).clamp(0.0, 1.0)];
    for f in faces {
        let n = f.uvs.len();
        for i in 0..n {
            let p0 = win(f.uvs[i]);
            let p1 = win(f.uvs[(i + 1) % n]);
            let (dx, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
            let l = (dx * dx + dy * dy).sqrt();
            if l == 0.0 || !l.is_finite() {
                continue;
            }
            let (ex, ey) = (dx / l, dy / l);
            let (nx, ny) = (-ey, ex);
            let a = [p0[0] + nx, p0[1] + ny];
            let b = [p0[0] - nx, p0[1] - ny];
            let c = [p1[0] + nx, p1[1] + ny];
            let d = [p1[0] - nx, p1[1] - ny];
            fb.triangle([a, b, c], [1.0, -1.0, 1.0], &shade);
            fb.triangle([d, c, b], [-1.0, 1.0, -1.0], &shade);
        }
    }
    fb
}

/// The alpha de-association of the OIIO PNG output for uint8 data: `c = round(c * 255 / a)`,
/// clamped (measured on the Blender 5.2 export: 89 at alpha 112 gives 203, so it rounds).
pub fn deassociate(px: &mut [[u8; 4]]) {
    for p in px.iter_mut() {
        let a = p[3] as f32;
        if p[3] != 0 {
            for c in 0..3 {
                let f = (p[c] as f32 * 255.0 / a).round();
                p[c] = f.min(255.0) as u8;
            }
        }
    }
}

/// PNG bytes of the layout (RGBA8, first row = v 1).
pub fn png(faces: &[Face], w: usize, h: usize, opacity: f32) -> Result<Vec<u8>> {
    let mut fb = draw(faces, w, h, opacity, (0, 0));
    deassociate(&mut fb.px);
    let data: Vec<u8> = fb.px.iter().flat_map(|p| *p).collect();
    crate::codec::encode_png(w as u32, h as u32, 4, &crate::codec::Samples::U8(data)).map_err(Error::msg)
}

/// Python `round()` (half to even).
fn round_half_even(x: f64) -> f64 {
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { x.round() }
}

/// Python `f"{v:.2g}"`.
fn fmt_g2(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let e = format!("{v:.1e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..2).contains(&exp) {
        let mant = mant.trim_end_matches('0').trim_end_matches('.');
        return format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let dec = (1 - exp).max(0) as usize;
    let s = format!("{v:.dec$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// export_uv_svg.export as a string.
pub fn svg(faces: &[Face], w: usize, h: usize, opacity: f32, desc: &str) -> String {
    let mut s = String::new();
    s.push_str("<?xml version=\"1.0\" standalone=\"no\"?>\n");
    s.push_str("<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \n");
    s.push_str("  \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\">\n");
    s.push_str(&format!("<svg width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\"\n"));
    s.push_str("     xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\">\n");
    let esc = desc.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    s.push_str(&format!("<desc>{esc}</desc>\n"));
    let op = fmt_g2(opacity as f64);
    for f in faces {
        let c = f.color.map(|v| round_half_even(v as f64 * 255.0) as i64);
        s.push_str("<polygon stroke=\"black\" stroke-width=\"1\"");
        s.push_str(&format!(" fill=\"rgb({}, {}, {})\" fill-opacity=\"{op}\"", c[0], c[1], c[2]));
        s.push_str(" points=\"");
        for uv in &f.uvs {
            let x = uv[0] as f64;
            let y = 1.0 - uv[1] as f64;
            s.push_str(&format!("{:.3},{:.3} ", x * w as f64, y * h as f64));
        }
        s.push_str("\" />\n");
    }
    s.push_str("\n</svg>\n");
    s
}

const DOC: &str = "UV0 layout image (Blender uv.export_layout).";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "uv_layout",
        group: "model",
        doc: DOC,
        params: vec![
            req("out", PType::Str, ".png or .svg path"),
            opt("objects", PType::StrList, json!("*"), "objects"),
            opt("size_px", PType::NumOrVec2, json!([1024, 1024]), "n or [w,h]"),
            opt("opacity", PType::Num, json!(0.25), "fill opacity"),
        ],
        run: Arc::new(run),
    });
}

fn run(ctx: &mut Ctx, a: &hcsmith_core::ops::Args) -> Result<Value> {
    let s = a.vec("size_px");
    let (w, h) = (s[0] as i64, s[1] as i64);
    if !(8..=32768).contains(&w) || !(8..=32768).contains(&h) {
        return Err(Error::msg(format!("op 'uv_layout': size_px must be 8..32768, got [{w}, {h}]")));
    }
    let opacity = a.num("opacity");
    if !(0.0..=1.0).contains(&opacity) {
        return Err(Error::msg(format!("op 'uv_layout': opacity must be 0..1, got {opacity}")));
    }
    let mut nodes: Vec<usize> = Vec::new();
    for pat in a.strs("objects") {
        for n in ctx.scene.select_objects(&pat)? {
            if !nodes.contains(&n) {
                nodes.push(n);
            }
        }
    }
    let mut faces = Vec::new();
    let mut used = Vec::new();
    for &n in &nodes {
        let Some(m) = ctx.scene.node_mesh(n) else { continue };
        match mesh_faces(&ctx.scene, m)? {
            Some(f) => {
                faces.extend(f);
                used.push(ctx.scene.node_name(n));
            }
            None => ctx.warn(format!("uv_layout: object '{}' has no UV map", ctx.scene.node_name(n))),
        }
    }
    if used.is_empty() {
        return Err(Error::msg("op 'uv_layout': no selected object has a UV map"));
    }
    let p = ctx.path(&a.str("out"));
    let is_svg = p.extension().map(|e| e.eq_ignore_ascii_case("svg")).unwrap_or(false);
    let is_png = p.extension().map(|e| e.eq_ignore_ascii_case("png")).unwrap_or(false);
    if !is_svg && !is_png {
        return Err(Error::msg(format!("op 'uv_layout': out must end with .png or .svg, got {}", p.display())));
    }
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    if is_svg {
        let src = ctx.scene.source.as_ref().and_then(|s| s.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let desc = format!("{src}, (hcsmith {})", crate::VERSION);
        std::fs::write(&p, svg(&faces, w as usize, h as usize, opacity as f32, &desc))?;
    } else {
        std::fs::write(&p, png(&faces, w as usize, h as usize, opacity as f32)?)?;
    }
    Ok(json!({"path": p.display().to_string(), "objects": used, "faces": faces.len(), "size_px": [w, h]}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g2_format_like_python() {
        assert_eq!(fmt_g2(0.25), "0.25");
        assert_eq!(fmt_g2(1.0), "1");
        assert_eq!(fmt_g2(0.5), "0.5");
        assert_eq!(fmt_g2(0.0), "0");
        assert_eq!(fmt_g2(0.333), "0.33");
    }

    #[test]
    fn layout_draws_edges_and_fill() {
        let faces = vec![Face { uvs: vec![[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]], color: [0.8, 0.8, 0.8] }];
        let fb = draw(&faces, 64, 64, 0.25, (0, 0));
        // Centre: fill only (0.8 * 0.25 = 0.2 -> 51, alpha 64).
        assert_eq!(fb.px[32 * 64 + 32], [51, 51, 51, 64]);
        // Outside: clear.
        assert_eq!(fb.px[2 * 64 + 2], [0, 0, 0, 0]);
        // On the left edge (x = 16): the line is opaque at its centre column pixels.
        let e = fb.px[32 * 64 + 16];
        assert!(e[3] > 64, "edge alpha {e:?}");
    }
}
