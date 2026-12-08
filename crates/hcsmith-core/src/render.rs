//! Headless CPU raster: textured preview PNGs (orthographic, fitted camera) and contact sheets.
//! No window, no GPU, no X/Wayland. `raster_tri` is the reusable triangle rasterizer (a bake crate
//! can use it in UV space).

use crate::scene::{Scene, axes};
use crate::{Error, Result};
use glam::{DMat3, DVec2, DVec3, Vec3, Vec4};
use std::collections::HashMap;
use std::path::Path;

/// Rasterize one triangle in pixel space (pixel centres at +0.5). Calls `f(x, y, bary)` for each
/// covered pixel (top-left fill rule, both windings).
pub fn raster_tri(w: usize, h: usize, p: [DVec2; 3], f: impl FnMut(usize, usize, [f64; 3])) {
    raster_tri_rows(w, 0, h, p, f)
}

/// Like [`raster_tri`], but only rows `y0..y1` (for banded, parallel rasterization).
pub fn raster_tri_rows(w: usize, y0: usize, y1: usize, p: [DVec2; 3], mut f: impl FnMut(usize, usize, [f64; 3])) {
    let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
    if area.abs() < 1e-12 || y1 <= y0 {
        return;
    }
    let lo = p[0].min(p[1]).min(p[2]);
    let hi = p[0].max(p[1]).max(p[2]);
    let x0 = (lo.x.floor().max(0.0)) as i64;
    let ya = (lo.y.floor().max(y0 as f64)) as i64;
    let x1 = (hi.x.ceil().min(w as f64 - 1.0)) as i64;
    let yb = (hi.y.ceil().min(y1 as f64 - 1.0)) as i64;
    let inv = 1.0 / area;
    for y in ya..=yb {
        for x in x0..=x1 {
            let q = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
            let w0 = (p[2] - p[1]).perp_dot(q - p[1]) * inv;
            let w1 = (p[0] - p[2]).perp_dot(q - p[2]) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                f(x as usize, y as usize, [w0, w1, w2]);
            }
        }
    }
}

/// Decoded RGBA8 image with bilinear, repeating lookup (returns linear RGBA when `srgb`).
#[derive(Clone)]
pub struct Texture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 4]>,
}

fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
/// sRGB byte -> linear lookup table.
fn srgb_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_lin(i as f32 / 255.0)))
}

/// Decoded textures by a hash of the encoded bytes (shared by all renders of the process, so a
/// script with several render ops decodes each image once). Holds at most 16 images.
fn decode_cached(bytes: &[u8]) -> Option<std::sync::Arc<Texture>> {
    use std::hash::{Hash, Hasher};
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<(u64, usize), std::sync::Arc<Texture>>>> = std::sync::OnceLock::new();
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hs);
    let key = (hs.finish(), bytes.len());
    let c = CACHE.get_or_init(Default::default);
    if let Some(t) = c.lock().ok()?.get(&key) {
        return Some(t.clone());
    }
    let t = std::sync::Arc::new(Texture::decode(bytes).ok()?);
    if let Ok(mut m) = c.lock() {
        if m.len() >= 16 {
            m.clear();
        }
        m.insert(key, t.clone());
    }
    Some(t)
}

fn lin_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

impl Texture {
    pub fn decode(bytes: &[u8]) -> Result<Texture> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| Error::msg(format!("cannot decode image: {e}")))?
            .to_rgba8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let px = img.pixels().map(|p| p.0).collect();
        Ok(Texture { w, h, px })
    }
    pub fn sample(&self, uv: [f32; 2], srgb: bool) -> Vec4 {
        let u = uv[0] - uv[0].floor();
        let v = uv[1] - uv[1].floor();
        let x = u * self.w as f32 - 0.5;
        let y = v * self.h as f32 - 0.5;
        let (xi, yi) = (x.floor(), y.floor());
        let (fx, fy) = (x - xi, y - yi);
        let lut = srgb_lut();
        let get = |xx: i64, yy: i64| -> Vec4 {
            let xx = xx.rem_euclid(self.w as i64) as usize;
            let yy = yy.rem_euclid(self.h as i64) as usize;
            let p = self.px[yy * self.w + xx];
            if srgb {
                Vec4::new(lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], p[3] as f32 / 255.0)
            } else {
                Vec4::new(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, p[3] as f32 / 255.0)
            }
        };
        let (xi, yi) = (xi as i64, yi as i64);
        let a = get(xi, yi).lerp(get(xi + 1, yi), fx);
        let b = get(xi, yi + 1).lerp(get(xi + 1, yi + 1), fx);
        a.lerp(b, fy)
    }
}

/// Valid view names.
pub const VIEWS: &[&str] = &["iso", "front", "back", "left", "right", "side", "top", "bottom"];

/// Camera basis (right, up, forward = view direction) in Z-up world. "front" looks along +Y (from
/// -Y), "side" = "right" looks along -X (from +X), "top" looks down -Z with +Y up, "iso" looks from
/// (+X, -Y, +Z).
pub fn view_basis(view: &str) -> Result<(DVec3, DVec3, DVec3)> {
    let fwd = match view {
        "front" => DVec3::Y,
        "back" => -DVec3::Y,
        "right" | "side" => -DVec3::X,
        "left" => DVec3::X,
        "top" => -DVec3::Z,
        "bottom" => DVec3::Z,
        "iso" => DVec3::new(-1.0, 1.0, -0.8165).normalize(),
        _ => return Err(Error::msg(format!("bad view '{view}'. Valid: {}", VIEWS.join(", ")))),
    };
    let up_hint = if view == "top" {
        DVec3::Y
    } else if view == "bottom" {
        -DVec3::Y
    } else {
        DVec3::Z
    };
    let right = fwd.cross(up_hint).normalize();
    let up = right.cross(fwd).normalize();
    Ok((right, up, fwd))
}

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub view: String,
    pub width: usize,
    pub height: usize,
    /// "texture" (base colour texture x factor), "solid" (factor only), "normal" (normal colours),
    /// "uv_checker".
    pub shading: String,
    pub objects: String,
    pub background: [f32; 3],
    pub ssaa: usize,
    /// Transparent background (RGBA PNG).
    pub transparent: bool,
    /// Flat light: base colour without shading (for UV and colour checks).
    pub flat: bool,
    /// uv_checker: squares over the 0..1 UV square, and the two colours (linear RGB).
    pub checker_squares: usize,
    pub checker_colors: [[f32; 3]; 2],
    }

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions {
            view: "iso".into(),
            width: 512,
            height: 512,
            shading: "texture".into(),
            objects: "*".into(),
            background: [0.82, 0.84, 0.87],
            ssaa: 2,
            transparent: false,
            flat: false,
            checker_squares: 8,
            checker_colors: [[0.9, 0.9, 0.9], [0.15, 0.15, 0.2]],
            }
    }
}

struct Tri {
    p: [DVec3; 3],
    n: [DVec3; 3],
    uv: [[f32; 2]; 3],
    color: Vec4,
    tex: Option<usize>,
    double_sided: bool,
}

/// Collect world-space Z-up triangles with shading data.
/// Decoded textures by image index (reuse it across renders of the same scene).
#[derive(Default)]
pub struct TexCache {
    pub map: HashMap<usize, usize>,
    pub list: Vec<std::sync::Arc<Texture>>,
}

fn collect(scene: &Scene, objects: &str, cache: &mut TexCache, want_tex: bool) -> Result<Vec<Tri>> {
    let mut out = Vec::new();
    let TexCache { map: tex_map, list: textures } = cache;
    let nodes = if scene.instances().is_empty() {
        vec![]
    } else {
        scene.select_objects(objects)?
    };
    let worlds = scene.world_matrices();
    for node in nodes {
        let world = worlds[node];
        let nm = DMat3::from_mat4(world).inverse().transpose();
        let Some(mesh) = scene.node_mesh(node) else { continue };
        for pi in 0..scene.prim_count(mesh) {
            let md = scene.read_prim(mesh, pi)?;
            if md.mode != 4 {
                continue;
            }
            let (color, tex, ds, uvset) = match md.material {
                Some(mi) => {
                    let m = &scene.materials()[mi];
                    let f = m.get("pbrMetallicRoughness").and_then(|p| p.get("baseColorFactor")).and_then(|v| v.as_array());
                    let c = f
                        .map(|a| {
                            Vec4::new(
                                a[0].as_f64().unwrap_or(1.0) as f32,
                                a[1].as_f64().unwrap_or(1.0) as f32,
                                a[2].as_f64().unwrap_or(1.0) as f32,
                                a[3].as_f64().unwrap_or(1.0) as f32,
                            )
                        })
                        .unwrap_or(Vec4::ONE);
                    let ds = m.get("doubleSided").and_then(|v| v.as_bool()).unwrap_or(false);
                    let mut t = None;
                    let mut uvset = 0;
                    if want_tex {
                        if let Some((img, uv)) = scene.material_image(mi, "baseColorTexture") {
                            uvset = uv;
                            if let Some(&ti) = tex_map.get(&img) {
                                t = Some(ti);
                            } else if let Some(im) = scene.data.images.get(img) {
                                if let Some(tx) = decode_cached(&im.bytes) {
                                    textures.push(tx);
                                    tex_map.insert(img, textures.len() - 1);
                                    t = Some(textures.len() - 1);
                                }
                            }
                        }
                    }
                    (c, t, ds, uvset)
                }
                None => (Vec4::new(0.8, 0.8, 0.8, 1.0), None, false, 0),
            };
            let uva = md.attr(&format!("TEXCOORD_{uvset}"));
            let tex = if uva.is_some() { tex } else { None };
            let nrm = md.attr("NORMAL");
            for f in 0..md.tri_count() {
                let t = md.tri(f);
                let p = t.map(|v| axes::gltf_to_zup(world.transform_point3(md.pos(v).as_dvec3())));
                let fnrm = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                let n = match nrm {
                    Some(a) => t.map(|v| {
                        let n = axes::gltf_to_zup((nm * a.vec3(v).as_dvec3()).normalize_or_zero());
                        if n.length_squared() > 0.0 { n } else { fnrm }
                    }),
                    None => [fnrm; 3],
                };
                let uv = match uva {
                    Some(a) => t.map(|v| [a.row(v)[0], a.row(v)[1]]),
                    None => [[0.0; 2]; 3],
                };
                out.push(Tri {
                    p,
                    n,
                    uv,
                    color,
                    tex,
                    double_sided: ds,
                });
            }
        }
    }
    Ok(out)
}

/// RGB8 image buffer.
pub struct Image8 {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 3]>,
    /// Optional alpha (0 = background); the PNG is RGBA when present.
    pub alpha: Option<Vec<u8>>,
    }

impl Image8 {
    pub fn save_png(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut buf = Vec::with_capacity(self.w * self.h * 4);
        let ct = if let Some(a) = &self.alpha {
            for (p, &al) in self.px.iter().zip(a) {
                buf.extend_from_slice(p);
                buf.push(al);
            }
            image::ColorType::Rgba8
        } else {
            for p in &self.px {
                buf.extend_from_slice(p);
            }
            image::ColorType::Rgb8
        };
        image::save_buffer(path, &buf, self.w as u32, self.h as u32, ct)
            .map_err(|e| Error::msg(format!("cannot write PNG {}: {e}", path.display())))
    }
}

/// Render one view. Returns the image and info (camera, pixel size in metres).
pub fn render(scene: &Scene, o: &RenderOptions) -> Result<(Image8, serde_json::Value)> {
    render_cached(scene, o, &mut TexCache::default())
}

/// Render with a texture cache.
pub fn render_cached(scene: &Scene, o: &RenderOptions, cache: &mut TexCache) -> Result<(Image8, serde_json::Value)> {
    let (right, up, fwd) = view_basis(&o.view)?;
    let valid_shading = ["texture", "solid", "normal", "uv_checker"];
    if !valid_shading.contains(&o.shading.as_str()) {
        return Err(Error::msg(format!("bad shading '{}'. Valid: {}", o.shading, valid_shading.join(", "))));
    }
    let tris = collect(scene, &o.objects, cache, o.shading == "texture")?;
    let textures = &cache.list;
    let ss = o.ssaa.clamp(1, 4);
    let (w, h) = (o.width.max(8) * ss, o.height.max(8) * ss);
    // Fit.
    let mut lo = DVec2::splat(f64::INFINITY);
    let mut hi = DVec2::splat(f64::NEG_INFINITY);
    let mut dlo = f64::INFINITY;
    for t in &tris {
        for p in &t.p {
            let q = DVec2::new(p.dot(right), p.dot(up));
            lo = lo.min(q);
            hi = hi.max(q);
            dlo = dlo.min(p.dot(fwd));
        }
    }
    if tris.is_empty() {
        lo = DVec2::splat(-1.0);
        hi = DVec2::splat(1.0);
    }
    let ext = (hi - lo).max(DVec2::splat(1e-6));
    let scale = ((w as f64) / ext.x).min((h as f64) / ext.y) * 0.9;
    let center = (lo + hi) * 0.5;
    let to_px = |p: DVec3| -> (DVec2, f64) {
        let q = DVec2::new(p.dot(right), p.dot(up)) - center;
        (DVec2::new(w as f64 * 0.5 + q.x * scale, h as f64 * 0.5 - q.y * scale), p.dot(fwd))
    };
    let bg = Vec3::from(o.background);
    // Light: key from upper left of the camera, plus a fill and ambient.
    let key = (-fwd * 0.6 + up * 0.6 - right * 0.4).normalize();
    let fill = (-fwd * 0.5 - up * 0.2 + right * 0.6).normalize();
    // Project once; bin triangles into horizontal bands; raster the bands in parallel.
    let proj: Vec<([DVec2; 3], [f64; 3], bool)> = tris
        .iter()
        .map(|t| {
            let (a, za) = to_px(t.p[0]);
            let (b, zb) = to_px(t.p[1]);
            let (c, zc) = to_px(t.p[2]);
            let fnrm = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]);
            ([a, b, c], [za, zb, zc], fnrm.dot(fwd) > 0.0)
        })
        .collect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
    let band_h = (h / (threads * 4)).max(16);
    let nbands = h.div_ceil(band_h);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nbands];
    for (k, (p, _, _)) in proj.iter().enumerate() {
        let ylo = p[0].y.min(p[1].y).min(p[2].y).floor().max(0.0) as usize;
        let yhi = (p[0].y.max(p[1].y).max(p[2].y).ceil().max(0.0) as usize).min(h.saturating_sub(1));
        if ylo > yhi || ylo >= h {
            continue;
        }
        for bin in bins.iter_mut().take(yhi / band_h + 1).skip(ylo / band_h) {
            bin.push(k as u32);
        }
    }
    let mut color = vec![Vec3::ZERO; w * h];
    let mut cov = vec![false; w * h];
    let jobs: std::sync::Mutex<Vec<(usize, (&mut [Vec3], &mut [bool]))>> = std::sync::Mutex::new(color.chunks_mut(band_h * w).zip(cov.chunks_mut(band_h * w)).enumerate().collect());
    let shade_band = |bi: usize, color: &mut [Vec3], cov: &mut [bool]| {
        let y0 = bi * band_h;
        let y1 = (y0 + band_h).min(h);
        color.fill(bg);
        let mut depth = vec![f64::INFINITY; (y1 - y0) * w];
        for &k in &bins[bi] {
            let t = &tris[k as usize];
            let (pp, zz, back) = &proj[k as usize];
            let (za, zb, zc, back) = (zz[0], zz[1], zz[2], *back);
            raster_tri_rows(w, y0, y1, *pp, |x, y, bc| {
                let z = za * bc[0] + zb * bc[1] + zc * bc[2];
                let i = (y - y0) * w + x;
                if z >= depth[i] {
                    return;
                }
                depth[i] = z;
                let mut n = (t.n[0] * bc[0] + t.n[1] * bc[1] + t.n[2] * bc[2]).normalize_or_zero();
                if back {
                    n = -n;
                }
                let uv = [
                    (t.uv[0][0] as f64 * bc[0] + t.uv[1][0] as f64 * bc[1] + t.uv[2][0] as f64 * bc[2]) as f32,
                    (t.uv[0][1] as f64 * bc[0] + t.uv[1][1] as f64 * bc[1] + t.uv[2][1] as f64 * bc[2]) as f32,
                ];
                let base: Vec3 = match o.shading.as_str() {
                    "normal" => {
                        color[i] = Vec3::new((n.x * 0.5 + 0.5) as f32, (n.y * 0.5 + 0.5) as f32, (n.z * 0.5 + 0.5) as f32);
                        let c = color[i];
                        color[i] = Vec3::new(srgb_to_lin(c.x), srgb_to_lin(c.y), srgb_to_lin(c.z));
                        return;
                    }
                    "uv_checker" => {
                        let k = o.checker_squares.max(1) as f32;
                        let cu = ((uv[0] * k).floor() as i64 + (uv[1] * k).floor() as i64).rem_euclid(2);
                        Vec3::from(o.checker_colors[cu as usize])
                    }
                    _ => {
                        let mut c = t.color;
                        if let Some(ti) = t.tex {
                            c *= textures[ti].sample(uv, true);
                        }
                        c.truncate()
                    }
                };
                let lambert = (n.dot(key).max(0.0) * 0.75 + n.dot(fill).max(0.0) * 0.25) as f32;
                let shade = if o.flat { 1.0 } else { 0.28 + 0.85 * lambert };
                let mut out = base * shade;
                if back && !t.double_sided && o.shading != "uv_checker" && !o.flat {
                    // Show back faces of single-sided materials in a dull red tint (flipped normals).
                    out = out * 0.5 + Vec3::new(0.35, 0.02, 0.02);
                }
                color[i] = out;
            });
        }
        for (c, d) in cov.iter_mut().zip(&depth) {
            *c = d.is_finite();
        }
    };
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let job = jobs.lock().unwrap().pop();
                    let Some((bi, (chunk, cv))) = job else { break };
                    shade_band(bi, chunk, cv);
                }
            });
        }
    });
    drop(jobs);
    // Downsample and encode sRGB.
    let (ow, oh) = (w / ss, h / ss);
    let mut px = vec![[0u8; 3]; ow * oh];
    let mut alpha = vec![255u8; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let mut acc = Vec3::ZERO;
            for sy in 0..ss {
                for sx in 0..ss {
                    acc += color[(y * ss + sy) * w + x * ss + sx];
                }
            }
            acc /= (ss * ss) as f32;
            if o.transparent {
                let mut n = 0usize;
                let mut fg = Vec3::ZERO;
                for sy in 0..ss {
                    for sx in 0..ss {
                        let i = (y * ss + sy) * w + x * ss + sx;
                        if cov[i] {
                            n += 1;
                            fg += color[i];
                        }
                    }
                }
                alpha[y * ow + x] = ((n * 255) as f32 / (ss * ss) as f32).round() as u8;
                acc = if n > 0 { fg / n as f32 } else { Vec3::ZERO };
            }
            px[y * ow + x] = [
                (lin_to_srgb(acc.x) * 255.0).round() as u8,
                (lin_to_srgb(acc.y) * 255.0).round() as u8,
                (lin_to_srgb(acc.z) * 255.0).round() as u8,
            ];
        }
    }
    let info = serde_json::json!({
        "view": o.view, "width": ow, "height": oh, "tris": tris.len(), "textures": textures.len(),
        "metres_per_pixel": if scale > 0.0 { (ss as f64) / scale } else { 0.0 },
        "camera": {"right": right.to_array(), "up": up.to_array(), "forward": fwd.to_array(), "projection": "orthographic"},
    });
    Ok((Image8 { w: ow, h: oh, px, alpha: if o.transparent { Some(alpha) } else { None } }, info))
}

/// Contact sheet: one row of views (same camera rules each), cells of `cell` x `cell` pixels.
pub fn contact_sheet(scene: &Scene, views: &[String], cell: usize, shading: &str, objects: &str) -> Result<(Image8, serde_json::Value)> {
    let n = views.len().max(1);
    let cols = n.min(4);
    let rows = n.div_ceil(cols);
    let (w, h) = (cols * cell, rows * cell);
    let mut px = vec![[255u8; 3]; w * h];
    let mut infos = Vec::new();
    let mut cache = TexCache::default();
    for (k, v) in views.iter().enumerate() {
        let o = RenderOptions {
            view: v.clone(),
            width: cell,
            height: cell,
            shading: shading.into(),
            objects: objects.into(),
            ..Default::default()
        };
        let (img, info) = render_cached(scene, &o, &mut cache)?;
        let (cx, cy) = ((k % cols) * cell, (k / cols) * cell);
        for y in 0..img.h {
            for x in 0..img.w {
                px[(cy + y) * w + cx + x] = img.px[y * img.w + x];
            }
        }
        // 1 px separator.
        for y in 0..cell {
            px[(cy + y) * w + cx] = [255, 255, 255];
        }
        infos.push(info);
    }
    Ok((
        Image8 { w, h, px, alpha: None },
        serde_json::json!({"views": views, "cell_px": cell, "layout": format!("{cols} columns x {rows} rows, left to right"), "cells": infos}),
    ))
}
