//! Projection retexture (BAKE.md phase B3): render projection source views of the final mesh, then bake
//! painted views back into UV0.
//!
//! Port of the game-project tool `export_mesh_projection_sources.py` (cameras,
//! surface streams, flat albedo views) and `build_mesh_projection.py` + `projection_atlas.py` (bake:
//! UV0 raster, per-view depth test, facing weight, registration edge feather, background guard,
//! linear-light blend, `pad_maps` gutter). The file layout (`source.json`, `surface-NNN.npz`,
//! `albedo-VIEW.png`, `painted-VIEW.png`, `registration.json`) is the same, so the Python tools and
//! hcsmith can read the files of each other. Registration (SIFT/contour fit) stays in Python: the
//! bake reads the fitted matrices from `registration.json`.
//!
//! Space: Blender world, Z up, metres (the glTF scene goes through the Z-up axis change).
//! View image coordinates: u right, v down, 0..1 over `size` metres (ortho).

use crate::edt;
use crate::fileio::{NpyArray, npz_bytes, sha256_hex};
use crate::tess::BakeMesh;
use glam::{DMat3, DVec2, DVec3};
use hcsmith_core::{Error, Result, Scene};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------------------------
// Views (cameras)

/// One projection camera. `basis` rows are the camera X (right), Y (up) and Z (back) axes in world
/// space (`camera.matrix_world.to_3x3().transposed()` in the Python tool).
#[derive(Clone, Debug)]
pub struct View {
    pub name: String,
    pub origin: DVec3,
    pub basis: [DVec3; 3],
    /// Ortho: image width and height in metres. Persp: 2 * tan(fov / 2) (image width at 1 m).
    pub size: f64,
    pub resolution: [usize; 2],
    pub persp: bool,
}

impl View {
    /// `camera_project` (build_building_uv.py): image uv (u right, v down) and camera-space z
    /// (larger = nearer the camera; the camera looks along -Z).
    #[inline]
    pub fn project(&self, p: DVec3) -> (DVec2, f64) {
        let d = p - self.origin;
        let l = DVec3::new(d.dot(self.basis[0]), d.dot(self.basis[1]), d.dot(self.basis[2]));
        if self.persp {
            let s = self.size * (-l.z).max(1e-9);
            (DVec2::new(0.5 + l.x / s, 0.5 - l.y / s), l.z)
        } else {
            (DVec2::new(0.5 + l.x / self.size, 0.5 - l.y / self.size), l.z)
        }
    }

    /// Unit vector from the surface point to the camera (ortho: the camera Z axis).
    #[inline]
    pub fn toward_camera(&self, p: DVec3) -> DVec3 {
        if self.persp { (self.origin - p).normalize_or_zero() } else { self.basis[2] }
    }

    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "origin": [self.origin.x, self.origin.y, self.origin.z],
            "basis": self.basis.iter().map(|r| vec![r.x, r.y, r.z]).collect::<Vec<_>>(),
            "size": self.size,
            "resolution": self.resolution,
        });
        if self.persp {
            v["projection"] = json!("persp");
            v["fov_deg"] = json!((2.0 * (self.size / 2.0).atan()).to_degrees());
        }
        v
    }

    pub fn from_json(name: &str, v: &Value) -> Result<View> {
        let bad = || Error::msg(format!("projection view '{name}': needs origin [x,y,z], basis [[3]x3], size, resolution [w,h]"));
        let vec3 = |a: &Value| -> Option<DVec3> {
            let a = a.as_array()?;
            Some(DVec3::new(a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?))
        };
        let origin = vec3(v.get("origin").ok_or_else(bad)?).ok_or_else(bad)?;
        let b = v.get("basis").and_then(|b| b.as_array()).ok_or_else(bad)?;
        if b.len() != 3 {
            return Err(bad());
        }
        let basis = [vec3(&b[0]).ok_or_else(bad)?, vec3(&b[1]).ok_or_else(bad)?, vec3(&b[2]).ok_or_else(bad)?];
        let size = v.get("size").and_then(|s| s.as_f64()).ok_or_else(bad)?;
        let r = v.get("resolution").and_then(|r| r.as_array()).ok_or_else(bad)?;
        let resolution = [r.first().and_then(|x| x.as_u64()).ok_or_else(bad)? as usize, r.get(1).and_then(|x| x.as_u64()).ok_or_else(bad)? as usize];
        let persp = v.get("projection").and_then(|p| p.as_str()) == Some("persp");
        Ok(View { name: name.into(), origin, basis, size, resolution, persp })
    }
}

/// The recorded directions of `export_mesh_projection_sources.py` (camera position = centre + 4 m * dir).
pub const DIRECTIONS: &[(&str, [f64; 3])] = &[
    ("front", [0.0, -1.0, 0.0]),
    ("right", [1.0, 0.0, 0.0]),
    ("back", [0.0, 1.0, 0.0]),
    ("left", [-1.0, 0.0, 0.0]),
    ("top", [0.0, -0.5, 1.0]),
    ("under", [0.0, -0.5, -1.0]),
    ("front-right", [1.0, -1.0, 0.1]),
    ("back-left", [-1.0, 1.0, 0.1]),
    ("back-top", [0.0, 1.0, 1.0]),
];
/// Opt-in mirrors of the three-quarter cameras (`EXTRA_DIRECTIONS`).
pub const EXTRA_DIRECTIONS: &[(&str, [f64; 3])] = &[("back-right", [1.0, 1.0, 0.1]), ("front-left", [-1.0, -1.0, 0.1])];
/// Head close-up directions (`--head-views`).
pub const HEAD_DIRECTIONS: &[(&str, [f64; 3])] = &[
    ("face-front", [0.0, -1.0, 0.0]),
    ("face-right", [1.0, 0.0, 0.0]),
    ("face-back", [0.0, 1.0, 0.0]),
    ("face-left", [-1.0, 0.0, 0.0]),
    ("face-top", [0.0, 0.0, 1.0]),
];

/// Camera basis for a camera at `dir` from the target that looks at the target with world Z up
/// (Blender `to_track_quat("-Z", "Y")`). Rows: X, Y, Z of the camera.
pub fn look_basis(dir: DVec3) -> [DVec3; 3] {
    let z = dir.normalize();
    let mut x = DVec3::Z.cross(z);
    if x.length() < 1e-9 {
        x = DVec3::X;
    }
    let x = x.normalize();
    let y = z.cross(x).normalize();
    [x, y, z]
}

/// A view from a direction. `persp_fov_deg` = None gives ortho.
pub fn view_from_direction(name: &str, center: DVec3, dir: DVec3, span_m: f64, distance_m: f64, px: usize, persp_fov_deg: Option<f64>) -> View {
    let basis = look_basis(dir);
    let origin = center + dir.normalize() * distance_m;
    match persp_fov_deg {
        None => View { name: name.into(), origin, basis, size: span_m, resolution: [px, px], persp: false },
        Some(f) => View { name: name.into(), origin, basis, size: 2.0 * (f.to_radians() / 2.0).tan(), resolution: [px, px], persp: true },
    }
}

// ---------------------------------------------------------------------------------------------
// Surfaces (per object and material, per-corner streams as the Python exporter writes them)

#[derive(Clone, Debug)]
pub struct Surface {
    pub node: usize,
    pub node_name: String,
    /// glTF material index (None = no material).
    pub material: Option<usize>,
    pub material_name: String,
    /// World position per corner (Z-up, metres), f32 as the `.npz` stores it.
    pub p: Vec<[f32; 3]>,
    /// World corner normal per corner (unit).
    pub n: Vec<[f32; 3]>,
    /// UV0 per corner in Blender convention (V up: v = 1 - v_gltf).
    pub uv: Vec<[f32; 2]>,
}

impl Surface {
    pub fn tri_count(&self) -> usize {
        self.p.len() / 3
    }
}

/// Mesh objects that match the patterns (empty = all objects with a mesh), in scene order.
pub fn mesh_objects(scene: &Scene, patterns: &[String]) -> Result<Vec<usize>> {
    let mut out = vec![];
    let all: Vec<usize> = scene.select_objects("*")?.into_iter().filter(|&n| scene.node_mesh(n).is_some()).collect();
    if patterns.is_empty() {
        return Ok(all);
    }
    for pat in patterns {
        for n in scene.select_objects(pat)? {
            if scene.node_mesh(n).is_some() && !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out.sort_by_key(|n| all.iter().position(|a| a == n).unwrap_or(usize::MAX));
    Ok(out)
}

/// Build the surface streams. Materials are in the order of first use in the object (Blender slots).
pub fn surfaces(scene: &Scene, objects: &[usize]) -> Result<Vec<Surface>> {
    let mut out = vec![];
    for &node in objects {
        let m = BakeMesh::from_scene(scene, node)?;
        if !m.has_uv(0) {
            return Err(Error::msg(format!("projection: object '{}' has no UV0 (TEXCOORD_0)", m.name)));
        }
        let nm: DMat3 = m.normal_matrix();
        let mut order: Vec<Option<usize>> = vec![];
        for p in &m.prims {
            if !order.contains(&p.material) {
                order.push(p.material);
            }
        }
        // Blender import: faces with a repeated vertex and later duplicates of a face (same vertex
        // set) are removed (mesh validation), so the streams do not have them.
        let mut seen = std::collections::HashSet::new();
        let keep: Vec<bool> = m
            .tris
            .iter()
            .map(|t| {
                let mut k = *t;
                k.sort();
                k[0] != k[1] && k[1] != k[2] && seen.insert(k)
            })
            .collect();
        for mat in order {
            let mut s = Surface {
                node,
                node_name: m.name.clone(),
                material: mat,
                material_name: mat.map(|i| scene.material_name(i)).unwrap_or_default(),
                p: vec![],
                n: vec![],
                uv: vec![],
            };
            for (t, tri) in m.tris.iter().enumerate() {
                if !keep[t] || m.prims[m.tri_prim[t] as usize].material != mat {
                    continue;
                }
                for k in 0..3 {
                    let v = tri[k] as usize;
                    let p = m.obmat.transform_point3(m.pos[v].as_dvec3());
                    let cn = m.corner_n[t * 3 + k];
                    let n = (nm * cn.as_dvec3()).as_vec3().normalize_or_zero();
                    let uv = m.uv_blender(0, t * 3 + k);
                    s.p.push([p.x as f32, p.y as f32, p.z as f32]);
                    s.n.push([n.x, n.y, n.z]);
                    s.uv.push([uv.x, uv.y]);
                }
            }
            if !s.p.is_empty() {
                out.push(s);
            }
        }
    }
    if out.is_empty() {
        return Err(Error::msg("projection: no triangles in the selected objects"));
    }
    Ok(out)
}

/// Surfaces from the `.npz` streams that `source.json` lists (the geometry the Python bake uses).
pub fn surfaces_from_npz(scene: &Scene, dir: &Path, manifest: &Value) -> Result<Vec<Surface>> {
    let rows = manifest.get("surfaces").and_then(|v| v.as_array()).ok_or_else(|| Error::msg("source.json has no surfaces"))?;
    let mut out = vec![];
    for row in rows {
        let file = row.get("file").and_then(|v| v.as_str()).ok_or_else(|| Error::msg("source.json surface without file"))?;
        let bytes = std::fs::read(dir.join(file)).map_err(|e| Error::msg(format!("{file}: {e}")))?;
        if let Some(h) = row.get("sha256").and_then(|v| v.as_str()) {
            if sha256_hex(&bytes) != h {
                return Err(Error::msg("Projection surface stream changed after export"));
            }
        }
        let arrs = crate::fileio::read_npz(&bytes).map_err(|e| Error::msg(format!("{file}: {e}")))?;
        let get_f = |k: &str| -> Result<Vec<f32>> {
            match arrs.iter().find(|a| a.0 == k).map(|a| &a.1) {
                Some(crate::fileio::NpzArr::F(_, v)) => Ok(v.clone()),
                _ => Err(Error::msg(format!("{file}: no float array '{k}'"))),
            }
        };
        let (p, n, uv) = (get_f("p")?, get_f("n")?, get_f("uv")?);
        let tri: Vec<i64> = match arrs.iter().find(|a| a.0 == "tri").map(|a| &a.1) {
            Some(crate::fileio::NpzArr::I(_, v)) => v.clone(),
            _ => return Err(Error::msg(format!("{file}: no int array 'tri'"))),
        };
        let mname = row.get("material").and_then(|v| v.as_str()).unwrap_or("");
        let material = (0..scene.materials().len()).find(|&i| scene.material_name(i) == mname);
        let node_name = row.get("node").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let node = scene.find_object(&node_name).unwrap_or(usize::MAX);
        let mut s = Surface { node, node_name, material, material_name: mname.into(), p: vec![], n: vec![], uv: vec![] };
        for &c in &tri {
            let c = c as usize;
            if c * 3 + 2 >= p.len() || c * 3 + 2 >= n.len() || c * 2 + 1 >= uv.len() {
                return Err(Error::msg(format!("{file}: tri index out of range")));
            }
            s.p.push([p[3 * c], p[3 * c + 1], p[3 * c + 2]]);
            s.n.push([n[3 * c], n[3 * c + 1], n[3 * c + 2]]);
            s.uv.push([uv[2 * c], uv[2 * c + 1]]);
        }
        out.push(s);
    }
    Ok(out)
}

fn surface_npz(s: &Surface) -> Vec<u8> {
    let n = s.p.len();
    let p: Vec<f32> = s.p.iter().flatten().copied().collect();
    let nn: Vec<f32> = s.n.iter().flatten().copied().collect();
    let uv: Vec<f32> = s.uv.iter().flatten().copied().collect();
    let tri: Vec<i32> = (0..n as i32).collect();
    npz_bytes(&[NpyArray::f32("p", vec![n, 3], &p), NpyArray::f32("n", vec![n, 3], &nn), NpyArray::f32("uv", vec![n, 2], &uv), NpyArray::i32("tri", vec![n / 3, 3], &tri)])
}

/// World bounds (min, max) of all corners, f32 as the exporter computes them.
pub fn bounds(surfs: &[Surface]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for s in surfs {
        for p in &s.p {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    (lo, hi)
}

// ---------------------------------------------------------------------------------------------
// Textures and images

/// 8-bit image, row 0 = top, `c` channels.
#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub px: Vec<u8>,
}

/// Decode like PIL `convert(mode)` / cv2 IMREAD_COLOR: 16-bit samples keep the high byte, alpha is
/// dropped for 3 channels, gray is copied to RGB, a missing alpha is 255.
pub fn decode_image(bytes: &[u8], channels: usize) -> Result<Img> {
    let d = image::load_from_memory(bytes).map_err(|e| Error::msg(format!("cannot decode image: {e}")))?;
    let (w, h) = (d.width() as usize, d.height() as usize);
    let rgba16 = d.to_rgba16();
    let has16 = matches!(d.color(), image::ColorType::Rgb16 | image::ColorType::Rgba16 | image::ColorType::L16 | image::ColorType::La16);
    let rgba8: Vec<u8> = if has16 { rgba16.as_raw().iter().map(|v| (v >> 8) as u8).collect() } else { d.to_rgba8().into_raw() };
    let mut px = Vec::with_capacity(w * h * channels);
    for q in rgba8.chunks_exact(4) {
        px.extend_from_slice(&q[..channels]);
    }
    Ok(Img { w, h, c: channels, px })
}

pub fn read_image(path: &Path, channels: usize) -> Result<Img> {
    let b = std::fs::read(path).map_err(|e| Error::msg(format!("cannot read {}: {e}", path.display())))?;
    decode_image(&b, channels).map_err(|e| Error::msg(format!("{}: {e}", path.display())))
}

/// Encode an 8-bit PNG (1, 2, 3 or 4 channels).
pub fn png_bytes(w: usize, h: usize, c: usize, px: &[u8]) -> Result<Vec<u8>> {
    let ct = match c {
        1 => image::ExtendedColorType::L8,
        2 => image::ExtendedColorType::La8,
        3 => image::ExtendedColorType::Rgb8,
        _ => image::ExtendedColorType::Rgba8,
    };
    let mut out = Vec::new();
    image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut out), px, w as u32, h as u32, ct).map_err(|e| Error::msg(format!("png encode: {e}")))?;
    Ok(out)
}

fn png16_gray(w: usize, h: usize, px: &[u16]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_be_bytes()).collect();
    image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut out), &bytes, w as u32, h as u32, image::ExtendedColorType::L16)
        .map_err(|e| Error::msg(format!("png encode: {e}")))?;
    Ok(out)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(path, bytes).map_err(|e| Error::msg(format!("cannot write {}: {e}", path.display())))
}

/// Encoded bytes of the image that a texture index uses.
pub fn texture_bytes(scene: &Scene, texture: usize) -> Result<Vec<u8>> {
    let tex = scene.textures().get(texture).ok_or_else(|| Error::msg(format!("texture {texture} does not exist")))?;
    let src = tex
        .get("source")
        .and_then(|v| v.as_u64())
        .or_else(|| tex.get("extensions").and_then(|e| e.as_object()).and_then(|e| e.values().find_map(|x| x.get("source").and_then(|v| v.as_u64()))))
        .ok_or_else(|| Error::msg(format!("texture {texture} has no image source")))? as usize;
    Ok(scene.data.images.get(src).ok_or_else(|| Error::msg(format!("image {src} does not exist")))?.bytes.clone())
}

/// `cv2.resize(..., INTER_LINEAR)` for float images (half-pixel centres, edge clamp).
pub fn resize_linear(src: &[f32], sw: usize, sh: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let tab = |sn: usize, dn: usize| -> Vec<(usize, usize, f32, f32)> {
        let scale = 1.0 / (dn as f64 / sn as f64);
        (0..dn)
            .map(|d| {
                let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let mut s = f.floor() as i64;
                let mut fr = f - s as f32;
                if s < 0 {
                    fr = 0.0;
                    s = 0;
                }
                if s >= sn as i64 - 1 {
                    fr = 0.0;
                    s = sn as i64 - 1;
                }
                let s = s as usize;
                (s, (s + 1).min(sn - 1), 1.0 - fr, fr)
            })
            .collect()
    };
    let tx = tab(sw, dw);
    let ty = tab(sh, dh);
    let mut out = vec![0f32; dw * dh * c];
    for (dy, &(y0, y1, b0, b1)) in ty.iter().enumerate() {
        for (dx, &(x0, x1, a0, a1)) in tx.iter().enumerate() {
            for k in 0..c {
                let r0 = src[(y0 * sw + x0) * c + k] * a0 + src[(y0 * sw + x1) * c + k] * a1;
                let r1 = src[(y1 * sw + x0) * c + k] * a0 + src[(y1 * sw + x1) * c + k] * a1;
                out[(dy * dw + dx) * c + k] = r0 * b0 + r1 * b1;
            }
        }
    }
    out
}

fn srgb_to_linear32(v: f32) -> f32 {
    // projection_atlas.srgb_to_linear on 0..255 values, float32 arithmetic.
    let r = v / 255.0f32;
    if r <= 0.04045f32 { r / 12.92f32 } else { ((r + 0.055f32) / 1.055f32).powf(2.4f32) }
}

fn linear_to_srgb32(v: f32) -> f32 {
    // projection_atlas.linear_to_srgb, float32 arithmetic, result 0..255.
    let r = v.clamp(0.0, 1.0);
    255.0f32 * if r <= 0.0031308f32 { r * 12.92f32 } else { 1.055f32 * r.powf((1.0f64 / 2.4) as f32) - 0.055f32 }
}

/// `scipy.ndimage.map_coordinates(order=1, mode='nearest')` for one channel image of f32 values.
#[inline]
fn bilinear_nearest(im: &[f32], w: usize, h: usize, c: usize, k: usize, x: f64, y: f64) -> f32 {
    let (y0f, x0f) = (y.floor(), x.floor());
    let (ty, tx) = (y - y0f, x - x0f);
    let wy = [1.0 - ty, ty];
    let wx = [1.0 - tx, tx];
    let (y0, x0) = (y0f as i64, x0f as i64);
    let mut t = 0.0f64;
    for (a, wya) in wy.iter().enumerate() {
        let yy = (y0 + a as i64).clamp(0, h as i64 - 1) as usize;
        for (b, wxb) in wx.iter().enumerate() {
            let xx = (x0 + b as i64).clamp(0, w as i64 - 1) as usize;
            t += im[(yy * w + xx) * c + k] as f64 * wya * wxb;
        }
    }
    t as f32
}

/// `image_sample` (build_building_uv.py): uv 0..1 (u right, v down), pixel centres at +0.5.
#[inline]
fn image_sample(im: &[f32], w: usize, h: usize, c: usize, k: usize, uv: DVec2) -> f32 {
    bilinear_nearest(im, w, h, c, k, uv.x * w as f64 - 0.5, uv.y * h as f64 - 0.5)
}

// ---------------------------------------------------------------------------------------------
// Triangle raster with the Python rules

/// `build_building_uv.samples` + `projection_atlas.raster_samples` (strict = true removes the
/// samples with a barycentric weight below -1e-12). `p` are the uv corners, `size` the image size.
/// Calls `f(x, y, [b0, b1, b2])` in numpy order (rows, then columns).
#[inline]
fn samples(uv: [DVec2; 3], size: [usize; 2], strict: bool, mut f: impl FnMut(usize, usize, [f64; 3])) {
    let sz = DVec2::new(size[0] as f64, size[1] as f64);
    let p = [uv[0] * sz - 0.5, uv[1] * sz - 0.5, uv[2] * sz - 0.5];
    let mn = p[0].min(p[1]).min(p[2]);
    let mx = p[0].max(p[1]).max(p[2]);
    let lo = [(mn.x.ceil() as i64).max(0), (mn.y.ceil() as i64).max(0)];
    let hi = [(mx.x.floor() as i64).min(size[0] as i64 - 1), (mx.y.floor() as i64).min(size[1] as i64 - 1)];
    if hi[0] < lo[0] || hi[1] < lo[1] {
        return;
    }
    let a = p[1] - p[0];
    let b = p[2] - p[0];
    let det = a.x * b.y - a.y * b.x;
    if det.abs() < 1e-9 || !det.is_finite() {
        return;
    }
    for y in lo[1]..=hi[1] {
        for x in lo[0]..=hi[0] {
            let q = DVec2::new(x as f64 - p[0].x, y as f64 - p[0].y);
            let u = (q.x * b.y - q.y * b.x) / det;
            let v = (a.x * q.y - a.y * q.x) / det;
            if !(u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001) {
                continue;
            }
            let w = [1.0 - u - v, u, v];
            if strict && !(w[0] >= -1e-12 && w[1] >= -1e-12 && w[2] >= -1e-12) {
                continue;
            }
            f(x as usize, y as usize, w);
        }
    }
}

#[inline]
fn bary3(w: [f64; 3], v: [[f32; 3]; 3]) -> DVec3 {
    let mut out = [0f64; 3];
    for (k, o) in out.iter_mut().enumerate() {
        *o = w[0] * v[0][k] as f64 + w[1] * v[1][k] as f64 + w[2] * v[2][k] as f64;
    }
    DVec3::from(out)
}

/// Depth of a view at `px` x `px` (`depths` in build_mesh_projection.py): max camera z over all
/// surfaces, both faces. f32 like the numpy array; -1e6 = no surface.
pub fn depth_map(view: &View, surfs: &[Surface], px: usize) -> Vec<f32> {
    let mut depth = vec![-1e6f32; px * px];
    for s in surfs {
        let proj: Vec<(DVec2, f64)> = s.p.iter().map(|p| view.project(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))).collect();
        for t in 0..s.tri_count() {
            let c = [proj[3 * t], proj[3 * t + 1], proj[3 * t + 2]];
            samples([c[0].0, c[1].0, c[2].0], [px, px], false, |x, y, w| {
                let z = if view.persp {
                    -1.0 / (w[0] / -c[0].1 + w[1] / -c[1].1 + w[2] / -c[2].1)
                } else {
                    w[0] * c[0].1 + w[1] * c[1].1 + w[2] * c[2].1
                };
                let d = &mut depth[y * px + x];
                // numpy: np.maximum(depth f32, z f64) stored as f32.
                *d = (*d as f64).max(z) as f32;
            });
        }
    }
    depth
}

/// `visible_depth`: conservative 2x2 footprint test against the depth map.
#[inline]
fn visible_depth(depth: &[f32], w: usize, h: usize, uv: DVec2, z: f64, bias: f64) -> bool {
    let cx = uv.x * w as f64 - 0.5;
    let cy = uv.y * h as f64 - 0.5;
    let (lx, ly) = (cx.floor(), cy.floor());
    let (fx, fy) = (cx - lx, cy - ly);
    let (lx, ly) = (lx as i64, ly as i64);
    let mut closest = f64::NEG_INFINITY;
    for (dx, dy) in [(0i64, 0i64), (1, 0), (0, 1), (1, 1)] {
        let x = (lx + dx).clamp(0, w as i64 - 1) as usize;
        let y = (ly + dy).clamp(0, h as i64 - 1) as usize;
        let cxw = if dx != 0 { fx } else { 1.0 - fx };
        let cyw = if dy != 0 { fy } else { 1.0 - fy };
        if cxw > 1e-6 && cyw > 1e-6 {
            closest = closest.max(depth[y * w + x] as f64);
        }
    }
    z >= closest - bias && uv.x.min(uv.y) > 0.0 && uv.x.max(uv.y) < 1.0
}

// ---------------------------------------------------------------------------------------------
// Source views render (export_mesh_projection_sources.py)

/// World colour of the source views (Workbench world colour, linear).
pub const WORLD_COLOR: [f32; 3] = [0.215, 0.235, 0.26];

pub struct RenderOpts {
    /// Supersamples per axis (odd: the centre sample gives the depth/normal/id passes).
    pub aa: usize,
    /// Extra passes: depth (16-bit PNG), normal (world, 8-bit), id (R = object + 1, G = material + 1).
    pub passes: Vec<String>,
}

pub const RENDER_PASSES: &[&str] = &["albedo", "geometry", "depth", "normal", "id"];

struct TexLin {
    w: usize,
    h: usize,
    lin: Vec<[f32; 3]>,
}

impl TexLin {
    fn sample(&self, u: f64, v: f64) -> [f32; 3] {
        // GPU sRGB texture: decode each texel, then bilinear (glTF uv, row 0 = top, REPEAT).
        let x = u * self.w as f64 - 0.5;
        let y = v * self.h as f64 - 0.5;
        let (xf, yf) = (x.floor(), y.floor());
        let (fx, fy) = ((x - xf) as f32, (y - yf) as f32);
        let g = |xi: i64, yi: i64| self.lin[(yi.rem_euclid(self.h as i64) as usize) * self.w + xi.rem_euclid(self.w as i64) as usize];
        let (xi, yi) = (xf as i64, yf as i64);
        let (a, b, c, d) = (g(xi, yi), g(xi + 1, yi), g(xi, yi + 1), g(xi + 1, yi + 1));
        let mut o = [0f32; 3];
        for k in 0..3 {
            o[k] = (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy;
        }
        o
    }
}

/// Rendered images of one view: name -> (channels, 8-bit pixels) and 16-bit depth.
pub struct ViewImages {
    pub albedo: Vec<u8>,
    pub geometry: Vec<u8>,
    pub normal: Vec<u8>,
    pub id: Vec<u8>,
    pub depth16: Vec<u16>,
    pub depth_range_m: [f64; 2],
    pub covered_px: usize,
}

/// Render one source view: flat unlit base colour (albedo), a lit grey guide (geometry), and the
/// optional depth, normal and id passes.
fn render_view(view: &View, surfs: &[Surface], uvs: &[Vec<[f32; 2]>], tex: &[Option<std::sync::Arc<TexLin>>], obj_index: &[usize], o: &RenderOpts) -> ViewImages {
    let [w, h] = view.resolution;
    let aa = o.aa.max(1);
    // Triangles in pixel space.
    struct T {
        s: u32,
        t: u32,
        p: [DVec2; 3],
        z: [f64; 3],
    }
    let mut tris = vec![];
    for (si, s) in surfs.iter().enumerate() {
        for t in 0..s.tri_count() {
            let mut p = [DVec2::ZERO; 3];
            let mut z = [0f64; 3];
            for k in 0..3 {
                let q = s.p[3 * t + k];
                let (uv, zz) = view.project(DVec3::new(q[0] as f64, q[1] as f64, q[2] as f64));
                p[k] = DVec2::new(uv.x * w as f64, uv.y * h as f64);
                z[k] = zz;
            }
            // Blender camera clip range (0.1 m .. 1000 m).
            if z.iter().all(|&zz| -zz < 0.1 || -zz > 1000.0) {
                continue;
            }
            tris.push(T { s: si as u32, t: t as u32, p, z });
        }
    }
    const TILE: usize = 16;
    let ntiles = h.div_ceil(TILE);
    let mut bins: Vec<Vec<u32>> = vec![vec![]; ntiles];
    for (i, t) in tris.iter().enumerate() {
        let y0 = t.p.iter().map(|p| p.y).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let y1 = t.p.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max).ceil().max(0.0) as usize;
        if y0 >= h {
            continue;
        }
        for b in bins.iter_mut().take((y1 / TILE).min(ntiles - 1) + 1).skip(y0 / TILE) {
            b.push(i as u32);
        }
    }
    let bg = WORLD_COLOR;
    let light = (view.basis[0] * -0.35 + view.basis[1] * 0.55 + view.basis[2] * 0.75).normalize();
    let tiles: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<f64>, usize)> = (0..ntiles)
        .into_par_iter()
        .map(|ti| {
            let y0 = ti * TILE;
            let y1 = (y0 + TILE).min(h);
            let rows = y1 - y0;
            let ns = rows * w * aa * aa;
            let mut zb = vec![f64::NEG_INFINITY; ns];
            let mut id = vec![u32::MAX; ns];
            let mut bw = vec![[0f32; 2]; ns];
            let sw = w * aa;
            for &i in &bins[ti] {
                let t = &tris[i as usize];
                let a = t.p[1] - t.p[0];
                let b = t.p[2] - t.p[0];
                let det = a.x * b.y - a.y * b.x;
                if det.abs() < 1e-12 {
                    continue;
                }
                let mn = t.p[0].min(t.p[1]).min(t.p[2]);
                let mx = t.p[0].max(t.p[1]).max(t.p[2]);
                let sx0 = ((mn.x * aa as f64 - 0.5).ceil().max(0.0)) as usize;
                let sx1 = ((mx.x * aa as f64 - 0.5).floor().min((sw - 1) as f64)) as i64;
                let sy0 = ((mn.y * aa as f64 - 0.5).ceil().max((y0 * aa) as f64)) as usize;
                let sy1 = ((mx.y * aa as f64 - 0.5).floor().min((y1 * aa - 1) as f64)) as i64;
                if sx1 < sx0 as i64 || sy1 < sy0 as i64 {
                    continue;
                }
                for sy in sy0..=sy1 as usize {
                    let py = (sy as f64 + 0.5) / aa as f64;
                    for sx in sx0..=sx1 as usize {
                        let px = (sx as f64 + 0.5) / aa as f64;
                        let qx = px - t.p[0].x;
                        let qy = py - t.p[0].y;
                        let u = (qx * b.y - qy * b.x) / det;
                        let v = (a.x * qy - a.y * qx) / det;
                        if u < 0.0 || v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        let w3 = [1.0 - u - v, u, v];
                        let (z, wc) = if view.persp {
                            let iz = [w3[0] / -t.z[0], w3[1] / -t.z[1], w3[2] / -t.z[2]];
                            let s = iz[0] + iz[1] + iz[2];
                            (-1.0 / s, [iz[1] / s, iz[2] / s])
                        } else {
                            (w3[0] * t.z[0] + w3[1] * t.z[1] + w3[2] * t.z[2], [u, v])
                        };
                        if -z < 0.1 || -z > 1000.0 {
                            continue;
                        }
                        let k = (sy - y0 * aa) * sw + sx;
                        if z > zb[k] {
                            zb[k] = z;
                            id[k] = i;
                            bw[k] = [wc[0] as f32, wc[1] as f32];
                        }
                    }
                }
            }
            let mut alb = vec![0u8; rows * w * 3];
            let mut geo = vec![0u8; rows * w * 3];
            let mut nor = vec![0u8; rows * w * 3];
            let mut idp = vec![0u8; rows * w * 3];
            let mut dep = vec![f64::NAN; rows * w];
            let mut covered = 0;
            let centre = aa / 2;
            for r in 0..rows {
                for x in 0..w {
                    let mut ca = [0f32; 3];
                    let mut cg = [0f32; 3];
                    for sy in 0..aa {
                        for sx in 0..aa {
                            let k = (r * aa + sy) * sw + x * aa + sx;
                            let (a3, g3) = if id[k] == u32::MAX {
                                (bg, bg)
                            } else {
                                let t = &tris[id[k] as usize];
                                let s = &surfs[t.s as usize];
                                let [u, v] = bw[k];
                                let wt = [1.0 - u - v, u, v];
                                let c0 = 3 * t.t as usize;
                                let mut tu = 0f64;
                                let mut tv = 0f64;
                                let mut n = DVec3::ZERO;
                                for j in 0..3 {
                                    let q = uvs[t.s as usize][c0 + j];
                                    tu += wt[j] as f64 * q[0] as f64;
                                    tv += wt[j] as f64 * q[1] as f64;
                                    let nn = s.n[c0 + j];
                                    n += DVec3::new(nn[0] as f64, nn[1] as f64, nn[2] as f64) * wt[j] as f64;
                                }
                                let n = n.normalize_or_zero();
                                let a3 = match &tex[t.s as usize] {
                                    Some(tx) => tx.sample(tu, tv),
                                    None => [0.8, 0.8, 0.8],
                                };
                                let nd = n.dot(view.toward_camera(DVec3::ZERO)).abs();
                                let lam = n.dot(light).abs().max(0.0);
                                let g = (0.65 * (0.2 + 0.55 * lam + 0.25 * nd)) as f32;
                                if sy == centre && sx == centre {
                                    let e = |c: f64| ((c * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                                    let o3 = (r * w + x) * 3;
                                    nor[o3] = e(n.x);
                                    nor[o3 + 1] = e(n.y);
                                    nor[o3 + 2] = e(n.z);
                                    idp[o3] = (obj_index[t.s as usize] + 1).min(255) as u8;
                                    idp[o3 + 1] = s.material.map(|m| (m + 1).min(255) as u8).unwrap_or(0);
                                    dep[r * w + x] = -zb[k];
                                }
                                (a3, [g, g, g])
                            };
                            for j in 0..3 {
                                ca[j] += a3[j];
                                cg[j] += g3[j];
                            }
                        }
                    }
                    if id[(r * aa + centre) * sw + x * aa + centre] != u32::MAX {
                        covered += 1;
                    }
                    let inv = 1.0 / (aa * aa) as f32;
                    for j in 0..3 {
                        alb[(r * w + x) * 3 + j] = (crate::material::linear_to_srgb(ca[j] * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
                        geo[(r * w + x) * 3 + j] = (crate::material::linear_to_srgb(cg[j] * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            (alb, geo, nor, idp, dep, covered)
        })
        .collect();
    let mut out = ViewImages { albedo: vec![], geometry: vec![], normal: vec![], id: vec![], depth16: vec![], depth_range_m: [0.0, 0.0], covered_px: 0 };
    let mut dep = vec![];
    for (a, g, n, i, d, c) in tiles {
        out.albedo.extend(a);
        out.geometry.extend(g);
        out.normal.extend(n);
        out.id.extend(i);
        dep.extend(d);
        out.covered_px += c;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &d in &dep {
        if d.is_finite() {
            lo = lo.min(d);
            hi = hi.max(d);
        }
    }
    if !lo.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    let span = (hi - lo).max(1e-9);
    // 65535 = nearest surface (lo), 1 = farthest (hi), 0 = background.
    out.depth16 = dep.iter().map(|&d| if d.is_finite() { (1.0 + (hi - d) / span * 65534.0).round() as u16 } else { 0 }).collect();
    out.depth_range_m = [lo, hi];
    out
}

/// Parameters of `projection_views`.
pub struct ViewsParams {
    pub objects: Vec<String>,
    pub size_px: usize,
    pub views: Vec<String>,
    pub extra_views: Vec<String>,
    pub head_object: Option<String>,
    pub cameras_from: Option<PathBuf>,
    pub persp_fov_deg: Option<f64>,
    pub camera_distance_m: f64,
    pub span_scale: f64,
    pub render: RenderOpts,
    pub out_dir: PathBuf,
    pub source: Option<PathBuf>,
    pub write_surfaces: bool,
}

/// Write the projection sources: cameras, surface streams, rendered views and `source.json`.
pub fn write_sources(scene: &Scene, p: &ViewsParams) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let objects = mesh_objects(scene, &p.objects)?;
    let surfs = surfaces(scene, &objects)?;
    let (lo, hi) = bounds(&surfs);
    let center = DVec3::new((lo[0] as f64 + hi[0] as f64) / 2.0, (lo[1] as f64 + hi[1] as f64) / 2.0, (lo[2] as f64 + hi[2] as f64) / 2.0);
    let ext = (0..3).map(|k| (hi[k] - lo[k]) as f64).fold(0.0, f64::max);
    let span = ext * p.span_scale;
    // Directions.
    let mut dirs: Vec<(String, [f64; 3])> = vec![];
    let all: Vec<&(&str, [f64; 3])> = DIRECTIONS.iter().chain(EXTRA_DIRECTIONS.iter()).chain(HEAD_DIRECTIONS.iter()).collect();
    let wanted: Vec<String> = if p.views.is_empty() { DIRECTIONS.iter().map(|d| d.0.to_string()).collect() } else { p.views.clone() };
    for v in wanted.iter().chain(p.extra_views.iter()) {
        let d = all.iter().find(|d| d.0 == v).ok_or_else(|| {
            Error::msg(format!("projection_views: unknown view '{v}'. Valid: {}", all.iter().map(|d| d.0).collect::<Vec<_>>().join(", ")))
        })?;
        if v.starts_with("face-") && p.head_object.is_none() {
            return Err(Error::msg(format!("projection_views: view '{v}' needs head_object")));
        }
        if !dirs.iter().any(|x| x.0 == *v) {
            dirs.push((v.clone(), d.1));
        }
    }
    if p.head_object.is_some() {
        for d in HEAD_DIRECTIONS {
            if !dirs.iter().any(|x| x.0 == d.0) {
                dirs.push((d.0.to_string(), d.1));
            }
        }
    }
    let (head_center, head_span) = match &p.head_object {
        Some(name) => {
            let hs: Vec<Surface> = surfs.iter().filter(|s| s.node_name.split('.').next() == Some(name.as_str())).cloned().collect();
            if hs.is_empty() {
                return Err(Error::msg(format!("projection_views: head_object '{name}' has no surfaces")));
            }
            let (l, h) = bounds(&hs);
            let c = DVec3::new((l[0] as f64 + h[0] as f64) / 2.0, (l[1] as f64 + h[1] as f64) / 2.0, (l[2] as f64 + h[2] as f64) / 2.0);
            (c, (0..3).map(|k| (h[k] - l[k]) as f64).fold(0.0, f64::max) * 1.25)
        }
        None => (center, span),
    };
    let retained: Option<Value> = match &p.cameras_from {
        Some(path) => Some(serde_json::from_slice(&std::fs::read(path).map_err(|e| Error::msg(format!("cameras_from {}: {e}", path.display())))?).map_err(|e| Error::msg(format!("cameras_from: {e}")))?),
        None => None,
    };
    let mut views = vec![];
    for (name, d) in &dirs {
        let face = name.starts_with("face-");
        let mut v = view_from_direction(name, if face { head_center } else { center }, DVec3::from(*d), if face { head_span } else { span }, p.camera_distance_m, p.size_px, p.persp_fov_deg);
        if let Some(r) = &retained {
            let rv = r.get("views").and_then(|vv| vv.get(name)).ok_or_else(|| Error::msg(format!("cameras_from: no view '{name}'")))?;
            let mut rvv = View::from_json(name, rv)?;
            rvv.resolution = [p.size_px, p.size_px];
            v = rvv;
        }
        views.push(v);
    }
    // Textures (linear) per surface: the base colour texture of the material.
    let mut cache: std::collections::HashMap<usize, std::sync::Arc<TexLin>> = Default::default();
    let mut tex = vec![];
    let mut uvs = vec![];
    for s in &surfs {
        uvs.push(s.uv.iter().map(|q| [q[0], 1.0 - q[1]]).collect::<Vec<_>>());
        let ti = s.material.and_then(|m| scene.materials()[m].get("pbrMetallicRoughness")?.get("baseColorTexture")?.get("index")?.as_u64()).map(|t| t as usize);
        tex.push(match ti {
            Some(t) => {
                if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(t) {
                    let img = decode_image(&texture_bytes(scene, t)?, 3)?;
                    let lut: Vec<f32> = (0..256).map(|i| crate::material::srgb_to_linear(i as f32 / 255.0)).collect();
                    let lin = img.px.chunks_exact(3).map(|q| [lut[q[0] as usize], lut[q[1] as usize], lut[q[2] as usize]]).collect();
                    e.insert(std::sync::Arc::new(TexLin { w: img.w, h: img.h, lin }));
                }
                Some(cache[&t].clone())
            }
            None => None,
        });
    }
    let obj_index: Vec<usize> = surfs.iter().map(|s| objects.iter().position(|&o| o == s.node).unwrap_or(0)).collect();
    std::fs::create_dir_all(&p.out_dir)?;
    let mut surf_json = vec![];
    if p.write_surfaces {
        for (i, s) in surfs.iter().enumerate() {
            let name = format!("surface-{i:03}.npz");
            let bytes = surface_npz(s);
            write_file(&p.out_dir.join(&name), &bytes)?;
            surf_json.push(json!({"file": name, "node": s.node_name, "sha256": sha256_hex(&bytes), "material": s.material_name, "triangles": s.tri_count()}));
        }
    }
    let mut views_json = serde_json::Map::new();
    let mut files = vec![];
    let mut covered = serde_json::Map::new();
    for v in &views {
        let im = render_view(v, &surfs, &uvs, &tex, &obj_index, &p.render);
        let [w, h] = v.resolution;
        let mut vj = v.to_json();
        let want = |k: &str| p.render.passes.iter().any(|x| x == k);
        let mut put = |kind: &str, bytes: Vec<u8>| -> Result<()> {
            let f = p.out_dir.join(format!("{kind}-{}.png", v.name));
            write_file(&f, &bytes)?;
            files.push(f.to_string_lossy().to_string());
            Ok(())
        };
        if want("albedo") {
            put("albedo", png_bytes(w, h, 3, &im.albedo)?)?;
        }
        if want("geometry") {
            put("geometry", png_bytes(w, h, 3, &im.geometry)?)?;
        }
        if want("normal") {
            put("normal", png_bytes(w, h, 3, &im.normal)?)?;
        }
        if want("id") {
            put("id", png_bytes(w, h, 3, &im.id)?)?;
        }
        if want("depth") {
            put("depth", png16_gray(w, h, &im.depth16)?)?;
            vj["depth_range_m"] = json!(im.depth_range_m);
        }
        covered.insert(v.name.clone(), json!(im.covered_px));
        views_json.insert(v.name.clone(), vj);
    }
    let source = p.source.clone().or_else(|| scene.source.clone());
    let mut report = json!({
        "schema": 2,
        "generator": "hcsmith projection_views",
        "coordinate_frame": "Blender world Z-up",
        "surfaces": surf_json,
        "views": views_json,
        "bounds": [lo, hi],
        "stage": "rendered-final-rest-geometry; painting-pending",
        "passes": {
            "albedo": "flat unlit base colour texture, world colour background (0.215, 0.235, 0.26 linear), sRGB",
            "geometry": "grey 0.65 lit guide (approximation of Workbench STUDIO; not Blender-exact)",
            "depth": "16-bit: 65535 = depth_range_m[0] (nearest), 1 = depth_range_m[1], 0 = background; metres along the view axis",
            "normal": "world normal (Z up) * 0.5 + 0.5, 8-bit; 0 = background",
            "id": "R = object index + 1 (selected objects order), G = glTF material index + 1, 0 = background"
        },
        "objects": objects.iter().map(|&o| scene.node_name(o)).collect::<Vec<_>>(),
    });
    if let Some(src) = &source {
        let abs = std::fs::canonicalize(src).unwrap_or(src.clone());
        report["source"] = json!(abs.to_string_lossy());
        if let Ok(b) = std::fs::read(&abs) {
            report["source_sha256"] = json!(sha256_hex(&b));
        }
    }
    write_file(&p.out_dir.join("source.json"), (serde_json::to_string_pretty(&report).unwrap() + "\n").as_bytes())?;
    Ok(json!({
        "out_dir": p.out_dir.to_string_lossy(),
        "views": views.iter().map(|v| v.name.clone()).collect::<Vec<_>>(),
        "surfaces": surfs.len(),
        "triangles": surfs.iter().map(|s| s.tri_count()).sum::<usize>(),
        "bounds_m": [lo, hi],
        "span_m": span,
        "covered_px": covered,
        "files": files.len(),
        "time_s": t0.elapsed().as_secs_f64(),
        "self_check": {"views_cover_object": covered.values().all(|c| c.as_u64().unwrap_or(0) > 0)},
    }))
}

// ---------------------------------------------------------------------------------------------
// Bake painted views into UV0 (build_mesh_projection.py `bake`)

pub const GEOMETRY_SOURCES: &[&str] = &["scene", "npz"];
pub const UNSEEN_MODES: &[&str] = &["keep", "tone", "fill"];

pub struct BakeProjParams {
    pub objects: Vec<String>,
    pub dir: PathBuf,
    pub views: Vec<String>,
    /// View name -> 2x3 affine fit (painted uv = M * [u, v, 1]).
    pub fits: Vec<[[f64; 3]; 2]>,
    pub size_px: [usize; 2],
    pub source_resolution: bool,
    pub padding_px: usize,
    pub background_inset_px: f64,
    pub head_views_above: Option<[f64; 2]>,
    pub unseen: String,
    pub uv_overlap_tolerance_m: f64,
    pub depth_px: usize,
    /// "scene": geometry from the loaded scene; "npz": the surface streams that source.json lists.
    pub geometry: String,
    pub out_dir: Option<PathBuf>,
    pub threads: usize,
}

/// Background guard of a painting (`background_guard`): 0 on the flat border colour, ramps to 1
/// over 4 px after `inset_px`.
pub fn background_guard(paint: &[f32], w: usize, h: usize, inset_px: f64) -> Result<Vec<f32>> {
    if !(1.0..=16.0).contains(&inset_px) {
        return Err(Error::msg("Background inset must be between 1 and 16 pixels"));
    }
    let mut border: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    let mut add = |x: usize, y: usize| {
        for k in 0..3 {
            border[k].push(paint[(y * w + x) * 3 + k]);
        }
    };
    for y in 0..6.min(h) {
        for x in 0..w {
            add(x, y);
        }
    }
    for y in h.saturating_sub(6)..h {
        for x in 0..w {
            add(x, y);
        }
    }
    for y in 0..h {
        for x in 0..6.min(w) {
            add(x, y);
        }
    }
    for y in 0..h {
        for x in w.saturating_sub(6)..w {
            add(x, y);
        }
    }
    let mut med = [0f32; 3];
    for k in 0..3 {
        let v = &mut border[k];
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        med[k] = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    }
    let fg: Vec<bool> = (0..w * h)
        .map(|i| {
            let d0 = paint[i * 3] - med[0];
            let d1 = paint[i * 3 + 1] - med[1];
            let d2 = paint[i * 3 + 2] - med[2];
            let n = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
            // background = n < 30; the transform input is ~background.
            n >= 30.0f32
        })
        .collect();
    let (_, dist) = edt::feature_transform(&fg, w, h);
    Ok(dist.iter().zip(&fg).map(|(&d, &f)| if !f { 0.0 } else { ((d - inset_px) / 4.0).clamp(0.0, 1.0) as f32 }).collect())
}

/// Read `registration.json` (the `matrix` of each view).
pub fn read_fits(path: &Path, views: &[String]) -> Result<Vec<[[f64; 3]; 2]>> {
    let v: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| Error::msg(format!("registration {}: {e}", path.display())))?).map_err(|e| Error::msg(format!("registration: {e}")))?;
    let mut out = vec![];
    for name in views {
        let m = v.get(name).and_then(|r| r.get("matrix")).and_then(|m| m.as_array()).ok_or_else(|| Error::msg(format!("registration: no matrix for view '{name}'")))?;
        let row = |i: usize| -> Result<[f64; 3]> {
            let r = m.get(i).and_then(|r| r.as_array()).ok_or_else(|| Error::msg("registration: matrix must be 2x3"))?;
            Ok([r[0].as_f64().unwrap_or(f64::NAN), r[1].as_f64().unwrap_or(f64::NAN), r[2].as_f64().unwrap_or(f64::NAN)])
        };
        out.push([row(0)?, row(1)?]);
    }
    Ok(out)
}

struct Painting {
    w: usize,
    h: usize,
    lin: Vec<f32>,
    guard: Vec<f32>,
}

/// Per-material result maps (8-bit, row 0 = top).
pub struct MaterialMaps {
    pub material: usize,
    pub name: String,
    pub w: usize,
    pub h: usize,
    pub albedo: Vec<u8>,
    pub orm: Vec<u8>,
    pub normal: Vec<u8>,
    pub record: Value,
    pub orm_texture: Option<usize>,
    pub base_texture: usize,
    pub normal_texture: Option<usize>,
    pub ao_texture: Option<usize>,
}

/// Bake the painted views. Returns the maps per material and the report.
pub fn bake_projection(scene: &Scene, p: &BakeProjParams) -> Result<(Vec<MaterialMaps>, Value)> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(p.threads).build().map_err(|e| Error::msg(format!("thread pool: {e}")))?;
    pool.install(|| bake_projection_inner(scene, p))
}

fn bake_projection_inner(scene: &Scene, p: &BakeProjParams) -> Result<(Vec<MaterialMaps>, Value)> {
    let t0 = std::time::Instant::now();
    if !(1e-5..=0.02).contains(&p.uv_overlap_tolerance_m) {
        return Err(Error::msg("UV0 overlap tolerance must be between 1e-5 and 0.02 m"));
    }
    if p.unseen != "keep" {
        return Err(Error::msg(format!("projection_bake: unseen '{}' is not ported yet. Valid now: keep", p.unseen)));
    }
    if p.views.is_empty() || p.views.iter().enumerate().any(|(i, v)| p.views[..i].contains(v)) {
        return Err(Error::msg("Provide unique projection views"));
    }
    if let Some([a, b]) = p.head_views_above {
        if a >= b {
            return Err(Error::msg("Head view fade requires Z0 < Z1"));
        }
    }
    if p.padding_px > 128 {
        return Err(Error::msg("Padding must be an integer in 0..128"));
    }
    let manifest: Value = serde_json::from_slice(&std::fs::read(p.dir.join("source.json")).map_err(|e| Error::msg(format!("{}/source.json: {e}", p.dir.display())))?)
        .map_err(|e| Error::msg(format!("source.json: {e}")))?;
    let mut views = vec![];
    for name in &p.views {
        let vj = manifest.get("views").and_then(|v| v.get(name)).ok_or_else(|| {
            let have: Vec<String> = manifest.get("views").and_then(|v| v.as_object()).map(|o| o.keys().cloned().collect()).unwrap_or_default();
            Error::msg(format!("projection_bake: source.json has no view '{name}'. Views: {}", have.join(", ")))
        })?;
        views.push(View::from_json(name, vj)?);
    }
    let surfs = if p.geometry == "npz" { surfaces_from_npz(scene, &p.dir, &manifest)? } else { surfaces(scene, &mesh_objects(scene, &p.objects)?)? };
    // Paintings (cv2.imread BGR -> RGB float32), guards, linear colour.
    let paintings: Vec<Painting> = p
        .views
        .par_iter()
        .map(|name| -> Result<Painting> {
            let img = read_image(&p.dir.join(format!("painted-{name}.png")), 3)?;
            let f: Vec<f32> = img.px.iter().map(|&b| b as f32).collect();
            let guard = background_guard(&f, img.w, img.h, p.background_inset_px)?;
            let lin = f.iter().map(|&v| srgb_to_linear32(v)).collect();
            Ok(Painting { w: img.w, h: img.h, lin, guard })
        })
        .collect::<Result<Vec<_>>>()?;
    let depths: Vec<Vec<f32>> = views.par_iter().map(|v| depth_map(v, &surfs, p.depth_px)).collect();
    let max_size = views.iter().map(|v| v.size).fold(f64::NEG_INFINITY, f64::max);
    let t_prep = t0.elapsed().as_secs_f64();

    let mut out = vec![];
    let mats = scene.materials();
    let names: Vec<String> = (0..mats.len()).map(|i| scene.material_name(i)).collect();
    for (i, n) in names.iter().enumerate() {
        if names[..i].contains(n) {
            return Err(Error::msg("Projection requires unambiguous material names"));
        }
    }
    for (mi, mat) in mats.iter().enumerate() {
        let selected: Vec<&Surface> = surfs.iter().filter(|s| s.material == Some(mi)).collect();
        if selected.is_empty() {
            continue;
        }
        let pbr = mat.get("pbrMetallicRoughness");
        for info in [pbr.and_then(|x| x.get("baseColorTexture")), pbr.and_then(|x| x.get("metallicRoughnessTexture")), mat.get("normalTexture"), mat.get("occlusionTexture")].into_iter().flatten() {
            if info.get("texCoord").and_then(|v| v.as_u64()).unwrap_or(0) != 0 || info.get("extensions").and_then(|e| e.get("KHR_texture_transform")).is_some() {
                return Err(Error::msg("Projection requires untransformed UV0 for every PBR channel"));
            }
        }
        let tex_index = |v: Option<&Value>| v.and_then(|t| t.get("index")).and_then(|i| i.as_u64()).map(|i| i as usize);
        let base_tex = tex_index(pbr.and_then(|x| x.get("baseColorTexture"))).ok_or_else(|| Error::msg(format!("No base color texture: {}", names[mi])))?;
        let base_img = decode_image(&texture_bytes(scene, base_tex)?, 4)?;
        let (w, h) = if p.source_resolution { (base_img.w, base_img.h) } else { (p.size_px[0], p.size_px[1]) };
        let to_f = |img: &Img| -> Vec<f32> { img.px.iter().map(|&b| b as f32).collect() };
        let original_rgba = resize_linear(&to_f(&base_img), base_img.w, base_img.h, 4, w, h);

        // UV0 raster: samples in the Python order.
        struct Tri<'a> {
            s: &'a Surface,
            t: usize,
        }
        let mut tris = vec![];
        for s in &selected {
            for t in 0..s.tri_count() {
                tris.push(Tri { s, t });
            }
        }
        // Validate UVs first (same error as the tool).
        for tr in &tris {
            for k in 0..3 {
                let q = tr.s.uv[3 * tr.t + k];
                let v = 1.0f32 - q[1];
                if !q[0].is_finite() || !v.is_finite() || q[0] < -1e-6 || v < -1e-6 || q[0] > 1.0 + 1e-6 || v > 1.0 + 1e-6 {
                    return Err(Error::msg("Projection requires finite, packed UV0 in [0,1]"));
                }
            }
        }
        struct Sample {
            x: u32,
            y: u32,
            pos: [f32; 3],
            color: [f32; 3],
            wsum: f32,
        }
        let per_tri: Vec<Vec<Sample>> = tris
            .par_iter()
            .map(|tr| {
                let s = tr.s;
                let c = 3 * tr.t;
                let uv = [0, 1, 2].map(|k| DVec2::new(s.uv[c + k][0] as f64, (1.0f32 - s.uv[c + k][1]) as f64));
                let pv = [s.p[c], s.p[c + 1], s.p[c + 2]];
                let nv = [s.n[c], s.n[c + 1], s.n[c + 2]];
                let mut res = vec![];
                samples(uv, [w, h], true, |x, y, b| {
                    let point = bary3(b, pv);
                    let mut normal = bary3(b, nv);
                    normal /= normal.length().max(1e-9);
                    let mut color = [0f32; 3];
                    let mut wsum = 0f32;
                    for (vi, view) in views.iter().enumerate() {
                        let (proj, z) = view.project(point);
                        let facing = normal.dot(view.toward_camera(point)).max(0.0);
                        let visible = visible_depth(&depths[vi], p.depth_px, p.depth_px, proj, z, view.size * 0.0015);
                        let f = &p.fits[vi];
                        let al = DVec2::new(proj.x * f[0][0] + proj.y * f[0][1] + f[0][2], proj.x * f[1][0] + proj.y * f[1][1] + f[1][2]);
                        let edge = al.x.min(al.y).min(1.0 - al.x.max(al.y));
                        let detail = 36f64.min((max_size / view.size).powi(2));
                        let pt = &paintings[vi];
                        let guard = image_sample(&pt.guard, pt.w, pt.h, 1, 0, al);
                        let mut weight = facing.powf(4.0) * (visible as u8 as f64) * (edge / 0.015).clamp(0.0, 1.0) * detail * guard as f64;
                        if let Some([lo, hi]) = p.head_views_above {
                            if view.name.starts_with("face-") {
                                weight *= ((point.z - lo) / (hi - lo)).clamp(0.0, 1.0);
                            }
                        }
                        for k in 0..3 {
                            let sv = image_sample(&pt.lin, pt.w, pt.h, 3, k, al);
                            color[k] = (color[k] as f64 + sv as f64 * weight) as f32;
                        }
                        wsum = (wsum as f64 + weight) as f32;
                    }
                    res.push(Sample { x: x as u32, y: y as u32, pos: [point.x as f32, point.y as f32, point.z as f32], color, wsum });
                });
                res
            })
            .collect();
        let mut rgb = vec![[0f32; 3]; w * h];
        let mut total = vec![0f32; w * h];
        let mut occupied = vec![false; w * h];
        let mut positions = vec![[0f32; 3]; w * h];
        for list in per_tri.iter() {
            for sm in list {
                let i = sm.y as usize * w + sm.x as usize;
                if occupied[i] {
                    let q = positions[i];
                    // numpy: positions (f32) - points (f64), norm in f64.
                    let d = ((q[0] as f64 - sm.pos[0] as f64).powi(2) + (q[1] as f64 - sm.pos[1] as f64).powi(2) + (q[2] as f64 - sm.pos[2] as f64).powi(2)).sqrt();
                    if d > p.uv_overlap_tolerance_m {
                        return Err(Error::msg(format!(
                            "Overlapping UV0 charts refer to different surfaces at pixel [{}, {}] ({d:.6} m apart); repack before projection",
                            sm.x, sm.y
                        )));
                    }
                }
                occupied[i] = true;
                positions[i] = sm.pos;
            }
            for sm in list {
                if sm.wsum > 0.025f32 {
                    let i = sm.y as usize * w + sm.x as usize;
                    for k in 0..3 {
                        rgb[i][k] += sm.color[k];
                    }
                    total[i] += sm.wsum;
                }
            }
        }
        let painted: Vec<bool> = total.iter().map(|&t| t > 0.025f32).collect();
        let n_painted = (0..w * h).filter(|&i| painted[i] && occupied[i]).count();
        if n_painted == 0 {
            return Err(Error::msg(format!("No registered view paints {}; retain source and fix coverage", names[mi])));
        }
        let mut result: Vec<f32> = (0..w * h).flat_map(|i| [original_rgba[i * 4], original_rgba[i * 4 + 1], original_rgba[i * 4 + 2]]).collect();
        for i in 0..w * h {
            if painted[i] {
                for k in 0..3 {
                    result[i * 3 + k] = linear_to_srgb32(rgb[i][k] / total[i]);
                }
            }
        }
        // ORM: R occlusion, G roughness, B metallic.
        let orm_tex = tex_index(pbr.and_then(|x| x.get("metallicRoughnessTexture")));
        let ao_tex = tex_index(mat.get("occlusionTexture"));
        let normal_tex = tex_index(mat.get("normalTexture"));
        let load3 = |t: usize| -> Result<Vec<f32>> {
            let img = decode_image(&texture_bytes(scene, t)?, 3)?;
            Ok(resize_linear(&to_f(&img), img.w, img.h, 3, w, h))
        };
        let mut orm = match orm_tex {
            Some(t) => load3(t)?,
            None => {
                let rough = pbr.and_then(|x| x.get("roughnessFactor")).and_then(|v| v.as_f64()).unwrap_or(1.0);
                let metal = pbr.and_then(|x| x.get("metallicFactor")).and_then(|v| v.as_f64()).unwrap_or(1.0);
                (0..w * h).flat_map(|_| [255.0f32, (255.0 * rough) as f32, (255.0 * metal) as f32]).collect()
            }
        };
        let ao = match ao_tex {
            Some(t) => Some(load3(t)?),
            None => None,
        };
        for i in 0..w * h {
            orm[i * 3] = ao.as_ref().map(|a| a[i * 3]).unwrap_or(255.0);
        }
        let mut normal: Vec<f32> = match normal_tex {
            Some(t) => {
                let raw = load3(t)?;
                let mut o = vec![0f32; raw.len()];
                for i in 0..w * h {
                    let v = [raw[i * 3] / 127.5f32 - 1.0, raw[i * 3 + 1] / 127.5f32 - 1.0, raw[i * 3 + 2] / 127.5f32 - 1.0];
                    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    let ok = len > 1e-6f32;
                    let mut u = if ok { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 0.0] };
                    if !ok {
                        u[2] = 1.0;
                    }
                    for k in 0..3 {
                        o[i * 3 + k] = (u[k] + 1.0) * 127.5;
                    }
                }
                o
            }
            None => (0..w * h).flat_map(|_| [127.5f32, 127.5, 255.0]).collect(),
        };
        let mut albedo: Vec<f32> = (0..w * h).flat_map(|i| [result[i * 3], result[i * 3 + 1], result[i * 3 + 2], original_rgba[i * 4 + 3]]).collect();
        let gutter = edt::pad_maps(&mut [&mut albedo, &mut orm, &mut normal], &[4, 3, 3], &occupied, w, h, p.padding_px);
        let q = |v: &[f32]| -> Vec<u8> { v.iter().map(|x| x.clamp(0.0, 255.0).round_ties_even() as u8).collect() };
        let n_occ = occupied.iter().filter(|&&o| o).count();
        let record = json!({
            "material": names[mi],
            "occupied_texels": n_occ,
            "painted_texels": n_painted,
            "unseen_texels_keep_provider": (0..w * h).filter(|&i| occupied[i] && !painted[i]).count(),
            "texture_size": [w, h],
            "padding_px": p.padding_px,
            "gutter_texels": gutter,
            "unseen_texels": p.unseen,
        });
        out.push(MaterialMaps {
            material: mi,
            name: names[mi].clone(),
            w,
            h,
            albedo: q(&albedo),
            orm: q(&orm),
            normal: q(&normal),
            record,
            orm_texture: orm_tex,
            base_texture: base_tex,
            normal_texture: normal_tex,
            ao_texture: ao_tex,
        });
    }
    let report = json!({
        "schema": 1,
        "generator": "hcsmith projection_bake",
        "views": p.views,
        "materials": out.iter().map(|m| m.record.clone()).collect::<Vec<_>>(),
        "normals": "authored UV0 tangent normals, linear vector filtering and normalization; +Y",
        "orm": "linear R=occlusion G=roughness B=metallic; authored channels retained",
        "albedo": "sRGB storage, linear-light projection blending; source alpha retained",
        "background_guard_px": 4.0,
        "background_inset_px": p.background_inset_px,
        "head_views_above": p.head_views_above,
        "uv_overlap_tolerance_m": p.uv_overlap_tolerance_m,
        "depth_px": p.depth_px,
        "time_s": {"prepare": t_prep, "total": t0.elapsed().as_secs_f64()},
    });
    Ok((out, report))
}

/// Put the baked maps into the scene materials (copy-on-write textures; samplers kept), as the tool does.
pub fn apply_maps(scene: &mut Scene, maps: &[MaterialMaps]) -> Result<Value> {
    let mut out = vec![];
    for m in maps {
        let add = |scene: &mut Scene, old: Option<usize>, kind: &str, png: Vec<u8>| -> usize {
            let ti = scene.add_texture(&format!("{}_projection_{kind}", m.name), png);
            if let Some(o) = old {
                if let Some(sampler) = scene.textures()[o].get("sampler").cloned() {
                    scene.array_mut("textures")[ti]["sampler"] = sampler;
                }
            }
            ti
        };
        let a = add(scene, Some(m.base_texture), "albedo", png_bytes(m.w, m.h, 4, &m.albedo)?);
        let o = add(scene, m.orm_texture, "orm", png_bytes(m.w, m.h, 3, &m.orm)?);
        let n = add(scene, m.normal_texture, "normal", png_bytes(m.w, m.h, 3, &m.normal)?);
        let mut ao = o;
        if let Some(at) = m.ao_texture {
            if scene.textures()[at].get("sampler") != scene.textures()[o].get("sampler") {
                let mut copy = scene.textures()[at].clone();
                copy["source"] = scene.textures()[o]["source"].clone();
                if let Some(obj) = copy.as_object_mut() {
                    obj.remove("extensions");
                }
                let tx = scene.array_mut("textures");
                tx.push(copy);
                ao = tx.len() - 1;
            }
        }
        let mats = scene.array_mut("materials");
        let mat = &mut mats[m.material];
        if mat.get("pbrMetallicRoughness").is_none() {
            mat["pbrMetallicRoughness"] = json!({});
        }
        let pbr = &mut mat["pbrMetallicRoughness"];
        pbr["baseColorTexture"]["index"] = json!(a);
        if m.orm_texture.is_none() {
            pbr["roughnessFactor"] = json!(1.0);
            pbr["metallicFactor"] = json!(1.0);
            pbr["metallicRoughnessTexture"] = json!({"index": o});
        } else {
            pbr["metallicRoughnessTexture"]["index"] = json!(o);
        }
        if mat.get("occlusionTexture").is_none() {
            mat["occlusionTexture"] = json!({"index": ao});
        } else {
            mat["occlusionTexture"]["index"] = json!(ao);
        }
        if mat.get("normalTexture").is_none() {
            mat["normalTexture"] = json!({"index": n});
        } else {
            mat["normalTexture"]["index"] = json!(n);
        }
        out.push(json!({"material": m.name, "textures": {"albedo": a, "orm": o, "normal": n, "occlusion": ao}}));
    }
    Ok(json!(out))
}

/// Write the maps as `baked-NN-{albedo,orm,normal}.png` (NN = material index) and `bake.json`.
pub fn write_maps(dir: &Path, maps: &[MaterialMaps], report: &Value) -> Result<Vec<String>> {
    let mut files = vec![];
    for m in maps {
        for (kind, c, px) in [("albedo", 4, &m.albedo), ("orm", 3, &m.orm), ("normal", 3, &m.normal)] {
            let f = dir.join(format!("baked-{:02}-{kind}.png", m.material));
            write_file(&f, &png_bytes(m.w, m.h, c, px)?)?;
            files.push(f.to_string_lossy().to_string());
        }
    }
    write_file(&dir.join("bake.json"), (serde_json::to_string_pretty(report).unwrap() + "\n").as_bytes())?;
    Ok(files)
}
