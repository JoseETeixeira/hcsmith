//! hcsmith-bake: texture bake for hcsmith (headless, CPU).
//!
//! Ported from Blender 5.2 (commit fbe6228): UV raster (`zbuf.cc`, `bake.cc`), cage rays (`bake.cc`),
//! normal space conversion (`bake.cc`), 8-bit normal bias (`object_bake_api.cc`), margin "extend"
//! (`imbuf/intern/filter.cc`). These parts are GPL-2.0-or-later and the Cycles parts are Apache-2.0, so this crate is GPL-3.0-or-later.
//! The pass values follow Cycles (`init_from_bake.h`, `shade_surface.h`, Apache-2.0).
//! See `bake/PORTED.md` for the function list.
//!
//! Op: `bake` (see `register`). Space: Z-up world metres. Images: glTF convention (row 0 = V 0 = top).

pub mod cage;
/// Light bake passes `diffuse` and `combined` (lane M6-D).
pub mod combined;
pub mod custom_normals;
pub mod edt;
pub mod fileio;
pub mod ggx;
pub mod project;
pub mod project_op;
pub mod margin;
pub mod light;
pub mod material;
/// Node-tree emission evaluator for pass emission (lane M6-E).
pub mod nodes;
pub mod passes;
pub mod raster;
pub mod tangent;
pub mod tess;
/// `texture_layers` op (Ucupaint port, lane M4b-C).
pub mod texlayers;

use cage::HighSet;
use glam::Vec4;
use hcsmith_core::bvh::Bvh;
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Param, Registry, choice, opt, req};
use hcsmith_core::{Error, Result, Scene};
use passes::{Axis, Pass, Space};
use serde_json::{Value, json};
use std::sync::Arc;

pub const SPACES: &[&str] = &["tangent", "object", "world"];
pub const MARGIN_TYPES: &[&str] = &["extend", "adjacent_faces"];
pub const COLOR_SPACES: &[&str] = &["srgb", "linear"];
pub const TARGET_SLOTS: &[&str] = &["baseColorTexture", "normalTexture", "occlusionTexture", "emissiveTexture"];

/// All bake settings (units in the names).
#[derive(Clone, Debug)]
pub struct BakeParams {
    pub pass: Pass,
    pub low: String,
    pub high: Vec<String>,
    pub width_px: usize,
    pub height_px: usize,
    pub uv_set: usize,
    pub margin_px: usize,
    /// "extend" or "adjacent_faces" (Blender margin types).
    pub margin_type: String,
    /// adjacent_faces: join mesh edges by vertex position (the glTF split at UV seams is undone).
    pub margin_weld: bool,
    /// The low object as after a Blender glTF import with merge_vertices and shade_smooth_by_angle (cage ray normals).
    pub low_smooth_angle_deg: Option<f32>,
    pub cage_extrusion_m: f32,
    pub max_ray_distance_m: f32,
    pub normal_space: Space,
    pub swizzle: [Axis; 3],
    pub samples: u32,
    pub ao_distance_m: f64,
    /// AO occluders (object names). None = the high objects (or the low object when `high` is empty).
    pub occluders: Option<Vec<String>>,
    pub bit_depth: u8,
    pub srgb: bool,
    pub source_slot: String,
    pub threads: usize,
    /// Use the normal texture of the high material (normal and AO passes), as Blender/Cycles does.
    pub high_normal_map: bool,
    /// Passes diffuse and combined: the Blender `pass_filter` flags.
    pub pass_filter: combined::PassFilter,
    /// Passes diffuse and combined: random seed (Cycles `seed`).
    pub seed: u32,
}

impl BakeParams {
    pub fn new(pass: Pass, low: &str, high: &[&str], size_px: usize) -> BakeParams {
        BakeParams {
            pass,
            low: low.into(),
            high: high.iter().map(|s| s.to_string()).collect(),
            width_px: size_px,
            height_px: size_px,
            uv_set: 0,
            margin_px: 16,
            margin_type: "extend".into(),
            margin_weld: false,
            low_smooth_angle_deg: None,
            cage_extrusion_m: 0.0,
            max_ray_distance_m: 0.0,
            normal_space: Space::Tangent,
            swizzle: [Axis { index: 0, sign: 1.0 }, Axis { index: 1, sign: 1.0 }, Axis { index: 2, sign: 1.0 }],
            samples: match pass {
                Pass::Ao => 64,
                Pass::Diffuse | Pass::Combined => 128,
                _ => 1,
            },
            ao_distance_m: 10.0,
            occluders: None,
            bit_depth: 8,
            srgb: pass.default_srgb(),
            source_slot: "baseColorTexture".into(),
            threads: default_threads(),
            high_normal_map: true,
            pass_filter: combined::PassFilter::default(),
            seed: 0,
        }
    }
}

pub fn default_threads() -> usize {
    std::env::var("HCSMITH_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(4).clamp(1, 32)
}

/// Bake result: the final image and counts.
pub struct BakeImage {
    pub width: usize,
    pub height: usize,
    /// Final values per texel, glTF row order (row 0 = top). 8-bit: 0..255; 16-bit: 0..65535.
    pub rgb: Vec<[u16; 3]>,
    pub bit_depth: u8,
    /// Float values before quantization (glTF row order), for parity tests. Margin texels included.
    pub float_rgba: Vec<[f32; 4]>,
    /// Mask per texel (glTF row order): 0 empty, 1 baked, 2 margin.
    pub mask: Vec<u8>,
    pub stats: Value,
}

/// Run a bake on a scene.
pub fn bake(scene: &Scene, p: &BakeParams) -> Result<BakeImage> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(p.threads).build().map_err(|e| Error::msg(format!("thread pool: {e}")))?;
    pool.install(|| bake_inner(scene, p))
}

fn find(scene: &Scene, name: &str, what: &str) -> Result<usize> {
    scene.find_object(name).map_err(|e| Error::msg(format!("bake: {what}: {e}")))
}

/// Objects for a list of names or globs. A glob does not select `skip` (the low object); an exact
/// name of the low object in `high` is an error (checked before).
fn resolve(scene: &Scene, pats: &[String], skip: usize, what: &str) -> Result<Vec<usize>> {
    let mut out = vec![];
    for pat in pats {
        let nodes = scene.select_objects(pat).map_err(|e| Error::msg(format!("bake: {what}: {e}")))?;
        let nodes: Vec<usize> = nodes.into_iter().filter(|&n| n != skip).collect();
        if nodes.is_empty() {
            return Err(Error::msg(format!("bake: {what}: '{pat}' matches only the low object. Objects: {}", scene.object_names().join(", "))));
        }
        for n in nodes {
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    Ok(out)
}

fn bake_inner(scene: &Scene, p: &BakeParams) -> Result<BakeImage> {
    let t0 = std::time::Instant::now();
    let (w, h) = (p.width_px, p.height_px);
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err(Error::msg(format!("bake: size_px must be 1..16384, got {w} x {h}")));
    }
    let low_node = find(scene, &p.low, "low")?;
    if p.high.iter().any(|x| x == &p.low) {
        return Err(Error::msg(format!("bake: the low object '{}' is also in 'high'. Remove it from 'high' (Blender hides the active object from rays)", p.low)));
    }
    if p.pass == Pass::Normal && p.high.is_empty() {
        return Err(Error::msg("bake: pass 'normal' needs at least one 'high' object (the low surface normal is the flat colour 128,128,255). Valid passes with no high: ao, base_color, emission, roughness, metallic, texture"));
    }
    let mut low = tess::BakeMesh::from_scene(scene, low_node)?;
    if let Some(deg) = p.low_smooth_angle_deg {
        low.smooth_by_angle((deg as f64).to_radians() as f32);
    }
    if !low.has_uv(p.uv_set) {
        let have: Vec<String> = (0..low.uvs.len()).filter(|&s| low.has_uv(s)).map(|s| format!("{s}")).collect();
        return Err(Error::msg(format!(
            "bake: object '{}' has no UV set {} (TEXCOORD_{}). UV sets: {}. Make UVs first (for example the uv_unwrap op)",
            p.low,
            p.uv_set,
            p.uv_set,
            if have.is_empty() { "(none)".into() } else { have.join(", ") }
        )));
    }
    let mut highs = Vec::new();
    for node in resolve(scene, &p.high, low_node, "high")? {
        highs.push(tess::BakeMesh::from_scene(scene, node)?);
    }
    // Materials: always read (normal maps and metallic matter for normal and AO too).
    let mut mats_all = material::Materials::load(scene)?;
    let use_map = p.high_normal_map && matches!(p.pass, Pass::Normal | Pass::Ao);
    {
        let surf: Vec<&mut tess::BakeMesh> = if highs.is_empty() { vec![&mut low] } else { highs.iter_mut().collect() };
        for bm in surf {
            let used: Vec<usize> = bm.prims.iter().filter_map(|pr| pr.material).collect();
            let slots: Vec<&str> = match p.pass {
                Pass::BaseColor => vec!["baseColorTexture"],
                Pass::Emission => vec!["emissiveTexture"],
                Pass::Roughness | Pass::Metallic => vec!["metallicRoughnessTexture"],
                Pass::Normal => vec!["normalTexture", "metallicRoughnessTexture", "baseColorTexture"],
                Pass::Ao => vec!["normalTexture", "metallicRoughnessTexture"],
                Pass::Position => vec![],
                Pass::Diffuse | Pass::Combined => vec!["baseColorTexture", "metallicRoughnessTexture", "emissiveTexture", "normalTexture"],
                Pass::Texture if p.source_slot.starts_with("debug_") => vec!["normalTexture", "metallicRoughnessTexture", "baseColorTexture"],
                Pass::Texture => vec![p.source_slot.as_str()],
            };
            mats_all.decode_for(scene, &used, &slots)?;
            if use_map || (p.high_normal_map && matches!(p.pass, Pass::Diffuse | Pass::Combined)) || (p.pass == Pass::Texture && p.source_slot.starts_with("debug_")) {
                // MikkTSpace of the surface mesh for the normal map UV set (first material that has one).
                let set = used.iter().find_map(|&mi| mats_all.mats.get(mi).and_then(|mt| mt.slots.get("normalTexture")).map(|r| r.uv_set));
                if let Some(set) = set {
                    if bm.has_uv(set) {
                        bm.ensure_tangents(set);
                    }
                }
            }
        }
    }
    let t_load = t0.elapsed().as_secs_f64();
    // 1. UV raster.
    let mut px = raster::populate(&low, p.uv_set, w, h);
    let covered = px.iter().filter(|q| q.prim >= 0).count();
    // 2. Surface points.
    let high_set = HighSet::new(highs.iter().collect());
    let t_bvh = t0.elapsed().as_secs_f64();
    let hits = if highs.is_empty() { cage::self_hits(&low, &px) } else { cage::cast_all(&low, &mut px, &high_set, p.cage_extrusion_m, p.max_ray_distance_m) };
    let hit_count = hits.iter().filter(|x| x.is_some()).count();
    let t_rays = t0.elapsed().as_secs_f64();
    // 3. Pass values.
    let light_vals = if matches!(p.pass, Pass::Diffuse | Pass::Combined) {
        let lb = combined::LightBake { pass: p.pass, filter: p.pass_filter, samples: p.samples.max(1), seed: p.seed, use_map: p.high_normal_map };
        Some(combined::evaluate(scene, &low, &high_set, &hits, &px, &mut mats_all, &lb)?)
    } else {
        None
    };
    // Pass emission: materials with a shader node tree (extras.hcsmith_nodes) use the node evaluator.
    let node_mats = if p.pass == Pass::Emission {
        let surf: Vec<&tess::BakeMesh> = if highs.is_empty() { vec![&low] } else { highs.iter().collect() };
        let used: Vec<usize> = surf.iter().flat_map(|bm| bm.prims.iter().filter_map(|pr| pr.material)).collect();
        let nm = nodes::NodeMats::load(scene, &used)?;
        if nm.trees.is_empty() { None } else { Some(nm) }
    } else {
        None
    };
    let mats = Some(mats_all);
    let mut occ: Vec<Bvh> = vec![];
    // Scene node of each occluder BVH (used to skip the shaded triangle itself, as Cycles does).
    let mut occ_nodes: Vec<usize> = vec![];
    if p.pass == Pass::Ao {
        match &p.occluders {
            Some(list) => {
                for node in resolve(scene, list, usize::MAX, "occluders")? {
                    occ.push(Bvh::new(tess::BakeMesh::from_scene(scene, node)?.world_tris()));
                    occ_nodes.push(node);
                }
            }
            None => {
                if highs.is_empty() {
                    occ.push(Bvh::new(low.world_tris()));
                    occ_nodes.push(low.node);
                } else {
                    // Reuse the high BVHs (same triangles).
                    occ_nodes = highs.iter().map(|m| m.node).collect();
                }
            }
        }
    }
    let occ_ref: &[Bvh] = if p.pass == Pass::Ao && p.occluders.is_none() && !highs.is_empty() { &high_set.bvhs } else { &occ };
    let occ_set = passes::Occluders { bvhs: occ_ref, nodes: &occ_nodes };
    let vals = match (light_vals, &node_mats) {
        (Some(v), _) => v,
        (None, Some(nm)) => nodes::evaluate(&low, &high_set, &hits, mats.as_ref().expect("materials"), nm),
        (None, None) => passes::evaluate(p.pass, &low, &high_set, &hits, mats.as_ref(), &occ_set, p.samples.max(1), p.ao_distance_m, &p.source_slot, use_map),
    };
    let t_pass = t0.elapsed().as_secs_f64();
    // 4. Buffer in Blender row order (row 0 = bottom).
    if p.pass == Pass::Normal && p.normal_space == Space::Tangent {
        low.ensure_tangents(p.uv_set);
    }
    let tangent = p.pass == Pass::Normal && p.normal_space == Space::Tangent;
    let mut buf = vec![[0f32; 4]; w * h];
    let mut mask = vec![margin::MASK_NULL; w * h];
    for i in 0..w * h {
        match vals[i] {
            Some(v) => {
                mask[i] = margin::MASK_USED;
                buf[i] = match p.pass {
                    Pass::Normal => {
                        let n = v.truncate();
                        let c = match p.normal_space {
                            Space::Tangent => passes::compress(passes::world_to_tangent(&low, &px[i], n), &p.swizzle),
                            Space::Object => passes::compress(passes::world_to_object(&low, n), &p.swizzle),
                            Space::World => passes::compress(n, &p.swizzle),
                        };
                        [c[0], c[1], c[2], 1.0]
                    }
                    _ => v.to_array(),
                };
            }
            None => {
                buf[i] = if tangent { [0.5, 0.5, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] };
            }
        }
    }
    // Colour management: scene linear to sRGB for colour passes on an sRGB target.
    if p.srgb {
        for b in buf.iter_mut() {
            for c in 0..3 {
                b[c] = material::linear_to_srgb(b[c]);
            }
        }
    }
    let float_before_q = buf.clone();
    let filled;
    let mut out16 = vec![[0u16; 3]; w * h];
    if p.bit_depth == 8 {
        if tangent {
            // bias_tangent_normal_pixels
            for b in buf.iter_mut() {
                for c in 0..2 {
                    if (b[c] - 0.5).abs() < 1.0 / 255.0 {
                        b[c] = 0.5 + 1e-5;
                    }
                }
            }
        }
        for b in buf.iter_mut() {
            for c in 0..4 {
                b[c] = to_u8(b[c]) as f32;
            }
        }
        filled = apply_margin(&p, &low, &px, &mut buf, &mut mask, w, h, true);
        for (o, b) in out16.iter_mut().zip(&buf) {
            *o = [b[0] as u16, b[1] as u16, b[2] as u16];
        }
    } else {
        filled = apply_margin(&p, &low, &px, &mut buf, &mut mask, w, h, false);
        for (o, b) in out16.iter_mut().zip(&buf) {
            *o = [to_u16(b[0]), to_u16(b[1]), to_u16(b[2])];
        }
    }
    // 5. Flip to glTF row order.
    let rgb = flip_rows(&out16, w, h);
    let mask_out = flip_rows(&mask, w, h);
    let fl = flip_rows(&float_before_q, w, h);
    let stats = stats_json(p, &vals, &buf, covered, hit_count, filled, w, h, [t_load, t_bvh, t_rays, t_pass, t0.elapsed().as_secs_f64()]);
    Ok(BakeImage { width: w, height: h, rgb, bit_depth: p.bit_depth, float_rgba: fl, mask: mask_out, stats })
}

/// Rows in reverse order (Blender row 0 = bottom <-> glTF/PNG row 0 = top).
pub fn flip_rows<T: Clone>(v: &[T], w: usize, h: usize) -> Vec<T> {
    let mut o = Vec::with_capacity(v.len());
    for y in (0..h).rev() {
        o.extend_from_slice(&v[y * w..(y + 1) * w]);
    }
    o
}

/// Blender `unit_float_to_uchar_clamp`.
pub fn to_u8(v: f32) -> u8 {
    if v >= 1.0 - 0.5 / 255.0 {
        255
    } else if v <= 0.0 {
        0
    } else {
        (v * 255.0 + 0.5) as u8
    }
}

/// Blender `unit_float_to_ushort_clamp`.
pub fn to_u16(v: f32) -> u16 {
    if v >= 1.0 - 0.5 / 65535.0 {
        65535
    } else if v <= 0.0 {
        0
    } else {
        (v * 65535.0 + 0.5) as u16
    }
}

#[allow(clippy::too_many_arguments)]
fn stats_json(p: &BakeParams, vals: &[Option<Vec4>], buf: &[[f32; 4]], covered: usize, hits: usize, filled: usize, w: usize, h: usize, t: [f64; 5]) -> Value {
    let r1 = |x: f64| (x * 10.0).round() / 10.0;
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    let maxv = if p.bit_depth == 8 { 255.0 } else { 1.0 };
    let mut check = json!({});
    let used: Vec<usize> = (0..vals.len()).filter(|&i| vals[i].is_some()).collect();
    if !used.is_empty() {
        let n = used.len() as f64;
        match p.pass {
            Pass::Normal => {
                // Decoded z (blue) on baked texels.
                let mut zpos = 0usize;
                let mut mean = [0f64; 3];
                for &i in &used {
                    let b = buf[i];
                    let dz = b[2] as f64 / maxv * 2.0 - 1.0;
                    if dz > 0.0 {
                        zpos += 1;
                    }
                    for c in 0..3 {
                        mean[c] += b[c] as f64 / maxv / n;
                    }
                }
                check = json!({"share_z_positive": r3(zpos as f64 / n), "mean_rgb_0_1": [r3(mean[0]), r3(mean[1]), r3(mean[2])],
                    "hint": "tangent space: flat = (0.5, 0.5, 1.0) = (128,128,255). share_z_positive under 0.8 means rays miss or hit the back side: change cage_extrusion_m / max_ray_distance_m"});
            }
            _ => {
                let mut mean = [0f64; 3];
                let mut lo = f64::MAX;
                let mut hi = f64::MIN;
                for &i in &used {
                    let b = buf[i];
                    for c in 0..3 {
                        mean[c] += b[c] as f64 / maxv / n;
                    }
                    lo = lo.min(b[0] as f64 / maxv);
                    hi = hi.max(b[0] as f64 / maxv);
                }
                check = json!({"mean_rgb_0_1": [r3(mean[0]), r3(mean[1]), r3(mean[2])], "min_r_0_1": r3(lo), "max_r_0_1": r3(hi)});
            }
        }
    }
    json!({
        "pass": PASSES_NAME(p.pass), "size_px": [w, h], "bit_depth": p.bit_depth, "color_space": if p.srgb { "srgb" } else { "linear" },
        "texels_in_uv": covered, "texels_baked": hits, "texels_ray_missed": covered - hits.min(covered), "texels_margin": filled,
        "baked_share_of_uv": if covered > 0 { r3(hits as f64 / covered as f64) } else { 0.0 },
        "ms": {"load": r1(t[0] * 1000.0), "bvh": r1((t[1] - t[0]) * 1000.0), "rays": r1((t[2] - t[1]) * 1000.0), "pass": r1((t[3] - t[2]) * 1000.0), "total": r1(t[4] * 1000.0)},
        "self_check": check,
    })
}

#[allow(non_snake_case)]
fn PASSES_NAME(p: Pass) -> &'static str {
    passes::PASSES[[Pass::Normal, Pass::Ao, Pass::BaseColor, Pass::Emission, Pass::Roughness, Pass::Metallic, Pass::Texture, Pass::Position, Pass::Diffuse, Pass::Combined].iter().position(|x| *x == p).unwrap()]
}

impl BakeImage {
    /// Encode as PNG (RGB, 8 or 16 bit).
    pub fn png_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let enc = image::codecs::png::PngEncoder::new(&mut out);
        use image::ImageEncoder;
        if self.bit_depth == 8 {
            let raw: Vec<u8> = self.rgb.iter().flat_map(|p| [p[0] as u8, p[1] as u8, p[2] as u8]).collect();
            enc.write_image(&raw, self.width as u32, self.height as u32, image::ExtendedColorType::Rgb8).map_err(|e| Error::msg(format!("png encode: {e}")))?;
        } else {
            // The image crate takes 16-bit samples in native byte order and writes them big-endian.
            let raw: Vec<u8> = self.rgb.iter().flat_map(|p| [p[0].to_ne_bytes(), p[1].to_ne_bytes(), p[2].to_ne_bytes()]).flatten().collect();
            enc.write_image(&raw, self.width as u32, self.height as u32, image::ExtendedColorType::Rgb16).map_err(|e| Error::msg(format!("png encode: {e}")))?;
        }
        Ok(out)
    }
}

/// Parse the op arguments into `BakeParams`.
pub fn params_from_args(a: &Args) -> Result<BakeParams> {
    let pass = Pass::parse(&a.str("pass")).ok_or_else(|| Error::msg(format!("bake: bad pass. Valid: {}", passes::PASSES.join(", "))))?;
    let size = a.vec("size_px");
    let (w, h) = (size.first().copied().unwrap_or(1024.0), size.get(1).copied().unwrap_or(1024.0));
    if w.fract() != 0.0 || h.fract() != 0.0 || w < 1.0 || h < 1.0 {
        return Err(Error::msg(format!("bake: size_px must be whole pixels >= 1 (n or [w,h]), got {size:?}")));
    }
    let mut p = BakeParams::new(pass, &a.str("low"), &[], w as usize);
    p.height_px = h as usize;
    p.high = a.strs("high");
    p.uv_set = a.int("uv_set").max(0) as usize;
    p.margin_px = a.int("margin_px").max(0) as usize;
    p.cage_extrusion_m = a.num("cage_extrusion_m") as f32;
    p.max_ray_distance_m = a.num("max_ray_distance_m") as f32;
    if p.cage_extrusion_m < 0.0 || p.max_ray_distance_m < 0.0 {
        return Err(Error::msg("bake: cage_extrusion_m and max_ray_distance_m must be >= 0 metres (0 = no limit for max_ray_distance_m)"));
    }
    p.normal_space = match a.str("normal_space").as_str() {
        "object" => Space::Object,
        "world" => Space::World,
        _ => Space::Tangent,
    };
    let sw = a.strs("swizzle");
    if sw.len() != 3 {
        return Err(Error::msg(format!("bake: swizzle must be 3 axes for R, G, B, for example [\"+X\",\"+Y\",\"+Z\"] (OpenGL, green up) or [\"+X\",\"-Y\",\"+Z\"] (DirectX). Valid axes: {}", passes::SWIZZLE.join(", "))));
    }
    for (k, s) in sw.iter().enumerate() {
        p.swizzle[k] = passes::parse_axis(s).ok_or_else(|| Error::msg(format!("bake: bad swizzle axis '{s}'. Valid: {}", passes::SWIZZLE.join(", "))))?;
    }
    if a.has("samples") {
        let s = a.int("samples");
        if !(1..=4096).contains(&s) {
            return Err(Error::msg(format!("bake: samples must be 1..4096, got {s}")));
        }
        p.samples = s as u32;
    }
    p.ao_distance_m = a.num("ao_distance_m");
    if p.ao_distance_m <= 0.0 {
        return Err(Error::msg("bake: ao_distance_m must be > 0 metres"));
    }
    if a.has("occluders") {
        p.occluders = Some(a.strs("occluders"));
    }
    let bd = a.int("bit_depth");
    if bd != 8 && bd != 16 {
        return Err(Error::msg(format!("bake: bit_depth must be 8 or 16, got {bd}")));
    }
    p.bit_depth = bd as u8;
    if let Some(cs) = a.opt_str("color_space") {
        p.srgb = cs == "srgb";
    }
    p.source_slot = a.str("source_slot");
    if a.has("threads") {
        p.threads = a.int("threads").clamp(1, 32) as usize;
    }
    p.high_normal_map = a.bool("high_normal_map");
    if a.has("pass_filter") {
        p.pass_filter = combined::PassFilter::parse(&a.strs("pass_filter"))?;
    }
    if a.has("seed") {
        p.seed = a.int("seed").max(0) as u32;
    }
    p.margin_type = a.str("margin_type");
    p.margin_weld = a.bool("margin_weld");
    p.low_smooth_angle_deg = a.opt_num("low_smooth_angle_deg").map(|x| x as f32);
    if !MARGIN_TYPES.contains(&p.margin_type.as_str()) {
        return Err(Error::msg(format!("bake: bad margin_type. Valid: {}", MARGIN_TYPES.join(", "))));
    }
    Ok(p)
}

/// Margin of `p.margin_type` (`RE_bake_margin`).
#[allow(clippy::too_many_arguments)]
fn apply_margin(p: &BakeParams, low: &tess::BakeMesh, px: &[raster::BakePixel], buf: &mut [[f32; 4]], mask: &mut [u8], w: usize, h: usize, byte: bool) -> usize {
    // Blender (`object_bake_api.cc` bake_init_api_data) forces "extend" for tangent-space normal bakes.
    let tangent_normal = p.pass == Pass::Normal && p.normal_space == Space::Tangent;
    if p.margin_type == "adjacent_faces" && !tangent_normal {
        let prim: Vec<i32> = px.iter().map(|q| q.prim).collect();
        let uv: Vec<[f32; 2]> = (0..low.tris.len() * 3).map(|c| low.uv_blender(p.uv_set, c).to_array()).collect();
        let tris: Vec<[u32; 3]> = if p.margin_weld {
            let mut ids: std::collections::HashMap<[u32; 3], u32> = std::collections::HashMap::new();
            let canon: Vec<u32> = low.pos.iter().enumerate().map(|(i, q)| *ids.entry(q.to_array().map(f32::to_bits)).or_insert(i as u32)).collect();
            low.tris.iter().map(|t| t.map(|v| canon[v as usize])).collect()
        } else {
            low.tris.clone()
        };
        margin::adjacent_faces(buf, mask, &prim, w, h, p.margin_px, byte, &tris, &uv)
    } else {
        margin::extend(buf, mask, w, h, p.margin_px, byte)
    }
}

fn run_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let p = params_from_args(a)?;
    let out = a.opt_str("out");
    let target = a.opt_str("target_material");
    if out.is_none() && target.is_none() && a.opt_str("out_raw").is_none() {
        return Err(Error::msg("bake: give 'out' (PNG path), 'out_raw' (float RGBA file) and/or 'target_material' (material that gets the image). Nothing would be saved"));
    }
    let img = bake(&ctx.scene, &p)?;
    let png = img.png_bytes()?;
    let mut res = img.stats.clone();
    if let Some(o) = &out {
        let path = ctx.path(o);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&path, &png)?;
        res["out"] = json!(path.to_string_lossy());
    }
    if let Some(o) = a.opt_str("out_raw") {
        let path = ctx.path(&o);
        let mut raw = Vec::with_capacity(img.float_rgba.len() * 16);
        for px in &img.float_rgba {
            for c in px {
                raw.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(&path, raw)?;
        let mut mp = path.clone().into_os_string();
        mp.push(".mask");
        std::fs::write(&mp, &img.mask)?;
        res["out_raw"] = json!(path.to_string_lossy());
    }
    if let Some(mname) = &target {
        let slot = a.opt_str("target_slot").unwrap_or_else(|| default_slot(p.pass).to_string());
        if !TARGET_SLOTS.contains(&slot.as_str()) {
            return Err(Error::msg(format!("bake: bad target_slot '{slot}'. Valid: {}", TARGET_SLOTS.join(", "))));
        }
        let mi = ctx.scene.find_material(mname).map_err(|e| Error::msg(format!("bake: target_material: {e}")))?;
        let tex_name = format!("{}_{}", p.low, PASSES_NAME(p.pass));
        let ti = ctx.scene.add_texture(&tex_name, png);
        let tref = json!({"index": ti, "texCoord": p.uv_set});
        let mats = ctx.scene.array_mut("materials");
        let m = &mut mats[mi];
        match slot.as_str() {
            "baseColorTexture" => {
                if m.get("pbrMetallicRoughness").is_none() {
                    m["pbrMetallicRoughness"] = json!({});
                }
                m["pbrMetallicRoughness"]["baseColorTexture"] = tref;
            }
            "emissiveTexture" => {
                m["emissiveTexture"] = tref;
                let ef = m.get("emissiveFactor").and_then(|v| v.as_array()).map(|a| a.iter().all(|x| x.as_f64() == Some(0.0))).unwrap_or(true);
                if ef {
                    m["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
                }
            }
            s => m[s] = tref,
        }
        res["target"] = json!({"material": mname, "slot": slot, "texture": ti, "texCoord": p.uv_set});
    }
    Ok(res)
}

fn default_slot(p: Pass) -> &'static str {
    match p {
        Pass::Normal => "normalTexture",
        Pass::Ao => "occlusionTexture",
        Pass::Emission => "emissiveTexture",
        _ => "baseColorTexture",
    }
}

pub const OP_DOC: &str = "Bake a texture into the UV map of the low object (Blender bake port, CPU, no window). \
Each texel of the low UV map casts a ray from the low surface (moved out by cage_extrusion_m along the smooth vertex normal) \
inward to the high objects; the first hit within max_ray_distance_m gives the value. Pass normal: high surface normal in \
the low tangent space (MikkTSpace of the low mesh, OpenGL green up by default; flat = 128,128,255). Pass ao: share of \
open cosine-weighted rays (white = open). Passes base_color/emission/roughness/metallic/texture: glTF material values of the \
high surface. With high = [] the low object bakes its own material/AO into the UV set uv_set. Space: Z-up world metres. \
normal_space object/world and pass position use Blender axes (X right, Y back, Z up); for glTF Y-up axes give \
swizzle [\"+X\",\"+Z\",\"-Y\"]. The high normalTexture is applied as Cycles does (high_normal_map = true). \
Pass emission: a material with a node tree (hcsmith node API) gives the Cycles emission of that tree.";

/// Optional choice parameter without a default.
fn opt_choice(name: &'static str, choices: &'static [&'static str], doc: &'static str) -> Param {
    Param { name, ty: PType::Str, default: Some(Value::Null), choices, doc }
}

/// Register the `bake` op. Use the core op `append` to put the high and low objects in one scene.
pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "bake",
        group: "bake",
        doc: OP_DOC,
        params: vec![
            choice("pass", None, passes::PASSES, "what to bake"),
            req("low", PType::Str, "object that receives the texture (its UV set uv_set is the layout)"),
            opt("high", PType::StrList, json!([]), "source objects; [] = bake the low object onto itself (not for pass normal)"),
            opt("size_px", PType::NumOrVec2, json!(1024), "image size in pixels: n or [width, height]"),
            opt("uv_set", PType::Int, json!(0), "UV set of the low object (0 = TEXCOORD_0)"),
            opt("margin_px", PType::Int, json!(16), "texel bleed outside the UV islands, pixels (Blender default 16)"),
            opt("margin_weld", PType::Bool, json!(false), "margin_type adjacent_faces: join mesh edges by vertex position, so the margin also crosses UV seams (Blender: glTF import with merge vertices). false = edges by glTF vertex index (Blender default import)"),
            opt("low_smooth_angle_deg", PType::Num, Value::Null, "cage rays as Blender after a glTF import with merge vertices and shade smooth by this angle: low vertices joined by position, split at sharp edges"),
            choice("margin_type", Some("extend"), MARGIN_TYPES, "margin method: extend = Blender 'Extend'; adjacent_faces = Blender 'Adjacent Faces' (copies texels across mesh edges; see margin_weld). Tangent-space normal bakes always use extend, as in Blender"),
            opt("cage_extrusion_m", PType::Num, json!(0.0), "ray start offset outward from the low surface, metres (Blender cage_extrusion)"),
            opt("max_ray_distance_m", PType::Num, json!(0.0), "longest ray from the start point, metres; 0 = no limit (Blender max_ray_distance)"),
            choice("normal_space", Some("tangent"), SPACES, "pass normal: output space"),
            opt("swizzle", PType::StrList, json!(["+X", "+Y", "+Z"]), "pass normal: axis for R, G, B. [\"+X\",\"+Y\",\"+Z\"] = OpenGL (green up), [\"+X\",\"-Y\",\"+Z\"] = DirectX"),
            opt("samples", PType::Int, Value::Null, "rays per texel: ao default 64; diffuse and combined 128 (paths, sample 0 at the texel centre); other passes 1 (exact texel centre)"),
            opt("pass_filter", PType::StrList, Value::Null, "passes diffuse and combined: Blender bake pass_filter flags (emit, direct, indirect, color, diffuse, glossy, transmission); default all. diffuse without color = light divided by the diffuse colour (Cycles)"),
            opt("seed", PType::Int, json!(0), "passes diffuse and combined: random seed"),
            opt("high_normal_map", PType::Bool, json!(true), "passes normal and ao: apply the normalTexture of the high material (Blender does); false = geometry normals only"),
            opt("ao_distance_m", PType::Num, json!(10.0), "pass ao only: how far away a surface can be and still darken a texel, metres (Blender World > Ambient Occlusion > Distance; default 10 m = Blender with no world). Not a ray setting: cage_extrusion_m and max_ray_distance_m are the ray settings"),
            opt("occluders", PType::StrList, Value::Null, "pass ao: objects that block rays; default = the high objects (or the low object when high = [])"),
            opt("bit_depth", PType::Int, json!(8), "8 or 16 bits per channel PNG"),
            opt_choice("color_space", COLOR_SPACES, "output encoding; default srgb for base_color and emission, linear for normal, ao, roughness, metallic, texture"),
            choice("source_slot", Some("baseColorTexture"), material::SLOTS, "pass texture: material slot of the high object to copy (raw values)"),
            opt("out", PType::Str, Value::Null, "PNG path to write (relative to the script folder)"),
            opt("out_raw", PType::Str, Value::Null, "test output: float32 RGBA before quantization and margin (rows top first) + PATH.mask (u8: 0 empty, 1 baked, 2 margin)"),
            opt("target_material", PType::Str, Value::Null, "material that gets the baked image as a texture (uses texCoord = uv_set)"),
            opt_choice("target_slot", TARGET_SLOTS, "slot in target_material; default: normal->normalTexture, ao->occlusionTexture, emission->emissiveTexture, others->baseColorTexture"),
            opt("threads", PType::Int, Value::Null, "CPU threads (default 4 or env HCSMITH_THREADS)"),
        ],
        run: Arc::new(run_op),
    });
    project_op::register(reg);
    texlayers::register(reg);
}

