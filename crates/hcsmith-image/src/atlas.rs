//! `atlas` op: port of Shotariya's Material Combiner 2.1.3 (`bpy.ops.smc.combiner`,
//! operators/combiner/combiner_ops.py). Lane M4b-A.
//!
//! The steps follow `Combiner.invoke` + `Combiner.execute`:
//!
//! 1. `get_mats_uv`: the UVs of each material, each face moved by `align_uv` (the floor of its
//!    smallest UV, so the face starts in tile (0, 0)). glTF faces are triangles; a vertex that two
//!    triangles move by different tiles is split.
//! 2. `get_duplicates` / `sort_materials`: materials with the same images and factors share a rect.
//! 3. `get_size` (crop on): `uv_size = clip(max uv, 1, 25)`; size = image size x uv_size + padding.
//!    A material without an image gets a 32 px square (`smc_diffuse_size`).
//! 4. `pack`: `BinaryTreeBinPacker` (atlas_pack.rs) in the `_size_sorting` order.
//! 5. `get_atlas` + `_get_uv_image`: each rect gets its image, tiled `uv_size` times from the bottom.
//! 6. `align_uvs`: UV0 of each face goes into its rect.
//! 7. One material for all; the primitives of a mesh that now have equal attributes merge.
//!
//! Differences to the add-on (so that the textured render does not change; see NOTES.md):
//! the UV remap is exact (the add-on maps 1 px inside each rect), the padding gets the wrap
//! continuation of the tiles (the add-on leaves it transparent), the base colour is
//! texture x baseColorFactor (glTF), rect sizes are integers, and the metallicRoughness, normal,
//! occlusion and emissive maps get atlases with the same layout (factors go into the pixels).
//! The sampler wrap modes (repeat, clamp, mirror) are kept: a clamp axis is not moved, a mirror axis
//! moves by even tiles.

use crate::atlas_pack;
use crate::codec::{self, Samples};
use crate::color::{linear_to_srgb, srgb_to_linear};
use crate::imbuf::unit_float_to_uchar_clamp;
use hcsmith_core::mesh::{Attribute, MeshData};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, choice, opt};
use hcsmith_core::scene::Scene;
use hcsmith_core::{Error, Result};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::sync::Arc;

const REPEAT: u32 = 10497;
const CLAMP: u32 = 33071;
const MIRROR: u32 = 33648;

/// The texture slots of a glTF material, in atlas order.
const SLOTS: [&str; 5] = ["baseColor", "metallicRoughness", "normal", "occlusion", "emissive"];
const SUFFIX: [&str; 5] = ["", "_mr", "_normal", "_occlusion", "_emissive"];

#[derive(Clone, Debug, Default)]
struct Tex {
    img: Option<usize>,
    tex_coord: usize,
    wrap: [u32; 2],
}

/// The parts of a glTF material that the atlas uses.
#[derive(Clone, Debug)]
struct Mat {
    tex: [Option<Tex>; 5],
    base: [f32; 4],
    metal: f32,
    rough: f32,
    normal_scale: f32,
    occl_strength: f32,
    emissive: [f32; 3],
    alpha_mode: String,
    cutoff: f32,
    double_sided: bool,
    /// Equal keys share one rect (sort_materials).
    key: String,
}

fn f32s(v: Option<&Value>, d: &[f32]) -> Vec<f32> {
    match v.and_then(|x| x.as_array()) {
        Some(a) => d.iter().enumerate().map(|(i, &dv)| a.get(i).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(dv)).collect(),
        None => d.to_vec(),
    }
}

fn parse_tex(scene: &Scene, t: Option<&Value>, warn: &mut Vec<String>, mat_name: &str) -> Option<Tex> {
    let t = t?;
    let ti = t.get("index")?.as_u64()? as usize;
    let tex = scene.textures().get(ti)?;
    let src = tex
        .get("source")
        .and_then(|v| v.as_u64())
        .or_else(|| tex.get("extensions").and_then(|e| e.as_object()).and_then(|e| e.values().find_map(|x| x.get("source").and_then(|v| v.as_u64()))))
        .map(|v| v as usize);
    let mut wrap = [REPEAT, REPEAT];
    if let Some(s) = tex.get("sampler").and_then(|v| v.as_u64()).and_then(|s| scene.doc().get("samplers").and_then(|a| a.get(s as usize))) {
        wrap = [s.get("wrapS").and_then(|v| v.as_u64()).unwrap_or(10497) as u32, s.get("wrapT").and_then(|v| v.as_u64()).unwrap_or(10497) as u32];
    }
    if t.get("extensions").and_then(|e| e.get("KHR_texture_transform")).is_some() {
        warn.push(format!("atlas: material '{mat_name}': KHR_texture_transform is not baked"));
    }
    Some(Tex { img: src, tex_coord: t.get("texCoord").and_then(|v| v.as_u64()).unwrap_or(0) as usize, wrap })
}

fn parse_mat(scene: &Scene, mi: usize, warn: &mut Vec<String>) -> Mat {
    let m = &scene.materials()[mi];
    let name = scene.material_name(mi);
    let pbr = m.get("pbrMetallicRoughness");
    let g = |k: &str| pbr.and_then(|p| p.get(k));
    let tex = [
        parse_tex(scene, g("baseColorTexture"), warn, &name),
        parse_tex(scene, g("metallicRoughnessTexture"), warn, &name),
        parse_tex(scene, m.get("normalTexture"), warn, &name),
        parse_tex(scene, m.get("occlusionTexture"), warn, &name),
        parse_tex(scene, m.get("emissiveTexture"), warn, &name),
    ];
    let base = f32s(g("baseColorFactor"), &[1.0; 4]);
    let em = f32s(m.get("emissiveFactor"), &[0.0; 3]);
    let num = |v: Option<&Value>, d: f32| v.and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
    let mut mat = Mat {
        tex,
        base: [base[0], base[1], base[2], base[3]],
        metal: num(g("metallicFactor"), 1.0),
        rough: num(g("roughnessFactor"), 1.0),
        normal_scale: num(m.get("normalTexture").and_then(|t| t.get("scale")), 1.0),
        occl_strength: num(m.get("occlusionTexture").and_then(|t| t.get("strength")), 1.0),
        emissive: [em[0], em[1], em[2]],
        alpha_mode: m.get("alphaMode").and_then(|v| v.as_str()).unwrap_or("OPAQUE").to_string(),
        cutoff: num(m.get("alphaCutoff"), 0.5),
        double_sided: m.get("doubleSided").and_then(|v| v.as_bool()).unwrap_or(false),
        key: String::new(),
    };
    if let Some(ext) = m.get("extensions").and_then(|e| e.as_object()) {
        let names: Vec<&str> = ext.keys().map(|s| s.as_str()).collect();
        if !names.is_empty() {
            warn.push(format!("atlas: material '{name}': extensions {} are not kept", names.join(", ")));
        }
    }
    let tk = |t: &Option<Tex>| t.as_ref().map(|t| format!("{:?}/{}/{:?}", t.img, t.tex_coord, t.wrap)).unwrap_or_default();
    mat.key = format!(
        "{}|{}|{}|{}|{}|{:?}|{}|{}|{}|{}|{:?}|{}|{}|{}",
        tk(&mat.tex[0]),
        tk(&mat.tex[1]),
        tk(&mat.tex[2]),
        tk(&mat.tex[3]),
        tk(&mat.tex[4]),
        mat.base,
        mat.metal,
        mat.rough,
        mat.normal_scale,
        mat.occl_strength,
        mat.emissive,
        mat.alpha_mode,
        mat.cutoff,
        mat.double_sided
    );
    mat
}

/// A decoded image: top-down RGBA8.
#[derive(Clone)]
struct Img {
    w: usize,
    h: usize,
    px: Vec<[u8; 4]>,
}

fn decode(bytes: &[u8]) -> std::result::Result<Img, String> {
    let d = codec::decode(bytes)?;
    if d.cmyk {
        return Err("CMYK JPEG is not supported".into());
    }
    let (w, h, c) = (d.width as usize, d.height as usize, d.channels as usize);
    let v: Vec<u8> = match &d.samples {
        Samples::U8(v) => v.clone(),
        Samples::U16(v) => v.iter().map(|&s| ((s as u32 * 255 + 32767) / 65535) as u8).collect(),
    };
    let px = v
        .chunks_exact(c)
        .map(|p| match c {
            1 => [p[0], p[0], p[0], 255],
            2 => [p[0], p[0], p[0], p[1]],
            3 => [p[0], p[1], p[2], 255],
            _ => [p[0], p[1], p[2], p[3]],
        })
        .collect();
    Ok(Img { w, h, px })
}

fn scaled(img: &Img, w: usize, h: usize) -> Img {
    if (img.w, img.h) == (w, h) {
        return img.clone();
    }
    let flat: Vec<u8> = img.px.iter().flat_map(|p| *p).collect();
    let s = crate::scale::box_u8(&flat, img.w, img.h, w, h);
    Img { w, h, px: s.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect() }
}

#[inline]
fn wrap_idx(c: i64, n: i64, mode: u32) -> usize {
    (match mode {
        CLAMP => c.clamp(0, n - 1),
        MIRROR => {
            let m = c.rem_euclid(2 * n);
            if m >= n { 2 * n - 1 - m } else { m }
        }
        _ => c.rem_euclid(n),
    }) as usize
}

/// Tile shift of a face on one axis (`align_uv`): floor of the smallest UV; even tiles on a mirror
/// axis; none on a clamp axis.
#[inline]
fn shift(min: f32, mode: u32) -> f32 {
    if !min.is_finite() {
        return 0.0;
    }
    match mode {
        CLAMP => 0.0,
        MIRROR => 2.0 * (min / 2.0).floor(),
        _ => min.floor(),
    }
}

/// One rect of the atlas (a group of equal materials).
struct Rect {
    mat: usize,
    /// Smallest and largest UV (Blender space, after the face shifts).
    lo: [f32; 2],
    hi: [f32; 2],
    /// Image size of the rect (pixels per UV unit), or None for a colour rect.
    img: Option<(usize, usize)>,
    wrap: [u32; 2],
    /// Content size, padded size, UV origin and extent.
    content: (i64, i64),
    size: (i64, i64),
    origin: [f64; 2],
    ext: [f64; 2],
    fit: (i64, i64),
}

const DOC: &str = "Material Combiner: one atlas and one material for the objects; UV0 remapped.";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "atlas",
        group: "material",
        doc: DOC,
        params: vec![
            opt("objects", PType::StrList, json!("*"), "objects"),
            opt("image", PType::Str, json!(""), "also save the PNG"),
            opt("padding_px", PType::Int, json!(4), "padding"),
            opt("max_px", PType::Int, json!(8192), "size limit"),
            choice("size", Some("auto"), &["auto", "quad", "po2"], "atlas shape"),
        ],
        run: Arc::new(run),
    });
}

/// Blender UV (v up) of a glTF UV: the importer does `v = 1 - v` in float32.
#[inline]
fn bl(uv: &[f32]) -> [f32; 2] {
    [uv[0], -uv[1] + 1.0]
}

/// The atlas UV source: UV set and face shifts of one primitive.
fn prim_uv(md: &MeshData, set: usize) -> Option<&Attribute> {
    md.attr(&format!("TEXCOORD_{set}"))
}

fn run(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let pad = a.int("padding_px");
    let max_px = a.int("max_px");
    // `smc_diffuse_size` (add-on default 32): the square of a material without an image.
    let color_px: i64 = 32;
    if !(0..=256).contains(&pad) || !(8..=32768).contains(&max_px) {
        return Err(Error::msg("op 'atlas': padding_px must be 0..256, max_px 8..32768"));
    }
    let hp = pad / 2;
    let name = "Atlas";
    let mut warn: Vec<String> = Vec::new();

    // Objects and their meshes (a mesh that other objects share is made unique first).
    let mut nodes: Vec<usize> = Vec::new();
    for pat in a.strs("objects") {
        for n in ctx.scene.select_objects(&pat)? {
            if !nodes.contains(&n) {
                nodes.push(n);
            }
        }
    }
    let mut meshes: Vec<usize> = Vec::new();
    for &n in &nodes {
        let Some(m) = ctx.scene.node_mesh(n) else { continue };
        let outside = ctx.scene.nodes().iter().enumerate().any(|(i, nd)| !nodes.contains(&i) && nd.get("mesh").and_then(|v| v.as_u64()) == Some(m as u64));
        let m = if outside { ctx.scene.make_mesh_unique(n)? } else { m };
        if !meshes.contains(&m) {
            meshes.push(m);
        }
    }

    // Primitives to combine and their materials (first-use order).
    let mut prims: Vec<(usize, usize, MeshData)> = Vec::new();
    let mut mats: Vec<usize> = Vec::new();
    for &m in &meshes {
        for (pi, md) in ctx.scene.read_mesh(m)?.into_iter().enumerate() {
            if md.mode != 4 {
                continue;
            }
            let Some(mi) = md.material else { continue };
            if !mats.contains(&mi) {
                mats.push(mi);
            }
            prims.push((m, pi, md));
        }
    }
    if mats.is_empty() {
        return Err(Error::msg("op 'atlas': the objects have no triangles with a material"));
    }
    let infos: Vec<Mat> = mats.iter().map(|&mi| parse_mat(&ctx.scene, mi, &mut warn)).collect();

    // Rects: one for each group of equal materials (get_duplicates).
    let mut rect_of: Vec<usize> = Vec::with_capacity(mats.len());
    let mut rects: Vec<Rect> = Vec::new();
    for (k, info) in infos.iter().enumerate() {
        match (0..k).find(|&j| infos[j].key == info.key) {
            Some(j) => rect_of.push(rect_of[j]),
            None => {
                let wrap = info.tex.iter().flatten().find(|t| t.img.is_some()).map(|t| t.wrap).unwrap_or([REPEAT, REPEAT]);
                rects.push(Rect { mat: k, lo: [0.0; 2], hi: [1.0; 2], img: None, wrap, content: (0, 0), size: (0, 0), origin: [0.0; 2], ext: [1.0; 2], fit: (0, 0) });
                rect_of.push(rects.len() - 1);
            }
        }
    }
    if rects.len() == 1 && mats.len() == 1 {
        return Err(Error::msg("op 'atlas': only one material: nothing to combine"));
    }
    for (k, info) in infos.iter().enumerate() {
        let base_tc = info.tex[0].as_ref().map(|t| t.tex_coord).unwrap_or(0);
        if info.tex.iter().flatten().any(|t| t.tex_coord != base_tc) {
            warn.push("atlas: a material uses two UV sets; the base colour UV set is used for all maps".into());
        }
        if info.tex.iter().flatten().any(|t| t.img.is_some() && t.wrap != rects[rect_of[k]].wrap) {
            warn.push("atlas: the maps of a material have different wrap modes".into());
        }
    }

    // Decoded images.
    let mut images: HashMap<usize, Option<Img>> = HashMap::new();
    for info in &infos {
        for t in info.tex.iter().flatten() {
            let Some(ii) = t.img else { continue };
            if images.contains_key(&ii) {
                continue;
            }
            let dec = match ctx.scene.data.images.get(ii) {
                Some(im) if !im.bytes.is_empty() => decode(&im.bytes).map_err(|e| e.to_string()),
                _ => Err("no image data".to_string()),
            };
            match dec {
                Ok(i) => {
                    images.insert(ii, Some(i));
                }
                Err(e) => {
                    warn.push(format!("atlas: image {ii}: {e}; a colour is used"));
                    images.insert(ii, None);
                }
            }
        }
    }
    let img_of = |t: &Option<Tex>| -> Option<&Img> { t.as_ref().and_then(|t| t.img).and_then(|i| images.get(&i)).and_then(|x| x.as_ref()) };

    // get_mats_uv: shifted UV range of each rect.
    let uv_set = |mi: usize| infos[mats.iter().position(|&x| x == mi).unwrap()].tex[0].as_ref().map(|t| t.tex_coord).unwrap_or(0);
    for (_, _, md) in &prims {
        let mi = md.material.unwrap();
        let k = mats.iter().position(|&x| x == mi).unwrap();
        let r = &mut rects[rect_of[k]];
        let Some(uv) = prim_uv(md, uv_set(mi)) else {
            r.lo = [r.lo[0].min(0.0), r.lo[1].min(0.0)];
            continue;
        };
        for t in 0..md.tri_count() {
            let c = md.tri(t).map(|v| bl(uv.row(v)));
            let sx = shift(c[0][0].min(c[1][0]).min(c[2][0]), r.wrap[0]);
            let sy = shift(c[0][1].min(c[1][1]).min(c[2][1]), r.wrap[1]);
            for p in c {
                let (u, v) = (p[0] - sx, p[1] - sy);
                if u.is_finite() {
                    r.lo[0] = r.lo[0].min(u);
                    r.hi[0] = r.hi[0].max(u);
                }
                if v.is_finite() {
                    r.lo[1] = r.lo[1].min(v);
                    r.hi[1] = r.hi[1].max(v);
                }
            }
        }
    }

    // get_size.
    for r in rects.iter_mut() {
        let info = &infos[r.mat];
        let dims = img_of(&info.tex[0]).map(|i| (i.w, i.h)).or_else(|| {
            let v: Vec<(usize, usize)> = info.tex.iter().filter_map(|t| img_of(t).map(|i| (i.w, i.h))).collect();
            if v.is_empty() { None } else { Some((v.iter().map(|d| d.0).max().unwrap(), v.iter().map(|d| d.1).max().unwrap())) }
        });
        for ax in 0..2 {
            r.origin[ax] = (r.lo[ax] as f64).floor().min(0.0);
            let span = r.hi[ax] as f64 - r.origin[ax];
            if span > 25.0 {
                warn.push(format!("atlas: material '{}': UVs span {span:.1} tiles; the atlas holds 25", ctx.scene.material_name(mats[r.mat])));
            }
            r.ext[ax] = span.clamp(1.0, 25.0);
        }
        r.img = dims;
        r.content = match dims {
            Some((w, h)) => ((w as f64 * r.ext[0] - 1e-3).ceil().max(1.0) as i64, (h as f64 * r.ext[1] - 1e-3).ceil().max(1.0) as i64),
            None => (color_px, color_px),
        };
        r.size = (r.content.0 + pad, r.content.1 + pad);
    }

    // pack, in the `_size_sorting` order (reverse, stable). The 4th key (`img_or_color`) is still
    // None when get_size sorts, so equal sizes keep their order.
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|&i, &j| {
        let (a, b) = (&rects[i], &rects[j]);
        let ka = (a.size.0.max(a.size.1), a.size.0 * a.size.1, a.size.0);
        let kb = (b.size.0.max(b.size.1), b.size.0 * b.size.1, b.size.0);
        kb.cmp(&ka)
    });
    let fits = atlas_pack::pack(&order.iter().map(|&i| rects[i].size).collect::<Vec<_>>());
    for (k, &i) in order.iter().enumerate() {
        rects[i].fit = fits[k].ok_or_else(|| Error::msg("op 'atlas': the packer could not place a rect"))?;
    }
    let pw = rects.iter().map(|r| r.fit.0 + r.size.0).max().unwrap_or(1).max(1);
    let ph = rects.iter().map(|r| r.fit.1 + r.size.1).max().unwrap_or(1).max(1);
    let (aw, ah) = match a.str("size").as_str() {
        "quad" => (pw.max(ph), pw.max(ph)),
        "po2" => ((pw as u64).next_power_of_two() as i64, (ph as u64).next_power_of_two() as i64),
        _ => (pw, ph),
    };
    let (w, h) = (aw as usize, ah as usize);

    // Which maps get an atlas.
    let any_tex = |s: usize| infos.iter().any(|m| img_of(&m.tex[s]).is_some());
    let differ = |f: &dyn Fn(&Mat) -> String| infos.iter().any(|m| f(m) != f(&infos[0]));
    let want = [
        true,
        any_tex(1) || differ(&|m| format!("{}/{}", m.metal, m.rough)),
        any_tex(2),
        any_tex(3),
        any_tex(4) || (differ(&|m| format!("{:?}", m.emissive)) && infos.iter().any(|m| m.emissive != [0.0; 3])),
    ];

    // get_atlas: the pixels of each map.
    let mut atlases: Vec<Option<Vec<[u8; 4]>>> = vec![None; 5];
    for s in 0..5 {
        if !want[s] {
            continue;
        }
        let mut px = vec![[0u8; 4]; w * h];
        for r in &rects {
            let m = &infos[r.mat];
            let src = img_of(&m.tex[s]).map(|i| match r.img {
                Some((iw, ih)) if (iw, ih) != (i.w, i.h) => {
                    warn.push(format!("atlas: a {} image is scaled to {iw}x{ih}", SLOTS[s]));
                    scaled(i, iw, ih)
                }
                _ => i.clone(),
            });
            let wrap = m.tex[s].as_ref().map(|t| t.wrap).unwrap_or(r.wrap);
            let opaque = m.alpha_mode == "OPAQUE";
            let srgb_mul = |p: [u8; 4], f: [f32; 3]| -> [u8; 4] {
                if f == [1.0; 3] {
                    return p;
                }
                let c = |k: usize| unit_float_to_uchar_clamp(linear_to_srgb(srgb_to_linear(p[k] as f32 / 255.0) * f[k]));
                [c(0), c(1), c(2), p[3]]
            };
            let col = |f: [f32; 3]| [0, 1, 2].map(|k| unit_float_to_uchar_clamp(linear_to_srgb(f[k])));
            let tf = |p: [u8; 4]| -> [u8; 4] {
                match s {
                    0 => {
                        let mut q = srgb_mul(p, [m.base[0], m.base[1], m.base[2]]);
                        q[3] = if opaque { 255 } else if m.base[3] == 1.0 { p[3] } else { unit_float_to_uchar_clamp(p[3] as f32 / 255.0 * m.base[3]) };
                        q
                    }
                    1 => {
                        let k = |v: u8, f: f32| if f == 1.0 { v } else { unit_float_to_uchar_clamp(v as f32 / 255.0 * f) };
                        [p[0], k(p[1], m.rough), k(p[2], m.metal), 255]
                    }
                    2 => {
                        if m.normal_scale == 1.0 {
                            return [p[0], p[1], p[2], 255];
                        }
                        let n = [p[0], p[1], p[2]].map(|v| v as f32 / 255.0 * 2.0 - 1.0);
                        let n = [n[0] * m.normal_scale, n[1] * m.normal_scale, n[2]];
                        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
                        let e = n.map(|x| unit_float_to_uchar_clamp((x / l + 1.0) * 0.5));
                        [e[0], e[1], e[2], 255]
                    }
                    3 => {
                        let o = unit_float_to_uchar_clamp(1.0 + m.occl_strength * (p[0] as f32 / 255.0 - 1.0));
                        [o, o, o, 255]
                    }
                    _ => {
                        let q = srgb_mul(p, m.emissive);
                        [q[0], q[1], q[2], 255]
                    }
                }
            };
            let constant: [u8; 4] = match s {
                0 => {
                    let c = col([m.base[0], m.base[1], m.base[2]]);
                    [c[0], c[1], c[2], if opaque { 255 } else { unit_float_to_uchar_clamp(m.base[3]) }]
                }
                1 => [255, unit_float_to_uchar_clamp(m.rough), unit_float_to_uchar_clamp(m.metal), 255],
                2 => [128, 128, 255, 255],
                3 => [255, 255, 255, 255],
                _ => {
                    let c = col(m.emissive);
                    [c[0], c[1], c[2], 255]
                }
            };
            let (x0, y0) = (r.fit.0 + hp, r.fit.1 + hp);
            let ch = r.content.1;
            for y in r.fit.1..(r.fit.1 + r.size.1).min(ah) {
                for x in r.fit.0..(r.fit.0 + r.size.0).min(aw) {
                    let v = match &src {
                        Some(i) => {
                            let (iw, ih) = (i.w as i64, i.h as i64);
                            let col = wrap_idx(x - x0 + (r.origin[0] * iw as f64) as i64, iw, wrap[0]);
                            let rb = wrap_idx(y0 + ch - 1 - y + (r.origin[1] * ih as f64) as i64, ih, wrap[1]);
                            tf(i.px[(i.h - 1 - rb) * i.w + col])
                        }
                        None => constant,
                    };
                    px[y as usize * w + x as usize] = v;
                }
            }
        }
        atlases[s] = Some(px);
    }

    // align_uvs + vertex split: the new primitives.
    let mut new_prims: HashMap<usize, Vec<(usize, MeshData)>> = HashMap::new();
    for (m, pi, md) in prims.iter() {
        let mi = md.material.unwrap();
        let k = mats.iter().position(|&x| x == mi).unwrap();
        let r = &rects[rect_of[k]];
        let (x0, y0) = ((r.fit.0 + hp) as f64, (r.fit.1 + hp) as f64);
        let (sx, sy) = match r.img {
            Some((iw, ih)) => (iw as f64, ih as f64),
            None => (r.content.0 as f64 / r.ext[0], r.content.1 as f64 / r.ext[1]),
        };
        let ch = r.content.1 as f64;
        let uv = prim_uv(md, uv_set(mi));
        let mut key: HashMap<(u32, i32, i32), u32> = HashMap::new();
        let mut new_to_old: Vec<u32> = Vec::new();
        let mut new_uv: Vec<f32> = Vec::new();
        let mut idx: Vec<u32> = Vec::with_capacity(md.indices.len());
        for t in 0..md.tri_count() {
            let tri = md.tri(t);
            let c = tri.map(|v| uv.map(|a| bl(a.row(v))).unwrap_or([0.0, 0.0]));
            let shx = shift(c[0][0].min(c[1][0]).min(c[2][0]), r.wrap[0]);
            let shy = shift(c[0][1].min(c[1][1]).min(c[2][1]), r.wrap[1]);
            for (j, &v) in tri.iter().enumerate() {
                let kk = (v as u32, shx as i32, shy as i32);
                let ni = *key.entry(kk).or_insert_with(|| {
                    new_to_old.push(v as u32);
                    let u = (c[j][0] - shx) as f64 - r.origin[0];
                    let vv = (c[j][1] - shy) as f64 - r.origin[1];
                    let px = x0 + u * sx;
                    let py = y0 + ch - vv * sy;
                    new_uv.extend_from_slice(&[(px / w as f64) as f32, (py / h as f64) as f32]);
                    (new_to_old.len() - 1) as u32
                });
                idx.push(ni);
            }
        }
        let (attrs, targets) = md.gather_vertices(&new_to_old);
        let mut nd = MeshData { attrs, targets, indices: idx, mode: 4, material: None };
        nd.set_attr(Attribute { semantic: "TEXCOORD_0".into(), comps: 2, data: new_uv, component_type: hcsmith_core::gltf::FLOAT, normalized: false });
        new_prims.entry(*m).or_default().push((*pi, nd));
    }

    // The material and its textures.
    let mut tex_idx: [Option<usize>; 5] = [None; 5];
    let mut files: Vec<String> = Vec::new();
    let out_path = a.str("image");
    let (mut fw, mut fh) = (w, h);
    if aw.max(ah) > max_px {
        let k = max_px as f64 / aw.max(ah) as f64;
        fw = ((aw as f64 * k).round() as usize).max(1);
        fh = ((ah as f64 * k).round() as usize).max(1);
        warn.push(format!("atlas: the atlas is scaled from {aw}x{ah} to {fw}x{fh} (max_px)"));
    }
    for s in 0..5 {
        let Some(px) = &atlases[s] else { continue };
        let mut flat: Vec<u8> = px.iter().flat_map(|p| *p).collect();
        if (fw, fh) != (w, h) {
            flat = crate::scale::box_u8(&flat, w, h, fw, fh);
        }
        let bytes = codec::encode_png(fw as u32, fh as u32, 4, &Samples::U8(flat)).map_err(Error::msg)?;
        if !out_path.is_empty() {
            let mut p = ctx.path(&out_path);
            if s > 0 {
                let stem = p.file_stem().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
                p.set_file_name(format!("{stem}{}.png", SUFFIX[s]));
            }
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(&p, &bytes)?;
            files.push(p.display().to_string());
        }
        tex_idx[s] = Some(ctx.scene.add_texture(&format!("{name}{}", SUFFIX[s]), bytes));
    }
    let i0 = &infos[0];
    let mut pbr = Map::new();
    pbr.insert("baseColorTexture".into(), json!({"index": tex_idx[0].unwrap()}));
    match tex_idx[1] {
        Some(t) => {
            pbr.insert("metallicRoughnessTexture".into(), json!({"index": t}));
            pbr.insert("metallicFactor".into(), json!(1.0));
            pbr.insert("roughnessFactor".into(), json!(1.0));
        }
        None => {
            pbr.insert("metallicFactor".into(), json!(i0.metal));
            pbr.insert("roughnessFactor".into(), json!(i0.rough));
        }
    }
    let mut mj = Map::new();
    mj.insert("name".into(), json!(name));
    mj.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
    if let Some(t) = tex_idx[2] {
        mj.insert("normalTexture".into(), json!({"index": t}));
    }
    if let Some(t) = tex_idx[3] {
        mj.insert("occlusionTexture".into(), json!({"index": t}));
    }
    match tex_idx[4] {
        Some(t) => {
            mj.insert("emissiveTexture".into(), json!({"index": t}));
            mj.insert("emissiveFactor".into(), json!([1.0, 1.0, 1.0]));
        }
        None if i0.emissive != [0.0; 3] => {
            mj.insert("emissiveFactor".into(), json!(i0.emissive));
        }
        None => {}
    }
    if infos.iter().any(|m| m.emissive.iter().any(|&x| x > 1.0)) {
        warn.push("atlas: an emissive factor above 1 is clipped".into());
    }
    let alpha = if infos.iter().any(|m| m.alpha_mode == "BLEND") {
        "BLEND"
    } else if infos.iter().any(|m| m.alpha_mode == "MASK") {
        "MASK"
    } else {
        "OPAQUE"
    };
    if alpha != "OPAQUE" {
        mj.insert("alphaMode".into(), json!(alpha));
    }
    if alpha == "MASK" {
        let c = infos.iter().find(|m| m.alpha_mode == "MASK").map(|m| m.cutoff).unwrap_or(0.5);
        if infos.iter().any(|m| m.alpha_mode == "MASK" && m.cutoff != c) {
            warn.push("atlas: the materials have different alpha cutoffs".into());
        }
        mj.insert("alphaCutoff".into(), json!(c));
    }
    let ds = infos.iter().any(|m| m.double_sided);
    if ds && infos.iter().any(|m| !m.double_sided) {
        warn.push("atlas: single-sided and double-sided materials are merged as double-sided".into());
    }
    if ds {
        mj.insert("doubleSided".into(), json!(true));
    }
    let new_mat = ctx.scene.add_material(Value::Object(mj));

    // Write the meshes: the atlas primitives of a mesh with equal attributes merge.
    let mut prims_before = 0usize;
    let mut prims_after = 0usize;
    let sig = |md: &MeshData| {
        let mut s: Vec<(String, usize)> = md.attrs.iter().map(|a| (a.semantic.clone(), a.comps)).collect();
        s.sort();
        let t: Vec<Vec<String>> = md.targets.iter().map(|t| {
            let mut v: Vec<String> = t.iter().map(|a| a.semantic.clone()).collect();
            v.sort();
            v
        }).collect();
        format!("{s:?}{t:?}")
    };
    for &m in &meshes {
        let Some(list) = new_prims.remove(&m) else { continue };
        let old_json: Vec<Value> = ctx.scene.meshes()[m].get("primitives").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let mut all = ctx.scene.read_mesh(m)?;
        prims_before += all.len();
        let mut replaced: HashMap<usize, MeshData> = list.into_iter().collect();
        // Output: (data, source primitive index for the other JSON fields).
        let mut out: Vec<(MeshData, usize)> = Vec::new();
        let mut merged_at: HashMap<String, usize> = HashMap::new();
        for (pi, md) in all.drain(..).enumerate() {
            match replaced.remove(&pi) {
                Some(mut nd) => {
                    nd.material = Some(new_mat);
                    let s = sig(&nd);
                    match merged_at.get(&s) {
                        Some(&k) => out[k].0.append(&nd),
                        None => {
                            merged_at.insert(s, out.len());
                            out.push((nd, pi));
                        }
                    }
                }
                None => out.push((md, pi)),
            }
        }
        prims_after += out.len();
        let datas: Vec<MeshData> = out.iter().map(|(d, _)| d.clone()).collect();
        ctx.scene.write_mesh(m, &datas)?;
        // The other JSON fields (extras, extensions) come from the source primitive.
        let prim_json = ctx.scene.array_mut("meshes")[m]["primitives"].as_array_mut().unwrap();
        for (k, (d, src)) in out.iter().enumerate() {
            let Some(o) = prim_json[k].as_object_mut() else { continue };
            o.retain(|key, _| matches!(key.as_str(), "attributes" | "indices" | "material" | "mode" | "targets"));
            if let Some(old) = old_json.get(*src).and_then(|v| v.as_object()) {
                for (key, v) in old {
                    if !matches!(key.as_str(), "attributes" | "indices" | "material" | "mode" | "targets") {
                        o.insert(key.clone(), v.clone());
                    }
                }
            }
            if d.material == Some(new_mat) {
                if let Some(ext) = o.get_mut("extensions").and_then(|e| e.as_object_mut()) {
                    if ext.remove("KHR_materials_variants").is_some() {
                        warn.push("atlas: KHR_materials_variants of a merged primitive is dropped".into());
                    }
                    ext.remove("FB_ngon_encoding");
                }
                if o.get("extensions").and_then(|e| e.as_object()).map(|e| e.is_empty()).unwrap_or(false) {
                    o.remove("extensions");
                }
            }
        }
    }
    ctx.scene.drop_unused_materials_of(&mats);

    let content: i64 = rects.iter().map(|r| r.content.0 * r.content.1).sum();
    let fill = content as f64 / (aw * ah) as f64;
    warn.sort();
    warn.dedup();
    for wmsg in warn {
        ctx.warn(wmsg);
    }
    Ok(json!({
        "material": name,
        "materials_in": mats.len(),
        "rects": rects.len(),
        "atlas_px": [fw, fh],
        "fill": (fill * 1e4).round() / 1e4,
        "maps": (0..5).filter(|&s| atlases[s].is_some()).map(|s| SLOTS[s]).collect::<Vec<_>>(),
        "primitives": [prims_before, prims_after],
        "files": files,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hcsmith_core::ops::{RunOptions, run_ops};

    /// A quad (two triangles) at height `z` with the UVs `uv` (glTF, v down) and one material.
    fn quad(z: f32, uv: [[f32; 2]; 4], material: usize) -> MeshData {
        let p = vec![0.0, 0.0, z, 1.0, 0.0, z, 1.0, 1.0, z, 0.0, 1.0, z];
        let mut md = MeshData { attrs: vec![Attribute::new("POSITION", 3, p)], indices: vec![0, 1, 2, 0, 2, 3], mode: 4, ..Default::default() };
        md.set_attr(Attribute::new("TEXCOORD_0", 2, uv.concat()));
        md.material = Some(material);
        md
    }

    fn texel(img: &codec::Decoded, uv: [f32; 2]) -> [u8; 4] {
        let Samples::U8(s) = &img.samples else { panic!("8-bit") };
        let (w, h) = (img.width as f32, img.height as f32);
        let x = ((uv[0] - uv[0].floor()) * w).floor() as usize;
        let y = ((uv[1] - uv[1].floor()) * h).floor() as usize;
        let i = (y * img.width as usize + x) * img.channels as usize;
        let mut o = [255u8; 4];
        o[..img.channels as usize].copy_from_slice(&s[i..i + img.channels as usize]);
        o
    }

    /// Two objects: a 4x4 checker texture with tiled UVs (0..2) and a colour-only material. After
    /// the op: one material, and each triangle centre samples the same colour as before.
    #[test]
    fn atlas_keeps_colours_and_makes_one_material() {
        let mut px = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                px.extend_from_slice(if (x + y) % 2 == 0 { &[200, 30, 30, 255] } else { &[30, 200, 30, 255] });
            }
        }
        let png = codec::encode_png(4, 4, 4, &Samples::U8(px)).unwrap();
        let mut ctx = Ctx::new(std::path::Path::new("."));
        let t = ctx.scene.add_texture("checker", png);
        let ma = ctx.scene.add_material(json!({"name": "A", "pbrMetallicRoughness": {"baseColorTexture": {"index": t}}}));
        let mb = ctx.scene.add_material(json!({"name": "B", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 1.0, 1.0]}}));
        let uv_a = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        ctx.scene.add_object("A", &[quad(0.0, uv_a, ma)]).unwrap();
        ctx.scene.add_object("B", &[quad(1.0, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], mb)]).unwrap();
        let mut reg = hcsmith_core::registry();
        register(&mut reg);
        let mut lines = Vec::new();
        let ok = run_ops(&reg, &mut ctx, &[json!({"op": "atlas", "padding_px": 2})], &RunOptions::default(), |l| lines.push(l.clone()));
        assert!(ok, "{lines:?}");
        let r = &lines[0]["result"];
        assert_eq!(r["materials_in"], json!(2));
        assert_eq!(ctx.scene.materials().len(), 1, "{:?}", ctx.scene.materials());
        let (img, _) = ctx.scene.material_image(0, "baseColorTexture").unwrap();
        let atlas = codec::decode(&ctx.scene.data.images[img].bytes).unwrap();
        // Object A: tri centres (old UV -> checker texel, new UV -> atlas texel).
        let checker = |uv: [f32; 2]| {
            let (x, y) = (((uv[0] - uv[0].floor()) * 4.0) as usize, ((uv[1] - uv[1].floor()) * 4.0) as usize);
            if (x + y) % 2 == 0 { [200, 30, 30, 255] } else { [30, 200, 30, 255] }
        };
        for node in 0..2 {
            let mesh = ctx.scene.node_mesh(node).unwrap();
            let md = ctx.scene.read_prim(mesh, 0).unwrap();
            let uv = md.attr("TEXCOORD_0").unwrap();
            for tri in md.indices.chunks(3) {
                // Points inside the triangle near each corner and at the centre.
                for wts in [[1.0 / 3.0; 3], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] {
                    let at = |a: &Attribute| -> [f32; 2] {
                        let mut o = [0.0; 2];
                        for (k, &v) in tri.iter().enumerate() {
                            o[0] += wts[k] * a.row(v as usize)[0];
                            o[1] += wts[k] * a.row(v as usize)[1];
                        }
                        o
                    };
                    let new = texel(&atlas, at(uv));
                    // Old UV from the position (both quads: uv = position xy * scale).
                    let pos = md.attr("POSITION").unwrap();
                    let p = at(pos);
                    let want = if node == 0 { checker([p[0] * 2.0, p[1] * 2.0]) } else { [0, 0, 255, 255] };
                    assert_eq!(new, want, "node {node} point {p:?} uv {:?}", at(uv));
                }
            }
        }
    }
}
