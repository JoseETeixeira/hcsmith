//! Agent ops for the projection retexture: `projection_views` and `projection_bake`.

use crate::project::{self, BakeProjParams, GEOMETRY_SOURCES, RENDER_PASSES, RenderOpts, UNSEEN_MODES, ViewsParams};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Param, Registry, choice, opt, req};
use hcsmith_core::{Error, Result};
use serde_json::{Value, json};
use std::sync::Arc;

pub const PROJECTIONS: &[&str] = &["ortho", "persp"];

fn threads(a: &Args) -> usize {
    if a.has("threads") { a.int("threads").clamp(1, 32) as usize } else { crate::default_threads() }
}

fn run_views(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let size = a.int("size_px");
    if !(16..=8192).contains(&size) {
        return Err(Error::msg(format!("projection_views: size_px must be 16..8192 pixels, got {size}")));
    }
    let aa = a.int("aa");
    if !(1..=8).contains(&aa) {
        return Err(Error::msg(format!("projection_views: aa must be 1..8 samples per axis, got {aa}")));
    }
    let passes = a.strs("passes");
    for p in &passes {
        if !RENDER_PASSES.contains(&p.as_str()) {
            return Err(Error::msg(format!("projection_views: bad pass '{p}'. Valid: {}", RENDER_PASSES.join(", "))));
        }
    }
    let persp = a.str("projection") == "persp";
    let fov = a.num("fov_deg");
    if persp && !(1.0..=170.0).contains(&fov) {
        return Err(Error::msg("projection_views: fov_deg must be 1..170 degrees"));
    }
    let p = ViewsParams {
        objects: a.strs("objects"),
        size_px: size as usize,
        views: a.strs("views"),
        extra_views: a.strs("extra_views"),
        head_object: a.opt_str("head_object"),
        cameras_from: a.opt_str("cameras_from").map(|s| ctx.path(&s)),
        persp_fov_deg: if persp { Some(fov) } else { None },
        camera_distance_m: a.num("camera_distance_m"),
        span_scale: a.num("span_scale"),
        render: RenderOpts { aa: aa as usize, passes },
        out_dir: ctx.path(&a.str("out_dir")),
        source: a.opt_str("source").map(|s| ctx.path(&s)),
        write_surfaces: a.bool("surfaces"),
    };
    if p.camera_distance_m <= 0.0 || p.span_scale <= 0.0 {
        return Err(Error::msg("projection_views: camera_distance_m and span_scale must be > 0"));
    }
    let n = threads(a);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| Error::msg(format!("thread pool: {e}")))?;
    pool.install(|| project::write_sources(&ctx.scene, &p))
}

fn run_bake(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let dir = ctx.path(&a.str("dir"));
    let views = a.strs("views");
    let reg = a.str("registration");
    let fits = if reg == "identity" {
        vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]; views.len()]
    } else {
        project::read_fits(&ctx.path(&reg), &views)?
    };
    let size = a.vec("size_px");
    let (w, h) = (size.first().copied().unwrap_or(2048.0), size.get(1).copied().unwrap_or(size.first().copied().unwrap_or(2048.0)));
    if w.fract() != 0.0 || h.fract() != 0.0 || !(1.0..=8192.0).contains(&w) || !(1.0..=8192.0).contains(&h) {
        return Err(Error::msg("Atlas dimensions must be integers in 1..8192"));
    }
    let hva = if a.has("head_views_above") {
        let v = a.vec("head_views_above");
        Some([v[0], v[1]])
    } else {
        None
    };
    let padding = a.int("padding_px");
    if !(0..=128).contains(&padding) {
        return Err(Error::msg("Padding must be an integer in 0..128"));
    }
    let p = BakeProjParams {
        objects: a.strs("objects"),
        dir: dir.clone(),
        views,
        fits,
        size_px: [w as usize, h as usize],
        source_resolution: a.bool("source_resolution"),
        padding_px: padding as usize,
        background_inset_px: a.num("background_inset_px"),
        head_views_above: hva,
        unseen: a.str("unseen"),
        uv_overlap_tolerance_m: a.num("uv_overlap_tolerance_m"),
        depth_px: a.int("depth_px").clamp(16, 8192) as usize,
        geometry: a.str("geometry"),
        out_dir: a.opt_str("out_dir").map(|s| ctx.path(&s)),
        threads: threads(a),
    };
    let (maps, report) = project::bake_projection(&ctx.scene, &p)?;
    let mut res = json!({"materials": report["materials"].clone(), "time_s": report["time_s"].clone()});
    if let Some(o) = &p.out_dir {
        let files = project::write_maps(o, &maps, &report)?;
        res["files"] = json!(files);
    }
    if a.bool("apply") {
        res["applied"] = project::apply_maps(&mut ctx.scene, &maps)?;
    }
    let painted: u64 = maps.iter().map(|m| m.record["painted_texels"].as_u64().unwrap_or(0)).sum();
    let occ: u64 = maps.iter().map(|m| m.record["occupied_texels"].as_u64().unwrap_or(0)).sum();
    res["self_check"] = json!({"painted_share": if occ > 0 { painted as f64 / occ as f64 } else { 0.0 }, "every_material_painted": maps.iter().all(|m| m.record["painted_texels"].as_u64().unwrap_or(0) > 0)});
    Ok(res)
}

fn opt_str(name: &'static str, doc: &'static str) -> Param {
    opt(name, PType::Str, Value::Null, doc)
}

pub const VIEWS_DOC: &str = "Render the projection source views of the final mesh (port of export_mesh_projection_sources.py). \
Cameras look at the bounds centre from camera_distance_m along each recorded direction (front = -Y, right = +X, top = (0,-0.5,1), ...; Blender world Z up). \
Ortho views are square and span_scale * the largest bounds extent wide. Writes in out_dir: albedo-VIEW.png (flat unlit base colour, \
the registration reference that the painter paints over), geometry-VIEW.png (grey lit guide), optional depth/normal/id passes, \
surface-NNN.npz (per-corner p, n, uv, tri; same as the Blender tool) and source.json (cameras: origin, basis rows = camera X/Y/Z, size, resolution). \
Next: paint painted-VIEW.png over albedo-VIEW.png, register (Python tool), then projection_bake.";

pub const BAKE_DOC: &str = "Bake painted views back into UV0 of the scene meshes (port of build_mesh_projection.py bake + projection_atlas.pad_maps). \
Reads dir/source.json (cameras) and dir/painted-VIEW.png. Each UV0 texel takes the linear-light average of the views that see it: \
weight = facing^4 (normal . view axis) * depth-visible (2x2 conservative test, bias 0.15 % of the view size) * registration edge feather (1.5 % of the image) \
* close-view detail boost * background guard (painting border colour +- 30, 4 px ramp after background_inset_px). Texels with weight <= 0.025 keep the \
provider paint (unseen = keep). The maps get a nearest-texel gutter of padding_px. Output per material: albedo (RGBA, sRGB), ORM (R occlusion, G roughness, \
B metallic) and normal (+Y, normalized) maps; apply = true puts them into the material (new textures; the geometry does not change).";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "projection_views",
        group: "bake",
        doc: VIEWS_DOC,
        params: vec![
            req("out_dir", PType::Str, "folder for source.json, surface-NNN.npz and the view PNGs (relative to the script folder)"),
            opt("objects", PType::StrList, json!([]), "mesh objects (names or globs); [] = all meshes"),
            opt("size_px", PType::Int, json!(1536), "square view image size, pixels (Blender tool default 1536)"),
            opt("views", PType::StrList, json!([]), "view names; [] = the 9 recorded views: front, right, back, left, top, under, front-right, back-left, back-top"),
            opt("extra_views", PType::StrList, json!([]), "more views: back-right, front-left (mirrored three-quarter views)"),
            opt_str("head_object", "object name whose bounds get the face-front/right/back/left/top close views (span 1.25 x head extent)"),
            opt_str("cameras_from", "source.json to reuse the recorded cameras (origin, basis, size) after a rebuild"),
            choice("projection", Some("ortho"), PROJECTIONS, "camera type (the Blender tool and its registration use ortho)"),
            opt("fov_deg", PType::Num, json!(40.0), "projection persp: horizontal field of view, degrees"),
            opt("camera_distance_m", PType::Num, json!(4.0), "camera distance from the bounds centre, metres (Blender tool: 4)"),
            opt("span_scale", PType::Num, json!(1.14), "ortho image width = span_scale * largest bounds extent (Blender tool: 1.14)"),
            opt("aa", PType::Int, json!(3), "supersamples per axis per pixel (odd keeps the depth/normal/id passes at the pixel centre)"),
            opt("passes", PType::StrList, json!(["albedo", "geometry"]), "images per view: albedo, geometry, depth, normal, id"),
            opt("surfaces", PType::Bool, json!(true), "write surface-NNN.npz streams (needed by the Python bake)"),
            opt_str("source", "GLB path that source.json records (default: the loaded file) with its sha256"),
            opt("threads", PType::Int, Value::Null, "CPU threads (default 4 or env HCSMITH_THREADS)"),
        ],
        run: Arc::new(run_views),
    });
    reg.add(OpSpec {
        name: "projection_bake",
        group: "bake",
        doc: BAKE_DOC,
        params: vec![
            req("dir", PType::Str, "projection folder with source.json and painted-VIEW.png"),
            req("views", PType::StrList, "painted views to bake (unique names from source.json)"),
            req("registration", PType::Str, "registration.json with a 2x3 'matrix' per view (normalized image uv), or \"identity\" when the painted views are pixel-aligned with the albedo views"),
            opt("objects", PType::StrList, json!([]), "mesh objects (names or globs); [] = all meshes (must be the meshes that the views show)"),
            opt("size_px", PType::NumOrVec2, json!(2048), "atlas size, pixels: n or [width, height]"),
            opt("source_resolution", PType::Bool, json!(false), "keep each material's base colour texture size instead of size_px"),
            opt("padding_px", PType::Int, json!(16), "gutter around the UV charts, pixels (0..128)"),
            opt("background_inset_px", PType::Num, json!(1.0), "painting pixels inside the background to skip before the 4 px guard ramp (1..16)"),
            opt("head_views_above", PType::Vec2, Value::Null, "[z0, z1] metres: face-* views fade in between these world heights"),
            choice("unseen", Some("keep"), UNSEEN_MODES, "texels that no view sees: keep the provider paint (tone and fill are not ported yet)"),
            opt("uv_overlap_tolerance_m", PType::Num, json!(1e-5), "texels claimed twice must be at most this far apart in 3D, metres (1e-5..0.02)"),
            choice("geometry", Some("scene"), GEOMETRY_SOURCES, "triangles to bake: scene = the loaded meshes; npz = the surface-NNN.npz streams in source.json (exactly what the Python tool bakes)"),
            opt("depth_px", PType::Int, json!(1024), "visibility depth map size per view, pixels (Python tool: 1024)"),
            opt_str("out_dir", "folder for baked-NN-{albedo,orm,normal}.png and bake.json"),
            opt("apply", PType::Bool, json!(true), "put the maps into the materials as new textures"),
            opt("threads", PType::Int, Value::Null, "CPU threads (default 4 or env HCSMITH_THREADS)"),
        ],
        run: Arc::new(run_bake),
    });
}
