//! The op `render_pbr` (doc group `render_pbr`): the `BLENDER_EEVEE` raster of this crate for agents, with a
//! real or fitted camera, light presets (`light_preset.rs`), the world colour or an HDR environment, and the
//! Blender view transforms. `views` gives a contact sheet (up to 4 cells in a row).

use crate::agx::{Display, ViewSettings};
use crate::lights::{self, Light, LightValues};
use crate::pbr::{self, EngineSettings};
use crate::{geom, light_preset};
use glam::{DMat4, DQuat, DVec2, DVec3};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, choice, opt, req};
use hcsmith_core::render::Image8;
use hcsmith_core::render::camera::{Camera, CameraType, SensorFit};
use hcsmith_core::render::engines::RenderSettings;
use hcsmith_core::scene::Scene;
use hcsmith_core::{Error, Result};
use serde_json::{Value, json};
use std::sync::Arc;

/// The doc group of the op (an extended group: `hcsmith spec render_pbr`).
pub const GROUP: &str = "render_pbr";

const DOC: &str = "Blender EEVEE-like render on the CPU (Principled BSDF: base colour, metallic, roughness, normal map, \
emission, alpha; shadows; world colour or HDR). The pixels of `blender -b` EEVEE (gates: PSNR >= 35 dB on textured scenes, \
light units within 2 %, AgX within 1/255). Camera: `camera`, or no camera = ORTHO fitted to the objects from `view`.";

fn bad(m: impl std::fmt::Display) -> Error {
    Error::msg(format!("op 'render_pbr': {m}"))
}

fn vec3_of(v: &Value, k: &str) -> Result<DVec3> {
    let a = v.as_array().filter(|a| a.len() == 3 && a.iter().all(|x| x.is_number())).ok_or_else(|| bad(format!("camera.{k} must be [x,y,z]; got {v}")))?;
    Ok(DVec3::new(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()))
}

/// The camera keys of `render_workbench` (one camera shape for all render ops).
pub fn parse_camera(c: &Value) -> Result<Camera> {
    let m = c.as_object().ok_or_else(|| bad(format!("camera must be an object; got {c}")))?;
    const KEYS: &[&str] = &["type", "location", "look_at", "up", "rotation_deg", "lens_mm", "fov_deg", "ortho_scale_m", "sensor_fit", "sensor_width_mm", "sensor_height_mm", "shift_x", "shift_y", "clip_start", "clip_end"];
    if let Some(k) = m.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(bad(format!("unknown camera key '{k}'. Valid: {}", KEYS.join(", "))));
    }
    let num = |k: &str, d: f64| -> Result<f64> {
        match m.get(k) {
            None => Ok(d),
            Some(v) => v.as_f64().ok_or_else(|| bad(format!("camera.{k} must be a number; got {v}"))),
        }
    };
    let d = Camera::default();
    let kind = match m.get("type").and_then(|v| v.as_str()).unwrap_or("PERSP") {
        "PERSP" => CameraType::Persp,
        "ORTHO" => CameraType::Ortho,
        t => return Err(bad(format!("camera.type '{t}' (PERSP, ORTHO)"))),
    };
    let sensor_fit = match m.get("sensor_fit").and_then(|v| v.as_str()).unwrap_or("AUTO") {
        "AUTO" => SensorFit::Auto,
        "HORIZONTAL" => SensorFit::Horizontal,
        "VERTICAL" => SensorFit::Vertical,
        t => return Err(bad(format!("camera.sensor_fit '{t}' (AUTO, HORIZONTAL, VERTICAL)"))),
    };
    let loc = vec3_of(m.get("location").ok_or_else(|| bad("camera needs 'location' [x,y,z]"))?, "location")?;
    let world = match (m.get("look_at"), m.get("rotation_deg")) {
        (Some(_), Some(_)) => return Err(bad("camera takes 'look_at' or 'rotation_deg', not both")),
        (Some(t), None) => {
            let up = match m.get("up") {
                Some(u) => vec3_of(u, "up")?,
                None => DVec3::Z,
            };
            Camera::look_at(loc, vec3_of(t, "look_at")?, up)
        }
        (None, Some(r)) => {
            // Blender XYZ Euler (degrees): R = Rz * Ry * Rx.
            let r = vec3_of(r, "rotation_deg")?;
            DMat4::from_rotation_translation(DQuat::from_euler(glam::EulerRot::ZYX, r.z.to_radians(), r.y.to_radians(), r.x.to_radians()), loc)
        }
        (None, None) => return Err(bad("camera needs 'look_at' [x,y,z] or 'rotation_deg' [x,y,z]")),
    };
    let mut cam = Camera {
        kind,
        world,
        lens_mm: num("lens_mm", d.lens_mm)?,
        sensor_width_mm: num("sensor_width_mm", d.sensor_width_mm)?,
        sensor_height_mm: num("sensor_height_mm", d.sensor_height_mm)?,
        sensor_fit,
        ortho_scale_m: num("ortho_scale_m", d.ortho_scale_m)?,
        shift_x: num("shift_x", 0.0)?,
        shift_y: num("shift_y", 0.0)?,
        clip_start: num("clip_start", d.clip_start)?,
        clip_end: num("clip_end", d.clip_end)?,
    };
    if let Some(f) = m.get("fov_deg") {
        if m.contains_key("lens_mm") {
            return Err(bad("camera takes 'lens_mm' or 'fov_deg', not both"));
        }
        let f = f.as_f64().filter(|f| *f > 0.0 && *f < 180.0).ok_or_else(|| bad(format!("camera.fov_deg must be in (0, 180); got {f}")))?;
        cam.lens_mm = cam.sensor_size() / 2.0 / (f.to_radians() / 2.0).tan();
    }
    if !(cam.lens_mm > 0.0 && cam.ortho_scale_m > 0.0 && cam.clip_end > cam.clip_start && cam.clip_start >= 0.0) {
        return Err(bad("camera needs lens_mm > 0, ortho_scale_m > 0 and 0 <= clip_start < clip_end"));
    }
    Ok(cam)
}

/// The ORTHO camera of `view` fitted to the points (90 % of the frame), as `render_workbench` fits it.
fn fitted(view: &str, pts: &[DVec3], w: usize, h: usize) -> Result<Camera> {
    let (right, up, fwd) = hcsmith_core::render::view_basis(view)?;
    let (mut lo, mut hi, mut dlo, mut dhi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY), f64::INFINITY, f64::NEG_INFINITY);
    for p in pts {
        let q = DVec2::new(p.dot(right), p.dot(up));
        lo = lo.min(q);
        hi = hi.max(q);
        dlo = dlo.min(p.dot(fwd));
        dhi = dhi.max(p.dot(fwd));
    }
    if pts.is_empty() {
        (lo, hi, dlo, dhi) = (DVec2::splat(-1.0), DVec2::splat(1.0), -1.0, 1.0);
    }
    let ext = (hi - lo).max(DVec2::splat(1e-6));
    let px_per_m = (w as f64 / ext.x).min(h as f64 / ext.y) * 0.9;
    let mut cam = Camera::fitted_ortho(right, up, fwd, (lo + hi) * 0.5, px_per_m, w, h, 1.0 - dlo);
    cam.clip_start = 0.0;
    cam.clip_end = dhi - dlo + 2.0;
    Ok(cam)
}

/// The values of one `render_pbr` call (one cell of a sheet).
pub struct PbrOptions<'a> {
    pub width: usize,
    pub height: usize,
    pub camera: Option<Camera>,
    pub view: &'a str,
    pub objects: &'a str,
    pub preset: &'a str,
    /// `world` of the render extra (`World::from_json`).
    pub world: Value,
    pub samples: u32,
    pub shadows: bool,
    pub transparent: bool,
}

/// Render one frame: the linear image and the info JSON.
pub fn render_frame(scene: &Scene, o: &PbrOptions) -> Result<(hcsmith_core::render::engines::ImageF32, Value)> {
    let geo = geom::collect(scene, o.objects)?;
    let pts: Vec<DVec3> = geo.tris.iter().flat_map(|t| t.p.map(|p| p.as_dvec3())).collect();
    let cam = match &o.camera {
        Some(c) => c.clone(),
        None => fitted(o.view, &pts, o.width, o.height)?,
    };
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for p in &pts {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let (center, radius) = if pts.is_empty() { (DVec3::ZERO, 1.0) } else { ((lo + hi) * 0.5, 0.5 * (hi - lo).length()) };
    let scene_lights = lights::scene_lights(scene).map_err(|e| bad(e))?;
    let preset = match o.preset {
        "auto" if !scene_lights.is_empty() => "scene",
        "auto" => "three_point",
        p => p,
    };
    let lv: Vec<LightValues> = if preset == "scene" { scene_lights } else { light_preset::lights(preset, &cam, center, radius).map_err(|e| bad(e))? };
    let extra = json!({"world": o.world, "eevee": {"taa_render_samples": o.samples, "use_shadows": o.shadows}, "hcsmith": {"bsdf": "principled"}});
    let es = EngineSettings::from_extra(&extra)?;
    let mut ls: Vec<Light> = lv.iter().map(|l| Light::new(l, es.light_threshold)).collect();
    if !o.shadows {
        for l in &mut ls {
            l.use_shadow = false;
        }
    }
    let st = RenderSettings { engine: "BLENDER_EEVEE".into(), resolution_x: o.width, resolution_y: o.height, film_transparent: o.transparent, extra, ..Default::default() };
    let tris = geo.tris.len();
    let img = pbr::render_prepared(geo, ls, &cam, &st, es, o.width, o.height)?;
    let info = json!({
        "light_preset": preset,
        "lights": lv.iter().map(|l| json!({"type": l.kind, "energy": l.energy, "location": l.world.w_axis.truncate().to_array()})).collect::<Vec<_>>(),
        "triangles": tris,
        "camera": {"type": if cam.kind == CameraType::Persp { "PERSP" } else { "ORTHO" }, "location": cam.world.w_axis.truncate().to_array(),
                   "lens_mm": cam.lens_mm, "ortho_scale_m": cam.ortho_scale_m, "clip_start": cam.clip_start, "clip_end": cam.clip_end},
    });
    Ok((img, info))
}

fn run(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let s = a.vec("size_px");
    let views = a.strs("views");
    let sheet = a.given("views");
    let camera = match a.raw("camera") {
        Value::Null => None,
        c => Some(parse_camera(c)?),
    };
    if sheet && camera.is_some() {
        return Err(bad("give 'camera' or 'views', not both"));
    }
    let objs = a.strs("objects");
    let pattern = objs.first().cloned().unwrap_or("*".into());
    let mut world = json!({"color": a.vec3("world_color").to_array()});
    let preset = a.str("light_preset");
    match (preset.as_str(), a.opt_str("hdr")) {
        ("hdr_env", None) => return Err(bad("light_preset 'hdr_env' needs 'hdr' (an .hdr, .exr, .png or .jpg equirectangular image)")),
        (_, Some(h)) => {
            let p = ctx.path(&h);
            world["env"] = json!({"path": p.display().to_string(), "strength": a.num("hdr_strength"), "rotation": [0.0, 0.0, a.num("hdr_rotation_deg").to_radians()]});
        }
        _ => {}
    }
    let (bg, transparent) = match a.raw("background") {
        Value::String(b) if b == "world" => (None, false),
        Value::String(b) if b == "transparent" => (None, true),
        Value::Array(v) if v.len() >= 3 && v.iter().take(3).all(|x| x.is_number()) => (Some([0, 1, 2].map(|k| (v[k].as_f64().unwrap().clamp(0.0, 1.0) * 255.0 + 0.5) as u8)), true),
        other => return Err(bad(format!("background must be \"world\", \"transparent\" or [r,g,b] (display colour 0..1); got {other}"))),
    };
    let vs = ViewSettings::from_json(&json!({"view_transform": a.str("view_transform"), "look": a.str("look"), "exposure": a.num("exposure"), "gamma": a.num("gamma")})).map_err(bad)?;
    let ocio_dir = a.opt_str("ocio_dir").map(|d| ctx.path(&d).display().to_string());
    let disp = Display::with_ocio_dir(&vs, ocio_dir.as_deref()).map_err(bad)?;
    let samples = a.int("samples").clamp(1, 4096) as u32;
    let shadows = a.bool("shadows");
    let cells: Vec<String> = if sheet { views } else { vec![a.str("view")] };
    let (cw, ch) = if sheet { let c = a.int("cell_px").clamp(32, 4096) as usize; (c, c) } else { (s[0].max(1.0) as usize, s[1].max(1.0) as usize) };
    let cols = cells.len().min(4).max(1);
    let rows = cells.len().div_ceil(cols);
    let (w, h) = (cw * cols, ch * rows);
    let mut px = vec![[0u8; 3]; w * h];
    let mut alpha = vec![0u8; w * h];
    let mut infos = Vec::new();
    for (i, v) in cells.iter().enumerate() {
        let o = PbrOptions { width: cw, height: ch, camera: camera.clone(), view: v, objects: &pattern, preset: &preset, world: world.clone(), samples, shadows, transparent };
        let (img, info) = render_frame(&ctx.scene, &o)?;
        let rgba = pbr::to_display_rgba8(&img, &disp);
        let (ox, oy) = ((i % cols) * cw, (i / cols) * ch);
        for y in 0..ch {
            for x in 0..cw {
                let p = rgba[y * cw + x];
                let k = (oy + y) * w + ox + x;
                px[k] = [p[0], p[1], p[2]];
                alpha[k] = p[3];
            }
        }
        infos.push(info);
    }
    let img = match bg {
        Some(c) => {
            for (p, a) in px.iter_mut().zip(&alpha) {
                let t = *a as u32;
                *p = [0, 1, 2].map(|k| ((p[k] as u32 * t + c[k] as u32 * (255 - t) + 127) / 255) as u8);
            }
            Image8 { w, h, px, alpha: None }
        }
        None => Image8 { w, h, px, alpha: if transparent { Some(alpha) } else { None } },
    };
    let p = ctx.path(&a.str("out"));
    img.save_png(&p)?;
    let mut info = json!({"path": p.display().to_string(), "engine": "BLENDER_EEVEE", "size": [w, h], "view_transform": vs.view_transform, "look": vs.look,
                          "lut_source": disp.lut_source(), "seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0});
    if sheet {
        info["views"] = json!(cells);
        info["light_preset"] = infos[0]["light_preset"].clone();
        info["triangles"] = infos[0]["triangles"].clone();
    } else if let (Some(o), Some(f)) = (info.as_object_mut(), infos[0].as_object()) {
        for (k, v) in f {
            o.insert(k.clone(), v.clone());
        }
    }
    Ok(info)
}

/// Register the op `render_pbr`.
pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "render_pbr",
        group: GROUP,
        doc: DOC,
        params: vec![
            req("out", PType::Str, "output .png path"),
            opt("size_px", PType::NumOrVec2, json!([512, 512]), "image size in pixels: n or [w,h]"),
            opt("camera", PType::Any, Value::Null, "the render_workbench camera keys: {type PERSP|ORTHO, location, look_at (+ up) or rotation_deg, lens_mm or fov_deg, ortho_scale_m, sensor_fit, sensor_width_mm, sensor_height_mm, shift_x, shift_y, clip_start, clip_end}"),
            choice("view", Some("iso"), hcsmith_core::render::VIEWS, "the view of the fitted camera when `camera` is not given"),
            opt("views", PType::StrList, json!(["iso", "front", "side", "top"]), "contact sheet: give it to render these fitted views in one PNG (cells of cell_px, up to 4 in a row)"),
            opt("cell_px", PType::Int, json!(384), "sheet cell size in pixels"),
            opt("objects", PType::StrList, json!("*"), "object name or glob of the shown objects"),
            choice("light_preset", Some("auto"), light_preset::PRESETS, "auto = the scene lights, or three_point when the scene has none; scene; three_point; rim; hdr_env (world = `hdr`, no lights)"),
            opt("hdr", PType::Str, Value::Null, "equirectangular world image (.hdr, .exr, .png, .jpg); with any preset it lights the scene"),
            opt("hdr_strength", PType::Num, json!(1.0), "world strength of `hdr`"),
            opt("hdr_rotation_deg", PType::Num, json!(0.0), "rotation of `hdr` about Z (degrees)"),
            opt("world_color", PType::Vec3, json!([0.05, 0.05, 0.05]), "world colour (linear) when there is no `hdr` (Blender default 0.05)"),
            opt("background", PType::Any, json!("world"), "\"world\" (the world is seen), \"transparent\" (RGBA PNG, film_transparent) or [r,g,b] display colour 0..1"),
            choice("view_transform", Some("AgX"), &["AgX", "Filmic", "Standard"], "scene.view_settings.view_transform (Blender default AgX)"),
            opt("look", PType::Str, json!("None"), "scene.view_settings.look: None, or an AgX look (Punchy, Greyscale, Very High Contrast ... Very Low Contrast) or a Filmic look"),
            opt("exposure", PType::Num, json!(0.0), "scene.view_settings.exposure (stops)"),
            opt("gamma", PType::Num, json!(1.0), "scene.view_settings.gamma"),
            opt("samples", PType::Int, json!(64), "scene.eevee.taa_render_samples"),
            opt("shadows", PType::Bool, json!(true), "ray-traced light shadows (soft from the light size)"),
            opt("ocio_dir", PType::Str, Value::Null, "folder with the Blender colour management LUTs (datafiles/colormanagement); default: env HCSMITH_OCIO_DIR, else the embedded copy"),
        ],
        run: Arc::new(run),
    });
}
