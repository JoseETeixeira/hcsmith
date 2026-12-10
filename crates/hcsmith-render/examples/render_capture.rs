//! Gate harness (hcsmith side of gate 4): render one scene capture of a review script with the hcsmith engine
//! `BLENDER_EEVEE` (Principled BSDF, shadows, world, view transform of the scene).
//! Usage: render_capture CAPTURE.json OUT.png [--samples N] [--defect missing_texture|light_color|exposure2x]
//! The capture: {"glb", "resolution", "pixel_aspect", "film_transparent", "filter_size", "camera": {Blender
//! camera values, "matrix_world" (16, column major, Z-up)}, "lights": [{Blender light values, "matrix_world"}],
//! "world": {"color", "env"}, "view_settings"}. The defects are for the judge self-test only.
use glam::DMat4;
use hcsmith_core::render::camera::{Camera, CameraType, SensorFit};
use hcsmith_core::render::engines::{RenderSettings, render_with};
use hcsmith_core::scene::{Scene, axes};
use hcsmith_render::agx::{Display, ViewSettings};
use serde_json::{Value, json};

fn m16(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    DMat4::from_cols_slice(&a)
}

fn add_light(scene: &mut Scene, l: &Value) {
    let m = m16(&l["matrix_world"]);
    let c = |k: usize| axes::zup_to_gltf(m.col(k).truncate());
    let g = DMat4::from_cols(c(0).extend(0.0), c(1).extend(0.0), c(2).extend(0.0), c(3).extend(1.0));
    let mut bl = l.clone();
    bl.as_object_mut().unwrap().remove("matrix_world");
    let doc = scene.doc_mut();
    let root = doc.as_object_mut().unwrap();
    let ext = root.entry("extensions").or_insert_with(|| json!({}));
    let lights = ext.as_object_mut().unwrap().entry("KHR_lights_punctual").or_insert_with(|| json!({"lights": []}));
    let list = lights["lights"].as_array_mut().unwrap();
    list.push(json!({"type": "point", "extras": {"hcsmith_light": bl}}));
    let li = list.len() - 1;
    let nodes = root.entry("nodes").or_insert_with(|| json!([])).as_array_mut().unwrap();
    nodes.push(json!({"name": format!("light{li}"), "matrix": g.to_cols_array().to_vec(), "extensions": {"KHR_lights_punctual": {"light": li}}}));
    let ni = nodes.len() - 1;
    let si = root.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let scenes = root.entry("scenes").or_insert_with(|| json!([{"nodes": []}])).as_array_mut().unwrap();
    scenes[si]["nodes"].as_array_mut().unwrap().push(json!(ni));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cap: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let out = &a[2];
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let samples: u64 = opt("--samples").map(|s| s.parse().unwrap()).unwrap_or(64);
    let defect = opt("--defect").unwrap_or_default();
    hcsmith_render::register_engines();
    let mut scene = Scene::load(std::path::Path::new(cap["glb"].as_str().unwrap())).unwrap();
    if defect == "missing_texture" {
        // All base colour textures go away (the factor stays).
        if let Some(ms) = scene.doc_mut().get_mut("materials").and_then(|m| m.as_array_mut()) {
            for m in ms {
                if let Some(p) = m.get_mut("pbrMetallicRoughness").and_then(|p| p.as_object_mut()) {
                    p.remove("baseColorTexture");
                }
            }
        }
    }
    let mut lights: Vec<Value> = cap["lights"].as_array().cloned().unwrap_or_default();
    if defect == "light_color" {
        for l in &mut lights {
            l["color"] = json!([1.0, 0.25, 0.1]);
        }
    }
    for l in &lights {
        add_light(&mut scene, l);
    }
    let cj = &cap["camera"];
    let f = |k: &str, d: f64| cj.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
    let d = Camera::default();
    let cam = Camera {
        kind: if cj.get("type").and_then(|t| t.as_str()) == Some("ORTHO") { CameraType::Ortho } else { CameraType::Persp },
        world: m16(&cj["matrix_world"]),
        lens_mm: f("lens", 50.0),
        sensor_width_mm: f("sensor_width", 36.0),
        sensor_height_mm: f("sensor_height", 24.0),
        sensor_fit: match cj.get("sensor_fit").and_then(|x| x.as_str()).unwrap_or("AUTO") {
            "HORIZONTAL" => SensorFit::Horizontal,
            "VERTICAL" => SensorFit::Vertical,
            _ => SensorFit::Auto,
        },
        ortho_scale_m: f("ortho_scale", d.ortho_scale_m),
        shift_x: f("shift_x", 0.0),
        shift_y: f("shift_y", 0.0),
        clip_start: f("clip_start", 0.1),
        clip_end: f("clip_end", 1000.0),
    };
    if let Some(t) = cj.get("type").and_then(|t| t.as_str()).filter(|t| *t == "PANO") {
        panic!("not implemented: camera type {t}");
    }
    let mut vsj = cap["view_settings"].clone();
    if defect == "exposure2x" {
        vsj["exposure"] = json!(vsj["exposure"].as_f64().unwrap_or(0.0) + 1.0);
    }
    let vs = ViewSettings::from_json(&vsj).unwrap();
    let disp = Display::new(&vs).unwrap();
    let res = &cap["resolution"];
    let pa = &cap["pixel_aspect"];
    let mut world = cap["world"].clone();
    world.as_object_mut().map(|o| o.remove("approx"));
    let ex = json!({"world": world, "eevee": {"taa_render_samples": samples, "use_shadows": !a.iter().any(|x| x == "--no-shadows")}, "filter_size": cap["filter_size"], "hcsmith": {"bsdf": "principled"}});
    let st = RenderSettings {
        engine: "BLENDER_EEVEE".into(),
        resolution_x: res[0].as_u64().unwrap() as usize,
        resolution_y: res[1].as_u64().unwrap() as usize,
        pixel_aspect_x: pa[0].as_f64().unwrap_or(1.0),
        pixel_aspect_y: pa[1].as_f64().unwrap_or(1.0),
        film_transparent: cap["film_transparent"].as_bool().unwrap_or(false),
        extra: ex,
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let img = render_with(&scene, &cam, &st).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let px = hcsmith_render::pbr::to_display_rgba8(&img, &disp);
    let im8 = hcsmith_core::render::Image8 { w: img.w, h: img.h, px: px.iter().map(|p| [p[0], p[1], p[2]]).collect(), alpha: Some(px.iter().map(|p| p[3]).collect()) };
    im8.save_png(std::path::Path::new(out)).unwrap();
    println!("{out}: {secs:.2} s ({}x{}, {samples} samples{})", img.w, img.h, if defect.is_empty() { String::new() } else { format!(", defect {defect}") });
}
