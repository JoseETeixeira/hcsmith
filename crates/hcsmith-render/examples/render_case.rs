//! Gate harness (hcsmith side of gates 2 and 3): render the cases of a case file with the hcsmith engine
//! `BLENDER_EEVEE`. Usage: render_case CASES.json OUT_DIR [extra JSON] [case names...]
//! Case: {"name", "glb" (or none: an empty scene plus "plane"), "camera": {"matrix_world" (16, column major,
//! Z-up), "type", "lens", "ortho_scale", "clip_start", "clip_end"}, "lights": [{Blender light values,
//! "matrix_world"}]}. Writes OUT_DIR/hcsmith_<name>.png (view transform of the extra, default Standard) and
//! OUT_DIR/hcsmith_<name>.json (mean linear RGB of the float image).
use glam::{DMat4, DVec3};
use hcsmith_core::render::camera::{Camera, CameraType};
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
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let out = &a[2];
    let extra: Value = a.get(3).map(|s| serde_json::from_str(s).unwrap()).unwrap_or(json!({}));
    let only: Vec<&String> = a.iter().skip(4).collect();
    hcsmith_render::register_engines();
    let res = cases["resolution"].as_array().map(|r| (r[0].as_u64().unwrap() as usize, r[1].as_u64().unwrap() as usize)).unwrap_or((512, 512));
    let vs = ViewSettings::from_json(extra.get("view_settings").unwrap_or(&json!({"view_transform": "Standard"}))).unwrap();
    let disp = Display::new(&vs).unwrap();
    for c in cases["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        if !only.is_empty() && !only.iter().any(|o| o.as_str() == name) {
            continue;
        }
        let mut scene = match c.get("glb").and_then(|g| g.as_str()) {
            Some(g) => Scene::load(std::path::Path::new(g)).unwrap(),
            None => Scene::new(),
        };
        if let Some(p) = c.get("plane") {
            // A plane of size p["size"] at the origin, normal +Z, material colour p["color"] (Lambert).
            let s = p["size"].as_f64().unwrap() as f32 * 0.5;
            let col = p["color"].clone();
            let mi = scene.add_material(json!({"name": "plane", "pbrMetallicRoughness": {"baseColorFactor": [col[0], col[1], col[2], 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0}}));
            let pos: Vec<glam::Vec3> = [[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]].iter().map(|q| axes::zup_to_gltf_f(glam::Vec3::from(*q))).collect();
            let mut md = hcsmith_core::mesh::MeshData::from_positions(&pos, vec![0, 1, 2, 0, 2, 3]);
            md.material = Some(mi);
            scene.add_object("plane", &[md]).unwrap();
        }
        for l in c["lights"].as_array().unwrap() {
            add_light(&mut scene, l);
        }
        let cj = &c["camera"];
        let d = Camera::default();
        let cam = Camera {
            kind: if cj.get("type").and_then(|t| t.as_str()) == Some("ORTHO") { CameraType::Ortho } else { CameraType::Persp },
            world: m16(&cj["matrix_world"]),
            lens_mm: cj.get("lens").and_then(|x| x.as_f64()).unwrap_or(50.0),
            ortho_scale_m: cj.get("ortho_scale").and_then(|x| x.as_f64()).unwrap_or(d.ortho_scale_m),
            clip_start: cj.get("clip_start").and_then(|x| x.as_f64()).unwrap_or(0.1),
            clip_end: cj.get("clip_end").and_then(|x| x.as_f64()).unwrap_or(1000.0),
            ..d
        };
        let mut ex = json!({"world": {"color": [0.0, 0.0, 0.0]}, "eevee": {"taa_render_samples": 64}, "hcsmith": {"bsdf": "diffuse"}});
        if let Some(o) = extra.as_object() {
            for (k, v) in o {
                ex[k] = v.clone();
            }
        }
        let transparent = c.get("film_transparent").and_then(|x| x.as_bool()).unwrap_or(true);
        let st = RenderSettings { engine: "BLENDER_EEVEE".into(), resolution_x: res.0, resolution_y: res.1, film_transparent: transparent, extra: ex, ..Default::default() };
        let t0 = std::time::Instant::now();
        let img = render_with(&scene, &cam, &st).unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let px = hcsmith_render::pbr::to_display_rgba8(&img, &disp);
        let im8 = hcsmith_core::render::Image8 { w: img.w, h: img.h, px: px.iter().map(|p| [p[0], p[1], p[2]]).collect(), alpha: Some(px.iter().map(|p| p[3]).collect()) };
        im8.save_png(std::path::Path::new(&format!("{out}/hcsmith_{name}.png"))).unwrap();
        let n = img.px.len() as f64;
        let mean: Vec<f64> = (0..3).map(|k| img.px.iter().map(|p| p[k] as f64).sum::<f64>() / n).collect();
        std::fs::write(format!("{out}/hcsmith_{name}.json"), json!({"mean_rgb": mean, "seconds": secs}).to_string()).unwrap();
        println!("{name}: {secs:.2} s mean {mean:?}");
        let _ = DVec3::ZERO;
    }
}
