//! Parity check against the Blender oracle (`cloth/parity/oracle.py`).
//! Usage: parity <case.json> <oracle_out_dir> [--json]
//! Runs the implicit solver with the Blender edge order and triangles of the oracle and prints the
//! max and mean vertex difference (metres) per frame.

use hcsmith_cloth::cloth::{Cloth, ClothInput, Settings};
use hcsmith_cloth::collision::Collider;
use serde_json::Value;

fn v3s(v: &Value) -> Vec<[f32; 3]> {
    v.as_array().map(|a| a.iter().map(|p| [p[0].as_f64().unwrap() as f32, p[1].as_f64().unwrap() as f32, p[2].as_f64().unwrap() as f32]).collect()).unwrap_or_default()
}
fn u3s(v: &Value) -> Vec<[u32; 3]> {
    v.as_array().map(|a| a.iter().map(|p| [p[0].as_u64().unwrap() as u32, p[1].as_u64().unwrap() as u32, p[2].as_u64().unwrap() as u32]).collect()).unwrap_or_default()
}
fn u2s(v: &Value) -> Vec<[u32; 2]> {
    v.as_array().map(|a| a.iter().map(|p| [p[0].as_u64().unwrap() as u32, p[1].as_u64().unwrap() as u32]).collect()).unwrap_or_default()
}

pub fn settings_from_case(case: &Value) -> Settings {
    let mut s = Settings::default();
    let st = &case["settings"];
    let f = |k: &str, d: f32| st.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(d);
    s.steps_per_frame = st.get("quality").and_then(|v| v.as_u64()).unwrap_or(5) as u32;
    s.mass = f("mass", s.mass);
    s.air_damping = f("air_damping", s.air_damping);
    s.tension = f("tension_stiffness", s.tension);
    s.compression = f("compression_stiffness", s.compression);
    s.shear = f("shear_stiffness", s.shear);
    s.bending = f("bending_stiffness", s.bending);
    s.tension_damp = f("tension_damping", s.tension_damp);
    s.compression_damp = f("compression_damping", s.compression_damp);
    s.shear_damp = f("shear_damping", s.shear_damp);
    s.bending_damping = f("bending_damping", s.bending_damping);
    s.goalspring = f("pin_stiffness", s.goalspring);
    s.max_sewing = f("sewing_force_max", s.max_sewing);
    s.shrink_min = f("shrink_min", s.shrink_min);
    s.use_sewing = st.get("use_sewing_springs").and_then(|v| v.as_bool()).unwrap_or(false);
    let cc = &case["collision"];
    let c = |k: &str, d: f32| cc.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(d);
    s.collision = cc.get("use_collision").and_then(|v| v.as_bool()).unwrap_or(true);
    s.self_collision = cc.get("use_self_collision").and_then(|v| v.as_bool()).unwrap_or(false);
    s.loop_count = cc.get("collision_quality").and_then(|v| v.as_u64()).unwrap_or(2) as u32;
    s.epsilon = c("distance_min", s.epsilon);
    s.selfepsilon = c("self_distance_min", s.selfepsilon);
    s.self_friction = c("self_friction", s.self_friction);
    s.clamp = c("impulse_clamp", s.clamp);
    s.self_clamp = c("self_impulse_clamp", s.self_clamp);
    if let Some(g) = case.get("gravity").and_then(|v| v.as_array()) {
        s.gravity = [g[0].as_f64().unwrap() as f32, g[1].as_f64().unwrap() as f32, g[2].as_f64().unwrap() as f32];
    }
    s.use_pins = case.get("pin_weight").and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let case: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let dir = std::path::Path::new(&args[2]);
    let as_json = args.iter().any(|a| a == "--json");
    let topo: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("topo.json")).unwrap()).unwrap();
    let raw = std::fs::read(dir.join("frames.f32")).unwrap();
    let fl: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n = topo["n"].as_u64().unwrap() as usize;
    let nframes = fl.len() / (n * 3);
    let frame = |k: usize, i: usize| [fl[(k * n + i) * 3], fl[(k * n + i) * 3 + 1], fl[(k * n + i) * 3 + 2]];
    let input = ClothInput {
        positions: v3s(&case["positions"]),
        rest: case.get("rest").map(v3s),
        tris: u3s(&topo["tris"]),
        // Quad and n-gon cases: the case faces (Blender keeps them as the mesh faces).
        faces: case["tris"].as_array().filter(|a| a.iter().any(|f| f.as_array().map(|x| x.len()) != Some(3))).map(|a| {
            a.iter().map(|f| f.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()).collect()
        }),
        edges: Some(u2s(&topo["edges"])),
        loose_edges: vec![],
        pin_weight: case.get("pin_weight").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_f64().unwrap() as f32).collect()).unwrap_or_default(),
        self_exclude_weight: case
            .get("self_exclude")
            .and_then(|v| v.as_array())
            .map(|a| {
                let mut w = vec![0.0f32; n];
                for i in a {
                    w[i.as_u64().unwrap() as usize] = 1.0;
                }
                w
            })
            .unwrap_or_default(),
        ..Default::default()
    };
    let gscale: Vec<f64> = case.get("gravity_scale").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_f64().unwrap()).collect()).unwrap_or_default();
    let s = settings_from_case(&case);
    let mut cloth = Cloth::new(&input, s).expect("cloth");
    let mut colliders: Vec<Collider> = case
        .get("colliders")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .map(|c| {
                    Collider::new(
                        c.get("name").and_then(|v| v.as_str()).unwrap_or("c"),
                        v3s(&c["positions"]),
                        u3s(&c["tris"]),
                        c.get("thickness").and_then(|v| v.as_f64()).unwrap_or(0.02) as f32,
                        c.get("friction").and_then(|v| v.as_f64()).unwrap_or(5.0) as f32,
                        c.get("culling").and_then(|v| v.as_bool()).unwrap_or(true),
                        c.get("use_normal").and_then(|v| v.as_bool()).unwrap_or(false),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    // frame 0 check (start state)
    let mut rows = vec![];
    let t0 = std::time::Instant::now();
    for k in 1..nframes {
        if let Some(g) = gscale.get(k - 1) {
            // drape.py: scene.gravity = (0, 0, -9.81 * k) (double), stored as float32.
            let g0 = case.get("gravity").and_then(|v| v.as_array()).map(|a| [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()]).unwrap_or([0.0, 0.0, -9.81]);
            let k = *g;
            cloth.gravity_frame = Some([(g0[0] * k) as f32, (g0[1] * k) as f32, (g0[2] * k) as f32]);
        }
        cloth.step_frame(&mut colliders);
        let mut mx = 0f64;
        let mut sum = 0f64;
        for i in 0..n {
            let a = cloth.verts[i].x;
            let b = frame(k, i);
            let d = (((a[0] - b[0]) as f64).powi(2) + ((a[1] - b[1]) as f64).powi(2) + ((a[2] - b[2]) as f64).powi(2)).sqrt();
            mx = mx.max(d);
            sum += d;
        }
        rows.push((k, mx, sum / n as f64));
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Some(k) = args.iter().position(|a| a == "--dump") {
        let mut b = Vec::with_capacity(n * 12);
        for v in &cloth.verts {
            for c in v.x {
                b.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(&args[k + 1], b).unwrap();
    }
    if as_json {
        let v: Vec<Value> = rows.iter().map(|r| serde_json::json!({"frame": r.0, "max_m": r.1, "mean_m": r.2})).collect();
        println!("{}", serde_json::json!({"n": n, "frames": nframes - 1, "ms_total": ms, "rows": v}));
    } else {
        for r in &rows {
            println!("frame {:4}  max {:.3e} m  mean {:.3e} m", r.0, r.1, r.2);
        }
        println!("n={n} frames={} hcsmith_ms_total={ms:.1} last_iterations={}", nframes - 1, cloth.last_result.iterations);
        println!("time_s forces={:.2} cg={:.2} collision={:.2}", cloth.time_s[0], cloth.time_s[1], cloth.time_s[2]);
        println!("collision broad={:.2} narrow={:.2} response={:.2}", cloth.coll.time_s[0], cloth.coll.time_s[1], cloth.coll.time_s[2]);
    }
}
