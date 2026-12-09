//! Gate probe (hcsmith side) of lane M4-B. The oracle side is a `blender -b` probe script.
//!
//! - `fbx_probe dump IN.(fbx|glb) OUT.json [options_json]`: load the file (FBX through the
//!   `.fbx` format, glTF as is) and write the data that gate 1 compares, with the keys of the
//!   Blender probe.
//! - `fbx_probe convert IN OUT [options_json]`: load IN and save OUT (`.fbx`, `.glb`).

use hcsmith_core::Scene;
use hcsmith_core::armature::gltf_io::{self, node_world_blender};
use hcsmith_core::armature;
use hcsmith_core::bmath::M4;
use serde_json::{Map, Value, json};
use std::path::Path;

fn m16(m: &M4) -> Vec<f32> {
    // Blender matrices print by row; hcsmith stores m[col][row].
    let mut v = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            v.push(m[c][r]);
        }
    }
    v
}

fn load(path: &Path, o: &Value) -> Result<Scene, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext == "fbx" {
        let (scene, warnings) = hcsmith_fbx::import_fbx(path, o)?;
        for w in warnings {
            eprintln!("warning: {w}");
        }
        Ok(scene)
    } else {
        Scene::load(path).map_err(|e| e.to_string())
    }
}

fn sample(times: &[f32], values: &[f32], comps: usize, t: f32, cubic: bool) -> Vec<f32> {
    let at = |k: usize| -> Vec<f32> {
        if cubic {
            values[(k * 3 + 1) * comps..(k * 3 + 2) * comps].to_vec()
        } else {
            values[k * comps..(k + 1) * comps].to_vec()
        }
    };
    let n = times.len();
    if t <= times[0] {
        return at(0);
    }
    if t >= times[n - 1] {
        return at(n - 1);
    }
    let j = times.partition_point(|&x| x <= t);
    let f = (t - times[j - 1]) / (times[j] - times[j - 1]);
    let (a, b) = (at(j - 1), at(j));
    a.iter().zip(&b).map(|(x, y)| x + (y - x) * f).collect()
}

/// The Blender object world matrix of a node. A skinned mesh of an FBX import has the identity node
/// transform in the glTF (vertices in armature space); its Blender object values are in
/// `extras.hcsmith_fbx_object.skin_object` (and `matrix_parent_inverse`).
fn object_world(scene: &Scene, n: usize) -> M4 {
    let fx = scene.nodes()[n].get("extras").and_then(|e| e.get("hcsmith_fbx_object"));
    let Some(so) = fx.and_then(|e| e.get("skin_object")) else { return node_world_blender(scene, Some(n)) };
    let v3 = |k: &str| -> [f32; 3] {
        let a = so.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
        [0, 1, 2].map(|i| a.get(i).and_then(Value::as_f64).unwrap_or(0.0) as f32)
    };
    let mpi = fx
        .and_then(|e| e.get("matrix_parent_inverse"))
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>())
        .filter(|a| a.len() == 16)
        .map(|a| hcsmith_fbx::pymath::array_to_matrix4(&a))
        .unwrap_or(hcsmith_fbx::pymath::M4_IDENT);
    let basis = hcsmith_core::bmath::object_to_mat4(v3("loc"), hcsmith_core::bmath::ObRot::Euler(v3("rot"), 1), v3("scale"));
    let pw = node_world_blender(scene, scene.parents()[n]);
    hcsmith_fbx::pymath::mul(&hcsmith_fbx::pymath::mul(&pw, &mpi), &basis)
}

fn dump(scene: &Scene, src: &str) -> Value {
    let nodes = scene.nodes();
    let arm_ids = gltf_io::list_armatures(scene);
    let mut arms = Vec::new();
    let mut joints = std::collections::HashSet::new();
    for &a in &arm_ids {
        if let Ok((arm, _)) = gltf_io::read_armature(scene, a, &gltf_io::ImportSettings::default()) {
            for b in &arm.bones {
                joints.insert(b.node);
            }
            arms.push(arm);
        }
    }
    let fps_ex = (0..nodes.len()).find_map(|n| nodes[n].get("extras").and_then(|e| e.get("hcsmith_armature"))).cloned();
    let fps = fps_ex.as_ref().and_then(|e| e.get("fps")).and_then(Value::as_i64).unwrap_or(24);
    let fps_base = fps_ex.as_ref().and_then(|e| e.get("fps_base")).and_then(Value::as_f64).unwrap_or(1.0);
    let real_fps = fps as f64 / fps_base as f32 as f64;
    let mut objects = Vec::new();
    let mut meshes = Map::new();
    for n in 0..nodes.len() {
        if joints.contains(&n) {
            continue;
        }
        let name = scene.node_name(n);
        let mut o = json!({"name": name, "matrix_world": m16(&object_world(scene, n))});
        let Some(gm) = nodes[n].get("mesh").and_then(Value::as_u64).map(|x| x as usize) else {
            objects.push(o);
            continue;
        };
        let skin = nodes[n].get("skin").and_then(Value::as_u64).map(|x| x as usize);
        let me = match scene.source_mesh(gm) {
            Some(m) => m.clone(),
            None => match hcsmith_core::topomesh::from_gltf_with(scene, gm, skin, &Default::default()) {
                Ok((m, _)) => m,
                Err(e) => {
                    o["error"] = json!(e.0);
                    objects.push(o);
                    continue;
                }
            },
        };
        let mname = scene.meshes()[gm].get("name").and_then(Value::as_str).unwrap_or("").to_string();
        o["data"] = json!(mname);
        o["material_slots"] = json!(me.materials.iter().map(|m| m.map(|i| scene.material_name(i))).collect::<Vec<_>>());
        o["vertex_groups"] = json!(me.vertex_groups);
        objects.push(o);
        if meshes.contains_key(&mname) {
            continue;
        }
        let nf = me.faces_len();
        let mut uvs = Map::new();
        for l in &me.uv_layers {
            uvs.insert(l.name.clone(), json!(l.data.iter().flat_map(|u| [u[0], u[1]]).collect::<Vec<_>>()));
        }
        let shapes: Vec<Value> = me.shape_keys.iter().map(|k| json!({"name": k.name, "co": k.co.iter().flatten().copied().collect::<Vec<_>>()})).collect();
        meshes.insert(
            mname,
            json!({
                "co": me.positions.iter().flatten().copied().collect::<Vec<_>>(),
                "loop_totals": (0..nf).map(|f| me.face_offsets[f + 1] - me.face_offsets[f]).collect::<Vec<_>>(),
                "corner_verts": me.corner_verts,
                "material_index": (0..nf).map(|f| me.material_index.get(f).copied().unwrap_or(0)).collect::<Vec<_>>(),
                "uvs": uvs,
                "weights": me.dverts.iter().map(|d| d.iter().map(|&(g, w)| json!([g, w])).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "shapes": shapes,
            }),
        );
    }
    let mut armatures = Map::new();
    for arm in &arms {
        let bones: Vec<Value> = arm
            .bones
            .iter()
            .map(|b| json!({"name": b.name, "parent": b.parent.map(|p| arm.bones[p].name.clone()), "head": b.head, "tail": b.tail, "roll": b.roll, "use_connect": b.use_connect, "use_deform": b.use_deform}))
            .collect();
        let ml: Map<String, Value> = arm.bones.iter().map(|b| (b.name.clone(), json!(m16(&b.matrix_local)))).collect();
        armatures.insert(arm.name.clone(), json!({"bones": bones, "matrix_local": ml}));
    }
    // Actions: the pose at each key frame of each glTF animation.
    let mut actions = Vec::new();
    let mut work = scene.clone();
    for anim in scene.animations() {
        let aname = anim.get("name").and_then(Value::as_str).unwrap_or("").to_string();
        let samplers = anim.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut chans = Vec::new();
        let mut keyset: Vec<f64> = Vec::new();
        for ch in anim.get("channels").and_then(Value::as_array).into_iter().flatten() {
            let (Some(node), Some(path)) = (ch["target"].get("node").and_then(Value::as_u64), ch["target"].get("path").and_then(Value::as_str)) else { continue };
            let sp = &samplers[ch["sampler"].as_u64().unwrap_or(0) as usize];
            let acc = |k: &str| scene.data.accessors[sp[k].as_u64().unwrap() as usize].to_f32();
            let (input, output) = (acc("input"), acc("output"));
            let cubic = sp.get("interpolation").and_then(Value::as_str) == Some("CUBICSPLINE");
            let comps = output.len() / input.len() / if cubic { 3 } else { 1 };
            for &t in &input {
                keyset.push(t as f64 * real_fps);
            }
            chans.push((node as usize, path.to_string(), input, output, comps, cubic));
        }
        keyset.sort_by(|a, b| a.partial_cmp(b).unwrap());
        keyset.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
        let owners: Vec<usize> = arms.iter().enumerate().filter(|(_, a)| chans.iter().any(|c| a.bones.iter().any(|b| b.node == c.0))).map(|(i, _)| i).collect();
        let mut poses = Vec::new();
        for &f in &keyset {
            let t = (f / real_fps) as f32;
            for (node, path, input, output, comps, cubic) in &chans {
                let v = sample(input, output, *comps, t, *cubic);
                if path != "weights" {
                    work.array_mut("nodes")[*node][path.as_str()] = json!(v);
                }
            }
            let mut entry = json!({"frame": f});
            let mut bones = Map::new();
            let mut chans_out = Map::new();
            for &ai in &owners {
                let arm = &arms[ai];
                let pose = gltf_io::read_pose(&work, arm);
                let mats = armature::evaluate(arm, &pose);
                for (b, bp) in arm.bones.iter().zip(&pose.bones) {
                    let q = match bp.rotation {
                        hcsmith_core::bmath::ObRot::Quat(q) => q,
                        _ => [f32::NAN; 4],
                    };
                    chans_out.insert(b.name.clone(), json!([bp.location[0], bp.location[1], bp.location[2], q[0], q[1], q[2], q[3], bp.scale[0], bp.scale[1], bp.scale[2]]));
                }
                for (b, m) in arm.bones.iter().zip(&mats) {
                    bones.insert(b.name.clone(), json!(m16(m)));
                }
            }
            entry["bones"] = Value::Object(bones);
            entry["channels"] = Value::Object(chans_out);
            let mut worlds = Map::new();
            for (node, ..) in &chans {
                if !joints.contains(node) {
                    worlds.insert(scene.node_name(*node), json!(m16(&node_world_blender(&work, Some(*node)))));
                }
            }
            entry["object_worlds"] = Value::Object(worlds);
            poses.push(entry);
        }
        work = scene.clone();
        actions.push(json!({"name": aname, "armatures": owners.iter().map(|&i| arms[i].name.clone()).collect::<Vec<_>>(), "poses": poses}));
    }
    json!({"file": src, "fps": fps, "fps_base": fps_base, "objects": objects, "meshes": meshes, "armatures": armatures, "actions": actions})
}

/// Blender `fcurve_eval_keyframes` for LINEAR keys with constant extrapolation (float32).
fn fcurve_linear(frames: &[f32], val: &dyn Fn(usize) -> f32, f: f32) -> f32 {
    let n = frames.len();
    if f <= frames[0] {
        return val(0);
    }
    if f >= frames[n - 1] {
        return val(n - 1);
    }
    let i = frames.partition_point(|&x| x <= f);
    let (f0, f1) = (frames[i - 1], frames[i]);
    if f == f0 {
        return val(i - 1);
    }
    let fac = (f - f0) / (f1 - f0);
    let (a, b) = (val(i - 1), val(i));
    a + (b - a) * fac
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: fbx_probe dump IN OUT.json [options_json] | fbx_probe convert IN OUT [options_json]");
        std::process::exit(2);
    }
    let o: Value = a.get(4).map(|s| serde_json::from_str(s).expect("options json")).unwrap_or(Value::Null);
    let t0 = std::time::Instant::now();
    match a[1].as_str() {
        "dump" => {
            let scene = load(Path::new(&a[2]), &o).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1)
            });
            let load_s = t0.elapsed().as_secs_f64();
            let mut v = dump(&scene, &a[2]);
            if Path::new(&a[2]).extension().map(|e| e.to_string_lossy().to_lowercase()) == Some("fbx".into()) {
                let opt = hcsmith_fbx::import_options(&o).unwrap();
                let imp = hcsmith_fbx::import::load(Path::new(&a[2]), &opt).unwrap();
                let mut acts = Map::new();
                for act in &imp.actions {
                    let mut bones = Map::new();
                    for c in &act.curves {
                        let key = c.bone.clone().unwrap_or_else(|| "<object>".into());
                        bones.insert(key, json!({"frames": c.frames, "loc": c.loc, "rot": c.rot, "scale": c.scale}));
                    }
                    acts.insert(act.name.clone(), Value::Object(bones));
                }
                v["import_curves"] = Value::Object(acts);
                // The pose of the exact import channel values (no glTF conversion) at each key frame.
                let mut exact = Map::new();
                let arms = gltf_io::list_armatures(&scene).into_iter().filter_map(|a| gltf_io::read_armature(&scene, a, &gltf_io::ImportSettings::default()).ok().map(|x| x.0)).collect::<Vec<_>>();
                for act in &imp.actions {
                    let Some(arm) = arms.iter().find(|arm| act.curves.iter().any(|c| c.bone.as_ref().is_some_and(|b| arm.bone(b).is_some()))) else { continue };
                    let mut frames: Vec<f32> = act.curves.iter().flat_map(|c| c.frames.iter().copied()).collect();
                    frames.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    frames.dedup();
                    // Blender keeps the static import pose for the bones with no curve
                    // (`set_pose_matrix_and_custom_props`: matrix_basis = bind^-1 @ matrix, import_fbx.py:2818).
                    let bl_arm = act.curves.iter().find_map(|c| c.bone.as_ref()).and_then(|b| imp.armatures.iter().find(|x| x.bones.iter().any(|e| &e.name == b)));
                    let mut base = hcsmith_core::armature::PoseValues::rest(arm);
                    if let Some(ba) = bl_arm {
                        for (e, eb) in ba.bones.iter().enumerate() {
                            if let (Some(bi), Some(p)) = (arm.bone(&eb.name), ba.pose.get(e)) {
                                base.bones[bi] = p.clone();
                            }
                        }
                    }
                    let mut per = Map::new();
                    for f in frames {
                        let mut pose = base.clone();
                        for c in &act.curves {
                            let Some(bn) = c.bone.as_ref() else { continue };
                            let Some(bi) = arm.bone(bn) else { continue };
                            if c.frames.is_empty() {
                                continue;
                            }
                            // F-curve value at f: LINEAR keys (the importer), constant extrapolation.
                            let ev = |vals: &dyn Fn(usize) -> f32| -> f32 { fcurve_linear(&c.frames, vals, f) };
                            pose.bones[bi].location = [0, 1, 2].map(|k| ev(&|j| c.loc[j][k]));
                            pose.bones[bi].rotation = hcsmith_core::bmath::ObRot::Quat([0, 1, 2, 3].map(|k| ev(&|j| c.rot[j][k])));
                            pose.bones[bi].scale = [0, 1, 2].map(|k| ev(&|j| c.scale[j][k]));
                        }
                        let mats = armature::evaluate(arm, &pose);
                        let mut bm = Map::new();
                        for (b, m) in arm.bones.iter().zip(&mats) {
                            bm.insert(b.name.clone(), json!(m16(m)));
                        }
                        per.insert(format!("{f}"), Value::Object(bm));
                    }
                    exact.insert(act.name.clone(), Value::Object(per));
                }
                v["exact_pose"] = Value::Object(exact);
            }
            std::fs::write(&a[3], serde_json::to_vec(&v).unwrap()).unwrap();
            println!("PROBE_OK {} load_s={load_s:.3}", a[3]);
        }
        "convert" => {
            let out = Path::new(&a[3]);
            let scene = load(Path::new(&a[2]), &Value::Null).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1)
            });
            let load_s = t0.elapsed().as_secs_f64();
            let ext = out.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if ext == "fbx" {
                for w in hcsmith_fbx::save_fbx(&scene, out, &o).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1)
                }) {
                    eprintln!("warning: {w}");
                }
            } else {
                scene.save(out).unwrap_or_else(|e| {
                    eprintln!("error: {}", e.0);
                    std::process::exit(1)
                });
            }
            println!("CONVERT_OK {} load_s={load_s:.3} total_s={:.3}", a[3], t0.elapsed().as_secs_f64());
        }
        m => {
            eprintln!("unknown mode {m}");
            std::process::exit(2);
        }
    }
}
