//! SOMA round trip without the model: game pose -> SOMA -> game, on a male rig with clips and on a
//! second rig (the male clips retargeted to it by bone name).
//! usage: roundtrip MALE.glb FEMALE.glb [frame_step]

use hcsmith_core::action::retarget::{find_armature, map_pose_world};
use hcsmith_core::action::{apply_pose_channels, gltf_anim};
use hcsmith_core::armature::{self, PoseValues};
use hcsmith_core::scene::Scene;
use hcsmith_motion::rig::{SomaRig, m4_to_tf, model_to_runtime, pose_error};
use hcsmith_motion::soma;

#[derive(Default)]
struct Acc {
    mapped: (f32, f32),
    restored: (f32, f32),
    at_rest: (f32, f32),
    repr_mapped: (f32, f32),
    repr_restored: (f32, f32),
    worst_clip: String,
    dir_deg: f32,
    dir_worst: String,
    poses: usize,
}
fn mx(a: &mut (f32, f32), b: (f32, f32)) {
    a.0 = a.0.max(b.0);
    a.1 = a.1.max(b.1);
}

const SEGMENTS: [(&str, &str); 12] = [
    ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"), ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
    ("LeftLeg", "LeftShin"), ("LeftShin", "LeftFoot"), ("RightLeg", "RightShin"), ("RightShin", "RightFoot"),
    ("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase"), ("LeftShoulder", "LeftArm"), ("RightShoulder", "RightArm"),
];
fn gname(rig: &SomaRig, s: &str) -> Option<String> {
    rig.map.iter().find(|(a, _)| a == s).map(|(_, g)| g.clone())
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn len(a: [f32; 3]) -> f32 { dot(a, a).sqrt() }

fn run(name: &str, rig: &SomaRig, clips: &[(String, Vec<PoseValues>)]) -> Acc {
    let mapped = rig.mapped_game_bones();
    let all: Vec<usize> = (0..rig.game.bones.len()).collect();
    let mut acc = Acc::default();
    let m2r = model_to_runtime();
    for (clip, poses) in clips {
        let mut clip_worst = 0f32;
        for p in poses {
            let w0 = rig.game_world_mats(p);
            let s = rig.to_soma(p).unwrap();
            // Limb directions: game segment (bone -> next mapped bone) against the SOMA segment.
            let sw = soma::world_pose(&s, &rig.sk.parents, hcsmith_motion::xf::TI);
            for (seg_a, seg_b) in SEGMENTS {
                let (Some(ga), Some(gb)) = (gname(rig, seg_a), gname(rig, seg_b)) else { continue };
                let (ia, ib) = (rig.game.bone(&ga).unwrap(), rig.game.bone(&gb).unwrap());
                let gv = sub(m4_to_tf(&w0[ib]).p, m4_to_tf(&w0[ia]).p);
                let sv = sub(sw[rig.sk.index(seg_b).unwrap()].p, sw[rig.sk.index(seg_a).unwrap()].p);
                let c = (dot(gv, sv) / (len(gv) * len(sv))).clamp(-1.0, 1.0);
                let d = c.acos().to_degrees();
                if d > acc.dir_deg {
                    acc.dir_deg = d;
                    acc.dir_worst = format!("{seg_a}->{seg_b} in {clip}");
                }
            }
            let back_rest = rig.to_game(&s, None).unwrap();
            let back = rig.to_game(&s, Some(p)).unwrap();
            let wr = rig.game_world_mats(&back_rest);
            let wb = rig.game_world_mats(&back);
            let e_m = pose_error(&w0, &wb, &mapped);
            mx(&mut acc.mapped, e_m);
            mx(&mut acc.restored, pose_error(&w0, &wb, &all));
            mx(&mut acc.at_rest, pose_error(&w0, &wr, &all));
            let r = soma::represent(rig.sk, &rig.binding, &s, m2r);
            let back2 = rig.to_game(&r, Some(p)).unwrap();
            let w2 = rig.game_world_mats(&back2);
            let e_rm = pose_error(&w0, &w2, &mapped);
            mx(&mut acc.repr_mapped, e_rm);
            let e_rr = pose_error(&w0, &w2, &all);
            mx(&mut acc.repr_restored, e_rr);
            clip_worst = clip_worst.max(e_rr.0);
            if std::env::var("RT_VERBOSE").is_ok() && e_m.0 > 1e-3 {
                println!("    {clip}: mapped {:?}", e_m);
            }
            acc.poses += 1;
        }
        if clip_worst >= acc.repr_restored.0 {
            acc.worst_clip = clip.clone();
        }
    }
    println!("{name}: profile {}, {} pairs, scale {:.4}, yaw {:.2} deg, {} poses", rig.profile, rig.map.len(), rig.scale, rig.yaw_deg, acc.poses);
    println!("  rest match (deg): {}", rig.rest_match_deg.iter().map(|(n, d)| format!("{n} {d:.1}")).collect::<Vec<_>>().join(", "));
    println!("  direct, mapped bones:                         max pos {:.3e} m, max rot {:.3e} deg", acc.mapped.0, acc.mapped.1);
    println!("  direct, all bones, unmapped restored:         max pos {:.3e} m, max rot {:.3e} deg", acc.restored.0, acc.restored.1);
    println!("  direct, all bones, unmapped at rest (info):   max pos {:.3e} m, max rot {:.3e} deg", acc.at_rest.0, acc.at_rest.1);
    println!("  model representation, mapped bones:           max pos {:.3e} m, max rot {:.3e} deg", acc.repr_mapped.0, acc.repr_mapped.1);
    println!("  limb direction, game vs SOMA pose:            max {:.3} deg ({})", acc.dir_deg, acc.dir_worst);
    println!("  model representation, all, unmapped restored: max pos {:.3e} m, max rot {:.3e} deg (worst clip {})", acc.repr_restored.0, acc.repr_restored.1, acc.worst_clip);
    acc
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let male_scene = Scene::load(std::path::Path::new(&args[0])).unwrap();
    let female_scene = Scene::load(std::path::Path::new(&args[1])).unwrap();
    let male = find_armature(&male_scene, None).unwrap();
    let female = find_armature(&female_scene, None).unwrap();
    let mw = armature::armature_world(&male_scene, &male);
    let fw = armature::armature_world(&female_scene, &female);
    let fps = gltf_anim::scene_fps(&male_scene);
    let names = gltf_anim::track_names(&male_scene);
    let rest = PoseValues::rest(&male);
    let same: Vec<(String, String)> = female.bones.iter().filter(|b| male.bone(&b.name).is_some()).map(|b| (b.name.clone(), b.name.clone())).collect();
    let mut mclips = vec![("rest".to_string(), vec![rest.clone()])];
    let mut fclips = vec![("rest".to_string(), vec![PoseValues::rest(&female)])];
    for (i, n) in names.iter().enumerate() {
        let imp = gltf_anim::import_armature_action(&male_scene, &male, i, fps).unwrap();
        let fr = imp.action.frame_range();
        let mut mp = vec![];
        let mut fp = vec![];
        let mut f = fr[0] as i32;
        while f <= fr[1] as i32 {
            let ch = imp.action.evaluate(imp.slot, f as f32);
            let p = apply_pose_channels(&male, &rest, None, &ch);
            fp.push(map_pose_world(&male, &mw, &p, &female, &fw, &same, None).unwrap());
            mp.push(p);
            f += step as i32;
        }
        mclips.push((n.clone(), mp));
        fclips.push((n.clone(), fp));
    }
    let t0 = std::time::Instant::now();
    let mrig = SomaRig::new(male, mw, vec![], true).unwrap();
    let frig = SomaRig::new(female, fw, vec![], true).unwrap();
    println!("bind {:.3} s; {} clips, frame step {step}", t0.elapsed().as_secs_f64(), names.len());
    println!("map: {}", mrig.map.iter().map(|(s, g)| format!("{s}<-{g}")).collect::<Vec<_>>().join(", "));
    let t1 = std::time::Instant::now();
    let a = run("male DK_Segmented_Rigged.glb", &mrig, &mclips);
    let b = run("female female/body.glb (male clips retargeted by name)", &frig, &fclips);
    println!("round trips {:.3} s", t1.elapsed().as_secs_f64());
    let worst = a.repr_restored.0.max(b.repr_restored.0).max(a.mapped.0).max(b.mapped.0);
    println!("{} (limit 0.05 m; worst {:.3e} m)", if worst <= 0.05 { "PASS" } else { "FAIL" }, worst);
    std::process::exit(if worst <= 0.05 { 0 } else { 1 });
}
