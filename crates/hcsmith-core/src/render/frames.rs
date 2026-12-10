//! R4 frames and video (lane M6-C): the op `render_frames`, the evaluated scene of a frame, the Blender
//! frame file names and the movie step (the `ffmpeg` program; no encoder in the binary).
//!
//! Blender source: `blenlib/intern/path_utils.cc` (`BLI_path_frame`, `BLI_path_frame_range`),
//! `imbuf/intern/util.cc` and `blenkernel/intern/image_format.cc` (the file extension rule),
//! `imbuf/movie/intern/movie_write.cc` (`ffmpeg_filepath_get`: the movie file name), `render/intern/pipeline.cc`
//! (`RE_RenderAnim`: the frame loop `for (nfra = sfra; nfra <= efra; nfra += step)`).
//!
//! The frame loop: for each frame, the pose of each armature (the glTF importer action, `action::Action::evaluate`,
//! as `scene.frame_set`), then the evaluated mesh (shape key mix, then the armature deform of lane M5-B), then the
//! render engine of the step 0 engine table. Object (node) animation and morph weight animation are not ported
//! yet: the op gives a clear error.
//!
//! The default engine is the Workbench engine of lane M6-A (`BLENDER_WORKBENCH`). `HCSMITH_SOLID` is the
//! earlier engine of this lane (silhouette and a simple head light), kept as an option: the step 0 `Camera`, the
//! `raster_tri` fill rule, a z-buffer, one sample for each pixel. A perspective triangle with a vertex behind the
//! camera is not drawn (no near clip).

use super::camera::{Camera, CameraType, SensorFit};
use super::engines::{self, ImageF32, RenderSettings};
use super::raster::raster_tri;
use crate::action::{self, gltf_anim};
use crate::armature::{self, Armature, PoseValues};
use crate::ops::{PType, Registry, opt, req};
use crate::scene::{Scene, axes};
use crate::topomesh::{self, ExportOptions, TopoMesh};
use crate::{Error, Result};
use glam::{DMat4, DVec2, DVec3, EulerRot};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// The name of the earlier engine of this lane (an option; not the default).
pub const SOLID_ENGINE: &str = "HCSMITH_SOLID";

/// The default engine of `render_frames`: the Workbench engine of lane M6-A.
pub const DEFAULT_ENGINE: &str = super::workbench::ENGINE;

/// Register the engines that `render_frames` uses (one time; later calls do nothing).
pub fn ensure_engines() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if engines::engine(SOLID_ENGINE).is_none() {
            engines::register_engine(SOLID_ENGINE, solid_engine);
        }
        if engines::engine(DEFAULT_ENGINE).is_none() {
            super::workbench::register();
        }
    });
}

// ------------------------------------------------------------------------------------------------
// File names
// ------------------------------------------------------------------------------------------------

/// The last run of `#` in `path`: (start byte, length).
fn last_hash_run(path: &str) -> Option<(usize, usize)> {
    let b = path.as_bytes();
    let end = b.iter().rposition(|&c| c == b'#')?;
    let mut start = end;
    while start > 0 && b[start - 1] == b'#' {
        start -= 1;
    }
    Some((start, end + 1 - start))
}

/// `%0*d`: the frame number with `digits` digits (a minus sign counts as one digit, as in C).
fn pad(n: i64, digits: usize) -> String {
    if n < 0 { format!("-{:0w$}", -n, w = digits.saturating_sub(1)) } else { format!("{:0w$}", n, w = digits) }
}

/// The file extension of an image format (`BKE_image_path_ext_from_imformat`); `None` for a movie format.
pub fn image_extension(file_format: &str) -> Option<&'static str> {
    Some(match file_format {
        "PNG" => ".png",
        "JPEG" => ".jpg",
        "OPEN_EXR" | "OPEN_EXR_MULTILAYER" => ".exr",
        "TARGA" | "TARGA_RAW" => ".tga",
        "BMP" => ".bmp",
        "TIFF" => ".tif",
        "WEBP" => ".webp",
        "HDR" => ".hdr",
        _ => return None,
    })
}

fn add_extension(path: String, ext: &str, use_ext: bool) -> String {
    if use_ext && !ext.is_empty() && !path.to_ascii_lowercase().ends_with(ext) { path + ext } else { path }
}

/// `RenderData::frame_path` (`BKE_image_path_from_imformat`): the last `#` run becomes the frame number with as
/// many digits as the run; without `#` the frame number with 4 digits is added; then the file extension.
pub fn frame_path(filepath: &str, frame: i64, ext: &str, use_ext: bool) -> String {
    let p = match last_hash_run(filepath) {
        Some((s, n)) => format!("{}{}{}", &filepath[..s], pad(frame, n), &filepath[s + n..]),
        None => format!("{filepath}{}", pad(frame, 4)),
    };
    add_extension(p, ext, use_ext)
}

/// The movie file of an animation render (`ffmpeg_filepath_get`): the last `#` run becomes `start-end`
/// (`BLI_path_frame_range`); without `#`, `%04d-%04d` is added; then the extension of the container.
pub fn movie_path(filepath: &str, start: i64, end: i64, ext: &str, use_ext: bool) -> String {
    let p = match last_hash_run(filepath) {
        Some((s, n)) => format!("{}{}-{}{}", &filepath[..s], pad(start, n), pad(end, n), &filepath[s + n..]),
        None => format!("{filepath}{}-{}", pad(start, 4), pad(end, 4)),
    };
    add_extension(p, ext, use_ext)
}

/// The frames of `RE_RenderAnim`: `start, start + step, ...` up to `end` (no frame when `end < start`).
pub fn frame_numbers(start: i64, end: i64, step: i64) -> Result<Vec<i64>> {
    if step < 1 {
        return Err(Error::msg(format!("frame_step must be 1 or more (got {step})")));
    }
    Ok((start..=end).step_by(step as usize).collect())
}

// ------------------------------------------------------------------------------------------------
// Evaluated scene of a frame
// ------------------------------------------------------------------------------------------------

/// One mesh node that changes from frame to frame (skin or animated morph weights) and its source data.
struct Evaluated {
    node: usize,
    /// The mesh index in the frame copy (unique to this node).
    mesh: usize,
    /// Index into `FrameScene::arms` (None: no skin).
    arm: Option<usize>,
    topo: TopoMesh,
    /// The shape keys after the glTF import (values = the default weights), if any.
    key: Option<crate::shapekeys::KeyInfo>,
}

struct ArmEval {
    arm: Armature,
    action: Option<gltf_anim::ImportedAction>,
}

/// One glTF channel on a node that is not a bone (object TRS or morph weights), with its sampler data.
struct NodeChannel {
    node: usize,
    path: String,
    interpolation: String,
    times: Vec<f32>,
    values: Vec<f32>,
}

impl NodeChannel {
    /// The value at time `t`. Before the first key: the first key; after the last key: the last key (constant
    /// extrapolation of the importer F-curves). LINEAR: component lerp (a quaternion is normalized later, as the
    /// F-curve values of `rotation_quaternion`); STEP: the key at or before `t`; CUBICSPLINE: the glTF Hermite spline.
    fn sample(&self, t: f32) -> Vec<f32> {
        let nk = self.times.len();
        let cubic = self.interpolation == "CUBICSPLINE";
        let n = if nk == 0 { 0 } else { self.values.len() / nk / if cubic { 3 } else { 1 } };
        let key = |k: usize, part: usize| -> &[f32] {
            let base = if cubic { (k * 3 + part) * n } else { k * n };
            &self.values[base..base + n]
        };
        if nk == 0 || n == 0 {
            return Vec::new();
        }
        if t <= self.times[0] {
            return key(0, 1).to_vec();
        }
        if t >= self.times[nk - 1] {
            return key(nk - 1, 1).to_vec();
        }
        let k = self.times.partition_point(|&x| x <= t) - 1;
        let (t0, t1) = (self.times[k], self.times[k + 1]);
        let u = (t - t0) / (t1 - t0);
        match self.interpolation.as_str() {
            "STEP" => key(k, 1).to_vec(),
            "CUBICSPLINE" => {
                let dt = t1 - t0;
                let (u2, u3) = (u * u, u * u * u);
                let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
                let (p0, m0, p1, m1) = (key(k, 1), key(k, 2), key(k + 1, 1), key(k + 1, 0));
                (0..n).map(|i| h00 * p0[i] + h10 * dt * m0[i] + h01 * p1[i] + h11 * dt * m1[i]).collect()
            }
            _ => {
                let (a, b) = (key(k, 1), key(k + 1, 1));
                (0..n).map(|i| a[i] + (b[i] - a[i]) * u).collect()
            }
        }
    }
}

/// The scene at any frame of one glTF animation, as a Blender import of the file and `scene.frame_set`: the
/// channels of nodes that are not bones set the node TRS (object animation) or the shape key values (morph
/// weights); the skinned meshes deform with the importer action of their armature. Make it one time, then call
/// [`FrameScene::at`] for each frame.
pub struct FrameScene {
    base: Scene,
    arms: Vec<ArmEval>,
    evaluated: Vec<Evaluated>,
    channels: Vec<NodeChannel>,
    pub fps: f32,
    pub animation: Option<usize>,
}

/// The node world matrix in Z-up space.
pub fn world_zup(scene: &Scene, node: usize) -> DMat4 {
    let g = axes::zup_to_gltf_matrix();
    g.inverse() * scene.world_matrices()[node] * g
}

fn m4_to_dmat(m: &crate::bmath::M4) -> DMat4 {
    DMat4::from_cols_array_2d(&m.map(|c| c.map(|v| v as f64)))
}

/// The channels of animation `anim`: (node, path, sampler index).
fn animation_channels(scene: &Scene, anim: usize) -> Vec<(usize, String, usize)> {
    let a = &scene.animations()[anim];
    let mut out = Vec::new();
    for ch in a.get("channels").and_then(|c| c.as_array()).map(|v| v.as_slice()).unwrap_or(&[]) {
        let t = ch.get("target");
        let node = t.and_then(|t| t.get("node")).and_then(|v| v.as_u64());
        let path = t.and_then(|t| t.get("path")).and_then(|v| v.as_str());
        let smp = ch.get("sampler").and_then(|v| v.as_u64());
        if let (Some(n), Some(p), Some(s)) = (node, path, smp) {
            out.push((n as usize, p.to_string(), s as usize));
        }
    }
    out
}

/// The frame range of animation `anim` at `fps` (importer rule: frame = time * fps).
pub fn animation_frame_range(scene: &Scene, anim: usize, fps: f32) -> Option<(i64, i64)> {
    let a = scene.animations().get(anim)?;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for s in a.get("samplers").and_then(|s| s.as_array())? {
        let acc = s.get("input").and_then(|v| v.as_u64())? as usize;
        let a = scene.doc().get("accessors").and_then(|v| v.get(acc))?;
        if let (Some(mn), Some(mx)) = (a.get("min").and_then(|v| v.get(0)).and_then(|v| v.as_f64()), a.get("max").and_then(|v| v.get(0)).and_then(|v| v.as_f64())) {
            lo = lo.min(mn);
            hi = hi.max(mx);
        }
    }
    if !lo.is_finite() {
        return None;
    }
    Some(((lo * fps as f64).round() as i64, (hi * fps as f64).round() as i64))
}

fn accessor_f32(scene: &Scene, i: Option<u64>) -> Result<Vec<f32>> {
    let i = i.ok_or_else(|| Error::msg("animation sampler without accessor"))? as usize;
    Ok(scene.data.accessors.get(i).ok_or_else(|| Error::msg(format!("accessor {i} does not exist")))?.to_f32())
}

/// Set the glTF TRS of node `node` (a `matrix` node is decomposed first).
fn set_node_trs(scene: &mut Scene, node: usize, path: &str, v: &[f32]) {
    let local = scene.node_local(node);
    let n = &mut scene.doc_mut()["nodes"][node];
    if let Some(o) = n.as_object_mut() {
        if o.remove("matrix").is_some() {
            let (s, r, t) = local.to_scale_rotation_translation();
            o.insert("translation".into(), json!([t.x, t.y, t.z]));
            o.insert("rotation".into(), json!([r.x, r.y, r.z, r.w]));
            o.insert("scale".into(), json!([s.x, s.y, s.z]));
        }
        let val: Vec<f64> = if path == "rotation" {
            let l = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            v.iter().map(|x| if l > 0.0 { *x as f64 / l } else { *x as f64 }).collect()
        } else {
            v.iter().map(|x| *x as f64).collect()
        };
        o.insert(path.into(), json!(val));
    }
}

impl FrameScene {
    /// Prepare the frames of glTF animation `animation` (`None`: the rest pose of the file, no animation) at `fps`.
    pub fn new(scene: &Scene, animation: Option<usize>, fps: f32) -> Result<FrameScene> {
        if let Some(a) = animation {
            if a >= scene.animations().len() {
                return Err(Error::msg(format!("animation {a} does not exist (the scene has {})", scene.animations().len())));
            }
        }
        let mut base = scene.clone();
        let mut arms: Vec<ArmEval> = Vec::new();
        let mut by_skin: BTreeMap<usize, usize> = BTreeMap::new();
        let mut joints_all = BTreeSet::new();
        let mut skinned: Vec<(usize, usize, usize)> = Vec::new(); // (node, mesh, arm)
        for inst in scene.instances() {
            let Some(skin) = inst.skin else { continue };
            let ai = match by_skin.get(&skin) {
                Some(&i) => i,
                None => {
                    let arm = Armature::from_scene(scene, inst.node)?;
                    let action = match animation {
                        Some(a) => Some(gltf_anim::import_armature_action(scene, &arm, a, fps)?),
                        None => None,
                    };
                    joints_all.extend(arm.bones.iter().map(|b| b.node));
                    arms.push(ArmEval { arm, action });
                    by_skin.insert(skin, arms.len() - 1);
                    arms.len() - 1
                }
            };
            skinned.push((inst.node, inst.mesh, ai));
        }
        // Channels of nodes that are not bones: object TRS and morph weights.
        let mut channels = Vec::new();
        let mut morph_nodes = BTreeSet::new();
        if let Some(a) = animation {
            let samplers = scene.animations()[a].get("samplers").and_then(|s| s.as_array()).cloned().unwrap_or_default();
            for (node, path, si) in animation_channels(scene, a) {
                if joints_all.contains(&node) && path != "weights" {
                    continue;
                }
                let smp = samplers.get(si).ok_or_else(|| Error::msg(format!("animation {a}: sampler {si} does not exist")))?;
                let interpolation = smp.get("interpolation").and_then(|v| v.as_str()).unwrap_or("LINEAR").to_string();
                let times = accessor_f32(scene, smp.get("input").and_then(|v| v.as_u64()))?;
                let values = accessor_f32(scene, smp.get("output").and_then(|v| v.as_u64()))?;
                if path == "weights" {
                    morph_nodes.insert(node);
                }
                channels.push(NodeChannel { node, path, interpolation, times, values });
            }
        }
        let mut evaluated = Vec::new();
        let mut nodes: Vec<(usize, usize, Option<usize>)> = skinned.iter().map(|&(n, m, a)| (n, m, Some(a))).collect();
        for &n in &morph_nodes {
            if !nodes.iter().any(|e| e.0 == n) {
                let m = scene.node_mesh(n).ok_or_else(|| Error::msg(format!("render_frames: morph weights on node '{}' with no mesh", scene.node_name(n))))?;
                nodes.push((n, m, None));
            }
        }
        for (node, mesh, arm) in nodes {
            let (topo, _) = topomesh::from_gltf(scene, mesh)?;
            let key = crate::shapekeys::import_key_info(scene, mesh, &topo);
            let mesh = base.make_mesh_unique(node)?;
            if let Some(o) = base.doc_mut()["nodes"][node].as_object_mut() {
                o.remove("skin");
                o.remove("weights");
            }
            evaluated.push(Evaluated { node, mesh, arm, topo, key });
        }
        Ok(FrameScene { base, arms, evaluated, channels, fps, animation })
    }

    /// The pose of each armature at `frame` (float frame, as `scene.frame_set`).
    pub fn poses(&self, frame: f32) -> Vec<PoseValues> {
        self.arms
            .iter()
            .map(|a| match &a.action {
                Some(imp) => {
                    let ch = imp.action.evaluate(imp.slot, frame);
                    action::apply_pose_channels(&a.arm, &PoseValues::rest(&a.arm), None, &ch)
                }
                None => PoseValues::rest(&a.arm),
            })
            .collect()
    }

    /// The scene at `frame`: a copy with the animated node TRS and the evaluated meshes (shape key mix, then the
    /// armature deform; node local space; normals again).
    pub fn at(&self, frame: f32) -> Result<Scene> {
        let poses = self.poses(frame);
        let mut out = self.base.clone();
        let t = frame / self.fps;
        let mut weights: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        for ch in &self.channels {
            let v = ch.sample(t);
            match ch.path.as_str() {
                "translation" | "rotation" | "scale" => set_node_trs(&mut out, ch.node, &ch.path, &v),
                "weights" => {
                    weights.insert(ch.node, v);
                }
                _ => {}
            }
        }
        let opt = ExportOptions { normals: true, texcoords: true, colors: true, morph: false, morph_normal: false, all_colors: false };
        let aws: Vec<crate::bmath::M4> = self.arms.iter().map(|a| armature::armature_world(&out, &a.arm)).collect();
        for e in &self.evaluated {
            let base_co = match &e.key {
                Some(k) => {
                    let mut k = k.clone();
                    if let Some(w) = weights.get(&e.node) {
                        // Block 0 is the Basis; block i + 1 is morph target i (importer order).
                        for (i, wv) in w.iter().enumerate() {
                            if let Some(b) = k.blocks.get_mut(i + 1) {
                                b.value = *wv;
                            }
                        }
                    }
                    crate::shapekeys::evaluate_relative(&e.topo, &k)
                }
                None => e.topo.positions.clone(),
            };
            let (co, to_local) = match e.arm {
                Some(ai) => {
                    let a = &self.arms[ai];
                    let co = armature::deform::deform_points(&a.arm, &aws[ai], &aws[ai], &base_co, &e.topo.vertex_groups, &e.topo.dverts, &poses[ai], false);
                    // The importer makes the skinned mesh object a child of the armature with the unit matrix.
                    (co, world_zup(&out, e.node).inverse() * m4_to_dmat(&aws[ai]))
                }
                None => (base_co, DMat4::IDENTITY),
            };
            let mut m = e.topo.clone();
            m.positions = co.iter().map(|p| to_local.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).as_vec3().to_array()).collect();
            m.shape_keys.clear();
            m.custom_normals = None;
            m.vertex_normals = None;
            m.skin.clear();
            out.write_mesh(e.mesh, &topomesh::to_gltf(&m, &opt))?;
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------------------------------------
// Temporary engine HCSMITH_SOLID
// ------------------------------------------------------------------------------------------------

struct SolidTri {
    p: [DVec3; 3],
    color: [f32; 3],
}

fn solid_tris(scene: &Scene) -> Result<Vec<SolidTri>> {
    let mut out = Vec::new();
    for inst in scene.instances() {
        for pi in 0..scene.prim_count(inst.mesh) {
            let md = scene.read_prim(inst.mesh, pi)?;
            if md.mode != 4 {
                continue;
            }
            let color = md
                .material
                .and_then(|mi| scene.materials()[mi].get("pbrMetallicRoughness").and_then(|p| p.get("baseColorFactor")).and_then(|v| v.as_array()).cloned())
                .map(|a| [0, 1, 2].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32))
                .unwrap_or([0.8, 0.8, 0.8]);
            let pts: Vec<DVec3> = md.positions().iter().map(|v| axes::gltf_to_zup(inst.world.transform_point3(v.as_dvec3()))).collect();
            for f in 0..md.tri_count() {
                let t = md.tri(f);
                out.push(SolidTri { p: t.map(|v| pts[v]), color });
            }
        }
    }
    Ok(out)
}

/// The world colour of `settings.extra.world.color` (linear), else the Blender default of a new world.
fn world_color(s: &RenderSettings) -> [f32; 3] {
    s.extra
        .get("world")
        .and_then(|w| w.get("color"))
        .and_then(|c| c.as_array())
        .map(|a| [0, 1, 2].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.05) as f32))
        .unwrap_or([0.05, 0.05, 0.05])
}

/// `HCSMITH_SOLID`: covered pixels get alpha 1 and the base colour times a head light; one sample for each pixel.
pub fn solid_engine(scene: &Scene, cam: &Camera, s: &RenderSettings) -> Result<ImageF32> {
    let (w, h) = s.size();
    let bg = if s.film_transparent { [0.0; 4] } else { let c = world_color(s); [c[0], c[1], c[2], 1.0] };
    let mut px = vec![bg; w * h];
    let mut zb = vec![f64::INFINITY; w * h];
    let vm = cam.view_matrix();
    let wm = cam.winmat(w, h, s.pixel_aspect_x, s.pixel_aspect_y);
    let persp = cam.kind == CameraType::Persp;
    let view_dir = (vm.inverse().transform_vector3(DVec3::NEG_Z)).normalize_or_zero();
    for t in solid_tris(scene)? {
        let mut q = [DVec2::ZERO; 3];
        let mut d = [0.0f64; 3];
        let mut ok = true;
        for k in 0..3 {
            let l = vm.transform_point3(t.p[k]);
            d[k] = -l.z;
            if persp && d[k] <= 0.0 {
                ok = false;
                break;
            }
            let c = wm * l.extend(1.0);
            let n = c.truncate() / c.w;
            q[k] = DVec2::new((n.x + 1.0) * 0.5 * w as f64, (1.0 - n.y) * 0.5 * h as f64);
        }
        if !ok {
            continue;
        }
        let nrm = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]).normalize_or_zero();
        let shade = (0.25 + 0.75 * nrm.dot(view_dir).abs()) as f32;
        let col = [t.color[0] * shade, t.color[1] * shade, t.color[2] * shade, 1.0];
        raster_tri(w, h, q, |x, y, b| {
            let z = if persp { 1.0 / (b[0] / d[0] + b[1] / d[1] + b[2] / d[2]) } else { b[0] * d[0] + b[1] * d[1] + b[2] * d[2] };
            let i = y * w + x;
            if z < zb[i] && (persp || (z >= cam.clip_start && z <= cam.clip_end)) {
                zb[i] = z;
                px[i] = col;
            }
        });
    }
    Ok(ImageF32 { w, h, px })
}

// ------------------------------------------------------------------------------------------------
// Image output and the movie step
// ------------------------------------------------------------------------------------------------

/// The colour output of the frames: `scene.view_settings` (JSON with the Blender names; a missing key has the
/// Blender default, view transform AgX), the LUT folder override and `scene.render.dither_intensity`.
#[derive(Clone, Debug)]
pub struct FrameColour {
    pub view: Value,
    pub ocio_dir: Option<String>,
    pub dither: f32,
}

impl FrameColour {
    /// View transform Standard and no dither (the bytes of the earlier hcsmith frames).
    pub fn standard() -> FrameColour {
        FrameColour { view: json!({"view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0}), ocio_dir: None, dither: 0.0 }
    }

    /// The display processor (`engines::display_processor`).
    pub fn processor(&self) -> Result<engines::DisplayProcessor> {
        engines::display_processor(&self.view, self.ocio_dir.as_deref())
    }
}

/// The 8-bit bytes of a linear premultiplied frame as Blender writes a render result (`engines::display_rgba8`:
/// view transform with predivide, straight alpha, dither). `rgba` false (`color_mode` RGB): the frame over black
/// first (`IMB_alpha_under_color_float`: alpha 1, the premultiplied colour), and the alpha bytes are 255.
pub fn to_rgba8(img: &ImageF32, p: &engines::DisplayProcessor, dither: f32, rgba: bool) -> Vec<u8> {
    let bytes = if rgba {
        engines::display_rgba8(img, p, dither)
    } else {
        let over = ImageF32 { w: img.w, h: img.h, px: img.px.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect() };
        engines::display_rgba8(&over, p, dither)
    };
    bytes.concat()
}

/// Write an 8-bit RGBA PNG (the parent folders are made).
pub fn save_rgba_png(path: &Path, w: usize, h: usize, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(path, rgba, w as u32, h as u32, image::ColorType::Rgba8).map_err(|e| Error::msg(format!("cannot write PNG {}: {e}", path.display())))
}

/// Write a frame as an 8-bit PNG (`image_settings.color_depth` "8") with the colour of `colour`: RGBA with straight
/// alpha, or (`rgba` false, `color_mode` RGB) the frame over black.
pub fn save_png8(path: &Path, img: &ImageF32, rgba: bool, colour: &FrameColour) -> Result<()> {
    let b = to_rgba8(img, &colour.processor()?, colour.dither, rgba);
    if rgba {
        return save_rgba_png(path, img.w, img.h, &b);
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let rgb: Vec<u8> = b.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    image::save_buffer(path, &rgb, img.w as u32, img.h as u32, image::ColorType::Rgb8).map_err(|e| Error::msg(format!("cannot write PNG {}: {e}", path.display())))
}

/// Movie settings (`scene.render.ffmpeg`, the values that hcsmith reads).
#[derive(Clone, Debug)]
pub struct MovieSettings {
    /// `ffmpeg.format`: MPEG4, MKV, QUICKTIME, WEBM.
    pub format: String,
    /// `ffmpeg.codec`: H264 only.
    pub codec: String,
    /// `ffmpeg.constant_rate_factor`: NONE, LOSSLESS, PERC_LOSSLESS, HIGH, MEDIUM, LOW, VERYLOW, LOWEST.
    pub crf: String,
    /// `ffmpeg.ffmpeg_preset`: BEST, GOOD, REALTIME.
    pub preset: String,
    pub fps: f64,
}

impl Default for MovieSettings {
    fn default() -> Self {
        MovieSettings { format: "MPEG4".into(), codec: "H264".into(), crf: "MEDIUM".into(), preset: "GOOD".into(), fps: 24.0 }
    }
}

impl MovieSettings {
    /// The file extension of the container (`ffmpeg_filepath_get`).
    pub fn extension(&self) -> Result<&'static str> {
        Ok(match self.format.as_str() {
            "MPEG4" => ".mp4",
            "MKV" => ".mkv",
            "QUICKTIME" => ".mov",
            "WEBM" => ".webm",
            f => return Err(Error::msg(format!("ffmpeg.format '{f}' is not supported (MPEG4, MKV, QUICKTIME, WEBM)"))),
        })
    }

    /// The `ffmpeg` arguments of the codec (Blender `movie_write.cc` H.264: CRF values and x264 presets).
    fn codec_args(&self) -> Result<Vec<String>> {
        if self.codec != "H264" {
            return Err(Error::msg(format!("ffmpeg.codec '{}' is not supported (H264)", self.codec)));
        }
        let crf = match self.crf.as_str() {
            "LOSSLESS" => "0",
            "PERC_LOSSLESS" => "17",
            "HIGH" => "20",
            "MEDIUM" | "NONE" => "23",
            "LOW" => "26",
            "VERYLOW" => "29",
            "LOWEST" => "32",
            c => return Err(Error::msg(format!("ffmpeg.constant_rate_factor '{c}' is not known"))),
        };
        let preset = match self.preset.as_str() {
            "BEST" => "slower",
            "GOOD" => "medium",
            "REALTIME" => "superfast",
            p => return Err(Error::msg(format!("ffmpeg.ffmpeg_preset '{p}' is not known (BEST, GOOD, REALTIME)"))),
        };
        Ok(["-c:v", "libx264", "-crf", crf, "-preset", preset, "-pix_fmt", "yuv420p"].iter().map(|s| s.to_string()).collect())
    }
}

/// The `ffmpeg` program on PATH, if any.
pub fn ffmpeg_program() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join("ffmpeg")).find(|p| p.is_file())
}

/// A movie that `ffmpeg` encodes from raw RGB frames on its standard input (the frames are composited over black,
/// as a Blender movie of a transparent film).
pub struct MovieWriter {
    child: Child,
    w: usize,
    h: usize,
    path: PathBuf,
}

impl MovieWriter {
    pub fn new(path: &Path, w: usize, h: usize, m: &MovieSettings) -> Result<MovieWriter> {
        let prog = ffmpeg_program().ok_or_else(|| Error::msg("the ffmpeg program is not on PATH: hcsmith has no movie encoder; the PNG frames are written"))?;
        let codec = m.codec_args()?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let (w2, h2) = (w + w % 2, h + h % 2);
        let mut cmd = Command::new(prog);
        cmd.args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s"])
            .arg(format!("{w}x{h}"))
            .arg("-r")
            .arg(format!("{}", m.fps))
            .args(["-i", "-"]);
        if (w2, h2) != (w, h) {
            // x264 with yuv420p needs even sizes.
            cmd.args(["-vf", &format!("pad={w2}:{h2}")]);
        }
        cmd.args(&codec).arg(path).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
        let child = cmd.spawn().map_err(|e| Error::msg(format!("cannot start ffmpeg: {e}")))?;
        Ok(MovieWriter { child, w, h, path: path.to_path_buf() })
    }

    /// Add one frame (8-bit RGBA with straight alpha, rows from the top).
    pub fn push(&mut self, rgba: &[u8]) -> Result<()> {
        if rgba.len() != self.w * self.h * 4 {
            return Err(Error::msg("movie frame size does not match"));
        }
        let mut rgb = Vec::with_capacity(self.w * self.h * 3);
        for p in rgba.chunks_exact(4) {
            let a = p[3] as u32;
            rgb.extend_from_slice(&[0, 1, 2].map(|i| ((p[i] as u32 * a + 127) / 255) as u8));
        }
        let stdin = self.child.stdin.as_mut().ok_or_else(|| Error::msg("ffmpeg stdin is closed"))?;
        stdin.write_all(&rgb).map_err(|e| Error::msg(format!("ffmpeg stopped: {e}")))
    }

    /// Close the input and wait for ffmpeg. Returns the movie path.
    pub fn finish(mut self) -> Result<PathBuf> {
        drop(self.child.stdin.take());
        let out = self.child.wait_with_output().map_err(|e| Error::msg(format!("ffmpeg: {e}")))?;
        if !out.status.success() {
            return Err(Error::msg(format!("ffmpeg failed ({}): {}", out.status, String::from_utf8_lossy(&out.stderr).trim())));
        }
        Ok(self.path)
    }
}

/// Encode PNG files (in order) into a movie with the `ffmpeg` program. Returns the movie path.
pub fn encode_pngs(pngs: &[String], path: &Path, m: &MovieSettings) -> Result<PathBuf> {
    let mut writer: Option<MovieWriter> = None;
    for p in pngs {
        let img = image::open(p).map_err(|e| Error::msg(format!("cannot read frame {p}: {e}")))?.to_rgba8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        if writer.is_none() {
            writer = Some(MovieWriter::new(path, w, h, m)?);
        }
        writer.as_mut().unwrap().push(img.as_raw())?;
    }
    writer.ok_or_else(|| Error::msg("no frames for the movie"))?.finish()
}

// ------------------------------------------------------------------------------------------------
// Op render_frames
// ------------------------------------------------------------------------------------------------

fn num(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

/// A camera from Blender camera values (`type`, `lens`, `sensor_width`, `sensor_height`, `sensor_fit`,
/// `ortho_scale`, `shift_x`, `shift_y`, `clip_start`, `clip_end`) and a pose: `matrix_world` (16 floats, column
/// major), or `location` with `rotation_euler_deg` (XYZ) or `look_at` (and `up`, default +Z).
pub fn camera_from_values(c: &Value) -> Result<Camera> {
    let d = Camera::default();
    let v3 = |k: &str| -> Option<DVec3> {
        let a = c.get(k)?.as_array()?;
        (a.len() == 3).then(|| DVec3::new(a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)))
    };
    let world = if let Some(m) = c.get("matrix_world").and_then(|m| m.as_array()) {
        let f: Vec<f64> = m.iter().filter_map(|x| x.as_f64()).collect();
        if f.len() != 16 {
            return Err(Error::msg("camera.matrix_world needs 16 numbers (column major)"));
        }
        DMat4::from_cols_slice(&f)
    } else {
        let loc = v3("location").unwrap_or(DVec3::ZERO);
        if let Some(t) = v3("look_at") {
            Camera::look_at(loc, t, v3("up").unwrap_or(DVec3::Z))
        } else {
            let r = v3("rotation_euler_deg").unwrap_or(DVec3::ZERO);
            let q = glam::DQuat::from_euler(EulerRot::ZYX, r.z.to_radians(), r.y.to_radians(), r.x.to_radians());
            DMat4::from_rotation_translation(q, loc)
        }
    };
    Ok(Camera {
        kind: match c.get("type").and_then(|t| t.as_str()).unwrap_or("PERSP") {
            "PERSP" => CameraType::Persp,
            "ORTHO" => CameraType::Ortho,
            t => return Err(Error::msg(format!("camera type '{t}' is not supported (PERSP, ORTHO)"))),
        },
        world,
        lens_mm: num(c, "lens", d.lens_mm),
        sensor_width_mm: num(c, "sensor_width", d.sensor_width_mm),
        sensor_height_mm: num(c, "sensor_height", d.sensor_height_mm),
        sensor_fit: match c.get("sensor_fit").and_then(|t| t.as_str()).unwrap_or("AUTO") {
            "AUTO" => SensorFit::Auto,
            "HORIZONTAL" => SensorFit::Horizontal,
            "VERTICAL" => SensorFit::Vertical,
            t => return Err(Error::msg(format!("bad sensor_fit '{t}' (AUTO, HORIZONTAL, VERTICAL)"))),
        },
        ortho_scale_m: num(c, "ortho_scale", d.ortho_scale_m),
        shift_x: num(c, "shift_x", 0.0),
        shift_y: num(c, "shift_y", 0.0),
        clip_start: num(c, "clip_start", d.clip_start),
        clip_end: num(c, "clip_end", d.clip_end),
    })
}

/// The camera of a camera node: the Blender values of `extras.hcsmith_camera` (an hcsmith file), else the glTF
/// camera as the Blender importer reads it (`sensor_fit` VERTICAL with `angle_y` = `yfov`; ORTHO `ortho_scale` =
/// 2 * max(xmag, ymag)). The pose is the node world matrix.
pub fn camera_from_node(scene: &Scene, node: usize) -> Result<Camera> {
    let n = &scene.nodes()[node];
    let ci = n.get("camera").and_then(|v| v.as_u64()).ok_or_else(|| Error::msg(format!("node '{}' has no camera", scene.node_name(node))))? as usize;
    let cj = scene.doc().get("cameras").and_then(|c| c.get(ci)).cloned().unwrap_or(Value::Null);
    let mut vals = cj.get("extras").and_then(|e| e.get("hcsmith_camera")).cloned().unwrap_or_else(|| {
        if let Some(o) = cj.get("orthographic") {
            json!({"type": "ORTHO", "ortho_scale": 2.0 * num(o, "xmag", 3.0).max(num(o, "ymag", 3.0)),
                   "clip_start": num(o, "znear", 0.1), "clip_end": num(o, "zfar", 1000.0)})
        } else {
            let p = cj.get("perspective").cloned().unwrap_or(Value::Null);
            let yfov = num(&p, "yfov", 0.6911);
            json!({"type": "PERSP", "sensor_fit": "VERTICAL", "sensor_height": 24.0, "lens": 12.0 / (yfov * 0.5).tan(),
                   "clip_start": num(&p, "znear", 0.1), "clip_end": num(&p, "zfar", 1000.0)})
        }
    });
    // The glTF camera looks along -Z with +Y up, as a Blender camera: the node world in Z-up space is the camera
    // object matrix after the importer axis correction (rotate +90 degrees about X).
    let w = world_zup(scene, node) * DMat4::from_rotation_x(std::f64::consts::FRAC_PI_2);
    vals["matrix_world"] = json!(w.to_cols_array().to_vec());
    camera_from_values(&vals)
}

/// The node with this name.
fn find_node(scene: &Scene, name: &str) -> Result<usize> {
    (0..scene.nodes().len()).find(|&i| scene.node_name(i) == name).ok_or_else(|| Error::msg(format!("no node named '{name}'")))
}

fn render_frames_op(ctx: &mut crate::ops::Ctx, a: &crate::ops::Args) -> Result<Value> {
    ensure_engines();
    let t0 = std::time::Instant::now();
    let scene = &ctx.scene;
    let ex = |k: &str| scene.doc().get("scenes").and_then(|s| s.get(0)).and_then(|s| s.get("extras")).and_then(|e| e.get(k)).cloned();
    // Camera: the op value, else the scene camera of the file.
    let cam = match a.raw("camera") {
        Value::Object(_) => camera_from_values(a.raw("camera"))?,
        Value::String(name) => camera_from_node(scene, find_node(scene, name)?)?,
        _ => match ex("hcsmith_scene_camera").and_then(|v| v.as_str().map(|s| s.to_string())) {
            Some(name) => camera_from_node(scene, find_node(scene, &name)?)?,
            None => return Err(Error::msg("render_frames: give camera (a camera node name or the camera values): the scene has no scene camera")),
        },
    };
    let fps = match a.opt_num("fps") {
        Some(f) if f > 0.0 => f as f32,
        Some(f) => return Err(Error::msg(format!("fps must be positive (got {f})"))),
        None => gltf_anim::scene_fps(scene),
    };
    let animation = match a.raw("animation") {
        Value::Null => (!scene.animations().is_empty()).then_some(0),
        Value::Number(n) => Some(n.as_u64().ok_or_else(|| Error::msg("animation index must be 0 or more"))? as usize),
        Value::String(s) => {
            let names = gltf_anim::track_names(scene);
            Some(names.iter().position(|n| n == s).ok_or_else(|| Error::msg(format!("animation '{s}' does not exist. Available: {}", names.join(", "))))?)
        }
        _ => return Err(Error::msg("animation must be a name or an index")),
    };
    let range = animation.and_then(|an| animation_frame_range(scene, an, fps));
    let start = a.opt_num("frame_start").map(|v| v as i64).or(range.map(|r| r.0)).unwrap_or(1);
    let end = a.opt_num("frame_end").map(|v| v as i64).or(range.map(|r| r.1)).unwrap_or(start);
    let frames = frame_numbers(start, end, a.int("frame_step"))?;
    let size = a.vec("size_px");
    let (rx, ry) = match size.len() {
        1 => (size[0] as usize, size[0] as usize),
        2 => (size[0] as usize, size[1] as usize),
        _ => return Err(Error::msg("size_px needs 1 or 2 numbers")),
    };
    let engine = a.opt_str("engine").or_else(|| ex("hcsmith_render").and_then(|r| r.get("engine").and_then(|e| e.as_str().map(|s| s.to_string())))).unwrap_or(DEFAULT_ENGINE.to_string());
    let settings = RenderSettings {
        engine,
        resolution_x: rx.max(1),
        resolution_y: ry.max(1),
        resolution_percentage: a.int("percentage").clamp(1, 10000) as u32,
        film_transparent: a.bool("film_transparent"),
        extra: json!({"world": ex("hcsmith_worlds").and_then(|ws| ws.get(0).cloned())}),
        ..Default::default()
    };
    let out = a.str("out");
    let out_abs = ctx.path(&out).to_string_lossy().to_string();
    let movie = match a.opt_str("video") {
        None => None,
        Some(fmt) => {
            let m = MovieSettings { format: fmt.to_ascii_uppercase(), fps: fps as f64, ..Default::default() };
            let ext = m.extension()?;
            Some((m, movie_path(&out_abs, start, end, ext, true)))
        }
    };
    // Colour: the op values, else the scene values (`scene.view_settings`, `render.dither_intensity`), else the
    // Blender defaults (AgX, dither 1).
    let view = match a.raw("view_settings") {
        Value::Object(_) => a.raw("view_settings").clone(),
        Value::Null => ex("hcsmith_view").unwrap_or(json!({})),
        _ => return Err(Error::msg("view_settings must be an object {view_transform, look, exposure, gamma}")),
    };
    let dither = a.opt_num("dither_intensity").or_else(|| ex("hcsmith_render").and_then(|r| r.get("dither_intensity").and_then(|d| d.as_f64()))).unwrap_or(1.0) as f32;
    let colour = FrameColour { view, ocio_dir: a.opt_str("ocio_dir"), dither };
    let proc = colour.processor()?;
    let fs = FrameScene::new(&ctx.scene, animation, fps)?;
    let (w, h) = settings.size();
    let mut writer = match &movie {
        Some((m, p)) => Some(MovieWriter::new(Path::new(p), w, h, m)?),
        None => None,
    };
    let mut files = Vec::new();
    for &f in &frames {
        let sc = fs.at(f as f32)?;
        let img = engines::render_with(&sc, &cam, &settings)?;
        let rgba = to_rgba8(&img, &proc, colour.dither, true);
        let p = frame_path(&out_abs, f, ".png", true);
        save_rgba_png(Path::new(&p), w, h, &rgba)?;
        if let Some(wr) = writer.as_mut() {
            wr.push(&rgba)?;
        }
        files.push(p);
    }
    let video = match writer {
        Some(wr) => Some(wr.finish()?.to_string_lossy().to_string()),
        None => None,
    };
    Ok(json!({
        "frames": files.len(), "frame_start": start, "frame_end": end, "frame_step": a.int("frame_step"),
        "first": files.first(), "last": files.last(), "video": video, "size_px": [w, h], "engine": settings.engine,
        "fps": fps, "animation": animation, "view_transform": colour.view.get("view_transform").cloned().unwrap_or(json!("AgX")),
        "dither_intensity": colour.dither, "ms": t0.elapsed().as_millis() as u64,
    }))
}

/// Add the op `render_frames` (doc group `render_ext`, an extended group).
pub fn register(reg: &mut Registry) {
    ensure_engines();
    reg.add(crate::ops::OpSpec {
        name: "render_frames",
        group: "render_ext",
        doc: "Render the frames of a glTF animation (skinned meshes deform as in Blender: importer action, shape key mix, armature) with a render engine to PNG frames, optionally a movie with the ffmpeg program on PATH. File names as Blender frame_path: the last '#' run is the frame number, else 4 digits are added; .png is added. Node TRS and morph weight channels are sampled too.",
        params: vec![
            req("out", PType::Str, "frame path, e.g. out/frame_####"),
            opt("camera", PType::Any, Value::Null, "camera node name, or {type, lens, sensor_width, sensor_height, sensor_fit, ortho_scale, shift_x, shift_y, clip_start, clip_end, location, rotation_euler_deg | look_at, up | matrix_world}; default: the scene camera"),
            opt("animation", PType::Any, Value::Null, "animation name or index; default: the first one"),
            opt("frame_start", PType::Int, Value::Null, "default: the first key frame (frame = time * fps)"),
            opt("frame_end", PType::Int, Value::Null, "default: the last key frame"),
            opt("frame_step", PType::Int, json!(1), "frame step"),
            opt("fps", PType::Num, Value::Null, "scene frame rate for the action import and the movie; default: the file value or 24"),
            opt("size_px", PType::NumOrVec2, json!([1920, 1080]), "resolution_x, resolution_y"),
            opt("percentage", PType::Int, json!(100), "resolution_percentage"),
            opt("film_transparent", PType::Bool, json!(false), "transparent background (RGBA)"),
            opt("engine", PType::Str, Value::Null, "render engine; default: the scene engine, else BLENDER_WORKBENCH"),
            opt("view_settings", PType::Any, Value::Null, "{view_transform AgX|Filmic|Standard, look, exposure, gamma}; default: the scene view settings, else AgX"),
            opt("dither_intensity", PType::Num, Value::Null, "8-bit dither noise (Blender render.dither_intensity); default: the scene value, else 1"),
            opt("ocio_dir", PType::Str, Value::Null, "Blender colormanagement folder for the AgX/Filmic LUTs; default: env HCSMITH_OCIO_DIR, else the embedded copy"),
            opt("video", PType::Str, Value::Null, "movie container MPEG4, MKV, QUICKTIME or WEBM (H.264, CRF 23) next to the frames"),
        ],
        run: std::sync::Arc::new(render_frames_op),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_and_movie_names_follow_blender() {
        assert_eq!(frame_path("/t/f_####", 7, ".png", true), "/t/f_0007.png");
        assert_eq!(frame_path("/t/g_##_x", 4, ".png", true), "/t/g_04_x.png");
        assert_eq!(frame_path("/t/a#b###", 12, ".png", true), "/t/a#b012.png");
        assert_eq!(frame_path("/t/nohash", 8, ".png", true), "/t/nohash0008.png");
        assert_eq!(frame_path("/t/dot.png", 3, ".png", true), "/t/dot.png0003.png");
        assert_eq!(frame_path("/t/x_####", 5, ".png", false), "/t/x_0005");
        assert_eq!(frame_path("/t/n_####", -2, ".png", true), "/t/n_-002.png");
        assert_eq!(movie_path("/t/vid_", 1, 6, ".mp4", true), "/t/vid_0001-0006.mp4");
        assert_eq!(movie_path("/t/v_##", 1, 6, ".mp4", true), "/t/v_01-06.mp4");
        assert_eq!(frame_numbers(1, 10, 3).unwrap(), vec![1, 4, 7, 10]);
        assert_eq!(frame_numbers(0, 5, 2).unwrap(), vec![0, 2, 4]);
        assert!(frame_numbers(3, 2, 1).unwrap().is_empty());
        assert!(frame_numbers(1, 2, 0).is_err());
    }

    #[test]
    fn camera_values_pose() {
        let c = camera_from_values(&json!({"location": [0.0, -5.0, 0.0], "rotation_euler_deg": [90.0, 0.0, 0.0]})).unwrap();
        let p = c.project(DVec3::ZERO, 100, 100, 1.0, 1.0).unwrap();
        assert!((p.px - DVec2::splat(50.0)).length() < 1e-9 && (p.depth - 5.0).abs() < 1e-9);
        let c2 = camera_from_values(&json!({"location": [0.0, -5.0, 0.0], "look_at": [0.0, 0.0, 0.0]})).unwrap();
        assert!((c2.world - c.world).abs().to_cols_array().iter().all(|v| *v < 1e-12));
    }
}
