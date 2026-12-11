//! Built-in ops (I/O, inspect, repair, reduce, modelling, materials, UV, render, weights, blender).

use crate::mesh::MeshData;
use crate::model::{self, BoolOp, CornerVal, CsgMesh, Solid};
use crate::ops::{Args, Ctx, OpSpec, PType, Registry, choice, object_summary, opt, req};
use crate::scene::{Scene, axes};
use crate::{Error, Result};
use glam::{DMat4, DQuat, DVec3, EulerRot, Vec3};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) const OBJ_DOC: &str = "name, glob (* ?) or list; \"*\" = all objects";

pub(crate) fn op(name: &'static str, group: &'static str, doc: &'static str, params: Vec<crate::ops::Param>, f: impl Fn(&mut Ctx, &Args) -> Result<Value> + Send + Sync + 'static) -> OpSpec {
    OpSpec { name, group, doc, params, run: Arc::new(f) }
}

fn fmt_options() -> crate::ops::Param {
    opt("options", PType::Any, json!({}), "options of .obj .ply .bvh .fbx: Blender operator names and defaults (wm.obj_import, import_anim.bvh, ...)")
}

/// Load any file of the format table into a new scene (glTF has no options).
fn load_any(ctx: &mut Ctx, p: &std::path::Path, options: &Value) -> Result<Scene> {
    if crate::formats::is_gltf(p) {
        crate::formats::no_options(p, options)?;
        return Scene::load(p);
    }
    let (scene, warnings) = crate::formats::import(p, options)?;
    for w in warnings {
        ctx.warn(w);
    }
    Ok(scene)
}

fn objects_p() -> crate::ops::Param {
    opt("objects", PType::StrList, json!("*"), OBJ_DOC)
}

/// Nodes selected by the `objects` parameter (each entry may be a glob).
pub fn sel(ctx: &Ctx, a: &Args, key: &str) -> Result<Vec<usize>> {
    let out = ctx.scene.select_objects_many(&a.strs(key))?;
    if out.is_empty() {
        return Err(Error::msg(format!("op '{}': no objects selected. Objects: {}", a.op, ctx.scene.object_names().join(", "))));
    }
    Ok(out)
}

/// Edit every triangle primitive of a node's mesh (the mesh is made private first).
pub fn edit_prims(scene: &mut Scene, node: usize, f: impl FnMut(&mut MeshData) -> Result<Value>) -> Result<Vec<Value>> {
    let mut users = scene.mesh_user_counts();
    edit_prims_counted(scene, node, &mut users, f)
}

/// `edit_prims` with the mesh user counts of `Scene::mesh_user_counts` (read once before a loop over
/// many objects, kept current by `Scene::make_mesh_unique_counted`).
pub fn edit_prims_counted(scene: &mut Scene, node: usize, users: &mut Vec<usize>, mut f: impl FnMut(&mut MeshData) -> Result<Value>) -> Result<Vec<Value>> {
    let m = scene.make_mesh_unique_counted(node, users)?;
    let mut prims = scene.read_mesh(m)?;
    let mut out = Vec::new();
    for md in prims.iter_mut() {
        if md.mode != 4 {
            out.push(json!({"skipped": format!("mode {} is not triangles", md.mode)}));
            continue;
        }
        out.push(f(md)?);
    }
    scene.write_mesh(m, &prims)?;
    Ok(out)
}

/// `edit_prims` on each object of the `objects` parameter; result: one `{object, primitives}` for each.
/// The mesh user counts are read once for all objects (see `edit_prims_counted`).
fn edit_selected(ctx: &mut Ctx, a: &Args, mut f: impl FnMut(&mut MeshData) -> Result<Value>) -> Result<Value> {
    let nodes = sel(ctx, a, "objects")?;
    let mut users = ctx.scene.mesh_user_counts();
    let mut out = Vec::new();
    for n in nodes {
        let r = edit_prims_counted(&mut ctx.scene, n, &mut users, &mut f)?;
        out.push(json!({"object": ctx.scene.node_name(n), "primitives": r}));
    }
    Ok(json!(out))
}

/// Matrix from local glTF coordinates of a node to Z-up world coordinates.
pub fn local_to_zup(scene: &Scene, node: usize) -> DMat4 {
    world_to_zup(scene.world_matrices()[node])
}

/// `local_to_zup` from a world matrix of `Scene::world_matrices` (read once for a loop over many objects).
fn world_to_zup(world: DMat4) -> DMat4 {
    axes::zup_to_gltf_matrix().inverse() * world
}

fn check_new_name(ctx: &Ctx, name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::msg("name must not be empty"));
    }
    // Same names as `Scene::node_name` ("node<i>" for a node with no name), with no String for each node.
    let taken = ctx.scene.nodes().iter().enumerate().any(|(i, n)| match n.get("name").and_then(|v| v.as_str()) {
        Some(s) => s == name,
        None => format!("node{i}") == name,
    });
    if taken {
        return Err(Error::msg(format!("an object or node named '{name}' already exists. Use another name, or `delete` it first. Objects: {}", ctx.scene.object_names().join(", "))));
    }
    Ok(())
}

fn material_opt(ctx: &Ctx, a: &Args) -> Result<Option<usize>> {
    match a.opt_str("material") {
        Some(m) => ctx.scene.find_material(&m).map(Some).map_err(|e| Error::msg(format!("{e}. Create it first with {{\"op\":\"material\",\"name\":\"{m}\",...}}"))),
        None => Ok(None),
    }
}

fn add_solid(ctx: &mut Ctx, a: &Args, s: Solid) -> Result<Value> {
    let name = a.str("name");
    check_new_name(ctx, &name)?;
    let mat = material_opt(ctx, a)?;
    let mut md = model::solid_to_mesh(&s, a.opt_num("smooth_angle_deg").unwrap_or(30.0));
    md.material = mat;
    ctx.scene.add_object(&name, &[md])?;
    Ok(Value::Null)
}

fn smooth_p() -> crate::ops::Param {
    opt("smooth_angle_deg", PType::Num, json!(30.0), "smooth shading below this face angle (0 = flat)")
}

/// Z-up transform: scale, then rotate (X, then Y, then Z, degrees), then move, about `pivot`.
pub fn zup_transform(mv: DVec3, rot_deg: DVec3, scale: DVec3, pivot: DVec3) -> DMat4 {
    let r = DQuat::from_euler(EulerRot::ZYX, rot_deg.z.to_radians(), rot_deg.y.to_radians(), rot_deg.x.to_radians());
    DMat4::from_translation(pivot + mv) * DMat4::from_quat(r) * DMat4::from_scale(scale) * DMat4::from_translation(-pivot)
}

/// Bbox centre of an object in Z-up world space; `world` = its entry of `Scene::world_matrices`.
fn object_center_zup(scene: &Scene, node: usize, world: DMat4) -> Result<DVec3> {
    let (pos, _) = crate::inspect::object_world_tris_at(scene, node, world)?;
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for p in &pos {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    Ok(if pos.is_empty() { DVec3::ZERO } else { (lo + hi) * 0.5 })
}

/// Apply a Z-up world transform to the geometry of a node (node transform unchanged).
pub fn apply_zup_to_geometry(scene: &mut Scene, node: usize, t: DMat4) -> Result<()> {
    let w = scene.world_matrices()[node];
    let mut users = scene.mesh_user_counts();
    apply_zup_to_geometry_at(scene, node, w, t, &mut users)
}

/// `apply_zup_to_geometry` with the world matrix `w` of the node and the mesh user counts `users`, read
/// once for a loop over many objects (see `edit_prims_counted`).
fn apply_zup_to_geometry_at(scene: &mut Scene, node: usize, w: DMat4, t: DMat4, users: &mut Vec<usize>) -> Result<()> {
    let g = axes::zup_to_gltf_matrix();
    let m = w.inverse() * g * t * g.inverse() * w;
    edit_prims_counted(scene, node, users, |md| {
        md.transform(m);
        Ok(Value::Null)
    })?;
    Ok(())
}

/// All triangle primitives of a node as one CSG mesh in the coordinate space `to_space * world`.
fn csg_of(scene: &Scene, node: usize, to_space: DMat4) -> Result<(CsgMesh, bool)> {
    csg_at(scene, node, to_space * scene.world_matrices()[node])
}

/// `csg_of` with the full matrix `m` = `to_space * world` (world read once for a loop over many objects).
fn csg_at(scene: &Scene, node: usize, m: DMat4) -> Result<(CsgMesh, bool)> {
    let mesh = scene.node_mesh(node).ok_or_else(|| Error::msg("object has no mesh"))?;
    let mut out = CsgMesh::default();
    let mut has_uv = true;
    for p in 0..scene.prim_count(mesh) {
        let md = scene.read_prim(mesh, p)?;
        if md.mode != 4 {
            continue;
        }
        let uv = md.attr("TEXCOORD_0");
        has_uv &= uv.is_some();
        let base = out.pos.len() as u32;
        for i in 0..md.vertex_count() {
            out.pos.push(m.transform_point3(md.pos(i).as_dvec3()));
        }
        let mat = md.material.map(|x| x as f64).unwrap_or(-1.0);
        for t in md.indices.chunks_exact(3) {
            out.tris.push([t[0] + base, t[1] + base, t[2] + base]);
            for &v in t {
                let u = uv.map(|a| [a.row(v as usize)[0] as f64, a.row(v as usize)[1] as f64]).unwrap_or([0.0, 0.0]);
                out.corner.push(CornerVal { uv: u, mat });
            }
        }
    }
    Ok((out, has_uv))
}

/// Build primitives (per material) from a CSG result (positions in the node's local glTF space).
/// Faces `0..hard_faces` keep their flat face normal (harden normals); the others get auto smooth.
fn prims_from_csg(c: &CsgMesh, with_uv: bool, smooth_deg: f64, hard_faces: usize) -> Vec<MeshData> {
    let mut groups: HashMap<i64, Vec<usize>> = HashMap::new();
    for f in 0..c.tris.len() {
        let mat = c.corner.get(f * 3).map(|v| v.mat.round() as i64).unwrap_or(-1);
        groups.entry(mat).or_default().push(f);
    }
    let mut keys: Vec<i64> = groups.keys().copied().collect();
    keys.sort();
    let mut out = Vec::new();
    for k in keys {
        let mut pos = Vec::new();
        let mut uvs = Vec::new();
        let mut idx = Vec::new();
        let mut hard = Vec::new();
        let mut map: HashMap<(u32, [u32; 2], [u32; 3]), u32> = HashMap::new();
        for &f in &groups[&k] {
            let hn = if f < hard_faces {
                let t = c.tris[f];
                let (a, b, d) = (c.pos[t[0] as usize], c.pos[t[1] as usize], c.pos[t[2] as usize]);
                (b - a).cross(d - a).normalize_or_zero().as_vec3()
            } else {
                Vec3::ZERO
            };
            for j in 0..3 {
                let v = c.tris[f][j];
                let uv = c.corner.get(f * 3 + j).map(|x| x.uv).unwrap_or([0.0, 0.0]);
                let key = (v, if with_uv { [(uv[0] as f32).to_bits(), (uv[1] as f32).to_bits()] } else { [0, 0] }, hn.to_array().map(f32::to_bits));
                let id = *map.entry(key).or_insert_with(|| {
                    pos.push(c.pos[v as usize].as_vec3());
                    uvs.extend_from_slice(&[uv[0] as f32, uv[1] as f32]);
                    hard.extend_from_slice(&[hn.x, hn.y, hn.z]);
                    (pos.len() - 1) as u32
                });
                idx.push(id);
            }
        }
        let mut md = MeshData::from_positions(&pos, idx);
        if with_uv {
            md.set_attr(crate::mesh::Attribute::new("TEXCOORD_0", 2, uvs));
        }
        if hard_faces > 0 {
            md.set_attr(crate::mesh::Attribute::new("_HARDN", 3, hard));
        }
        model::shade_auto(&mut md, smooth_deg);
        if hard_faces > 0 {
            let h = md.attr("_HARDN").cloned();
            if let (Some(h), Some(n)) = (h, md.attr_mut("NORMAL")) {
                for i in 0..h.len() {
                    let v = h.vec3(i);
                    if v != Vec3::ZERO {
                        n.set_vec3(i, v);
                    }
                }
            }
            md.remove_attr("_HARDN");
        }
        md.material = if k >= 0 { Some(k as usize) } else { None };
        out.push(md);
    }
    out
}

fn pbr_json(name: &str, a: &Args, old: Option<&Value>) -> Value {
    let mut m = old.cloned().unwrap_or_else(|| json!({"name": name, "pbrMetallicRoughness": {}}));
    let srgb = |c: f64| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    if old.is_none() || a.given("base_color") || a.given("base_color_srgb") {
        let c = if a.given("base_color_srgb") {
            let v = a.vec("base_color_srgb");
            vec![srgb(v[0]), srgb(v[1]), srgb(v[2]), v[3]]
        } else {
            a.vec("base_color")
        };
        m["pbrMetallicRoughness"]["baseColorFactor"] = json!(c.iter().map(|x| crate::ops::round6(*x)).collect::<Vec<_>>());
    }
    if old.is_none() || a.given("metallic") {
        m["pbrMetallicRoughness"]["metallicFactor"] = json!(a.num("metallic"));
    }
    if old.is_none() || a.given("roughness") {
        m["pbrMetallicRoughness"]["roughnessFactor"] = json!(a.num("roughness"));
    }
    if a.given("emissive") {
        m["emissiveFactor"] = json!(a.vec("emissive"));
    }
    if old.is_none() || a.given("double_sided") {
        if a.bool("double_sided") {
            m["doubleSided"] = json!(true);
        } else if let Some(o) = m.as_object_mut() {
            o.remove("doubleSided");
        }
    }
    m
}

fn set_prims_material(scene: &mut Scene, node: usize, mi: usize, users: &mut Vec<usize>) -> Result<()> {
    let m = scene.make_mesh_unique_counted(node, users)?;
    let n = scene.prim_count(m);
    for p in 0..n {
        scene.array_mut("meshes")[m]["primitives"][p]["material"] = json!(mi);
    }
    Ok(())
}

/// Merge primitives with the same material (and the same attribute set) into one.
fn merge_same_material(prims: Vec<MeshData>) -> Vec<MeshData> {
    let mut out: Vec<MeshData> = Vec::new();
    for p in prims {
        let names: Vec<&str> = p.attrs.iter().map(|a| a.semantic.as_str()).collect();
        if let Some(o) = out.iter_mut().find(|o| o.material == p.material && o.mode == p.mode && o.targets.len() == p.targets.len() && o.attrs.len() == names.len() && o.attrs.iter().all(|a| names.contains(&a.semantic.as_str()))) {
            o.append(&p);
        } else {
            out.push(p);
        }
    }
    out
}

/// Geometry of a node in the local space of another node (or Z-up world when `into` is None).
fn prims_in_space(scene: &Scene, node: usize, into: Option<usize>) -> Result<Vec<MeshData>> {
    let w = scene.world_matrices();
    let m = match into {
        Some(t) => w[t].inverse() * w[node],
        None => w[node],
    };
    prims_at(scene, node, m)
}

/// Geometry of a node moved by `m` (for example its world matrix, read once for many objects).
fn prims_at(scene: &Scene, node: usize, m: DMat4) -> Result<Vec<MeshData>> {
    let mesh = scene.node_mesh(node).ok_or_else(|| Error::msg("object has no mesh"))?;
    let mut prims = scene.read_mesh(mesh)?;
    for p in prims.iter_mut() {
        p.transform(m);
    }
    Ok(prims)
}

fn unweighted_skin_check(scene: &Scene, node: usize, apply: &str) -> Result<()> {
    if apply == "geometry" && scene.node_skin(node).is_some() {
        return Err(Error::msg(format!("object '{}' is skinned: moving its vertices breaks the bind pose. Use apply=\"node\" to change the node transform instead.", scene.node_name(node))));
    }
    Ok(())
}

/// `uv_unwrap` methods: charts, box, and the methods of `addons::xatlas::UV_METHODS` (lane M4b-B).
fn uv_methods() -> &'static [&'static str] {
    let mut v = vec!["charts", "box"];
    v.extend_from_slice(crate::addons::xatlas::UV_METHODS);
    Box::leak(v.into_boxed_slice())
}

pub fn register(reg: &mut Registry) {
    // ---------------------------------------------------------------- scene and files
    reg.add(op("new", "scene", "Start an empty scene.", vec![], |ctx, _| {
        ctx.scene = Scene::new();
        Ok(Value::Null)
    }));
    reg.add(op("load", "scene", "Load a file (replaces the scene). .glb/.gltf: all data that later ops do not touch is kept on save. \
.obj .ply .bvh .fbx: the Blender 5.2 importer ports (BVH: joint nodes + animation).", vec![req("path", PType::Str, "file path (.glb .gltf .obj .ply .bvh .fbx)"), fmt_options()], |ctx, a| {
        let p = ctx.path(&a.str("path"));
        ctx.scene = load_any(ctx, &p, a.raw("options"))?;
        let w = std::mem::take(&mut ctx.scene.data.warnings);
        for x in w {
            ctx.warn(x);
        }
        Ok(json!({"objects": ctx.scene.object_names(), "materials": ctx.scene.materials().len(), "images": ctx.scene.data.images.len(),
                  "skins": ctx.scene.skins().len(), "animations": ctx.scene.animations().len()}))
    }));
    reg.add(op(
        "append",
        "scene",
        "Add the content of a second .glb/.gltf to the scene (meshes, skeleton, skins, materials, images, animations). The scene stays. \
Joints: a joint (or armature root) of the file with the same name and the same place as a scene node is not added; the scene node is used (one skeleton, \
in each load order). The same joint name at another place is an error that names the fix. Any other used node name gets .001; the result lists \
renamed_nodes and a warning. Garment re-skin (weights from a skinned garment onto an edited one): load the skinned source file, append the edited \
file with objects = the garment (it gets .001 when the name is used), bind it (skin_of = the source garment), transfer_weights, delete the source \
garment, rename.",
        vec![
            req("path", PType::Str, "file path (.glb .gltf .obj .ply .bvh .fbx)"),
            opt("prefix", PType::Str, json!(""), "text before each appended name (empty keeps the names, so joints can match the scene joints)"),
            opt("objects", PType::Str, Value::Null, "only these objects of the file (name or glob); default: everything"),
            choice("joints", Some("reuse"), &["reuse", "rename"], "reuse = share the scene joints that have the same name and place; rename = add all joints (used names get .001)"),
            fmt_options(),
        ],
        |ctx, a| {
            let p = ctx.path(&a.str("path"));
            let mut other = load_any(ctx, &p, a.raw("options"))?;
            for x in std::mem::take(&mut other.data.warnings) {
                ctx.warn(x);
            }
            let r = crate::rig::append_opts(&mut ctx.scene, other, &a.str("prefix"), a.opt_str("objects").as_deref(), a.str("joints") == "reuse")?;
            if let Some(ws) = r.get("warnings").and_then(|v| v.as_array()) {
                for w in ws.iter().filter_map(|w| w.as_str()) {
                    ctx.warn(w.to_string());
                }
            }
            Ok(r)
        },
    ));
    reg.add(op("save", "scene", "Save the scene as .glb (binary) or .gltf (+ .bin); glTF is Y-up, hcsmith converts from Z-up on its own. \
.obj .ply: the visible mesh objects (Blender 5.2 exporter ports). .bvh: the armature of a BVH load (options.armature = another node). .fbx: exporter port.", vec![req("path", PType::Str, "output path (.glb .gltf .obj .ply .bvh .fbx)"), fmt_options()], |ctx, a| {
        let p = ctx.path(&a.str("path"));
        if crate::formats::is_gltf(&p) {
            crate::formats::no_options(&p, a.raw("options"))?;
            ctx.scene.save(&p)?;
        } else {
            for w in crate::formats::save(&ctx.scene, &p, a.raw("options"))? {
                ctx.warn(w);
            }
        }
        Ok(json!({"path": p.display().to_string(), "bytes": std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0)}))
    }));
    reg.add(op("list", "scene", "List objects with triangles, size (Z-up metres) and materials.", vec![], |ctx, _| {
        // The world matrix of each instance comes from one scene pass (not one pass for each object).
        let objs: Vec<Value> = ctx.scene.instances().iter().map(|i| crate::ops::object_summary_at(&ctx.scene, i.node, i.world, |_| false)).collect();
        let mats: Vec<String> = (0..ctx.scene.materials().len()).map(|i| ctx.scene.material_name(i)).collect();
        Ok(json!({"objects": objs, "materials": mats}))
    }));
    reg.add(op(
        "inspect",
        "check",
        "Quality report on a welded copy: tris, verts, bbox (Z-up metres), watertight, boundary / non-manifold / degenerate edges and faces, self-intersecting face pairs, shells, winding, UV sets, materials, images, skins, animations. Definitions (same counts as Blender bmesh): shells = groups of faces joined by welded vertices; self_intersect_pairs = triangle pairs that share no welded vertex and intersect (Blender isect_tri_tri_v3_ex, f32; touching coplanar pairs do not count).",
        vec![
            objects_p(),
            opt("weld_m", PType::Num, json!(1e-5), "weld distance for the topology copy (metres)"),
            opt("self_intersections", PType::Bool, json!(true), "count intersecting face pairs (slower on big meshes)"),
            choice("detail", Some("summary"), &["summary", "full"], "summary = totals and per-object stats; full = all fields"),
            opt("out", PType::Str, Value::Null, "also write the full JSON report to this path"),
        ],
        |ctx, a| {
            let mut opts = crate::inspect::InspectOptions { weld_m: a.num("weld_m"), self_intersections: a.bool("self_intersections"), objects: "*".into() };
            let pats = a.strs("objects");
            if pats.len() == 1 {
                opts.objects = pats[0].clone();
            }
            let r = crate::inspect::inspect(&ctx.scene, &opts)?;
            if let Some(out) = a.opt_str("out") {
                let p = ctx.path(&out);
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d)?;
                }
                std::fs::write(&p, serde_json::to_vec_pretty(&r).unwrap())?;
            }
            if a.str("detail") == "full" {
                return Ok(r);
            }
            let mut s = r.clone();
            if let Some(o) = s.as_object_mut() {
                o.remove("materials");
                o.remove("units");
                if let Some(objs) = o.get_mut("objects").and_then(|v| v.as_array_mut()) {
                    for ob in objs.iter_mut() {
                        if let Some(m) = ob.as_object_mut() {
                            for k in ["primitives", "bbox_min", "bbox_max", "verts", "collapsed_faces", "duplicate_faces", "surface_area_m2"] {
                                m.remove(k);
                            }
                        }
                    }
                }
            }
            Ok(s)
        },
    ));

    // ---------------------------------------------------------------- repair
    let weld_p = || opt("weld_m", PType::Num, json!(1e-5), "vertices nearer than this are one point (metres)");
    crate::csgtools::register_check(reg);
    reg.add(op(
        "weld",
        "repair",
        "Weld vertices by distance. seam_aware=true keeps UV / normal seams split (only the positions snap together), so textures stay right.",
        vec![objects_p(), opt("dist_m", PType::Num, json!(1e-5), "weld distance (metres)"), opt("seam_aware", PType::Bool, json!(true), "keep vertices with different UV / normal / colour / weights split"), opt("attr_eps", PType::Num, json!(1e-5), "two attribute values closer than this count as equal")],
        |ctx, a| {
            edit_selected(ctx, a, |md| Ok(crate::repair::weld(md, a.num("dist_m"), a.bool("seam_aware"), a.num("attr_eps") as f32)))
        },
    ));
    reg.add(op(
        "remove_loose",
        "repair",
        "Remove small loose parts (shells). A shell goes when its bbox diagonal < min_size_m or it has fewer than min_tris triangles. The largest shell always stays.",
        vec![objects_p(), req("min_size_m", PType::Num, "remove shells smaller than this (bbox diagonal, metres)"), opt("min_tris", PType::Int, json!(0), "also remove shells with fewer triangles"), weld_p()],
        |ctx, a| {
            edit_selected(ctx, a, |md| Ok(crate::repair::remove_loose(md, a.num("weld_m"), a.num("min_size_m"), a.int("min_tris").max(0) as usize)))
        },
    ));
    reg.add(op(
        "fill_holes",
        "repair",
        "Fill holes (boundary loops) with at most max_edges edges. Minimum-area triangulation that never adds a non-manifold edge; large loops are bridged first. Open chains that end on non-manifold edges (Tripo fins) close along those edges (through_nonmanifold). A loop whose fill would cut through other parts of the mesh stays open (max_crossings_per_edge). refine adds inner vertices in fills above 32 edges. Rim vertices are reused and new vertices interpolate UV0, normals and skin weights. Use max_edges 100000 to fill all holes.",
        vec![
            objects_p(),
            opt("max_edges", PType::Int, json!(32), "largest hole to fill (edges in its loop)"),
            opt("through_nonmanifold", PType::Bool, json!(true), "close open chains along existing non-manifold edges"),
            opt("refine", PType::Bool, json!(true), "add inner vertices in large fills (attributes interpolated)"),
            opt("max_crossings_per_edge", PType::Num, json!(2.0), "leave a hole open when its fill crosses more existing faces than this per loop edge (0 = never cross; 1e9 = fill all, like Blender holes_fill)"),
            weld_p(),
        ],
        |ctx, a| {
            let o = crate::holefill::FillOptions {
                max_edges: a.int("max_edges").max(3) as usize,
                through_nonmanifold: a.bool("through_nonmanifold"),
                refine: a.bool("refine"),
                max_crossings_per_edge: a.num("max_crossings_per_edge").max(0.0),
                ..Default::default()
            };
            edit_selected(ctx, a, |md| Ok(crate::holefill::fill_holes_ex(md, a.num("weld_m"), &o)))
        },
    ));
    reg.add(op(
        "fix_winding",
        "repair",
        "Make face winding consistent in each connected part; closed parts face outward, open parts follow the stored normals.",
        vec![objects_p(), weld_p()],
        |ctx, a| {
            edit_selected(ctx, a, |md| Ok(crate::repair::fix_winding(md, a.num("weld_m"))))
        },
    ));
    reg.add(op(
        "recalc_normals",
        "repair",
        "Recalculate normals. auto = smooth below angle_deg, sharp above (splits vertices); smooth = all smooth (keeps vertex count); flat = faceted.",
        vec![objects_p(), choice("mode", Some("auto"), &["auto", "smooth", "flat"], "normal mode"), opt("angle_deg", PType::Num, json!(30.0), "auto mode: sharp edge angle (degrees)"), weld_p()],
        |ctx, a| {
            let mode = a.str("mode");
            edit_selected(ctx, a, |md| {
                if mode == "auto" {
                    model::shade_auto(md, a.num("angle_deg"));
                    if md.has("TANGENT") && md.has("TEXCOORD_0") {
                        crate::repair::compute_tangents(md);
                    }
                    Ok(json!({"mode": "auto", "verts": md.vertex_count()}))
                } else {
                    Ok(crate::repair::recalc_normals(md, a.num("weld_m"), &mode, a.num("angle_deg")))
                }
            })
        },
    ));
    reg.add(op(
        "repair",
        "repair",
        "One-call repair for scanned / generated meshes (Tripo): seam-aware weld, remove loose parts, fill small holes, fix winding, fix zero-length normals, optional normal recalculation. Keeps UV0, textures and skin weights.",
        vec![
            objects_p(),
            weld_p(),
            opt("min_size_m", PType::Num, json!(0.0), "remove loose shells smaller than this (bbox diagonal, metres); 0 = keep all"),
            opt("min_tris", PType::Int, json!(0), "remove loose shells with fewer triangles"),
            opt("max_hole_edges", PType::Int, json!(32), "fill holes up to this many edges; 0 = no fill"),
            opt("through_nonmanifold", PType::Bool, json!(true), "hole fill: close open chains along existing non-manifold edges"),
            opt("max_crossings_per_edge", PType::Num, json!(2.0), "hole fill: leave a hole open when its fill crosses more existing faces than this per loop edge"),
            opt("fix_winding", PType::Bool, json!(true), "make winding consistent"),
            opt("recalc_normals", PType::Bool, json!(false), "recalculate normals (auto, 30 degrees); off keeps the source normals"),
        ],
        |ctx, a| {
            edit_selected(ctx, a, |md| {
                let d = a.num("weld_m");
                let w = crate::repair::weld(md, d, true, 1e-5);
                let l = if a.num("min_size_m") > 0.0 || a.int("min_tris") > 0 { crate::repair::remove_loose(md, d, a.num("min_size_m"), a.int("min_tris").max(0) as usize) } else { Value::Null };
                let h = if a.int("max_hole_edges") >= 3 {
                    let o = crate::holefill::FillOptions {
                        max_edges: a.int("max_hole_edges") as usize,
                        through_nonmanifold: a.bool("through_nonmanifold"),
                        max_crossings_per_edge: a.num("max_crossings_per_edge").max(0.0),
                        ..Default::default()
                    };
                    crate::holefill::fill_holes_ex(md, d, &o)
                } else {
                    Value::Null
                };
                let f = if a.bool("fix_winding") { crate::repair::fix_winding(md, d) } else { Value::Null };
                let zn = if a.bool("recalc_normals") {
                    model::shade_auto(md, 30.0);
                    0
                } else {
                    crate::repair::fix_bad_normals(md, d)
                };
                Ok(json!({"weld": w, "loose": l, "holes": h, "winding": f, "zero_normals_fixed": zn}))
            })
        },
    ));
    reg.add(op(
        "reduce",
        "repair",
        "Reduce triangles with meshoptimizer: UV / normal seams kept, error cap 1 % of the size, 8 passes. Skinned and morph meshes are skipped unless allow_skinned=true (then the cut is index-only, weights stay valid).",
        vec![
            objects_p(),
            opt("target_tris", PType::Int, Value::Null, "triangle budget for all selected objects (use this or ratio)"),
            opt("ratio", PType::Num, Value::Null, "fraction of triangles to keep, 0..1 (when target_tris is not given)"),
            opt("error", PType::Any, json!(0.01), "error cap as a fraction of the object size (0.01 = 1 %), or null for no cap"),
            opt("lock_border", PType::Bool, json!(false), "do not move open borders (tiling kit pieces)"),
            opt("allow_skinned", PType::Bool, json!(false), "also cut skinned / morph primitives (index-only)"),
            opt("update", PType::Bool, json!(true), "re-solve kept vertex positions and attributes (static meshes)"),
            opt("passes", PType::Int, json!(8), "progressive passes"),
        ],
        |ctx, a| {
            if !a.has("target_tris") && !a.has("ratio") {
                return Err(Error::msg("op 'reduce': give target_tris (a number of triangles) or ratio (0..1)"));
            }
            let error = match a.raw("error") {
                Value::Null => None,
                v => Some(v.as_f64().ok_or_else(|| Error::msg("op 'reduce': error must be a number (0.01 = 1 %) or null"))?),
            };
            let o = crate::reduce::ReduceOptions {
                target_tris: if a.has("target_tris") { Some(a.int("target_tris").max(0) as usize) } else { None },
                ratio: a.opt_num("ratio"),
                error,
                lock_border: a.bool("lock_border"),
                allow_skinned: a.bool("allow_skinned"),
                update: a.bool("update"),
                passes: a.int("passes").max(1) as usize,
                ..Default::default()
            };
            let nodes = sel(ctx, a, "objects")?;
            let mut users = ctx.scene.mesh_user_counts();
            let mut meshes = Vec::new();
            for &n in &nodes {
                let m = ctx.scene.make_mesh_unique_counted(n, &mut users)?;
                meshes.push((m, ctx.scene.read_mesh(m)?));
            }
            let report = {
                let mut refs: Vec<&mut MeshData> = meshes.iter_mut().flat_map(|(_, p)| p.iter_mut()).collect();
                crate::reduce::reduce_prims(&mut refs, &o)?
            };
            for (m, prims) in &meshes {
                ctx.scene.write_mesh(*m, prims)?;
            }
            if let Some(note) = report.get("note").and_then(|v| v.as_str()) {
                ctx.warn(note.to_string());
            }
            Ok(report)
        },
    ));

    // ---------------------------------------------------------------- modelling
    reg.add(op(
        "material",
        "material",
        "Create or update a PBR material and optionally assign it to objects. base_color is LINEAR RGBA (the same numbers as glTF baseColorFactor and the Blender Base Color socket); use base_color_srgb for sRGB / hex-picker values.",
        vec![
            req("name", PType::Str, "material name"),
            opt("base_color", PType::Vec4, json!([0.8, 0.8, 0.8, 1.0]), "linear [r,g,b] or [r,g,b,a], 0..1"),
            opt("base_color_srgb", PType::Vec4, Value::Null, "sRGB [r,g,b(,a)], 0..1 (converted to linear)"),
            opt("metallic", PType::Num, json!(0.0), "0..1"),
            opt("roughness", PType::Num, json!(0.5), "0..1"),
            opt("emissive", PType::Vec3, Value::Null, "linear [r,g,b] emission"),
            opt("double_sided", PType::Bool, json!(false), "render both sides"),
            opt("objects", PType::StrList, Value::Null, "assign to these objects (all their primitives)"),
        ],
        |ctx, a| {
            let name = a.str("name");
            let idx = match ctx.scene.find_material(&name) {
                Ok(i) => {
                    let old = ctx.scene.materials()[i].clone();
                    ctx.scene.array_mut("materials")[i] = pbr_json(&name, a, Some(&old));
                    i
                }
                Err(_) => {
                    let m = pbr_json(&name, a, None);
                    ctx.scene.add_material(m)
                }
            };
            let mut assigned = Vec::new();
            if a.has("objects") {
                let nodes = sel(ctx, a, "objects")?;
                let mut users = ctx.scene.mesh_user_counts();
                for n in nodes {
                    set_prims_material(&mut ctx.scene, n, idx, &mut users)?;
                    assigned.push(ctx.scene.node_name(n));
                }
            }
            Ok(json!({"material": name, "index": idx, "assigned": assigned, "base_color_linear": ctx.scene.materials()[idx]["pbrMetallicRoughness"]["baseColorFactor"]}))
        },
    ));
    reg.add(op(
        "box",
        "model",
        "Add a box. Give size_m + center_m, or min_m + max_m (Z-up metres). bevel_m rounds all 12 edges (bevel_segments=1 is a flat chamfer).",
        vec![
            req("name", PType::Str, "new object name"),
            opt("size_m", PType::Vec3, Value::Null, "[x,y,z] full size in metres"),
            opt("center_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] centre in metres"),
            opt("min_m", PType::Vec3, Value::Null, "[x,y,z] minimum corner (with max_m, instead of size_m/center_m)"),
            opt("max_m", PType::Vec3, Value::Null, "[x,y,z] maximum corner"),
            opt("bevel_m", PType::Num, json!(0.0), "bevel width on all edges (metres)"),
            opt("bevel_segments", PType::Int, json!(1), "bevel segments (1 = chamfer)"),
            opt("material", PType::Str, Value::Null, "material name (create it first with op material)"),
            smooth_p(),
        ],
        |ctx, a| {
            let (size, center) = match (a.opt_vec3("min_m"), a.opt_vec3("max_m"), a.opt_vec3("size_m")) {
                (Some(lo), Some(hi), None) => ((hi - lo).abs(), (lo + hi) * 0.5),
                (None, None, Some(s)) => (s, a.vec3("center_m")),
                _ => return Err(Error::msg("op 'box': give size_m (+ center_m), or min_m and max_m (not both forms)")),
            };
            if size.min_element() <= 0.0 {
                return Err(Error::msg(format!("op 'box': every size must be > 0, got {:?}", size.to_array())));
            }
            let s = model::bevel_box_solid(size, center, a.num("bevel_m"), a.int("bevel_segments").max(1) as usize)?;
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "cylinder",
        "model",
        "Add a cylinder, cone, frustum or prism along an axis. depth_m is the length along the axis, centred on center_m. top_radius_m: null = same as radius_m, 0 = cone. segments=6 makes a hexagonal prism. The first corner is at angle 0: +X for axis Z or Y, +Y for axis X; corners go counter-clockwise seen from the + end of the axis. Any direction: from_m + to_m (end face centres) instead of depth_m, center_m, axis; for a rod or strut, put both ends inside the parts it joins.",
        vec![
            req("name", PType::Str, "new object name"),
            req("radius_m", PType::Num, "radius at the - end of the axis (circumradius for prisms), metres"),
            opt("depth_m", PType::Num, Value::Null, "length along the axis, metres (or from_m + to_m)"),
            opt("center_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] centre of the axis segment"),
            choice("axis", Some("Z"), &["X", "Y", "Z"], "axis direction"),
            opt("from_m", PType::Vec3, Value::Null, "[x,y,z] centre of the end with radius_m"),
            opt("to_m", PType::Vec3, Value::Null, "[x,y,z] centre of the other end"),
            opt("top_radius_m", PType::Num, Value::Null, "radius at the + end (null = radius_m, 0 = cone)"),
            opt("segments", PType::Int, json!(32), "sides around the axis"),
            opt("material", PType::Str, Value::Null, "material name"),
            smooth_p(),
        ],
        |ctx, a| {
            let r = a.num("radius_m");
            let r2 = a.opt_num("top_radius_m").unwrap_or(r);
            let seg = a.int("segments").max(3) as usize;
            let s = match (a.opt_vec3("from_m"), a.opt_vec3("to_m")) {
                (Some(f), Some(t)) => {
                    if a.given("depth_m") || a.given("center_m") || a.given("axis") {
                        return Err(Error::msg("op 'cylinder': give from_m + to_m, or depth_m + center_m + axis, not both"));
                    }
                    if r <= 0.0 {
                        return Err(Error::msg("op 'cylinder': radius_m must be > 0"));
                    }
                    model::cylinder_between(r, r2, f, t, seg)?
                }
                (None, None) => {
                    let d = a.opt_num("depth_m").ok_or_else(|| Error::msg("op 'cylinder': give depth_m (with center_m and axis), or from_m and to_m"))?;
                    if r <= 0.0 || d <= 0.0 {
                        return Err(Error::msg("op 'cylinder': radius_m and depth_m must be > 0"));
                    }
                    model::cylinder_solid(r, r2, d, seg, &a.str("axis"), a.vec3("center_m"))?
                }
                _ => return Err(Error::msg("op 'cylinder': from_m and to_m go together (give both)")),
            };
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "sphere",
        "model",
        "Add a UV sphere (poles on Z).",
        vec![req("name", PType::Str, "new object name"), req("radius_m", PType::Num, "radius, metres"), opt("center_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] centre"), opt("segments", PType::Int, json!(32), "around Z"), opt("rings", PType::Int, json!(16), "from pole to pole"), opt("material", PType::Str, Value::Null, "material name"), smooth_p()],
        |ctx, a| {
            let s = model::sphere_solid(a.num("radius_m"), a.int("segments").max(3) as usize, a.int("rings").max(2) as usize, a.vec3("center_m"));
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "torus",
        "model",
        "Add a torus. axis goes through the hole: axis=Z lies flat in XY; axis=Y stands upright in the XZ plane (hole faces along Y); axis=X stands in the YZ plane.",
        vec![
            req("name", PType::Str, "new object name"),
            req("major_radius_m", PType::Num, "centre of the ring to the centre of the tube, metres"),
            req("minor_radius_m", PType::Num, "tube radius, metres"),
            opt("center_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] centre"),
            choice("axis", Some("Z"), &["X", "Y", "Z"], "axis through the hole"),
            opt("major_segments", PType::Int, json!(48), "segments around the ring"),
            opt("minor_segments", PType::Int, json!(12), "segments around the tube"),
            opt("material", PType::Str, Value::Null, "material name"),
            smooth_p(),
        ],
        |ctx, a| {
            let s = model::torus_solid(a.num("major_radius_m"), a.num("minor_radius_m"), a.int("major_segments").max(3) as usize, a.int("minor_segments").max(3) as usize, &a.str("axis"), a.vec3("center_m"))?;
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "tube",
        "model",
        "Add a tube (ring, band, washer, pipe): a cylinder with a round hole, rectangular cross-section. depth_m = length along axis (axis goes through the hole; X = ring in the YZ plane). A torus has a round cross-section: use tube for rings and bands.",
        vec![
            req("name", PType::Str, "new object name"),
            req("outer_radius_m", PType::Num, "outer radius, metres"),
            req("inner_radius_m", PType::Num, "hole radius, metres"),
            req("depth_m", PType::Num, "length along the axis, metres"),
            opt("center_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] centre"),
            choice("axis", Some("Z"), &["X", "Y", "Z"], "axis through the hole"),
            opt("segments", PType::Int, json!(32), "sides around the axis"),
            opt("material", PType::Str, Value::Null, "material name"),
            smooth_p(),
        ],
        |ctx, a| {
            let s = model::tube_solid(a.num("outer_radius_m"), a.num("inner_radius_m"), a.num("depth_m"), a.int("segments").max(3) as usize, &a.str("axis"), a.vec3("center_m"))?;
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "extrude",
        "model",
        "Extrude a closed 2D profile into a solid. profile_plane names the two axes of the points: \"XZ\" = points are [x,z] and the solid goes along Y from range_m[0] to range_m[1]; \"XY\" = [x,y], along Z; \"YZ\" = [y,z], along X. Points may include arcs: {\"arc_to\":[u,v],\"center\":[u,v],\"dir\":\"ccw\"|\"cw\"} (seen with +u right and +v up). One outline, no holes: for a frame or a ring, extrude the outer and the hole outline, then `boolean` mode=difference.",
        vec![
            req("name", PType::Str, "new object name"),
            Param { name: "profile_plane", ty: PType::Str, default: None, choices: &["XY", "XZ", "YZ"], doc: "plane of the points; the solid goes along the third axis" },
            req("points", PType::Points, "closed outline, [[u,v], ...] in metres (do not repeat the first point)"),
            req("range_m", PType::Vec2, "[from, to] along the third axis, metres (for example [-0.2, 0.2])"),
            opt("arc_segments", PType::Int, json!(16), "segments per half turn of an arc"),
            opt("material", PType::Str, Value::Null, "material name"),
            smooth_p(),
        ],
        |ctx, a| {
            let items = crate::ops::parse_points(a.raw("points"))?;
            let pts = model::expand_profile(&items, a.int("arc_segments").max(2) as usize)?;
            let r = a.vec("range_m");
            let s = model::extrude_solid(&pts, &a.str("profile_plane"), (r[0], r[1]))?;
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "revolve",
        "model",
        "Revolve (lathe) a profile around the vertical Z axis through center_m. points are [radius, z] in metres; a point with radius 0 lies on the axis. Open ends are capped flat.",
        vec![
            req("name", PType::Str, "new object name"),
            req("points", PType::Points, "[[radius, z], ...] from bottom to top, metres"),
            opt("center_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] point on the axis (z of the profile is added)"),
            opt("segments", PType::Int, json!(32), "segments around the axis"),
            opt("arc_segments", PType::Int, json!(16), "segments per half turn of an arc in the profile"),
            opt("material", PType::Str, Value::Null, "material name"),
            smooth_p(),
        ],
        |ctx, a| {
            let items = crate::ops::parse_points(a.raw("points"))?;
            let mut pts = Vec::new();
            for it in &items {
                if let model::ProfileItem::Point(p) = it {
                    pts.push(*p);
                } else {
                    pts = model::expand_profile(&items, a.int("arc_segments").max(2) as usize)?;
                    break;
                }
            }
            let s = model::revolve_solid(&pts, a.int("segments").max(3) as usize, a.vec3("center_m"))?;
            add_solid(ctx, a, s)
        },
    ));
    reg.add(op(
        "boolean",
        "model",
        "CSG boolean on closed solids (boolmesh). The target keeps its name; cutters are deleted unless keep_cutters=true. Faces keep their material (cut faces get the cutter's) and UV0. Parts that only touch (a vertex nearer than contact_tol_m to the other surface, a cut flush with a face) give holes: contact=fix moves those vertices overlap_m into the target (union) or out of it (difference). result: volume_m3, shells, genus (through holes) before and after. A union that fills an earlier cut of the target gets a warning; reapply_cuts=true cuts again. Best order: unions first, cuts last.",
        vec![
            req("target", PType::Str, "object that receives the result"),
            req("cutters", PType::StrList, "object name or list of names"),
            choice("mode", Some("difference"), &["difference", "union", "intersect"], "difference = target minus cutters"),
            opt("keep_cutters", PType::Bool, json!(false), "keep the cutter objects (materials stay in both cases)"),
            choice("contact", Some("fix"), &["fix", "warn", "off"], "fix = move touching vertices, warn = report only, off"),
            opt("contact_tol_m", PType::Num, json!(0.0001), "touch distance, metres"),
            opt("overlap_m", PType::Num, json!(0.001), "contact fix depth, metres"),
            opt("reapply_cuts", PType::Bool, json!(false), "union: cut the earlier cuts of the target again"),
            smooth_p(),
        ],
        |ctx, a| {
            let t = ctx.scene.find_object(&a.str("target"))?;
            let mode = BoolOp::parse(&a.str("mode"))?;
            let mut cutters = Vec::new();
            for c in a.strs("cutters") {
                for n in ctx.scene.select_objects(&c)? {
                    if n == t {
                        return Err(Error::msg("op 'boolean': a cutter cannot be the target"));
                    }
                    cutters.push(n);
                }
            }
            if ctx.scene.node_skin(t).is_some() {
                return Err(Error::msg("op 'boolean': the target is skinned; booleans on skinned meshes are not supported"));
            }
            let tname = ctx.scene.node_name(t);
            let before = object_summary(&ctx.scene, t, true);
            let winv = ctx.scene.world_matrices()[t].inverse();
            let (mut acc, mut uv_all) = csg_of(&ctx.scene, t, winv)?;
            let contact = a.str("contact");
            let (tol, ov) = (a.num("contact_tol_m").max(0.0), a.num("overlap_m").max(1e-9));
            let mut contact_rep = Vec::new();
            let history = ctx.cuts.get(&tname).cloned().unwrap_or_default();
            let mut filled = Vec::new();
            let mut new_cuts = Vec::new();
            for &c in &cutters {
                let cname = ctx.scene.node_name(c);
                let (mut cm, uv) = csg_of(&ctx.scene, c, winv)?;
                uv_all &= uv;
                if contact != "off" && mode != BoolOp::Intersect && tol > 0.0 {
                    let tb = crate::csgtools::csg_bvh(&acc);
                    let into = mode == BoolOp::Union;
                    let (n1, m1) = if contact == "fix" { crate::csgtools::nudge_near_surface(&mut cm, &tb, tol, ov, into) } else { (crate::csgtools::count_near_surface(&cm, &tb, tol), 0.0) };
                    let (mut n2, mut m2) = (0, 0.0);
                    if into {
                        let cb = crate::csgtools::csg_bvh(&cm);
                        (n2, m2) = if contact == "fix" { crate::csgtools::nudge_near_surface(&mut acc, &cb, tol, ov, true) } else { (crate::csgtools::count_near_surface(&acc, &cb, tol), 0.0) };
                    }
                    if n1 + n2 > 0 {
                        contact_rep.push(json!({"cutter": cname, "cutter_vertices": n1, "target_vertices": n2, "fixed": contact == "fix", "largest_move_m": crate::ops::round6(m1.max(m2))}));
                        if contact == "fix" {
                            ctx.warn(format!("boolean: near-tangent contact with '{cname}': {} vertices moved by up to {:.6} m so that the parts overlap by overlap_m", n1 + n2, m1.max(m2)));
                        } else {
                            ctx.warn(format!("boolean: near-tangent contact with '{cname}' ({} vertices nearer than contact_tol_m): the result can be not watertight. Use contact=\"fix\" or overlap the parts", n1 + n2));
                        }
                    }
                }
                if mode == BoolOp::Union {
                    for (cut_name, cut) in &history.cuts {
                        if let Ok(x) = model::csg(&cm, cut, BoolOp::Intersect) {
                            let v = crate::csgtools::csg_volume(&x);
                            if v > 1e-9 {
                                filled.push((cname.clone(), cut_name.clone(), v));
                            }
                        }
                    }
                }
                if mode == BoolOp::Difference {
                    new_cuts.push((cname.clone(), cm.clone()));
                }
                acc = model::csg(&acc, &cm, mode).map_err(|e| Error::msg(format!("{e} (cutter '{cname}')")))?;
            }
            let reapply = a.bool("reapply_cuts") && mode == BoolOp::Union && !filled.is_empty();
            if reapply {
                for (cut_name, cut) in &history.cuts {
                    acc = model::csg(&acc, cut, BoolOp::Difference).map_err(|e| Error::msg(format!("{e} (cut again: '{cut_name}')")))?;
                }
            }
            for (cn, cut, v) in &filled {
                if reapply {
                    ctx.warn(format!("boolean: the union with '{cn}' filled {v:.6} m3 of the earlier cut '{cut}'; the cut was made again (reapply_cuts)"));
                } else {
                    ctx.warn(format!("boolean: the union with '{cn}' fills {v:.6} m3 of the earlier cut '{cut}' of '{tname}'. Set reapply_cuts=true to cut it again after the union, or do all unions first and the cuts last"));
                }
            }
            let tmat = ctx.scene.read_mesh(ctx.scene.node_mesh(t).unwrap())?.iter().find_map(|p| p.material).map(|m| m as f64).unwrap_or(-1.0);
            for c in acc.corner.iter_mut() {
                if c.mat < -0.5 {
                    c.mat = tmat;
                }
            }
            let prims = prims_from_csg(&acc, uv_all, a.num("smooth_angle_deg"), 0);
            let m = ctx.scene.make_mesh_unique(t)?;
            ctx.scene.write_mesh(m, &prims)?;
            if !a.bool("keep_cutters") {
                ctx.scene.remove_nodes(&cutters)?;
            }
            if !new_cuts.is_empty() {
                ctx.cuts.entry(tname.clone()).or_default().cuts.extend(new_cuts);
            }
            if acc.tris.is_empty() {
                ctx.warn("the boolean result is empty (no faces)");
            }
            let t2 = ctx.scene.find_object(&tname)?;
            let after = object_summary(&ctx.scene, t2, true);
            if after["watertight"] == json!(false) {
                ctx.warn(format!("boolean: the result '{tname}' is not watertight ({} boundary, {} non-manifold edges). Parts that only touch cause this: make them overlap (extend, or contact=\"fix\" with a larger contact_tol_m)", after["boundary_edges"], after["nonmanifold_edges"]));
            }
            let pick = |o: &Value, k: &str| o.get(k).cloned().unwrap_or(Value::Null);
            let mut res = json!({
                "volume_m3": [pick(&before, "volume_m3"), pick(&after, "volume_m3")],
                "shells": [pick(&before, "shells"), pick(&after, "shells")],
                "genus": [pick(&before, "genus"), pick(&after, "genus")],
            });
            if !contact_rep.is_empty() {
                res["contacts"] = json!(contact_rep);
            }
            if !filled.is_empty() {
                res["filled_cuts"] = json!(filled.iter().map(|(c, k, v)| json!({"cutter": c, "cut": k, "volume_m3": crate::ops::round6(*v)})).collect::<Vec<_>>());
            }
            Ok(res)
        },
    ));
    crate::csgtools::register_extend(reg);
    let tf_params = || {
        vec![
            opt("move_m", PType::Vec3, json!([0, 0, 0]), "[x,y,z] translation, metres"),
            opt("rot_deg", PType::Vec3, json!([0, 0, 0]), "[x,y,z] rotation in DEGREES, applied X then Y then Z (extrinsic, world axes)"),
            opt("scale", PType::Vec3, json!([1, 1, 1]), "[x,y,z] scale factors"),
            choice("pivot", Some("center"), &["center", "origin", "point"], "rotate / scale about the bbox centre, the world origin, or pivot_m"),
            opt("pivot_m", PType::Vec3, Value::Null, "[x,y,z] pivot when pivot=\"point\""),
        ]
    };
    // `world` = the world matrix of `n` (from `Scene::world_matrices`).
    let pivot_of = |ctx: &Ctx, a: &Args, n: usize, world: DMat4| -> Result<DVec3> {
        Ok(match a.str("pivot").as_str() {
            "origin" => DVec3::ZERO,
            "point" => a.opt_vec3("pivot_m").ok_or_else(|| Error::msg("pivot=\"point\" needs pivot_m"))?,
            _ => object_center_zup(&ctx.scene, n, world)?,
        })
    };
    {
        let mut p = vec![objects_p()];
        p.extend(tf_params());
        p.push(choice("apply", Some("geometry"), &["geometry", "node"], "geometry = move the vertices (default); node = change the node transform (needed for skinned objects)"));
        reg.add(op("transform", "model", "Move, rotate (degrees) and scale objects in Z-up world space. Order: scale, rotate, move.", p, move |ctx, a| {
            // The world matrices, the parents and the mesh user counts are read once, not once for each
            // object (quadratic on many objects). A geometry edit does not change a node matrix. A node
            // edit updates `w` below to the values that `world_matrices` gives after the edit: one entry
            // for a node with no children, a full read again for a node with children.
            let nodes = sel(ctx, a, "objects")?;
            let mut w = ctx.scene.world_matrices();
            let parents = ctx.scene.parents();
            let mut users = ctx.scene.mesh_user_counts();
            let apply = a.str("apply");
            for n in nodes {
                unweighted_skin_check(&ctx.scene, n, &apply)?;
                let t = zup_transform(a.vec3("move_m"), a.vec3("rot_deg"), a.vec3("scale"), pivot_of(ctx, a, n, w[n])?);
                if apply == "geometry" {
                    apply_zup_to_geometry_at(&mut ctx.scene, n, w[n], t, &mut users)?;
                } else {
                    let tg = axes::zup_matrix_to_gltf(t);
                    let pw = parents[n].map(|p| w[p]).unwrap_or(DMat4::IDENTITY);
                    let local = pw.inverse() * tg * w[n];
                    let (s, r, tr) = local.to_scale_rotation_translation();
                    let node = &mut ctx.scene.array_mut("nodes")[n];
                    if let Some(o) = node.as_object_mut() {
                        o.remove("matrix");
                    }
                    node["translation"] = json!(tr.to_array());
                    node["rotation"] = json!(r.to_array());
                    node["scale"] = json!(s.to_array());
                    // A node with no children: only its own world matrix changes, and its parent matrix
                    // stays (same product as `world_matrices`). Else read all of them again.
                    if node.get("children").and_then(|v| v.as_array()).is_none_or(|c| c.is_empty()) {
                        let local = ctx.scene.node_local(n);
                        w[n] = parents[n].map_or(local, |p| w[p] * local);
                    } else {
                        w = ctx.scene.world_matrices();
                    }
                }
            }
            Ok(Value::Null)
        }));
    }
    {
        let mut p = vec![req("object", PType::Str, "object to copy"), req("name", PType::Str, "name of the copy")];
        p.extend(tf_params());
        reg.add(op("duplicate", "model", "Copy an object (geometry and materials), then transform the copy.", p, move |ctx, a| {
            let n = ctx.scene.find_object(&a.str("object"))?;
            let name = a.str("name");
            check_new_name(ctx, &name)?;
            let w = ctx.scene.world_matrices()[n];
            let t = zup_transform(a.vec3("move_m"), a.vec3("rot_deg"), a.vec3("scale"), pivot_of(ctx, a, n, w)?);
            let g = axes::zup_to_gltf_matrix();
            let mut prims = prims_at(&ctx.scene, n, w)?;
            for p in prims.iter_mut() {
                p.transform(g * t * g.inverse());
            }
            let nn = ctx.scene.add_object(&name, &prims)?;
            if let Some(s) = ctx.scene.node_skin(n) {
                ctx.scene.array_mut("nodes")[nn]["skin"] = json!(s);
            }
            Ok(Value::Null)
        }));
    }
    reg.add(op(
        "bevel",
        "model",
        "Bevel the sharp edges of objects: every manifold edge whose faces meet at more than angle_deg. The new edges are width_m from the old edge on both faces (like Blender Bevel, width type Offset). segments > 1 gives a round profile. Corners where 3 or more bevelled edges meet get a patch. An edge that ends at a vertex with no other sharp edge, or that touches a mesh boundary, is not bevelled (see dropped_edges). UV0 and materials are kept. Fails with a clear message when width_m is too large.",
        vec![
            objects_p(),
            req("width_m", PType::Num, "bevel width in metres (distance of the new edges from the old edge)"),
            opt("segments", PType::Int, json!(1), "rows across each edge (1 = flat chamfer, 3+ = round)"),
            opt("angle_deg", PType::Num, json!(30.0), "only edges whose faces meet at more than this angle are bevelled"),
            opt("harden_normals", PType::Bool, json!(true), "the old faces keep their flat normal; only the bevel strips and corners are smooth"),
            smooth_p(),
        ],
        |ctx, a| {
            let mut res = Vec::new();
            // Read once (bevel does not change node matrices or which nodes share a mesh, except by its own copies).
            let nodes = sel(ctx, a, "objects")?;
            let worlds = ctx.scene.world_matrices();
            let mut users = ctx.scene.mesh_user_counts();
            for n in nodes {
                if ctx.scene.node_mesh(n).is_none() {
                    continue;
                }
                if ctx.scene.node_skin(n).is_some() {
                    return Err(Error::msg(format!("op 'bevel': '{}' is skinned; bevel on skinned meshes is not supported", ctx.scene.node_name(n))));
                }
                let w = worlds[n];
                // Same product as `csg_of(.., DMat4::IDENTITY)` (keeps the sign of zero bit-identical).
                let (cm, uv) = csg_at(&ctx.scene, n, DMat4::IDENTITY * w)?;
                let o = crate::bevel::BevelOptions { width: a.num("width_m"), segments: a.int("segments").max(1) as usize, angle_deg: a.num("angle_deg") };
                let (mut out, mut st) = crate::bevel::bevel(&cm, &o).map_err(|e| Error::msg(format!("{e} (object '{}')", ctx.scene.node_name(n))))?;
                let winv = w.inverse();
                for p in out.pos.iter_mut() {
                    *p = winv.transform_point3(*p);
                }
                let hard = if a.bool("harden_normals") { st["faces_before"].as_u64().unwrap_or(0) as usize } else { 0 };
                let prims = prims_from_csg(&out, uv, a.num("smooth_angle_deg"), hard);
                let m = ctx.scene.make_mesh_unique_counted(n, &mut users)?;
                ctx.scene.write_mesh(m, &prims)?;
                st["object"] = json!(ctx.scene.node_name(n));
                if st["dropped_edges"].as_u64().unwrap_or(0) > 0 {
                    ctx.warn(&format!("bevel '{}': {} sharp edges not bevelled (open end or mesh boundary)", ctx.scene.node_name(n), st["dropped_edges"]));
                }
                res.push(st);
            }
            Ok(json!(res))
        },
    ));
    reg.add(op(
        "array",
        "model",
        "Repeat an object: linear (each copy moves offset_m more) or radial (each copy turns step_deg more, counter-clockwise seen from the + end of the axis, about the axis through center_m; give plane or axis). Radial result: radius_m = [nearest, farthest] distance of the part from the axis (where the copies start and end). join=true merges the copies into the object (closed solids: boolean union); false makes <object>_1, _2, ...",
        vec![
            req("object", PType::Str, "object to repeat (it is copy 0)"),
            req("count", PType::Int, "total number of instances, including the original"),
            choice("mode", Some("linear"), &["linear", "radial"], "array type"),
            opt("offset_m", PType::Vec3, json!([1, 0, 0]), "linear: [x,y,z] step between copies, metres"),
            opt("step_deg", PType::Num, Value::Null, "radial: angle between copies in degrees (default 360 / count)"),
            Param { name: "plane", ty: PType::Str, default: Some(Value::Null), choices: &["XY", "XZ", "YZ"], doc: "radial: plane of the circle (YZ = about X)" },
            choice("axis", Some("Z"), &["X", "Y", "Z"], "radial: rotation axis"),
            opt("center_m", PType::Vec3, json!([0, 0, 0]), "radial: a point on the rotation axis"),
            opt("join", PType::Bool, json!(true), "merge the copies into the object"),
            opt("union", PType::Bool, json!(true), "join: unite closed copies (false: only add the triangles)"),
        ],
        |ctx, a| {
            let n = ctx.scene.find_object(&a.str("object"))?;
            let count = a.int("count");
            if count < 1 {
                return Err(Error::msg("op 'array': count must be >= 1"));
            }
            let radial = a.str("mode") == "radial";
            let axis_name = match a.opt_str("plane") {
                Some(pl) => {
                    let ax = match pl.as_str() {
                        "XY" => "Z",
                        "XZ" => "Y",
                        _ => "X",
                    };
                    if a.given("axis") && a.str("axis") != ax {
                        return Err(Error::msg(format!("op 'array': plane {pl} turns about {ax}, but axis is {}. Give one of them", a.str("axis"))));
                    }
                    ax.to_string()
                }
                None => a.str("axis"),
            };
            let ax = model::axis_vec(&axis_name)?;
            let c = a.vec3("center_m");
            let step = a.opt_num("step_deg").unwrap_or(360.0 / count as f64);
            let g = axes::zup_to_gltf_matrix();
            let base = prims_in_space(&ctx.scene, n, None)?;
            let mut copies = Vec::new();
            for k in 1..count {
                let t = if !radial {
                    DMat4::from_translation(a.vec3("offset_m") * k as f64)
                } else {
                    DMat4::from_translation(c) * DMat4::from_axis_angle(ax, (step * k as f64).to_radians()) * DMat4::from_translation(-c)
                };
                let mut prims = base.clone();
                for p in prims.iter_mut() {
                    p.transform(g * t * g.inverse());
                }
                copies.push(prims);
            }
            let mut res = Value::Null;
            if radial {
                let (pos, _) = crate::inspect::object_world_tris(&ctx.scene, n)?;
                let (mut rmin, mut rmax, mut amin, mut amax) = (f64::INFINITY, 0.0f64, f64::INFINITY, f64::NEG_INFINITY);
                for p in &pos {
                    let v = *p - c;
                    let along = v.dot(ax);
                    let r = (v - ax * along).length();
                    rmin = rmin.min(r);
                    rmax = rmax.max(r);
                    amin = amin.min(along);
                    amax = amax.max(along);
                }
                if pos.is_empty() {
                    (rmin, amin, amax) = (0.0, 0.0, 0.0);
                }
                let r4 = crate::ops::round4;
                res = json!({"axis": axis_name, "center_m": [r4(c.x), r4(c.y), r4(c.z)], "step_deg": crate::ops::round6(step), "copies": count,
                             "radius_m": [r4(rmin), r4(rmax)], "along_axis_m": [r4(amin), r4(amax)]});
                let span = amax - amin;
                if span > rmax - rmin && span > rmax {
                    ctx.warn(format!(
                        "array: '{}' is longer along the rotation axis {axis_name} ({:.4} m) than its distance from the axis ({:.4} m), so the copies stay parallel to {axis_name}. For copies that point away from the axis (struts, fins), make the part in the plane of the circle, for example cylinder from_m/to_m",
                        ctx.scene.node_name(n), span, rmax
                    ));
                }
            }
            let closed = object_summary(&ctx.scene, n, true)["watertight"] == json!(true);
            if a.bool("join") && a.bool("union") && closed && count > 1 {
                let winv = ctx.scene.world_matrices()[n].inverse();
                let (mut acc, mut uv_all) = csg_of(&ctx.scene, n, winv)?;
                let mut ok = true;
                for k in 1..count {
                    let t = if !radial {
                        DMat4::from_translation(a.vec3("offset_m") * k as f64)
                    } else {
                        DMat4::from_translation(c) * DMat4::from_axis_angle(ax, (step * k as f64).to_radians()) * DMat4::from_translation(-c)
                    };
                    let (cm, uv) = csg_of(&ctx.scene, n, winv * g * t * g.inverse())?;
                    uv_all &= uv;
                    match model::csg(&acc, &cm, BoolOp::Union) {
                        Ok(x) => acc = x,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let tmat = ctx.scene.read_mesh(ctx.scene.node_mesh(n).unwrap())?.iter().find_map(|p| p.material).map(|m| m as f64).unwrap_or(-1.0);
                    for cv in acc.corner.iter_mut() {
                        if cv.mat < -0.5 {
                            cv.mat = tmat;
                        }
                    }
                    let prims = prims_from_csg(&acc, uv_all, 30.0, 0);
                    let m = ctx.scene.make_mesh_unique(n)?;
                    ctx.scene.write_mesh(m, &prims)?;
                    if let Value::Object(o) = &mut res {
                        o.insert("united".into(), json!(true));
                    } else {
                        res = json!({"united": true});
                    }
                    return Ok(res);
                }
                ctx.warn("array: the union of the copies failed; the copies are only put together (they can overlap)");
            }
            if a.bool("join") {
                let winv = ctx.scene.world_matrices()[n].inverse();
                let m = ctx.scene.make_mesh_unique(n)?;
                let mut all = ctx.scene.read_mesh(m)?;
                for c in copies {
                    for mut p in c {
                        p.transform(winv);
                        all.push(p);
                    }
                }
                let merged = merge_same_material(all);
                ctx.scene.write_mesh(m, &merged)?;
            } else {
                let bname = ctx.scene.node_name(n);
                for (k, c) in copies.iter().enumerate() {
                    let name = format!("{bname}_{}", k + 1);
                    check_new_name(ctx, &name)?;
                    ctx.scene.add_object(&name, c)?;
                }
            }
            Ok(res)
        },
    ));
    reg.add(op(
        "join",
        "model",
        "Join objects into one new object (primitives grouped by material). No boolean: overlapping parts stay overlapping (use boolean union for one solid).",
        vec![req("objects", PType::StrList, "objects to join (names or globs)"), req("name", PType::Str, "name of the joined object")],
        |ctx, a| {
            let nodes = sel(ctx, a, "objects")?;
            let name = a.str("name");
            if !nodes.iter().any(|&n| ctx.scene.node_name(n) == name) {
                check_new_name(ctx, &name)?;
            }
            // World matrices read once, not once for each object (quadratic on many objects).
            let w = ctx.scene.world_matrices();
            let mut all = Vec::new();
            for &n in &nodes {
                if ctx.scene.node_skin(n).is_some() {
                    return Err(Error::msg(format!("op 'join': '{}' is skinned; join does not support skinned objects", ctx.scene.node_name(n))));
                }
                all.extend(prims_at(&ctx.scene, n, w[n])?);
            }
            let merged = merge_same_material(all);
            ctx.scene.remove_nodes(&nodes)?;
            ctx.scene.add_object(&name, &merged)?;
            Ok(Value::Null)
        },
    ));
    reg.add(op(
        "delete",
        "model",
        "Delete objects (their child nodes move up to the parent). Materials (and their textures / images) that only the deleted objects used are removed too. Other unused materials stay (for example a material that no object uses yet); purge_unused=true removes ALL unused materials, textures and images. No other op removes materials.",
        vec![req("objects", PType::StrList, OBJ_DOC), opt("purge_unused", PType::Bool, json!(false), "also remove every material, texture and image that no object uses")],
        |ctx, a| {
            let nodes = sel(ctx, a, "objects")?;
            let mats = ctx.scene.materials_of_nodes(&nodes);
            ctx.scene.remove_nodes(&nodes)?;
            if a.bool("purge_unused") {
                ctx.scene.drop_unused_materials();
            } else {
                ctx.scene.drop_unused_materials_of(&mats);
            }
            Ok(Value::Null)
        },
    ));
    reg.add(op("rename", "model", "Rename an object (its node and mesh).", vec![req("object", PType::Str, "current name"), req("name", PType::Str, "new name")], |ctx, a| {
        let n = ctx.scene.find_object(&a.str("object"))?;
        let name = a.str("name");
        check_new_name(ctx, &name)?;
        ctx.scene.array_mut("nodes")[n]["name"] = json!(name);
        if let Some(m) = ctx.scene.node_mesh(n) {
            ctx.scene.array_mut("meshes")[m]["name"] = json!(name);
        }
        Ok(Value::Null)
    }));
    reg.add(op(
        "uv_unwrap",
        "model",
        "Make UV0 (replaces TEXCOORD_0). method=charts (default): charts split where the surface turns more than angle_deg, each chart flattened with LSCM (low stretch, no flips), packed into 0..1 without overlap, margin_px pixels apart at a size_px texture. method=box: cube projection in Z-up world axes, UV = metres / scale_m (tiling materials; islands overlap). Positions and triangles stay; vertices split only on UV seams.",
        vec![
            objects_p(),
            choice("method", Some("charts"), uv_methods(), "unwrap method"),
            opt("angle_deg", PType::Num, json!(66.0), "charts: largest angle between a face and its chart (degrees)"),
            opt("margin_px", PType::Num, json!(4.0), "charts: gap between charts in pixels at size_px"),
            opt("size_px", PType::Num, json!(1024.0), "charts: texture size that margin_px refers to"),
            opt("scale_m", PType::Num, json!(1.0), "box: metres per UV unit (texture repeat size)"),
        ],
        |ctx, a| {
            let method = a.str("method");
            if crate::addons::xatlas::UV_METHODS.contains(&method.as_str()) {
                return edit_selected(ctx, a, |md| crate::addons::xatlas::unwrap(md, &method, a));
            }
            if method != "box" {
                let o = crate::uvunwrap::UnwrapOptions { angle_deg: a.num("angle_deg"), margin_px: a.num("margin_px").max(0.0), size_px: a.num("size_px").max(1.0), lscm: true };
                return edit_selected(ctx, a, |md| Ok(crate::uvunwrap::unwrap(md, &o)));
            }
            // Box: the world matrices are read once for all objects (a UV edit does not change them).
            let nodes = sel(ctx, a, "objects")?;
            let worlds = ctx.scene.world_matrices();
            let mut users = ctx.scene.mesh_user_counts();
            for n in nodes {
                let m = world_to_zup(worlds[n]);
                let s = a.num("scale_m");
                if s <= 0.0 {
                    return Err(Error::msg("op 'uv_unwrap': scale_m must be > 0"));
                }
                edit_prims_counted(&mut ctx.scene, n, &mut users, |md| {
                    model::uv_box(md, m, s);
                    Ok(json!({"method": "box"}))
                })?;
            }
            Ok(json!([]))
        },
    ));

    // ---------------------------------------------------------------- render
    reg.add(op(
        "render",
        "render",
        "Headless preview PNG (CPU raster, orthographic camera fitted to the objects). Views: iso (from +X -Y +Z), front (from -Y), back, left (from -X), right = side (from +X), top, bottom. Back faces of single-sided materials show red.",
        vec![
            req("out", PType::Str, "output .png path"),
            choice("view", Some("iso"), crate::render::VIEWS, "camera view"),
            opt("size_px", PType::NumOrVec2, json!([512, 512]), "image size in pixels: n or [w,h]"),
            choice("shading", Some("texture"), &["texture", "solid", "normal", "uv_checker"], "texture = base colour texture x factor"),
            opt("objects", PType::StrList, json!("*"), OBJ_DOC),
            opt("background", PType::Any, json!("plain"), "\"plain\" (light grey), \"transparent\" (RGBA PNG) or [r,g,b] 0..1 (for example [0,0,0])"),
            choice("light", Some("studio"), &["studio", "flat"], "studio = soft shading; flat = pure base / checker colours"),
            opt("checker_squares", PType::Int, json!(8), "uv_checker: squares along each side of the 0..1 UV square"),
            opt("checker_colors", PType::Any, json!([[0.9, 0.9, 0.9], [0.15, 0.15, 0.2]]), "uv_checker: two colours [[r,g,b],[r,g,b]] 0..1, for example [[1,1,1],[1,0,0]]"),
            ],
        |ctx, a| {
            let s = a.vec("size_px");
            let objs = a.strs("objects");
            let mut o = crate::render::RenderOptions { view: a.str("view"), width: s[0] as usize, height: s[1] as usize, shading: a.str("shading"), objects: objs.first().cloned().unwrap_or("*".into()), ..Default::default() };
            match a.raw("background") {
                Value::String(b) if b == "transparent" => o.transparent = true,
                Value::String(b) if b == "plain" => {}
                Value::Array(v) if v.len() >= 3 => o.background = [0, 1, 2].map(|k| v[k].as_f64().unwrap_or(0.0) as f32),
                other => return Err(Error::msg(format!("op 'render': background must be \"plain\", \"transparent\" or [r,g,b]; got {other}"))),
            }
            o.flat = a.str("light") == "flat";
            o.checker_squares = a.int("checker_squares").clamp(1, 1024) as usize;
            if let Some(c) = a.raw("checker_colors").as_array() {
                if c.len() != 2 || c.iter().any(|x| x.as_array().map(|v| v.len() < 3).unwrap_or(true)) {
                    return Err(Error::msg("op 'render': checker_colors must be [[r,g,b],[r,g,b]]"));
                }
                for k in 0..2 {
                    o.checker_colors[k] = [0, 1, 2].map(|j| c[k][j].as_f64().unwrap_or(0.0) as f32);
                }
            }
            let (img, mut info) = crate::render::render(&ctx.scene, &o)?;
            let p = ctx.path(&a.str("out"));
            img.save_png(&p)?;
            info["path"] = json!(p.display().to_string());
            Ok(info)
        },
    ));
    reg.add(op(
        "contact_sheet",
        "render",
        "Several views in one PNG (up to 4 per row, same camera rules as render).",
        vec![
            req("out", PType::Str, "output .png path"),
            opt("views", PType::StrList, json!(["iso", "front", "side", "top"]), "views in order"),
            opt("cell_px", PType::Int, json!(384), "cell size in pixels"),
            choice("shading", Some("texture"), &["texture", "solid", "normal", "uv_checker"], "shading"),
            opt("objects", PType::StrList, json!("*"), OBJ_DOC),
        ],
        |ctx, a| {
            let views = a.strs("views");
            for v in &views {
                crate::render::view_basis(v)?;
            }
            let objs = a.strs("objects");
            let (img, mut info) = crate::render::contact_sheet(&ctx.scene, &views, a.int("cell_px").clamp(32, 4096) as usize, &a.str("shading"), &objs.first().cloned().unwrap_or("*".into()))?;
            let p = ctx.path(&a.str("out"));
            img.save_png(&p)?;
            info["path"] = json!(p.display().to_string());
            if let Some(o) = info.as_object_mut() {
                o.remove("cells");
            }
            Ok(info)
        },
    ));
    reg.add(op(
        "render_workbench",
        "render",
        "Blender Workbench (SOLID) render on the CPU, the pixels of `blender -b` BLENDER_WORKBENCH (silhouette IoU >= 0.995, clay PSNR >= 40 dB). PNG with the Standard view transform. Camera: `camera`, or no camera = ORTHO fitted to the objects from `view` (90 % of the frame).",
        vec![
            req("out", PType::Str, "output .png path"),
            opt("size_px", PType::NumOrVec2, json!([512, 512]), "image size in pixels: n or [w,h]"),
            opt("camera", PType::Any, Value::Null, "{type PERSP|ORTHO, location [x,y,z], look_at [x,y,z] (+ up, default [0,0,1]) or rotation_deg [x,y,z] (Blender XYZ Euler), lens_mm 50 or fov_deg, ortho_scale_m 6, sensor_fit AUTO|HORIZONTAL|VERTICAL, sensor_width_mm 36, sensor_height_mm 24, shift_x, shift_y, clip_start 0.1, clip_end 1000}"),
            choice("view", Some("iso"), crate::render::VIEWS, "the view of the fitted camera when `camera` is not given"),
            opt("shading", PType::Any, json!({}), "scene.display.shading values with the Blender names (see the guide below), for example {\"light\":\"FLAT\",\"color_type\":\"SINGLE\"}"),
            choice("render_aa", Some("8"), &["OFF", "5", "8", "11", "16", "32"], "scene.display.render_aa: TAA samples (OFF = 1 sample, no jitter)"),
            opt("objects", PType::StrList, json!("*"), OBJ_DOC),
            opt("background", PType::Any, json!("transparent"), "\"transparent\" (film_transparent: RGBA, straight alpha) or [r,g,b] display colour 0..1"),
        ],
        |ctx, a| {
            let s = a.vec("size_px");
            let objs = a.strs("objects");
            let background = match a.raw("background") {
                Value::String(b) if b == "transparent" => None,
                Value::Array(v) if v.len() >= 3 && v.iter().take(3).all(|x| x.is_number()) => Some([0, 1, 2].map(|k| v[k].as_f64().unwrap_or(0.0) as f32)),
                other => return Err(Error::msg(format!("op 'render_workbench': background must be \"transparent\" or [r,g,b]; got {other}"))),
            };
            let mut wb = match a.raw("shading") {
                Value::Object(m) => m.clone(),
                Value::Null => serde_json::Map::new(),
                other => return Err(Error::msg(format!("op 'render_workbench': shading must be an object; got {other}"))),
            };
            for k in ["camera", "render_aa"] {
                if wb.contains_key(k) {
                    return Err(Error::msg(format!("op 'render_workbench': '{k}' is an op parameter, not a shading key")));
                }
            }
            wb.insert("camera".into(), a.raw("camera").clone());
            wb.insert("render_aa".into(), json!(a.str("render_aa")));
            let wb = Value::Object(wb);
            let view = a.str("view");
            let pattern = objs.first().cloned().unwrap_or("*".into());
            let o = crate::render::workbench::OpRender { view: &view, width: s[0] as usize, height: s[1] as usize, objects: &pattern, background, workbench: &wb };
            let (img, mut info) = crate::render::workbench::op_render(&ctx.scene, &o)?;
            let p = ctx.path(&a.str("out"));
            img.save_png(&p)?;
            info["path"] = json!(p.display().to_string());
            Ok(info)
        },
    ));

    // ---------------------------------------------------------------- weights
    reg.add(op(
        "bind",
        "rig",
        "Bind mesh objects to a skeleton. skin_of = a skinned object whose skin (joints + inverse bind matrices) is reused; or skeleton = the root joint node (a new skin from the current pose). Vertices keep their rest-pose place. Vertices without weights get weight 1 on the nearest joint: run transfer_weights next for real weights.",
        vec![
            objects_p(),
            opt("skin_of", PType::Str, Value::Null, "skinned object whose skin to use"),
            opt("skeleton", PType::Str, Value::Null, "or: root joint node name (new skin)"),
        ],
        |ctx, a| {
            let targets = sel(ctx, a, "objects")?;
            let mut out = Vec::new();
            match (a.opt_str("skin_of"), a.opt_str("skeleton")) {
                (Some(o), _) => {
                    let n = ctx.scene.find_object(&o)?;
                    let skin = ctx.scene.node_skin(n).ok_or_else(|| Error::msg(format!("'{o}' has no skin. Skinned objects: {}", skinned_names(&ctx.scene))))?;
                    for t in targets {
                        if t != n {
                            out.push(crate::rig::bind_to_skin(&mut ctx.scene, t, skin)?);
                        }
                    }
                }
                (None, Some(root)) => {
                    let r = (0..ctx.scene.nodes().len()).find(|&i| ctx.scene.node_name(i) == root).ok_or_else(|| Error::msg(format!("no node named '{root}'")))?;
                    for t in targets {
                        let skin = crate::rig::make_skin(&mut ctx.scene, r, t)?;
                        out.push(crate::rig::bind_to_skin(&mut ctx.scene, t, skin)?);
                    }
                }
                _ => return Err(Error::msg("op 'bind': give skin_of (a skinned object) or skeleton (root joint node name)")),
            }
            for r in &out {
                if let Some(ws) = r.get("warnings").and_then(|v| v.as_array()) {
                    for w in ws.iter().filter_map(|w| w.as_str()) {
                        ctx.warn(w.to_string());
                    }
                }
            }
            Ok(json!(out))
        },
    ));
    reg.add(op(
        "transfer_weights",
        "rig",
        "Copy skin weights to the vertices of target objects from the nearest surface point of a skinned source (barycentric blend, top 4, renormalized). Joints match by node name. Use it after repair or edits of a garment. \
Target without a skin: put it in one scene with the skinned source (load the skinned source file, append the target file with \
objects = the target), then transfer_weights with source = the skinned object (it binds the target to that skin first, as bind skin_of does); see append.",
        vec![
            objects_p(),
            opt("source", PType::Str, Value::Null, "skinned source object in this scene"),
            opt("source_path", PType::Str, Value::Null, "or: a .glb with the skinned source"),
            opt("source_object", PType::Str, Value::Null, "object in source_path (default: the first skinned object)"),
            opt("max_dist_m", PType::Num, json!(0.05), "warn for vertices farther than this from the source (metres)"),
            opt("only_unweighted", PType::Bool, json!(false), "change only vertices without weights"),
        ],
        |ctx, a| {
            let (src_scene, src_node) = if let Some(p) = a.opt_str("source_path") {
                let s = Scene::load(&ctx.path(&p))?;
                let node = match a.opt_str("source_object") {
                    Some(o) => s.find_object(&o)?,
                    None => s.instances().iter().find(|i| i.skin.is_some()).map(|i| i.node).ok_or_else(|| Error::msg("source_path has no skinned object"))?,
                };
                (Some(s), node)
            } else if let Some(o) = a.opt_str("source") {
                (None, ctx.scene.find_object(&o)?)
            } else {
                return Err(Error::msg("op 'transfer_weights': give source (object in this scene) or source_path (a .glb)"));
            };
            let src = {
                let s = src_scene.as_ref().unwrap_or(&ctx.scene);
                crate::weights::source_from_scene(s, src_node)?
            };
            let src_skin_here = if src_scene.is_none() { ctx.scene.node_skin(src_node) } else { None };
            let mut out = Vec::new();
            for n in sel(ctx, a, "objects")? {
                if src_scene.is_none() && n == src_node {
                    continue;
                }
                let skin = match ctx.scene.node_skin(n) {
                    Some(s) => s,
                    None => match src_skin_here {
                        Some(s) => {
                            crate::rig::bind_to_skin(&mut ctx.scene, n, s)?;
                            s
                        }
                        None => {
                            return Err(Error::msg(format!(
                                "target '{}' has no skin. Run append (the skinned file) and bind (skin_of = the skinned object) first, then transfer_weights with source = that object.",
                                ctx.scene.node_name(n)
                            )));
                        }
                    },
                };
                let (joints, _) = ctx.scene.skin_joints(skin)?;
                let jmap: HashMap<String, u32> = joints.iter().enumerate().map(|(k, &j)| (ctx.scene.node_name(j), k as u32)).collect();
                let world = ctx.scene.world_matrices()[n];
                let r = edit_prims(&mut ctx.scene, n, |md| Ok(crate::weights::transfer(md, world, &src, &jmap, a.num("max_dist_m"), a.bool("only_unweighted"))))?;
                for p in &r {
                    if p.get("farther_than_max_dist").and_then(|v| v.as_u64()).unwrap_or(0) > 0 {
                        ctx.warn(format!("{}: some vertices are farther than max_dist_m from the source; check the deformation", ctx.scene.node_name(n)));
                    }
                }
                out.push(json!({"object": ctx.scene.node_name(n), "primitives": r}));
            }
            Ok(json!(out))
        },
    ));

    // ---------------------------------------------------------------- blender fallback
    reg.add(op(
        "blender",
        "fallback",
        "Run a bpy script in headless Blender (`blender -b --factory-startup`, never a window) for jobs that hcsmith does not do yet. The script gets sys.argv after \"--\": [input_glb, output_glb, *args]. input_glb is the current scene; if the script writes output_glb, it becomes the scene.",
        vec![
            req("script", PType::Str, "path of the .py script"),
            opt("args", PType::StrList, json!([]), "extra arguments after input and output"),
            opt("load_result", PType::Bool, json!(true), "load output_glb as the new scene when it exists"),
            opt("timeout_s", PType::Int, json!(600), "stop Blender after this many seconds"),
        ],
        |ctx, a| {
            let script = ctx.path(&a.str("script"));
            if !script.is_file() {
                return Err(Error::msg(format!("script not found: {}", script.display())));
            }
            let dir = std::env::temp_dir().join(format!("hcsmith-blender-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)));
            std::fs::create_dir_all(&dir)?;
            let inp = dir.join("input.glb");
            let outp = dir.join("output.glb");
            ctx.scene.save(&inp)?;
            let mut cmd = std::process::Command::new(&ctx.blender);
            cmd.arg("-b").arg("--factory-startup").arg("--python-exit-code").arg("1").arg("--python").arg(&script).arg("--").arg(&inp).arg(&outp);
            for x in a.strs("args") {
                cmd.arg(x);
            }
            cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
            let t0 = std::time::Instant::now();
            let mut child = cmd.spawn().map_err(|e| Error::msg(format!("cannot start '{}': {e}. Set HCSMITH_BLENDER to the blender binary.", ctx.blender)))?;
            let limit = std::time::Duration::from_secs(a.int("timeout_s").max(1) as u64);
            let status = loop {
                if let Some(s) = child.try_wait()? {
                    break s;
                }
                if t0.elapsed() > limit {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = std::fs::remove_dir_all(&dir);
                    return Err(Error::msg(format!("blender did not finish in {} s; it was stopped", limit.as_secs())));
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            let o = child.wait_with_output()?;
            let tail = |b: &[u8]| -> String {
                let s = String::from_utf8_lossy(b);
                let lines: Vec<&str> = s.lines().collect();
                lines[lines.len().saturating_sub(15)..].join("\n")
            };
            let _ = status;
            if !o.status.success() {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(Error::msg(format!("blender failed (exit {:?}). stderr tail:\n{}\nstdout tail:\n{}", o.status.code(), tail(&o.stderr), tail(&o.stdout))));
            }
            let mut loaded = false;
            if a.bool("load_result") && outp.is_file() {
                ctx.scene = Scene::load(&outp)?;
                ctx.scene.source = None;
                loaded = true;
            }
            let _ = std::fs::remove_dir_all(&dir);
            Ok(json!({"seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0, "loaded_result": loaded, "stdout_tail": tail(&o.stdout)}))
        },
    ));
}

use crate::ops::Param;

#[allow(dead_code)]
fn _unused(_: Vec3) {}

fn skinned_names(scene: &Scene) -> String {
    let v: Vec<String> = scene.instances().iter().filter(|i| i.skin.is_some()).map(|i| scene.node_name(i.node)).collect();
    if v.is_empty() { "none".into() } else { v.join(", ") }
}
