//! Port of the Blender 5.2 OBJ exporter (`io/wavefront_obj/exporter`): `OBJMesh`, `OBJWriter`
//! and `MTLWriter` for mesh objects. NURBS curves and animation frames are not ported.

use crate::axis::mat3_from_axis_conversion;
use crate::fmtf::{fixed, shortest};
use crate::mtl::{tex, MtlMaterial, MtlTexMap};
use hcsmith_core::topomesh::{linearrgb_to_srgb_simd, math_normalize, Domain, NgonMethod, NormalDomain, QuadMethod, TopoMesh};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// `BKE_blender_version_string()` of the Blender build that this port follows.
pub const BLENDER_VERSION_STRING: &str = "5.2.0 LTS";

const NEGATIVE_INIT: i32 = -10;
const NOT_FOUND: i32 = -1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PathMode {
    Auto,
    Absolute,
    Relative,
    Match,
    Strip,
    Copy,
}

#[derive(Clone, Debug)]
pub struct ObjExportOptions {
    pub forward_axis: i32,
    pub up_axis: i32,
    pub global_scale: f32,
    pub apply_transform: bool,
    pub export_uv: bool,
    pub export_normals: bool,
    pub export_colors: bool,
    pub export_materials: bool,
    pub export_pbr_extensions: bool,
    pub path_mode: PathMode,
    pub export_triangulated_mesh: bool,
    pub export_object_groups: bool,
    pub export_material_groups: bool,
    pub export_vertex_groups: bool,
    pub export_smooth_groups: bool,
    pub smooth_group_bitflags: bool,
}

impl Default for ObjExportOptions {
    fn default() -> Self {
        ObjExportOptions {
            forward_axis: 5,
            up_axis: 1,
            global_scale: 1.0,
            apply_transform: true,
            export_uv: true,
            export_normals: true,
            export_colors: false,
            export_materials: true,
            export_pbr_extensions: false,
            path_mode: PathMode::Auto,
            export_triangulated_mesh: false,
            export_object_groups: false,
            export_material_groups: false,
            export_vertex_groups: false,
            export_smooth_groups: false,
            smooth_group_bitflags: false,
        }
    }
}

/// One mesh object of the scene, in the depsgraph order.
pub struct ExportObject {
    pub name: String,
    pub mesh_name: String,
    pub mesh: TopoMesh,
    /// `object_to_world` as `m[col][row]`.
    pub matrix: [[f32; 4]; 4],
    /// Material of each slot: index into the material list, or None.
    pub materials: Vec<Option<usize>>,
}

/// One scene material: its name and glTF JSON (with `extras.hcsmith_bsdf` / `hcsmith_mtl`
/// when it came from the OBJ importer).
pub struct ExportMaterial {
    pub name: String,
    pub json: Value,
}

type M3 = [[f32; 3]; 3];

fn m3_mul(a: &M3, b: &M3) -> M3 {
    // (a * b)[col][row] = sum_k a[k][row] * b[col][k]
    let mut r = [[0f32; 3]; 3];
    for c in 0..3 {
        for row in 0..3 {
            r[c][row] = a[0][row] * b[c][0] + a[1][row] * b[c][1] + a[2][row] * b[c][2];
        }
    }
    r
}

fn m3_vec(a: &M3, v: [f32; 3]) -> [f32; 3] {
    let mut r = [0f32; 3];
    for row in 0..3 {
        r[row] = a[0][row] * v[0] + a[1][row] * v[1] + a[2][row] * v[2];
    }
    r
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `math::invert(float3x3)` (adjoint / determinant), then `transpose`.
fn invert_transpose(m: &M3) -> M3 {
    let (x, y, z) = (m[0], m[1], m[2]);
    let c0 = cross(y, z);
    let c1 = cross(z, x);
    let c2 = cross(x, y);
    let det = dot(x, c0);
    if det == 0.0 {
        return [[0.0; 3]; 3];
    }
    let inv = 1.0 / det;
    // inverse rows are c0, c1, c2 (scaled); the transpose has them as columns.
    [[c0[0] * inv, c0[1] * inv, c0[2] * inv], [c1[0] * inv, c1[1] * inv, c1[2] * inv], [c2[0] * inv, c2[1] * inv, c2[2] * inv]]
}

/// `BM_mesh_triangulate` (without an operator) kills each new triangle that has the same three
/// vertices as a triangle that is in the mesh at its creation (`r_faces_double`). The core
/// triangulation keeps them; this removes the same faces. `sizes` are the face sizes before the
/// triangulation. Core order: a triangulated face keeps its place with its last triangle; the
/// other triangles follow all old faces, in creation order.
pub(crate) fn kill_double_tris(m: &mut TopoMesh, sizes: &[usize]) {
    let nf_old = sizes.len();
    let key = |m: &TopoMesh, f: usize| -> [u32; 3] {
        let v = m.face_verts(f);
        let mut k = [v[0], v[1], v[2]];
        k.sort_unstable();
        k
    };
    let mut set: HashMap<[u32; 3], u32> = HashMap::new();
    for f in 0..nf_old {
        if sizes[f] == 3 {
            *set.entry(key(m, f)).or_insert(0) += 1;
        }
    }
    let mut keep = vec![true; m.faces_len()];
    let mut extra = nf_old;
    let mut any = false;
    for f in 0..nf_old {
        if sizes[f] < 4 {
            continue;
        }
        let t = sizes[f] - 2;
        let mut tris: Vec<usize> = (extra..extra + t - 1).collect();
        extra += t - 1;
        tris.push(f);
        for &o in &tris {
            let k = key(m, o);
            let c = set.entry(k).or_insert(0);
            if *c > 0 {
                keep[o] = false;
                any = true;
            }
            *c += 1;
        }
    }
    if any {
        m.keep_faces(&keep);
    }
}

/// `round_float_to_n_digits(f, 4)`.
fn round4(f: f32) -> f32 {
    let scale = 10.0f32.powf(4.0);
    (scale * f - 0.49999999f32).ceil() / scale
}

struct ObjMesh {
    name: String,
    mesh_name: String,
    mesh: TopoMesh,
    materials: Vec<Option<usize>>,
    transform: [[f32; 4]; 4],
    normal_transform: M3,
    mirrored: bool,
    uv_coords: Vec<[f32; 2]>,
    corner_to_uv: Vec<i32>,
    normal_coords: Vec<[f32; 3]>,
    corner_to_normal: Vec<i32>,
    face_order: Vec<usize>,
    smooth_groups: Vec<i32>,
}

impl ObjMesh {
    fn new(o: &ExportObject, opt: &ObjExportOptions) -> ObjMesh {
        let mut mesh = o.mesh.clone();
        let mut mesh_name = o.mesh_name.clone();
        if opt.export_triangulated_mesh && mesh.faces_len() > 0 {
            // triangulate_mesh_eval calls BM_mesh_triangulate(bm, MOD_TRIANGULATE_NGON_BEAUTY,
            // MOD_TRIANGULATE_QUAD_SHORTEDGE, 4, ...), but the parameters are (quad_method,
            // ngon_method): the quads use method 0 (BEAUTY) and the ngons use method 3, which is
            // not NGON_BEAUTY, so ear clipping. The result is a new mesh ("Mesh").
            let sizes: Vec<usize> = (0..mesh.faces_len()).map(|f| mesh.face(f).len()).collect();
            mesh.triangulate_bmesh(None, QuadMethod::Beauty, NgonMethod::EarClip);
            kill_double_tris(&mut mesh, &sizes);
            mesh_name = "Mesh".into();
        }
        // set_world_axes_transform
        let axes = mat3_from_axis_conversion(opt.forward_axis, opt.up_axis, 1, 2);
        let ow = if opt.apply_transform { o.matrix } else { [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]] };
        let ow3: M3 = [[ow[0][0], ow[0][1], ow[0][2]], [ow[1][0], ow[1][1], ow[1][2]], [ow[2][0], ow[2][1], ow[2][2]]];
        let t = m3_mul(&axes, &ow3);
        let loc = m3_vec(&axes, [ow[3][0], ow[3][1], ow[3][2]]);
        let mut m = [[t[0][0], t[0][1], t[0][2], 0.0], [t[1][0], t[1][1], t[1][2], 0.0], [t[2][0], t[2][1], t[2][2], 0.0], [loc[0], loc[1], loc[2], ow[3][3]]];
        let s = opt.global_scale;
        for c in 0..4 {
            for r in 0..3 {
                m[c][r] *= s;
            }
        }
        let nt = invert_transpose(&t);
        let mirrored = dot(cross(nt[0], nt[1]), nt[2]) < 0.0;
        ObjMesh {
            name: o.name.clone(),
            mesh_name,
            mesh,
            materials: o.materials.clone(),
            transform: m,
            normal_transform: nt,
            mirrored,
            uv_coords: vec![],
            corner_to_uv: vec![],
            normal_coords: vec![],
            corner_to_normal: vec![],
            face_order: vec![],
            smooth_groups: vec![],
        }
    }

    fn store_uv_coords_and_indices(&mut self) {
        let Some(layer) = self.mesh.uv_layers.first() else {
            self.uv_coords.clear();
            return;
        };
        if layer.data.is_empty() {
            self.uv_coords.clear();
            return;
        }
        let mut map: HashMap<(u32, u32), i32> = HashMap::new();
        self.corner_to_uv = Vec::with_capacity(layer.data.len());
        for uv in &layer.data {
            let k = (uv[0].to_bits(), uv[1].to_bits());
            let n = map.len() as i32;
            let i = *map.entry(k).or_insert_with(|| {
                self.uv_coords.push(*uv);
                n
            });
            self.corner_to_uv.push(i);
        }
    }

    fn store_normal_coords_and_indices(&mut self) {
        let mut set: HashMap<[u32; 3], i32> = HashMap::new();
        let mut coords: Vec<[f32; 3]> = Vec::new();
        let nt = self.normal_transform;
        let mut add = |n: [f32; 3]| -> i32 {
            let t = math_normalize(m3_vec(&nt, n));
            let r = [round4(t[0]), round4(t[1]), round4(t[2])];
            let k = [r[0].to_bits(), r[1].to_bits(), r[2].to_bits()];
            let len = coords.len() as i32;
            *set.entry(k).or_insert_with(|| {
                coords.push(r);
                len
            })
        };
        let me = &self.mesh;
        let nc = me.corners_len();
        let mut c2n = vec![0i32; nc];
        match me.normals_domain() {
            NormalDomain::Face => {
                let fnorm = me.face_normals_blender();
                for f in 0..me.faces_len() {
                    let i = add(fnorm[f]);
                    for c in me.face(f) {
                        c2n[c] = i;
                    }
                }
            }
            NormalDomain::Point => {
                let vn = me.vertex_normals_blender();
                let mut used = vec![false; me.verts_len()];
                for &v in &me.corner_verts {
                    used[v as usize] = true;
                }
                let mut vi = vec![0i32; me.verts_len()];
                for v in 0..me.verts_len() {
                    if used[v] {
                        vi[v] = add(vn[v]);
                    }
                }
                for c in 0..nc {
                    c2n[c] = vi[me.corner_verts[c] as usize];
                }
            }
            NormalDomain::Corner => {
                let cn = me.corner_normals();
                for c in 0..nc {
                    c2n[c] = add(cn[c]);
                }
            }
        }
        self.corner_to_normal = c2n;
        self.normal_coords = coords;
    }

    fn calc_face_order(&mut self) {
        let mi = &self.mesh.material_index;
        if mi.is_empty() || mi.iter().all(|&m| m == 0) {
            return;
        }
        let mut order: Vec<usize> = (0..mi.len()).collect();
        order.sort_by(|&a, &b| mi[a].cmp(&mi[b]).then(a.cmp(&b)));
        self.face_order = order;
    }

    fn remap(&self, i: i64) -> i64 {
        if i < 0 || i as usize >= self.face_order.len() {
            i
        } else {
            self.face_order[i as usize] as i64
        }
    }

    fn is_smooth(&self, f: usize) -> bool {
        !self.mesh.sharp_face.get(f).copied().unwrap_or(false)
    }

    /// `BKE_mesh_calc_smoothgroups` / `_bitflags` (use_boundary_vertices_for_bitflags = true).
    fn calc_smooth_groups(&mut self, use_bitflags: bool) {
        let me = &self.mesh;
        let nf = me.faces_len();
        if nf == 0 {
            return;
        }
        let ne = me.edges.len();
        let mut edge_faces: Vec<Vec<usize>> = vec![Vec::new(); ne];
        for f in 0..nf {
            for c in me.face(f) {
                edge_faces[me.corner_edges[c] as usize].push(f);
            }
        }
        let mut vert_faces: Vec<Vec<usize>> = Vec::new();
        if use_bitflags {
            vert_faces = vec![Vec::new(); me.verts_len()];
            for f in 0..nf {
                for c in me.face(f) {
                    vert_faces[me.corner_verts[c] as usize].push(f);
                }
            }
        }
        let sharp_e = &me.sharp_edge;
        let smooth = |f: usize| !me.sharp_face.get(f).copied().unwrap_or(false);
        let boundary = |f: usize, e: usize, users: &[usize]| -> bool {
            if smooth(f) && !(sharp_e.get(e).copied().unwrap_or(false)) && users.len() == 2 {
                let other = if f == users[0] { users[1] } else { users[0] };
                return !smooth(other);
            }
            true
        };
        const TEMP_ID: i32 = 3;
        const OVERFLOWED: i32 = 5;
        let mut groups = vec![0i32; nf];
        let mut stack = vec![0usize; nf];
        let mut face_prev = 0usize;
        let mut tot_group = 0i32;
        let mut overflow = false;
        loop {
            let mut face = face_prev;
            while face < nf && groups[face] != 0 {
                face += 1;
            }
            if face == nf {
                break;
            }
            let mut mask = 0i32;
            let mut gid = if use_bitflags {
                TEMP_ID
            } else {
                tot_group += 1;
                tot_group
            };
            face_prev = face + 1;
            groups[face] = gid;
            let (mut cur, mut end) = (0usize, 0usize);
            stack[end] = face;
            end += 1;
            while cur != end {
                let f = stack[cur];
                cur += 1;
                for c in me.face(f) {
                    let e = me.corner_edges[c] as usize;
                    let users = &edge_faces[e];
                    if !boundary(f, e, users) {
                        for &p in users {
                            if groups[p] == 0 {
                                groups[p] = gid;
                                stack[end] = p;
                                end += 1;
                            }
                        }
                    } else if use_bitflags {
                        let mut excl = |list: &[usize]| {
                            for &p in list {
                                let bit = groups[p];
                                if !(bit == 0 || bit == gid || bit == OVERFLOWED) && (mask & bit) == 0 {
                                    mask |= bit;
                                }
                            }
                        };
                        excl(users);
                        excl(&vert_faces[me.corner_verts[c] as usize]);
                    }
                }
            }
            if use_bitflags {
                gid = 1;
                let mut gid_bit = 0;
                while (gid & mask) != 0 && gid_bit < 32 {
                    gid = gid.wrapping_shl(1);
                    gid_bit += 1;
                }
                if gid_bit > 31 {
                    gid = OVERFLOWED;
                    overflow = true;
                }
                tot_group = tot_group.max(gid_bit);
                for &p in &stack[..end] {
                    groups[p] = gid;
                }
            }
        }
        if overflow {
            for g in groups.iter_mut() {
                if *g == OVERFLOWED {
                    *g = 0;
                }
            }
        }
        let _ = tot_group;
        self.smooth_groups = groups;
    }

    /// `get_face_deform_group_index`.
    fn face_deform_group(&self, f: usize) -> i32 {
        let me = &self.mesh;
        if me.dverts.is_empty() {
            return NOT_FOUND;
        }
        let n = me.vertex_groups.len();
        let mut w = vec![0f32; n];
        let mut found = false;
        for &v in me.face_verts(f) {
            for &(g, wt) in &me.dverts[v as usize] {
                if (g as usize) < n {
                    w[g as usize] += wt;
                    found = true;
                }
            }
        }
        if !found {
            return NOT_FOUND;
        }
        // std::max_element: the first largest.
        let mut best = 0usize;
        for i in 1..n {
            if w[i] > w[best] {
                best = i;
            }
        }
        best as i32
    }
}

/// The exporter `MTLMaterial` (`mtlmaterial_for_material`).
pub struct ExportMtl {
    pub name: String,
    pub m: MtlMaterial,
}

fn jf(v: &Value, k: &str) -> Option<f32> {
    v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32)
}

fn jf3(v: &Value, k: &str) -> Option<[f32; 3]> {
    let a = v.get(k)?.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
}

/// Principled BSDF input values (Blender 5.2 node defaults where the importer set nothing).
struct Bsdf {
    base_color: [f32; 3],
    metallic: f32,
    roughness: f32,
    ior: f32,
    alpha: f32,
    specular: f32,
    emission_color: [f32; 3],
    emission_strength: f32,
    sheen: f32,
    coat: f32,
    coat_roughness: f32,
    aniso: f32,
    aniso_rot: f32,
    transmission: f32,
}

fn bsdf_of(js: &Value) -> Bsdf {
    let mut b = Bsdf {
        base_color: [0.8, 0.8, 0.8],
        metallic: 0.0,
        roughness: 0.5,
        ior: 1.5,
        alpha: 1.0,
        specular: 0.5,
        emission_color: [1.0, 1.0, 1.0],
        emission_strength: 0.0,
        sheen: 0.0,
        coat: 0.0,
        coat_roughness: 0.03,
        aniso: 0.0,
        aniso_rot: 0.0,
        transmission: 0.0,
    };
    if let Some(s) = js.get("extras").and_then(|e| e.get("hcsmith_bsdf")) {
        if let Some(c) = jf3(s, "Base Color") {
            b.base_color = c;
        }
        let set = |k: &str, d: &mut f32| {
            if let Some(v) = jf(s, k) {
                *d = v;
            }
        };
        set("Metallic", &mut b.metallic);
        set("Roughness", &mut b.roughness);
        set("IOR", &mut b.ior);
        set("Alpha", &mut b.alpha);
        set("Specular IOR Level", &mut b.specular);
        if let Some(c) = jf3(s, "Emission Color") {
            b.emission_color = c;
        }
        set("Emission Strength", &mut b.emission_strength);
        set("Sheen Weight", &mut b.sheen);
        set("Coat Weight", &mut b.coat);
        set("Coat Roughness", &mut b.coat_roughness);
        set("Anisotropic", &mut b.aniso);
        set("Anisotropic Rotation", &mut b.aniso_rot);
        set("Transmission Weight", &mut b.transmission);
        return b;
    }
    // A glTF material: the values of the Blender glTF importer.
    let pbr = js.get("pbrMetallicRoughness").cloned().unwrap_or(Value::Null);
    if let Some(a) = pbr.get("baseColorFactor").and_then(|x| x.as_array()) {
        let g = |i: usize| a.get(i).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
        b.base_color = [g(0), g(1), g(2)];
        b.alpha = g(3);
    } else {
        b.base_color = [1.0, 1.0, 1.0];
    }
    b.metallic = jf(&pbr, "metallicFactor").unwrap_or(1.0);
    b.roughness = jf(&pbr, "roughnessFactor").unwrap_or(1.0);
    if let Some(e) = jf3(js, "emissiveFactor") {
        if e != [0.0, 0.0, 0.0] {
            b.emission_color = e;
            b.emission_strength = js.pointer("/extensions/KHR_materials_emissive_strength/emissiveStrength").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
        }
    }
    if let Some(i) = js.pointer("/extensions/KHR_materials_ior/ior").and_then(|x| x.as_f64()) {
        b.ior = i as f32;
    }
    b
}

/// The image path that the Blender OBJ importer gives to a texture map (`load_texture_image`).
fn imported_image_path(t: &Value) -> String {
    let path: String = t.get("path").and_then(|x| x.as_str()).unwrap_or("").chars().filter(|&c| c != '"').collect();
    let dir = t.get("dir").and_then(|x| x.as_str()).unwrap_or("");
    let tex_path = format!("{dir}{path}");
    let exists = |p: &str| !p.is_empty() && Path::new(p).is_file();
    if exists(&tex_path) {
        return tex_path;
    }
    if exists(&path) {
        return path;
    }
    let nu = path.replace('_', " ");
    if nu != path && nu != tex_path && exists(&nu) {
        return nu;
    }
    let base = path.rsplit(['/', '\\']).next().unwrap_or("");
    let bp = format!("{dir}{base}");
    if bp != tex_path && exists(&bp) {
        return bp;
    }
    tex_path
}

const TEX_SOCKET: [&str; 10] = ["Base Color", "Metallic", "Specular IOR Level", "Roughness", "Roughness", "Sheen Weight", "Metallic", "Emission Color", "Alpha", "Normal"];
const TEX_MAP_TYPE: [&str; 10] = ["map_Kd", "map_Pm", "map_Ks", "map_Ns", "map_Pr", "map_Ps", "map_refl", "map_Ke", "map_d", "map_Bump"];

/// `mtlmaterial_for_material`.
pub fn mtl_for_material(mat: &ExportMaterial) -> ExportMtl {
    let b = bsdf_of(&mat.json);
    let mut m = MtlMaterial::default();
    let roughness = b.roughness;
    let mut spec_exponent = 1.0 - roughness;
    spec_exponent *= spec_exponent * 1000.0;
    let transparent = b.alpha != 1.0;
    let em = [b.emission_color[0] * b.emission_strength, b.emission_color[1] * b.emission_strength, b.emission_color[2] * b.emission_strength];
    let coat = b.coat * 4.0;
    let mut illum = 2;
    if b.specular == 0.0 {
        illum = 1;
    } else if b.metallic > 0.0 {
        illum = if transparent { 6 } else { 3 };
    } else if transparent {
        illum = 9;
    }
    m.spec_exponent = spec_exponent;
    m.ambient_color = if b.metallic != 0.0 { [b.metallic; 3] } else { [1.0; 3] };
    m.color = b.base_color;
    m.spec_color = [b.specular; 3];
    m.emission_color = em;
    m.ior = b.ior;
    m.alpha = b.alpha;
    m.illum_mode = illum;
    m.roughness = roughness;
    m.metallic = b.metallic;
    m.sheen = b.sheen;
    m.cc_thickness = coat;
    m.cc_roughness = b.coat_roughness;
    m.aniso = b.aniso;
    m.aniso_rot = b.aniso_rot;
    m.transmit_color = [b.transmission; 3];
    // store_image_textures: the importer links one image node for each valid MTL map.
    if let Some(maps) = mat.json.pointer("/extras/hcsmith_mtl/maps").and_then(|x| x.as_array()) {
        let bm = mat.json.pointer("/extras/hcsmith_mtl/bm").and_then(|x| x.as_f64()).unwrap_or(-1.0) as f32;
        let import_key = |t: &Value| -> Option<usize> {
            let ty = t.get("type")?.as_str()?;
            crate::mtl::TEX_MAP_NAMES.iter().position(|n| *n == ty)
        };
        for key in 0..10 {
            if key == tex::EMISSION && b.emission_strength == 0.0 {
                continue;
            }
            let found = maps.iter().find(|t| import_key(t).map(|k| TEX_SOCKET[k] == TEX_SOCKET[key]).unwrap_or(false));
            let Some(t) = found else { continue };
            let path = imported_image_path(t);
            if path.is_empty() {
                continue;
            }
            let mut tm = MtlTexMap::default();
            if let Some(v) = jf3(t, "offset") {
                tm.translation = v;
            }
            if let Some(v) = jf3(t, "scale") {
                tm.scale = v;
            }
            tm.image_path = path;
            if key == tex::NORMAL {
                m.normal_strength = bm.max(0.0);
            }
            m.texture_maps[key] = tm;
        }
    }
    ExportMtl { name: mat.name.replace(' ', "_"), m }
}

/// `BLI_path_normalize` for the paths of this exporter: "//" and "/./" are removed, "a/../" is
/// removed.
fn path_normalize(p: &str) -> String {
    let abs = p.starts_with('/');
    let trailing = p.ends_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for s in p.split('/') {
        match s {
            "" | "." => {}
            ".." => {
                if parts.last().map(|l| *l != "..").unwrap_or(false) {
                    parts.pop();
                } else if !abs {
                    parts.push("..");
                }
            }
            s => parts.push(s),
        }
    }
    let mut out = if abs { "/".to_string() } else { String::new() };
    out.push_str(&parts.join("/"));
    if trailing && !parts.is_empty() {
        out.push('/');
    }
    out
}

/// `path_reference` (io/common/path_util.cc) for an absolute `filepath`.
fn path_reference(filepath: &str, dest_dir: &str, mode: PathMode, copies: &mut Vec<(String, String)>) -> String {
    let mut abs = path_normalize(filepath);
    let mut mode = mode;
    if mode == PathMode::Match {
        mode = if filepath.starts_with("//") { PathMode::Relative } else { PathMode::Absolute };
    } else if mode == PathMode::Auto {
        let d = if dest_dir.ends_with('/') { dest_dir.to_string() } else { format!("{dest_dir}/") };
        mode = if abs.starts_with(&d) { PathMode::Relative } else { PathMode::Absolute };
    } else if mode == PathMode::Copy {
        let base = abs.rsplit('/').next().unwrap_or("").to_string();
        let d = dest_dir.trim_end_matches('/');
        let cpy = format!("{d}/{base}");
        copies.push((abs.clone(), cpy.clone()));
        abs = cpy;
        mode = PathMode::Relative;
    }
    match mode {
        PathMode::Absolute => abs,
        PathMode::Relative => {
            let d: Vec<&str> = dest_dir.trim_end_matches('/').split('/').filter(|s| !s.is_empty()).collect();
            let f: Vec<&str> = abs.split('/').filter(|s| !s.is_empty()).collect();
            if !abs.starts_with('/') {
                return abs;
            }
            let mut common = 0;
            while common < d.len() && common + 1 < f.len() && d[common] == f[common] {
                common += 1;
            }
            let mut out = String::new();
            for _ in common..d.len() {
                out.push_str("../");
            }
            out.push_str(&f[common..].join("/"));
            out
        }
        PathMode::Strip => abs.rsplit('/').next().unwrap_or("").to_string(),
        _ => abs,
    }
}

struct Out(Vec<u8>);

impl Out {
    fn s(&mut self, t: &str) {
        self.0.extend_from_slice(t.as_bytes());
    }
}

fn is_pbr_map(k: usize) -> bool {
    k == tex::METALLIC || k == tex::ROUGHNESS || k == tex::SHEEN
}

fn is_non_pbr_map(k: usize) -> bool {
    k == tex::SPECULAR_EXPONENT || k == tex::REFLECTION
}

fn write_bsdf_properties(o: &mut Out, m: &MtlMaterial, pbr: bool) {
    let f = |o: &mut Out, t: &str, v: f32| o.s(&format!("{t} {}\n", fixed(v, 6)));
    let f3 = |o: &mut Out, t: &str, v: [f32; 3]| o.s(&format!("{t} {} {} {}\n", fixed(v[0], 6), fixed(v[1], 6), fixed(v[2], 6)));
    let has = |k: usize| m.texture_maps[k].is_valid();
    if !pbr {
        if !has(tex::SPECULAR_EXPONENT) {
            f(o, "Ns", m.spec_exponent);
        }
        f3(o, "Ka", m.ambient_color);
    }
    if !has(tex::COLOR) {
        f3(o, "Kd", m.color);
    }
    if !has(tex::SPECULAR) {
        f3(o, "Ks", m.spec_color);
    }
    if !has(tex::EMISSION) {
        f3(o, "Ke", m.emission_color);
    }
    f(o, "Ni", m.ior);
    if !has(tex::ALPHA) {
        f(o, "d", m.alpha);
    }
    o.s(&format!("illum {}\n", m.illum_mode));
    if pbr {
        if !has(tex::ROUGHNESS) && m.roughness >= 0.0 {
            f(o, "Pr", m.roughness);
        }
        if !has(tex::METALLIC) && m.metallic >= 0.0 {
            f(o, "Pm", m.metallic);
        }
        if !has(tex::SHEEN) && m.sheen >= 0.0 {
            f(o, "Ps", m.sheen);
        }
        if m.cc_thickness >= 0.0 {
            f(o, "Pc", m.cc_thickness);
        }
        if m.cc_roughness >= 0.0 {
            f(o, "Pcr", m.cc_roughness);
        }
        if m.aniso >= 0.0 {
            f(o, "aniso", m.aniso);
        }
        if m.aniso_rot >= 0.0 {
            f(o, "anisor", m.aniso_rot);
        }
        let t = m.transmit_color;
        if t[0] > 0.0 || t[1] > 0.0 || t[2] > 0.0 {
            f3(o, "Tf", t);
        }
    }
}

/// `MTLWriter::write_header` and `write_materials`. Returns the text and the files to copy.
fn mtl_text(mats: &mut [ExportMtl], dest_dir: &str, opt: &ObjExportOptions) -> (Vec<u8>, Vec<(String, String)>) {
    let mut o = Out(Vec::new());
    o.s(&format!("# Blender {BLENDER_VERSION_STRING} MTL File: 'None'\n"));
    o.s("# www.blender.org\n");
    let mut copies = Vec::new();
    if mats.is_empty() {
        return (o.0, copies);
    }
    mats.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    let pbr = opt.export_pbr_extensions;
    for mm in mats.iter() {
        o.s("\n");
        o.s(&format!("newmtl {}\n", mm.name));
        write_bsdf_properties(&mut o, &mm.m, pbr);
        for key in 0..10 {
            let t = &mm.m.texture_maps[key];
            if !t.is_valid() || (!pbr && is_pbr_map(key)) || (pbr && is_non_pbr_map(key)) {
                continue;
            }
            let mut options = String::new();
            if t.translation != [0.0, 0.0, 0.0] {
                options.push_str(&format!(" -o {} {} {}", shortest(t.translation[0]), shortest(t.translation[1]), shortest(t.translation[2])));
            }
            if t.scale != [1.0, 1.0, 1.0] {
                options.push_str(&format!(" -s {} {} {}", shortest(t.scale[0]), shortest(t.scale[1]), shortest(t.scale[2])));
            }
            if key == tex::NORMAL && mm.m.normal_strength > 0.0001 {
                options.push_str(&format!(" -bm {:.6}", mm.m.normal_strength));
            }
            let path = path_reference(&t.image_path, dest_dir, opt.path_mode, &mut copies).replace('\\', "/");
            o.s(&format!("{}{} {}\n", TEX_MAP_TYPE[key], options, path));
        }
    }
    (o.0, copies)
}

fn write_face(o: &mut Out, vi: &[u32], uv: &[i32], nr: &[i32], voff: i64, uoff: i64, noff: i64, mode: u8, flip: bool) {
    o.s("f");
    let n = vi.len();
    for k in 0..n {
        let j = if !flip || k == 0 { k } else { n - k };
        let v = vi[j] as i64 + voff;
        match mode {
            3 => o.s(&format!(" {}/{}/{}", v, uv[j] as i64 + uoff, nr[j] as i64 + noff)),
            2 => o.s(&format!(" {}//{}", v, nr[j] as i64 + noff)),
            1 => o.s(&format!(" {}/{}", v, uv[j] as i64 + uoff)),
            _ => o.s(&format!(" {}", v)),
        }
    }
    o.s("\n");
}

fn smooth_group(om: &ObjMesh, opt: &ObjExportOptions, f: i64) -> i32 {
    if f < 0 {
        return NEGATIVE_INIT;
    }
    if om.is_smooth(f as usize) {
        if !opt.export_smooth_groups {
            1
        } else {
            om.smooth_groups[f as usize]
        }
    } else {
        0
    }
}

/// Point colors of the active color attribute (the first color layer), linear RGBA.
fn point_colors(me: &TopoMesh) -> Option<Vec<[f32; 4]>> {
    let l = me.color_layers.first()?;
    match l.domain {
        Domain::Point => Some(l.data.clone()),
        Domain::Corner => {
            let nv = me.verts_len();
            let mut sum = vec![[0f32; 4]; nv];
            let mut w = vec![0f32; nv];
            for (c, &v) in me.corner_verts.iter().enumerate() {
                let d = l.data[c];
                let s = &mut sum[v as usize];
                for k in 0..4 {
                    s[k] += d[k] * 1.0;
                }
                w[v as usize] += 1.0;
            }
            for v in 0..nv {
                if w[v] > 0.0 {
                    let inv = 1.0 / w[v];
                    for k in 0..4 {
                        sum[v][k] *= inv;
                    }
                }
            }
            Some(sum)
        }
    }
}

/// `exporter_main` for one frame. Writes `path` and, with `export_materials`, the `.mtl` file.
pub fn export_obj(path: &Path, objects: &[ExportObject], materials: &[ExportMaterial], opt: &ObjExportOptions) -> Result<Vec<String>, String> {
    let mut warnings = Vec::new();
    if objects.is_empty() {
        warnings.push("OBJ Export: No information to write".to_string());
        return Ok(warnings);
    }
    let path_s = path.to_string_lossy().into_owned();
    let mtl_path = {
        let p = Path::new(&path_s);
        let fname = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let stem = match fname.rfind('.') {
            Some(i) if i > 0 => &fname[..i],
            _ => &fname[..],
        };
        let dir = &path_s[..path_s.len() - fname.len()];
        format!("{dir}{stem}.mtl")
    };
    let mtl_name = mtl_path.rsplit('/').next().unwrap_or("").to_string();
    let use_mtl = opt.export_materials || opt.export_material_groups;
    let mut out = Out(Vec::new());
    out.s(&format!("# Blender {BLENDER_VERSION_STRING}\n"));
    out.s("# www.blender.org\n");
    let mut meshes: Vec<ObjMesh> = objects.iter().map(|o| ObjMesh::new(o, opt)).collect();
    // add_materials
    let mut mtls: Vec<ExportMtl> = Vec::new();
    let mut mat_map: HashMap<usize, usize> = HashMap::new();
    let mut mtl_indices: Vec<Vec<i32>> = Vec::new();
    if use_mtl {
        if opt.export_materials {
            out.s(&format!("mtllib {mtl_name}\n"));
        }
        for om in &meshes {
            let mut idx = Vec::new();
            for slot in &om.materials {
                match slot.and_then(|m| if m < materials.len() { Some(m) } else { None }) {
                    None => idx.push(-1),
                    Some(m) => {
                        let i = *mat_map.entry(m).or_insert_with(|| {
                            mtls.push(mtl_for_material(&materials[m]));
                            mtls.len() - 1
                        });
                        idx.push(i as i32);
                    }
                }
            }
            mtl_indices.push(idx);
        }
    }
    for om in meshes.iter_mut() {
        if opt.export_normals {
            om.store_normal_coords_and_indices();
        }
        if opt.export_uv {
            om.store_uv_coords_and_indices();
        }
    }
    let (mut voff, mut uoff, mut noff) = (0i64, 0i64, 0i64);
    for (oi, om) in meshes.iter_mut().enumerate() {
        let name = om.name.replace(' ', "_");
        if opt.export_object_groups {
            out.s(&format!("g {}_{}\n", name, om.mesh_name.replace(' ', "_")));
        } else {
            out.s(&format!("o {name}\n"));
        }
        let t = om.transform;
        let tp = |p: [f32; 3]| -> [f32; 3] {
            let mut r = [0f32; 3];
            for row in 0..3 {
                r[row] = t[0][row] * p[0] + t[1][row] * p[1] + t[2][row] * p[2] + t[3][row];
            }
            r
        };
        let cols = if opt.export_colors { point_colors(&om.mesh) } else { None };
        for (i, &p) in om.mesh.positions.iter().enumerate() {
            let v = tp(p);
            match &cols {
                Some(c) => {
                    let l = c[i];
                    let s = [linearrgb_to_srgb_simd(l[0]), linearrgb_to_srgb_simd(l[1]), linearrgb_to_srgb_simd(l[2])];
                    out.s(&format!("v {} {} {} {} {} {}\n", fixed(v[0], 6), fixed(v[1], 6), fixed(v[2], 6), fixed(s[0], 4), fixed(s[1], 4), fixed(s[2], 4)));
                }
                None => out.s(&format!("v {} {} {}\n", fixed(v[0], 6), fixed(v[1], 6), fixed(v[2], 6))),
            }
        }
        let nf = om.mesh.faces_len();
        if nf > 0 {
            if opt.export_smooth_groups {
                om.calc_smooth_groups(opt.smooth_group_bitflags);
            }
            if opt.export_materials {
                om.calc_face_order();
            }
            if opt.export_normals {
                for n in &om.normal_coords {
                    out.s(&format!("vn {} {} {}\n", fixed(n[0], 4), fixed(n[1], 4), fixed(n[2], 4)));
                }
            }
            if opt.export_uv {
                for uv in &om.uv_coords {
                    out.s(&format!("vt {} {}\n", fixed(uv[0], 6), fixed(uv[1], 6)));
                }
            }
            let has_uv = opt.export_uv && !om.uv_coords.is_empty();
            let mode = if opt.export_normals {
                if has_uv { 3 } else { 2 }
            } else if has_uv {
                1
            } else {
                0
            };
            let nslots = om.materials.len();
            for idx in 0..nf as i64 {
                let prev_i = om.remap(idx - 1);
                let i = om.remap(idx);
                let fu = i as usize;
                let prev_g = smooth_group(om, opt, prev_i);
                let g = smooth_group(om, opt, i);
                if g != prev_g {
                    out.s(&format!("s {g}\n"));
                }
                if opt.export_vertex_groups {
                    let prev = if idx == 0 { NEGATIVE_INIT } else { om.face_deform_group(prev_i as usize) };
                    let cur = om.face_deform_group(fu);
                    if cur != prev {
                        if cur == NOT_FOUND {
                            out.s("g off\n");
                        } else {
                            out.s(&format!("g {}\n", om.mesh.vertex_groups[cur as usize]));
                        }
                    }
                }
                if use_mtl && nslots > 0 {
                    let mi = |f: usize| om.mesh.material_index.get(f).copied().unwrap_or(0).max(0) as i16 as i32;
                    let prev_mat = if idx == 0 { NEGATIVE_INIT } else { mi(prev_i as usize) };
                    let mat = mi(fu);
                    if mat != prev_mat {
                        let name_of = |s: i32| -> &str {
                            let Some(ix) = mtl_indices.get(oi) else { return "" };
                            if s < 0 || s as usize >= ix.len() {
                                return "";
                            }
                            let k = ix[s as usize];
                            if k < 0 || k as usize >= mtls.len() {
                                return "";
                            }
                            &mtls[k as usize].name
                        };
                        let mat_name = name_of(mat);
                        if opt.export_material_groups {
                            out.s(&format!("g {}_{}\n", name, mat_name));
                        }
                        if opt.export_materials {
                            out.s(&format!("usemtl {mat_name}\n"));
                        }
                    }
                }
                let r = om.mesh.face(fu);
                let vi = &om.mesh.corner_verts[r.clone()];
                let uv: &[i32] = if has_uv { &om.corner_to_uv[r.clone()] } else { &[] };
                let nr: &[i32] = if opt.export_normals { &om.corner_to_normal[r.clone()] } else { &[] };
                write_face(&mut out, vi, uv, nr, voff + 1, uoff + 1, noff + 1, mode, om.mirrored);
            }
        }
        // write_edges_indices: loose edges.
        let mut used = vec![false; om.mesh.edges.len()];
        for &e in &om.mesh.corner_edges {
            if (e as usize) < used.len() {
                used[e as usize] = true;
            }
        }
        for (i, e) in om.mesh.edges.iter().enumerate() {
            if !used[i] {
                out.s(&format!("l {} {}\n", e[0] as i64 + voff + 1, e[1] as i64 + voff + 1));
            }
        }
        voff += om.mesh.verts_len() as i64;
        uoff += om.uv_coords.len() as i64;
        noff += om.normal_coords.len() as i64;
    }
    std::fs::write(path, &out.0).map_err(|e| format!("OBJ Export: Cannot open file '{}': {e}", path.display()))?;
    if opt.export_materials {
        let dest_dir = path_normalize(&path_s[..path_s.len() - path_s.rsplit('/').next().unwrap_or("").len()]);
        let (text, copies) = mtl_text(&mut mtls, &dest_dir, opt);
        std::fs::write(&mtl_path, text).map_err(|e| format!("OBJ Export: Cannot create mtl file for '{}': {e}", path.display()))?;
        for (src, dst) in copies {
            if !Path::new(&src).exists() {
                warnings.push(format!("Missing source file '{src}', not copying"));
                continue;
            }
            if path_normalize(&src) == path_normalize(&dst) {
                continue;
            }
            if let Err(e) = std::fs::copy(&src, &dst) {
                warnings.push(format!("Can't copy '{src}' to '{dst}': {e}"));
            }
        }
    }
    Ok(warnings)
}
