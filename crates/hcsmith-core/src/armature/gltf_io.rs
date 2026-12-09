//! glTF import and export of armatures. Lane M5-B owns this file.
//!
//! Import: port of the Blender 5.2 glTF importer (`io_scene_gltf2/blender/imp/vnode.py`:
//! `mark_bones_and_armas`, `pick_bind_pose`, `prettify_bones` with `bone_heuristic` BLENDER,
//! TEMPERANCE or FORTUNE, `calc_bone_matrices`; `node.py`: `create_bones`). The rest pose is the
//! bind pose of the inverse bind matrices (lane C rule). The pose channels come from the node TRS.
//!
//! hcsmith model (lane M4-C rule B1 and this lane): an armature node with
//! `extras.hcsmith_armature`, and joint nodes with `extras.hcsmith_bone`. The joint node frame is
//! the Blender bone frame (no heuristic rotation), and the node TRS is `offset * channel`
//! (`BKE_pose_where_is_bone`). `hcsmith_bone` can hold the rest (`head`, `tail`, `roll` in
//! armature space, Z-up), `use_connect`, `use_deform`, `rotation_mode`, `length`; without a rest,
//! the node TRS give the rest.

use super::amath::*;
use super::bone::{armature_from_edit, EditBone, InheritScale};
use super::{Armature, Bone, BonePose, NodeMap, PoseValues};
use crate::bmath::{ObRot, M4};
use crate::ops::Registry;
use crate::scene::Scene;
use crate::topomesh::{m4_decompose, m4_inverted_safe};
use crate::{Error, Result};
use serde_json::{json, Value};

pub fn register(_reg: &mut Registry) {}

/// `import_scene.gltf(bone_heuristic=...)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Heuristic {
    #[default]
    Blender,
    Temperance,
    Fortune,
}

impl Heuristic {
    pub fn from_name(s: &str) -> Option<Heuristic> {
        Some(match s {
            "BLENDER" => Heuristic::Blender,
            "TEMPERANCE" => Heuristic::Temperance,
            "FORTUNE" => Heuristic::Fortune,
            _ => return None,
        })
    }
}

/// The importer settings that change bones (`bone_heuristic`, `guess_original_bind_pose`).
#[derive(Clone, Copy, Debug)]
pub struct ImportSettings {
    pub heuristic: Heuristic,
    pub guess_original_bind_pose: bool,
}

impl Default for ImportSettings {
    fn default() -> Self {
        ImportSettings { heuristic: Heuristic::Blender, guess_original_bind_pose: true }
    }
}

// ---------------------------------------------------------------------------------------------
// glTF values in Blender space (importer `convert_loc`, `convert_quat`, `convert_scale`)
// ---------------------------------------------------------------------------------------------

/// A JSON number as Python sees it: (value, is an int).
fn jnum(v: Option<&Value>) -> (f64, bool) {
    match v {
        Some(Value::Number(n)) => (n.as_f64().unwrap_or(0.0), n.is_i64() || n.is_u64()),
        _ => (0.0, true),
    }
}
/// Python unary minus: `-0` of an int is `+0`.
fn jneg(x: (f64, bool)) -> f64 {
    if x.1 && x.0 == 0.0 { 0.0 } else { -x.0 }
}

/// `matrix_gltf_to_blender` (16 column-major values) in the layout `m[col][row]`.
pub fn gltf_matrix_to_blender(m: &[f64]) -> M4 {
    let rows: [[f64; 4]; 4] =
        [[m[0], -m[8], m[4], m[12]], [-m[2], m[10], -m[6], -m[14]], [m[1], -m[9], m[5], m[13]], [m[3], -m[11], m[7], m[15]]];
    let mut r = [[0f32; 4]; 4];
    for (row, rv) in rows.iter().enumerate() {
        for (col, &x) in rv.iter().enumerate() {
            r[col][row] = x as f32;
        }
    }
    r
}

/// mathutils `Matrix.decompose()`: (location, rotation, scale).
pub fn py_decompose(m: &M4) -> (V3, Q4, V3) {
    let (loc, q) = m4_decompose(m);
    let (_, _, size) = crate::bmath::mat4_to_loc_rot_size(m);
    (loc, q, size)
}

/// `get_node_trs` (Blender space): location, rotation (w, x, y, z) and scale of a node.
pub fn node_trs_blender(node: &Value) -> (V3, Q4, V3) {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_array()) {
        let mv: Vec<f64> = m.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        if mv.len() == 16 {
            return py_decompose(&gltf_matrix_to_blender(&mv));
        }
    }
    let t = node.get("translation").and_then(|v| v.as_array());
    let r = node.get("rotation").and_then(|v| v.as_array());
    let s = node.get("scale").and_then(|v| v.as_array());
    let ti = |i: usize| -> (f64, bool) { t.map(|a| jnum(a.get(i))).unwrap_or((0.0, true)) };
    let ri = |i: usize, d: f64| -> (f64, bool) { r.map(|a| jnum(a.get(i))).unwrap_or((d, true)) };
    let si = |i: usize| -> f64 { s.map(|a| jnum(a.get(i)).0).unwrap_or(1.0) };
    let loc = [ti(0).0 as f32, jneg(ti(2)) as f32, ti(1).0 as f32];
    let quat = [ri(3, 1.0).0 as f32, ri(0, 0.0).0 as f32, jneg(ri(2, 0.0)) as f32, ri(1, 0.0).0 as f32];
    let scale = [si(0) as f32, si(2) as f32, si(1) as f32];
    (loc, quat, scale)
}

/// Write a Blender-space TRS into a glTF node (the inverse of `node_trs_blender`; a `matrix` goes).
pub fn set_node_trs_blender(node: &mut Value, loc: V3, q: Q4, scale: V3) {
    let o = node.as_object_mut().unwrap();
    o.remove("matrix");
    let t = [loc[0] as f64, loc[2] as f64, -(loc[1] as f64)];
    let r = [q[1] as f64, q[3] as f64, -(q[2] as f64), q[0] as f64];
    let s = [scale[0] as f64, scale[2] as f64, scale[1] as f64];
    o.insert("translation".into(), json!(t));
    o.insert("rotation".into(), json!(r));
    o.insert("scale".into(), json!(s));
}

/// `loc_quat_size_to_mat4` of a node TRS in Blender space (the object matrix of a node).
pub fn node_local_blender(node: &Value) -> M4 {
    let (l, q, s) = node_trs_blender(node);
    loc_quat_size_to_mat4(l, q, s)
}

/// The world matrix (Blender space) of node `n`, or the unit matrix for `None`.
pub fn node_world_blender(scene: &Scene, n: Option<usize>) -> M4 {
    let Some(n) = n else { return M4_IDENT };
    let parents = scene.parents();
    let mut chain = vec![n];
    let mut c = n;
    while let Some(p) = parents[c] {
        if chain.contains(&p) {
            break;
        }
        chain.push(p);
        c = p;
    }
    let nodes = scene.nodes();
    let mut m = node_local_blender(&nodes[*chain.last().unwrap()]);
    for &k in chain.iter().rev().skip(1) {
        m = mul_m4(&m, &node_local_blender(&nodes[k]));
    }
    m
}

// ---------------------------------------------------------------------------------------------
// vnode.py port
// ---------------------------------------------------------------------------------------------

const ROOT_NAME_DEFAULT: &str = "Armature";
const MIN_BONE_LENGTH: f64 = 0.004;

/// The importer virtual node tree. Index `n` (the node count) is the dummy root.
pub struct VTree {
    pub n: usize,
    pub parent: Vec<Option<usize>>,
    pub children: Vec<Vec<usize>>,
    pub is_bone: Vec<bool>,
    pub is_arma: Vec<bool>,
    pub arma_name: Vec<String>,
    pub bone_arma: Vec<Option<usize>>,
    pub base_trs: Vec<(V3, Q4, V3)>,
    pub rot_before: Vec<Q4>,
    pub rot_after: Vec<Q4>,
    pub bind_t: Vec<V3>,
    pub bind_r: Vec<Q4>,
    pub eb_t: Vec<V3>,
    pub eb_r: Vec<Q4>,
    pub bone_length: Vec<f64>,
    pub bind_arma: Vec<M4>,
    pub eb_arma: Vec<M4>,
}

impl VTree {
    /// `vnode.trs()`: (rotation after) (base TRS) (rotation before).
    pub fn trs(&self, i: usize) -> (V3, Q4, V3) {
        let (t, r, s) = self.base_trs[i];
        let ra = self.rot_after[i];
        let rb = self.rot_before[i];
        (mul_qt_v3(ra, t), mul_qt(mul_qt(ra, r), rb), scale_rot_swap(rb, s))
    }
    pub fn is_root(&self, i: usize) -> bool {
        i == self.n
    }
}

/// `scale_rot_swap_matrix(rot) @ s`.
fn scale_rot_swap(rot: Q4, s: V3) -> V3 {
    let m = nearby_signed_perm_matrix(rot);
    // Transpose (rows of m become columns), then absolute values: out[i] = sum_j |m[j][i]| s[j].
    let mut out = [0f32; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let mut acc = 0f64;
        for j in 0..3 {
            acc += (m[j][i].abs() * s[j]) as f64;
        }
        *o = acc as f32;
    }
    out
}

/// `nearby_signed_perm_matrix(rot)` as rows `m[row][col]`.
fn nearby_signed_perm_matrix(rot: Q4) -> [[f32; 3]; 3] {
    let q = quat_to_mat3(rot);
    // mathutils Matrix rows: row r = (q[0][r], q[1][r], q[2][r]).
    let mut m: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| q[c][r]));
    let sgn = |x: f32| if x > 0.0 { 1.0 } else { -1.0 };
    let (a, b, c) = (m[0][0].abs(), m[0][1].abs(), m[0][2].abs());
    let i = if a >= b && a >= c {
        0
    } else if b >= c {
        1
    } else {
        2
    };
    m[0][i] = sgn(m[0][i]);
    m[0][(i + 1) % 3] = 0.0;
    m[0][(i + 2) % 3] = 0.0;
    let (a, b) = (m[1][(i + 1) % 3].abs(), m[1][(i + 2) % 3].abs());
    let j = if a >= b { (i + 1) % 3 } else { (i + 2) % 3 };
    m[1][j] = sgn(m[1][j]);
    m[1][(j + 1) % 3] = 0.0;
    m[1][(j + 2) % 3] = 0.0;
    let k = 3 - i - j;
    m[2][k] = sgn(m[2][k]);
    m[2][(k + 1) % 3] = 0.0;
    m[2][(k + 2) % 3] = 0.0;
    m
}

/// mathutils `Matrix.to_quaternion()` of a 3x3 given as rows.
fn rows_to_quat(m: &[[f32; 3]; 3]) -> Q4 {
    let cm: crate::bmath::M3 = std::array::from_fn(|c| std::array::from_fn(|r| m[r][c]));
    mat3_to_quat(&cm)
}

/// `Vector.rotation_difference` (`rotation_between_vecs_to_quat` of the normalized vectors).
fn rotation_difference(a: V3, b: V3) -> Q4 {
    let v1 = normalize3(a).0;
    let v2 = normalize3(b).0;
    let (axis, l) = normalize3(cross3(v1, v2));
    if l > f32::EPSILON {
        let angle = angle_normalized_v3v3(v1, v2);
        let phi = 0.5 * angle;
        let si = phi.sin();
        [phi.cos(), axis[0] * si, axis[1] * si, axis[2] * si]
    } else if dot3(v1, v2) > 0.0 {
        QT_IDENT
    } else {
        // ortho_v3_v3, then axis_angle_to_quat(axis, pi).
        let axis = ortho_v3(v1);
        let (n, _) = normalize3(axis);
        let phi = 0.5 * std::f32::consts::PI;
        let si = phi.sin();
        [phi.cos(), n[0] * si, n[1] * si, n[2] * si]
    }
}

/// `ortho_v3_v3`.
fn ortho_v3(v: V3) -> V3 {
    let axis = {
        let (x, y, z) = (v[0].abs(), v[1].abs(), v[2].abs());
        if x >= y && x >= z {
            0
        } else if y >= z {
            1
        } else {
            2
        }
    };
    match axis {
        0 => [-v[1] - v[2], v[0], v[0]],
        1 => [v[1], -v[0] - v[2], v[1]],
        _ => [v[2], v[2], -v[0] - v[1]],
    }
}

fn skin_joints(s: &Value, nn: usize) -> Vec<usize> {
    s.get("joints").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).filter(|&x| x < nn).collect()).unwrap_or_default()
}

fn skin_ibms(scene: &Scene, s: &Value) -> Option<Vec<M4>> {
    let ai = s.get("inverseBindMatrices")?.as_u64()? as usize;
    let acc = scene.data.accessors.get(ai)?;
    let f = acc.to_f32();
    Some(f.chunks(16).filter(|c| c.len() == 16).map(|c| gltf_matrix_to_blender(&c.iter().map(|&x| x as f64).collect::<Vec<_>>())).collect())
}

/// `compute_vnodes` (the bone and armature passes) for a glTF scene.
pub fn compute_vtree(scene: &Scene, settings: &ImportSettings) -> VTree {
    let nodes = scene.nodes();
    let nn = nodes.len();
    let root = nn;
    let gparent = scene.parents();
    let mut parent: Vec<Option<usize>> = gparent.iter().map(|p| Some(p.unwrap_or(root))).collect();
    parent.push(None);
    let mut children: Vec<Vec<usize>> = nodes
        .iter()
        .map(|n| n.get("children").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).filter(|&x| x < nn).collect()).unwrap_or_default())
        .collect();
    children.push((0..nn).filter(|&i| gparent[i].is_none()).collect());
    let mut base_trs: Vec<(V3, Q4, V3)> = nodes.iter().map(node_trs_blender).collect();
    base_trs.push(([0.0; 3], QT_IDENT, [1.0; 3]));
    let mut t = VTree {
        n: nn,
        parent,
        children,
        is_bone: vec![false; nn + 1],
        is_arma: vec![false; nn + 1],
        arma_name: vec![String::new(); nn + 1],
        bone_arma: vec![None; nn + 1],
        base_trs,
        rot_before: vec![QT_IDENT; nn + 1],
        rot_after: vec![QT_IDENT; nn + 1],
        bind_t: vec![[0.0; 3]; nn + 1],
        bind_r: vec![QT_IDENT; nn + 1],
        eb_t: vec![[0.0; 3]; nn + 1],
        eb_r: vec![QT_IDENT; nn + 1],
        bone_length: vec![0.0; nn + 1],
        bind_arma: vec![M4_IDENT; nn + 1],
        eb_arma: vec![M4_IDENT; nn + 1],
    };
    let path = |t: &VTree, n: usize| -> Vec<usize> {
        let mut p = vec![n];
        let mut c = t.parent[n];
        while let Some(x) = c {
            p.push(x);
            c = t.parent[x];
        }
        p.reverse();
        p
    };
    // mark_bones_and_armas
    for s in scene.skins() {
        let js = skin_joints(s, nn);
        let mut desc = js.clone();
        if let Some(k) = s.get("skeleton").and_then(|v| v.as_u64()) {
            if (k as usize) < nn {
                desc.push(k as usize);
            }
        }
        if desc.is_empty() {
            continue;
        }
        let mut common: Vec<usize> = Vec::new();
        for &d in &desc {
            let p = path(&t, d);
            if common.is_empty() {
                common = p;
            } else {
                let mut i = 0;
                while i < common.len().min(p.len()) && common[i] == p[i] {
                    i += 1;
                }
                common.truncate(i);
            }
        }
        let mut arma = *common.last().unwrap_or(&root);
        if js.contains(&arma) {
            arma = t.parent[arma].unwrap_or(root);
        }
        if !t.is_bone[arma] {
            t.is_arma[arma] = true;
            t.arma_name[arma] = s.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or(ROOT_NAME_DEFAULT).to_string();
        }
        for &j in &js {
            let mut c = j;
            let mut guard = 0;
            while c != arma && guard <= nn {
                t.is_bone[c] = true;
                t.is_arma[c] = false;
                match t.parent[c] {
                    Some(p) => c = p,
                    None => break,
                }
                guard += 1;
            }
        }
    }
    fn visit_arma(t: &mut VTree, v: usize, cur: Option<usize>, depth: usize) {
        if depth > t.n + 1 {
            return;
        }
        let mut cur = cur;
        if t.is_arma[v] {
            cur = Some(v);
        } else if t.is_bone[v] {
            t.bone_arma[v] = cur;
        } else {
            cur = None;
        }
        for c in t.children[v].clone() {
            visit_arma(t, c, cur, depth + 1);
        }
    }
    visit_arma(&mut t, root, None, 0);
    // pick_bind_pose
    let mut inv_binds: std::collections::HashMap<usize, M4> = std::collections::HashMap::new();
    if settings.guess_original_bind_pose {
        inv_binds.insert(root, M4_IDENT);
        for s in scene.skins() {
            let Some(ibms) = skin_ibms(scene, s) else { continue };
            let js = skin_joints(s, nn);
            if let Some(k) = s.get("skeleton").and_then(|v| v.as_u64()) {
                let k = k as usize;
                if k < nn {
                    let mut skel = k;
                    if js.contains(&k) {
                        skel = t.parent[k].unwrap_or(root);
                    }
                    inv_binds.entry(skel).or_insert(M4_IDENT);
                }
            }
            for (i, &j) in js.iter().enumerate() {
                if let Some(m) = ibms.get(i) {
                    inv_binds.insert(j, *m);
                }
            }
        }
    }
    for v in 0..nn {
        if !t.is_bone[v] {
            continue;
        }
        t.bind_t[v] = t.base_trs[v].0;
        t.bind_r[v] = t.base_trs[v].1;
        if settings.guess_original_bind_pose {
            if let (Some(ib), Some(pb)) = (inv_binds.get(&v), t.parent[v].and_then(|p| inv_binds.get(&p))) {
                let bind_local = py_mul_m4(pb, &m4_inverted_safe(ib));
                let (bt, br) = m4_decompose(&bind_local);
                t.bind_t[v] = bt;
                t.bind_r[v] = br;
            }
        }
        t.eb_t[v] = t.bind_t[v];
        t.eb_r[v] = t.bind_r[v];
    }
    // prettify_bones
    fn pick_bone_length(t: &VTree, b: usize) -> f64 {
        let ls: Vec<f64> = t.children[b].iter().filter(|&&c| t.is_bone[c]).map(|&c| py_length(t.eb_t[c])).filter(|&l| l > MIN_BONE_LENGTH).collect();
        if !ls.is_empty() {
            return ls.iter().cloned().fold(f64::INFINITY, f64::min);
        }
        if let Some(p) = t.parent[b] {
            if t.is_bone[p] {
                return t.bone_length[p];
            }
        }
        let l = py_length(t.eb_t[b]);
        if l > MIN_BONE_LENGTH {
            return l;
        }
        1.0
    }
    fn temperance(t: &VTree, b: usize, parent_rot: Option<Q4>, h: Heuristic) -> Option<Q4> {
        let locs: Vec<V3> = t.children[b].iter().filter(|&&c| t.is_bone[c]).map(|&c| t.eb_t[c]).filter(|&l| py_length(l) > MIN_BONE_LENGTH).collect();
        if !locs.is_empty() {
            // sum(child_locs, Vector((0, 0, 0))): float additions in order.
            let mut c = [0f32; 3];
            for l in &locs {
                c = add3(c, *l);
            }
            let mut rot = rotation_difference([0.0, 1.0, 0.0], c);
            if h == Heuristic::Temperance {
                rot = rows_to_quat(&nearby_signed_perm_matrix(rot));
            }
            return Some(rot);
        }
        parent_rot
    }
    fn rotate_edit_bone(t: &mut VTree, b: usize, rot: Q4) {
        t.eb_r[b] = mul_qt(t.eb_r[b], rot);
        let inv = conj_qt(rot);
        for c in t.children[b].clone() {
            if t.is_bone[c] {
                t.eb_t[c] = mul_qt_v3(inv, t.eb_t[c]);
                t.eb_r[c] = mul_qt(inv, t.eb_r[c]);
            }
        }
        // local_rotation
        t.rot_before[b] = mul_qt(t.rot_before[b], rot);
        for c in t.children[b].clone() {
            t.rot_after[c] = mul_qt(inv, t.rot_after[c]);
        }
    }
    fn visit_pretty(t: &mut VTree, v: usize, parent_rot: Option<Q4>, h: Heuristic, depth: usize) {
        if depth > t.n + 1 {
            return;
        }
        let mut rot = None;
        if t.is_bone[v] {
            t.bone_length[v] = pick_bone_length(t, v);
            rot = match h {
                Heuristic::Blender => Some([std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0]),
                _ => temperance(t, v, parent_rot, h),
            };
            if let Some(r) = rot {
                rotate_edit_bone(t, v, r);
            }
        }
        for c in t.children[v].clone() {
            visit_pretty(t, c, rot, h, depth + 1);
        }
    }
    visit_pretty(&mut t, root, None, settings.heuristic, 0);
    // calc_bone_matrices
    fn visit_mats(t: &mut VTree, v: usize, depth: usize) {
        if depth > t.n + 1 {
            return;
        }
        if t.is_bone[v] {
            let (pb, pe) = match t.parent[v] {
                Some(p) if t.is_bone[p] => (t.bind_arma[p], t.eb_arma[p]),
                _ => (M4_IDENT, M4_IDENT),
            };
            t.bind_arma[v] = py_mul_m4(&pb, &py_loc_quat(t.bind_t[v], t.bind_r[v]));
            t.eb_arma[v] = py_mul_m4(&pe, &py_loc_quat(t.eb_t[v], t.eb_r[v]));
        }
        for c in t.children[v].clone() {
            visit_mats(t, c, depth + 1);
        }
    }
    visit_mats(&mut t, root, 0);
    t
}

/// Blender ID-like unique name (63 bytes, ".001" suffixes).
pub fn unique_name(used: &[String], want: &str) -> String {
    let mut stem: String = want.to_string();
    while stem.len() > 63 {
        stem.pop();
    }
    if !used.iter().any(|u| u == &stem) {
        return stem;
    }
    let mut k = 1;
    loop {
        let mut s = stem.clone();
        let suffix = format!(".{k:03}");
        while s.len() + suffix.len() > 63 {
            s.pop();
        }
        let name = format!("{s}{suffix}");
        if !used.iter().any(|u| u == &name) {
            return name;
        }
        k += 1;
    }
}

/// The bones of armature `arma` in the importer order (`create_bones`: depth first from the
/// armature children, only bone chains).
pub fn arma_bone_ids(t: &VTree, arma: usize) -> Vec<usize> {
    let mut out = Vec::new();
    fn visit(t: &VTree, v: usize, out: &mut Vec<usize>, depth: usize) {
        if depth > t.n + 1 || !t.is_bone[v] {
            return;
        }
        out.push(v);
        for &c in &t.children[v] {
            visit(t, c, out, depth + 1);
        }
    }
    for &c in &t.children[arma] {
        visit(t, c, &mut out, 0);
    }
    out
}

/// The armature object scale (`max(blender_arma.scale)` in `create_bones`).
fn arma_scale(t: &VTree, arma: usize) -> V3 {
    if t.is_root(arma) { [1.0; 3] } else { t.trs(arma).2 }
}

/// `create_bones` of the importer for armature `arma` of the tree: the armature (rest) and the
/// pose channels that give the node TRS of the file.
pub fn import_armature(scene: &Scene, t: &VTree, arma: usize, settings: &ImportSettings) -> (Armature, PoseValues) {
    let ids = arma_bone_ids(t, arma);
    let nodes = scene.nodes();
    let sc = arma_scale(t, arma);
    let max_scale = sc[0].max(sc[1]).max(sc[2]);
    let mut names: Vec<String> = Vec::new();
    let mut edit: Vec<EditBone> = Vec::with_capacity(ids.len());
    for &id in &ids {
        let base = nodes[id].get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| format!("Node_{id}"));
        let name = unique_name(&names, &base);
        names.push(name.clone());
        let mut eb = EditBone::new(&name);
        let m = &t.eb_arma[id];
        eb.head = py_mul_m4_v3(m, [0.0, 0.0, 0.0]);
        eb.tail = py_mul_m4_v3(m, [0.0, 1.0, 0.0]);
        let len = if settings.heuristic == Heuristic::Blender { t.bone_length[id] / max_scale as f64 } else { t.bone_length[id] };
        eb.set_length(len as f32);
        let z = py_mul_m4_v3(m, [0.0, 0.0, 1.0]);
        eb.align_roll(py_normalized(sub3(z, eb.head)));
        edit.push(eb);
    }
    for (k, &id) in ids.iter().enumerate() {
        if let Some(p) = t.parent[id] {
            if t.is_bone[p] {
                edit[k].parent = ids.iter().position(|&x| x == p);
            }
        }
    }
    let rest = armature_from_edit(&mut edit);
    let mut bones = Vec::with_capacity(rest.len());
    let mut maps = Vec::with_capacity(rest.len());
    let mut pose = PoseValues::default();
    for rb in &rest {
        let id = ids[rb.edit];
        let eb = &edit[rb.edit];
        bones.push(Bone {
            name: eb.name.clone(),
            parent: rb.parent,
            node: id,
            head: rb.arm_head,
            tail: rb.arm_tail,
            roll: rb.arm_roll,
            use_connect: rb.use_connect,
            use_deform: rb.use_deform,
            matrix_local: rb.arm_mat,
            length: rb.length,
            use_inherit_rotation: true,
            use_local_location: true,
            inherit_scale: InheritScale::Full,
        });
        let map = NodeMap { edit_t: t.eb_t[id], edit_r: t.eb_r[id], rot_before: t.rot_before[id], rot_after: t.rot_after[id], rotation_mode: 0 };
        let (tt, rr, ss) = t.trs(id);
        pose.bones.push(map.trs_to_pose(tt, rr, ss));
        maps.push(map);
    }
    let name = if t.is_root(arma) {
        t.arma_name[arma].clone()
    } else {
        nodes[arma].get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| t.arma_name[arma].clone())
    };
    let arm = Armature { name, node: if t.is_root(arma) { usize::MAX } else { arma }, bones, maps };
    (arm, pose)
}

impl NodeMap {
    /// Pose channel values of a node TRS (Blender space, before the importer rotations):
    /// `node.py` `create_bones` (location = er^-1 (t - et), rotation = er^-1 r, scale = s), with
    /// t, r, s from `vnode.trs()`.
    pub fn trs_to_pose(&self, t: V3, r: Q4, s: V3) -> BonePose {
        let erc = conj_qt(self.edit_r);
        let location = mul_qt_v3(erc, sub3(t, self.edit_t));
        let q = mul_qt(erc, r);
        let rotation = match self.rotation_mode {
            0 => ObRot::Quat(q),
            -1 => {
                let qn = normalize_qt(q);
                let ha = qn[0].clamp(-1.0, 1.0).acos();
                let si = ha.sin();
                let axis = if si.abs() < 1e-30 { [0.0, 1.0, 0.0] } else { [qn[1] / si, qn[2] / si, qn[3] / si] };
                ObRot::AxisAngle(axis, ha * 2.0)
            }
            order => ObRot::Euler(crate::bmath::mat3_normalized_to_compatible_eulo([0.0; 3], order, &quat_to_mat3(normalize_qt(q))), order),
        };
        BonePose { location, rotation, scale: s }
    }

    /// The node TRS (as `vnode.trs()` would give it) of pose channel values.
    pub fn pose_to_final_trs(&self, p: &BonePose) -> (V3, Q4, V3) {
        let q = match p.rotation {
            ObRot::Quat(q) => q,
            ObRot::Euler(e, order) => crate::bmath::eulo_to_quat(e, order),
            ObRot::AxisAngle(axis, angle) => {
                let (n, l) = normalize3(axis);
                if l == 0.0 {
                    QT_IDENT
                } else {
                    let phi = 0.5 * angle;
                    let si = phi.sin();
                    [phi.cos(), n[0] * si, n[1] * si, n[2] * si]
                }
            }
        };
        let t = add3(self.edit_t, mul_qt_v3(self.edit_r, p.location));
        let r = mul_qt(self.edit_r, q);
        (t, r, p.scale)
    }

    /// The base node TRS (the glTF node values in Blender space) of pose channel values: the
    /// inverse of `vnode.trs()`.
    pub fn pose_to_node_trs(&self, p: &BonePose) -> (V3, Q4, V3) {
        let (t, r, s) = self.pose_to_final_trs(p);
        let rai = conj_qt(self.rot_after);
        let rbi = conj_qt(self.rot_before);
        let bt = mul_qt_v3(rai, t);
        let br = mul_qt(mul_qt(rai, r), rbi);
        // scale_rot_swap_matrix is a permutation: apply its transpose.
        let m = nearby_signed_perm_matrix(self.rot_before);
        let mut bs = [0f32; 3];
        for (j, o) in bs.iter_mut().enumerate() {
            let mut acc = 0f32;
            for i in 0..3 {
                acc += m[j][i].abs() * s[i];
            }
            *o = acc;
        }
        (bt, br, bs)
    }
}

// ---------------------------------------------------------------------------------------------
// hcsmith model (extras.hcsmith_armature / extras.hcsmith_bone)
// ---------------------------------------------------------------------------------------------

fn extras<'a>(node: &'a Value, key: &str) -> Option<&'a Value> {
    node.get("extras").and_then(|e| e.get(key))
}

fn v3_of(v: Option<&Value>) -> Option<V3> {
    let a = v?.as_array()?;
    if a.len() != 3 {
        return None;
    }
    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
}

/// True when node `n` is an hcsmith armature node.
pub fn is_hcsmith_armature(scene: &Scene, n: usize) -> bool {
    scene.nodes().get(n).map(|x| extras(x, "hcsmith_armature").is_some()).unwrap_or(false)
}

/// The bone nodes of an hcsmith armature node: depth first, only nodes with `hcsmith_bone`.
pub fn hcsmith_bone_nodes(scene: &Scene, arma: usize) -> Vec<usize> {
    let nodes = scene.nodes();
    let kids = |n: usize| -> Vec<usize> { nodes[n].get("children").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).filter(|&x| x < nodes.len()).collect()).unwrap_or_default() };
    let mut out = Vec::new();
    fn visit(n: usize, kids: &dyn Fn(usize) -> Vec<usize>, nodes: &[Value], out: &mut Vec<usize>, depth: usize) {
        if depth > nodes.len() || extras(&nodes[n], "hcsmith_bone").is_none() {
            return;
        }
        out.push(n);
        for c in kids(n) {
            visit(c, kids, nodes, out, depth + 1);
        }
    }
    for c in kids(arma) {
        visit(c, &kids, nodes, &mut out, 0);
    }
    out
}

/// Read an hcsmith armature: the rest from `hcsmith_bone` (head, tail, roll) or from the node TRS,
/// and the pose from the node TRS.
pub fn read_hcsmith_armature(scene: &Scene, arma: usize) -> (Armature, PoseValues) {
    let nodes = scene.nodes();
    let ids = hcsmith_bone_nodes(scene, arma);
    let parents = scene.parents();
    let mut edit: Vec<EditBone> = Vec::with_capacity(ids.len());
    let mut names: Vec<String> = Vec::new();
    let mut node_arm: Vec<M4> = Vec::with_capacity(ids.len());
    let mut modes = Vec::with_capacity(ids.len());
    for (k, &id) in ids.iter().enumerate() {
        let ex = extras(&nodes[id], "hcsmith_bone").cloned().unwrap_or(Value::Null);
        let base = nodes[id].get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| format!("Node_{id}"));
        let name = unique_name(&names, &base);
        names.push(name.clone());
        let parent = parents[id].and_then(|p| ids.iter().position(|&x| x == p));
        let local = node_local_blender(&nodes[id]);
        let arm_m = match parent {
            Some(p) => mul_m4(&node_arm[p], &local),
            None => local,
        };
        node_arm.push(arm_m);
        let mut eb = EditBone::new(&name);
        eb.parent = parent;
        match (v3_of(ex.get("head")), v3_of(ex.get("tail"))) {
            (Some(h), Some(tl)) => {
                eb.head = h;
                eb.tail = tl;
                eb.roll = ex.get("roll").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            }
            _ => {
                let len = ex.get("length").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let m3 = m3_from_m4(&arm_m);
                let (y, roll) = super::bone::mat3_to_vec_roll(&normalize_m3(&m3));
                eb.head = [arm_m[3][0], arm_m[3][1], arm_m[3][2]];
                eb.tail = madd3(eb.head, normalize3(y).0, len);
                eb.roll = roll;
            }
        }
        eb.use_connect = ex.get("use_connect").and_then(|v| v.as_bool()).unwrap_or(false);
        eb.use_deform = ex.get("use_deform").and_then(|v| v.as_bool()).unwrap_or(true);
        eb.use_inherit_rotation = ex.get("use_inherit_rotation").and_then(|v| v.as_bool()).unwrap_or(true);
        eb.use_local_location = ex.get("use_local_location").and_then(|v| v.as_bool()).unwrap_or(true);
        eb.inherit_scale = ex.get("inherit_scale").and_then(|v| v.as_str()).and_then(InheritScale::from_name).unwrap_or_default();
        modes.push(ex.get("rotation_mode").and_then(|v| v.as_str()).and_then(crate::bmath::rotmode_from_name).unwrap_or(0));
        let _ = k;
        edit.push(eb);
    }
    let rest = armature_from_edit(&mut edit);
    let mut bones = Vec::new();
    let mut maps = Vec::new();
    let mut pose = PoseValues::default();
    for rb in &rest {
        let id = ids[rb.edit];
        let eb = &edit[rb.edit];
        bones.push(Bone {
            name: eb.name.clone(),
            parent: rb.parent,
            node: id,
            head: rb.arm_head,
            tail: rb.arm_tail,
            roll: rb.arm_roll,
            use_connect: rb.use_connect,
            use_deform: rb.use_deform,
            matrix_local: rb.arm_mat,
            length: rb.length,
            use_inherit_rotation: rb.use_inherit_rotation,
            use_local_location: rb.use_local_location,
            inherit_scale: rb.inherit_scale,
        });
        // The node TRS is offset * channel: edit TRS = the offset (or arm_mat for a root).
        let offs = match rb.parent {
            Some(p) => super::bone::offset_matrix(&rb.bone_mat, rb.head, rest[p].length),
            None => rb.arm_mat,
        };
        let (et, er, _) = mat4_to_loc_quat_size(&offs);
        let map = NodeMap { edit_t: et, edit_r: er, rot_before: QT_IDENT, rot_after: QT_IDENT, rotation_mode: modes[rb.edit] };
        let (t, r, s) = node_trs_blender(&nodes[id]);
        pose.bones.push(map.trs_to_pose(t, r, s));
        maps.push(map);
    }
    let name = nodes[arma].get("name").and_then(|v| v.as_str()).unwrap_or("Armature").to_string();
    (Armature { name, node: arma, bones, maps }, pose)
}

// ---------------------------------------------------------------------------------------------
// Scene level
// ---------------------------------------------------------------------------------------------

/// The armature (`VTree` armature index or hcsmith node) that node `n` belongs to: `n` is the
/// armature node, a bone, or a mesh with a skin.
pub fn find_arma(scene: &Scene, t: &VTree, n: usize) -> Option<usize> {
    let nodes = scene.nodes();
    // hcsmith model first.
    let parents = scene.parents();
    let mut c = Some(n);
    let mut guard = 0;
    while let Some(x) = c {
        if x >= nodes.len() {
            break;
        }
        if is_hcsmith_armature(scene, x) {
            return Some(x);
        }
        if extras(&nodes[x], "hcsmith_bone").is_none() {
            break;
        }
        c = parents[x];
        guard += 1;
        if guard > nodes.len() {
            break;
        }
    }
    if n == t.n || t.is_arma.get(n).copied().unwrap_or(false) {
        return Some(n);
    }
    if t.is_bone.get(n).copied().unwrap_or(false) {
        return t.bone_arma[n];
    }
    let skin = nodes.get(n)?.get("skin")?.as_u64()? as usize;
    let s = scene.skins().get(skin)?;
    let j0 = *skin_joints(s, nodes.len()).first()?;
    t.bone_arma[j0]
}

/// All armatures of the scene, in node order (the dummy root last): (armature id, name). The
/// armature id is a node index, or `usize::MAX` for the importer dummy root.
pub fn list_armatures(scene: &Scene) -> Vec<usize> {
    let t = compute_vtree(scene, &ImportSettings::default());
    let mut out = Vec::new();
    for n in 0..scene.nodes().len() {
        if is_hcsmith_armature(scene, n) || (t.is_arma[n] && !arma_bone_ids(&t, n).is_empty()) {
            out.push(n);
        }
    }
    if t.is_arma[t.n] && !arma_bone_ids(&t, t.n).is_empty() {
        out.push(usize::MAX);
    }
    out
}

/// `Armature::from_scene` with importer settings. `node` is the armature node, a bone node, a
/// skinned mesh node, or `usize::MAX` for the dummy root armature. Returns the armature and the
/// pose of the node TRS.
pub fn read_armature(scene: &Scene, node: usize, settings: &ImportSettings) -> Result<(Armature, PoseValues)> {
    let nn = scene.nodes().len();
    if node != usize::MAX && node >= nn {
        return Err(Error::msg(format!("node {node} does not exist")));
    }
    let t = compute_vtree(scene, settings);
    let q = if node == usize::MAX { nn } else { node };
    let arma = find_arma(scene, &t, q).ok_or_else(|| Error::msg(format!("node {} is not an armature, a bone or a skinned mesh", scene.node_name(node.min(nn.saturating_sub(1))))))?;
    if arma < nn && is_hcsmith_armature(scene, arma) {
        return Ok(read_hcsmith_armature(scene, arma));
    }
    let (arm, pose) = import_armature(scene, &t, arma, settings);
    if arm.bones.is_empty() {
        return Err(Error::msg("the armature has no bones"));
    }
    Ok((arm, pose))
}

/// The world matrix (Blender space) of the armature object: the armature node world, or the unit
/// matrix for the dummy root.
pub fn armature_world(scene: &Scene, arm: &Armature) -> M4 {
    if arm.node == usize::MAX || arm.node >= scene.nodes().len() {
        M4_IDENT
    } else {
        node_world_blender(scene, Some(arm.node))
    }
}

/// The pose of the node TRS of the scene (`pose.bones[]` values after the import).
pub fn read_pose(scene: &Scene, arm: &Armature) -> PoseValues {
    let nodes = scene.nodes();
    let mut pose = PoseValues::default();
    let hcs = arm.node != usize::MAX && arm.node < nodes.len() && is_hcsmith_armature(scene, arm.node);
    for (b, m) in arm.bones.iter().zip(&arm.maps) {
        let (tt, rr, ss) = match hcs {
            false => {
                // vnode.trs() with the base TRS of the node now.
                let (bt, br, bs) = node_trs_blender(&nodes[b.node]);
                (mul_qt_v3(m.rot_after, bt), mul_qt(mul_qt(m.rot_after, br), m.rot_before), scale_rot_swap(m.rot_before, bs))
            }
            true => node_trs_blender(&nodes[b.node]),
        };
        pose.bones.push(m.trs_to_pose(tt, rr, ss));
    }
    pose
}

/// Write a pose into the node TRS of the joints (the glTF skin then shows the pose).
pub fn write_pose(scene: &mut Scene, arm: &Armature, pose: &PoseValues) -> Result<()> {
    if pose.bones.len() != arm.bones.len() {
        return Err(Error::msg(format!("pose has {} bones, the armature has {}", pose.bones.len(), arm.bones.len())));
    }
    for ((b, m), p) in arm.bones.iter().zip(&arm.maps).zip(&pose.bones) {
        let (t, r, s) = m.pose_to_node_trs(p);
        let node = scene.array_mut("nodes").get_mut(b.node).ok_or_else(|| Error::msg("bone node does not exist"))?;
        set_node_trs_blender(node, t, r, s);
    }
    Ok(())
}

/// The `extras.hcsmith_bone` values of an edit bone (armature space head, tail and roll).
pub fn hcsmith_bone_extras(e: &EditBone, rotation_mode: &str) -> Value {
    json!({
        "head": e.head, "tail": e.tail, "roll": e.roll, "use_connect": e.use_connect, "use_deform": e.use_deform,
        "use_inherit_rotation": e.use_inherit_rotation, "use_local_location": e.use_local_location,
        "inherit_scale": e.inherit_scale.name(), "rotation_mode": rotation_mode,
    })
}

/// The node TRS (Blender space) of rest bone `k` with pose channel `p` in the hcsmith model:
/// node TRS = offset * channel (offset = `offs_bone`, or `arm_mat` for a root bone).
pub fn hcsmith_node_trs(rest: &[super::bone::RestBone], k: usize, p: &BonePose) -> (V3, Q4, V3) {
    let rb = &rest[k];
    let offs = match rb.parent {
        Some(pi) => super::bone::offset_matrix(&rb.bone_mat, rb.head, rest[pi].length),
        None => rb.arm_mat,
    };
    let (et, er, _) = mat4_to_loc_quat_size(&offs);
    let map = NodeMap { edit_t: et, edit_r: er, rot_before: QT_IDENT, rot_after: QT_IDENT, rotation_mode: 0 };
    map.pose_to_node_trs(p)
}

/// Set the node TRS of a node (Blender space values).
pub fn set_node_trs(scene: &mut Scene, node: usize, t: V3, r: Q4, s: V3) -> Result<()> {
    let n = scene.array_mut("nodes").get_mut(node).ok_or_else(|| Error::msg("node does not exist"))?;
    set_node_trs_blender(n, t, r, s);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// glTF exporter skin part (io_scene_gltf2 blender/exp: tree.py, joints.py, skins.py,
// primitive_extract.py `__get_bone_data`, primitive_attributes.py skin attributes)
// ---------------------------------------------------------------------------------------------

/// `axis_basis_change` of the exporter (`gltf_yup`).
pub const AXIS_BASIS_CHANGE: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// The exported skin of an armature: joints (bone indices, `get_all_bones` order), inverse bind
/// matrices and joint node TRS (glTF space: translation, rotation x y z w, scale).
#[derive(Clone, Debug)]
pub struct SkinExport {
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<M4>,
    pub joint_trs: Vec<(V3, [f32; 4], V3)>,
    /// Parent joint (index in `joints`) of each joint, or None (child of the armature node).
    pub joint_parent: Vec<Option<usize>>,
}

/// The joints, inverse bind matrices and joint node TRS that the Blender exporter writes with the
/// default settings (`export_rest_position_armature` true: the rest pose), or with
/// `export_def_bones` (only deform bones; a non-deform bone is skipped and its deform children
/// go to the next deform ancestor, `break_bone_hierarchy` rule for def bones).
pub fn export_skin(arm: &Armature, armature_world: &M4, def_bones: bool) -> SkinExport {
    let n = arm.bones.len();
    let keep: Vec<bool> = arm.bones.iter().map(|b| !def_bones || b.use_deform).collect();
    // The vtree parent of a kept bone: the nearest kept ancestor.
    let kept_parent = |mut k: usize| -> Option<usize> {
        while let Some(p) = arm.bones[k].parent {
            if keep[p] {
                return Some(p);
            }
            k = p;
        }
        None
    };
    // get_all_bones: depth first; `recursive_node_traverse` visits the root bones and the
    // children of each bone in `_sort_by_name` order (a stable natural sort).
    let mut order = Vec::new();
    fn visit(k: usize, arm: &Armature, keep: &[bool], kp: &dyn Fn(usize) -> Option<usize>, out: &mut Vec<usize>) {
        out.push(k);
        let mut kids: Vec<usize> = (0..arm.bones.len()).filter(|&c| keep[c] && kp(c) == Some(k)).collect();
        kids.sort_by(|&a, &b| natural_cmp(&arm.bones[a].name, &arm.bones[b].name));
        for c in kids {
            visit(c, arm, keep, kp, out);
        }
    }
    let mut roots: Vec<usize> = (0..n).filter(|&k| keep[k] && kept_parent(k).is_none()).collect();
    roots.sort_by(|&a, &b| natural_cmp(&arm.bones[a].name, &arm.bones[b].name));
    for k in roots {
        visit(k, arm, &keep, &kept_parent, &mut order);
    }
    let mw: Vec<M4> = (0..n).map(|k| py_mul_m4(&py_mul_m4(armature_world, &arm.bones[k].matrix_local), &AXIS_BASIS_CHANGE)).collect();
    let mut out = SkinExport { joints: Vec::new(), inverse_bind: Vec::new(), joint_trs: Vec::new(), joint_parent: Vec::new() };
    for &k in &order {
        let ibm = py_inverted_safe(&py_mul_m4(&AXIS_BASIS_CHANGE, &py_mul_m4(armature_world, &arm.bones[k].matrix_local)));
        let parent_mw = match kept_parent(k) {
            Some(p) => mw[p],
            None => *armature_world,
        };
        let local = py_mul_m4(&py_inverted_safe(&parent_mw), &mw[k]);
        let (t, q, s) = py_decompose(&local);
        let t = [t[0], t[2], -t[1]];
        let q = [q[0], q[1], q[3], -q[2]];
        let s = [s[0], s[2], s[1]];
        out.joints.push(k);
        out.inverse_bind.push(ibm);
        out.joint_trs.push((t, [q[1], q[2], q[3], q[0]], s));
        out.joint_parent.push(kept_parent(k).and_then(|p| order.iter().position(|&x| x == p)));
    }
    out
}

/// The key order of the exporter `_natural_sort_key`: the name splits into text and digit runs
/// (`re.split(r'(\d+)')`), the text runs compare in lower case, the digit runs as integers.
pub fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    fn chunks(s: &str) -> Vec<(bool, String)> {
        let mut out: Vec<(bool, String)> = vec![(false, String::new())];
        for ch in s.chars() {
            let d = ch.is_ascii_digit();
            if out.last().map(|x| x.0) != Some(d) {
                out.push((d, String::new()));
            }
            out.last_mut().unwrap().1.push(ch);
        }
        out.into_iter().map(|(d, t)| if d { (true, t) } else { (false, t.to_lowercase()) }).collect()
    }
    let (ca, cb) = (chunks(a), chunks(b));
    for (x, y) in ca.iter().zip(&cb) {
        let o = if x.0 && y.0 {
            let (p, q) = (x.1.trim_start_matches('0'), y.1.trim_start_matches('0'));
            p.len().cmp(&q.len()).then_with(|| p.cmp(q))
        } else {
            x.1.cmp(&y.1)
        };
        if o != Ordering::Equal {
            return o;
        }
    }
    ca.len().cmp(&cb.len())
}

/// JOINTS_0 / WEIGHTS_0 of each vertex (`__get_bone_data`, then the limit to `influences` and the
/// float32 normalization of `primitive_attributes.py`). `joint_names` is the joint name list;
/// a vertex without a joint weight gets the neutral joint index `joint_names.len()` (weight 1).
pub fn export_weights(groups: &[String], dverts: &[Vec<(u32, f32)>], joint_names: &[String], influences: usize) -> Vec<(Vec<u32>, Vec<f32>)> {
    let group_to_joint: Vec<Option<u32>> = groups.iter().map(|g| joint_names.iter().position(|j| j == g).map(|x| x as u32)).collect();
    let mut out = Vec::with_capacity(dverts.len());
    for dv in dverts {
        let mut bones: Vec<(u32, f32)> = Vec::new();
        for &(g, w) in dv {
            if w <= 0.0001 {
                continue;
            }
            if let Some(Some(j)) = group_to_joint.get(g as usize) {
                bones.push((*j, w));
            }
        }
        // Python list.sort(key=weight, reverse=True): stable, ties keep their order.
        bones.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if bones.is_empty() {
            bones.push((joint_names.len() as u32, 1.0));
        }
        let sets = bones.len().div_ceil(4).min(influences.div_ceil(4).max(1));
        let mut js = vec![0u32; sets * 4];
        let mut ws = vec![0f32; sets * 4];
        for (i, &(j, w)) in bones.iter().enumerate().take(sets * 4) {
            js[i] = j;
            ws[i] = w;
        }
        // Only the influences wanted: the last set loses its extra places.
        for i in influences.min(sets * 4)..sets * 4 {
            js[i] = 0;
            ws[i] = 0.0;
        }
        let mut total = 0f32;
        for s in 0..sets {
            let mut sum = 0f32;
            for i in 0..4 {
                sum += ws[s * 4 + i];
            }
            total = if s == 0 { sum } else { total + sum };
        }
        for w in ws.iter_mut() {
            *w /= total;
        }
        out.push((js, ws));
    }
    out
}
