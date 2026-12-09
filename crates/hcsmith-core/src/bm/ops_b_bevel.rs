//! `bmesh.ops.bevel`: a port of Blender 5.2 `bmo_bevel.cc` and `tools/bmesh_bevel.cc`
//! (`BM_mesh_bevel`). The guide `docs/ported/bevel.md` gives the arguments and the limits.
//!
//! The Blender structures live in arenas: `Bev::bvs` (one `BevVert` per beveled vertex, with its
//! `EdgeHalf` array) and `Bev::bnd` (all `BoundVert`s). An `EdgeHalf` pointer is an `Eh`
//! (BevVert index, edge index); a `BoundVert` pointer is an index into `Bev::bnd`.

use super::super::mesh::*;
use super::geom_slots;
use crate::bm::ops_a::exec;
use serde_json::{json, Value};
use std::collections::HashMap;

#[path = "ops_b_bevel_bound.rs"]
pub mod bound;
#[path = "ops_b_bevel_build.rs"]
pub mod build;
#[path = "ops_b_bevel_math.rs"]
pub mod math;
#[path = "ops_b_bevel_vmesh.rs"]
pub mod vmesh;

use math::*;

pub const BEVEL_EPSILON_D: f64 = 1e-6;
pub const BEVEL_EPSILON: f32 = 1e-6;
pub const BEVEL_EPSILON_SQ: f32 = 1e-12;
pub const BEVEL_EPSILON_BIG: f32 = 1e-4;
pub const BEVEL_EPSILON_BIG_SQ: f32 = 1e-8;
pub fn bevel_epsilon_ang() -> f32 {
    2.0f32 * (std::f32::consts::PI / 180.0)
}
pub fn bevel_small_ang() -> f32 {
    10.0f32 * (std::f32::consts::PI / 180.0)
}
pub fn bevel_small_ang_dot() -> f32 {
    1.0 - bevel_small_ang().cos()
}
pub fn bevel_epsilon_ang_dot() -> f32 {
    1.0 - bevel_epsilon_ang().cos()
}
pub const BEVEL_MAX_ADJUST_PCT: f32 = 10.0;
pub const BEVEL_MAX_AUTO_ADJUST_PCT: f32 = 300.0;
pub const BEVEL_MATCH_SPEC_WEIGHT: f64 = 0.2;
pub const BEVEL_GOOD_ANGLE: f32 = 0.1;

pub const PRO_SQUARE_R: f32 = 1e4;
pub const PRO_CIRCLE_R: f32 = 2.0;
pub const PRO_LINE_R: f32 = 1.0;
pub const PRO_SQUARE_IN_R: f32 = 0.0;

pub const AMT_OFFSET: i32 = 0;
pub const AMT_WIDTH: i32 = 1;
pub const AMT_DEPTH: i32 = 2;
pub const AMT_PERCENT: i32 = 3;
pub const AMT_ABSOLUTE: i32 = 4;
pub const PROFILE_SUPERELLIPSE: i32 = 0;
pub const PROFILE_CUSTOM: i32 = 1;
pub const FACE_STRENGTH_NONE: i32 = 0;
pub const FACE_STRENGTH_NEW: i32 = 1;
pub const FACE_STRENGTH_AFFECTED: i32 = 2;
pub const FACE_STRENGTH_ALL: i32 = 3;
pub const MITER_SHARP: i32 = 0;
pub const MITER_PATCH: i32 = 1;
pub const MITER_ARC: i32 = 2;
pub const VMESH_ADJ: i32 = 0;
pub const VMESH_CUTOFF: i32 = 1;
pub const AFFECT_VERTICES: i32 = 0;
pub const AFFECT_EDGES: i32 = 1;

/// Tool flags of `bmo_bevel.cc`.
pub const EDGE_OUT: u16 = 4;
pub const VERT_OUT: u16 = 8;

/// `STD_UV_CONNECT_LIMIT`.
pub const STD_UV_CONNECT_LIMIT: f32 = 0.0001;

/// An `EdgeHalf *`: (BevVert index, index in `BevVert::edges`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eh {
    pub bv: usize,
    pub i: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct NewVert {
    pub v: u32,
    pub co: V3,
}
impl Default for NewVert {
    fn default() -> Self {
        NewVert { v: NIL, co: [0.0; 3] }
    }
}

#[derive(Clone, Debug)]
pub struct EdgeHalf {
    pub e: u32,
    pub fprev: u32,
    pub fnext: u32,
    pub leftv: Option<usize>,
    pub rightv: Option<usize>,
    pub profile_index: i32,
    pub seg: i32,
    pub offset_l: f32,
    pub offset_r: f32,
    pub offset_l_spec: f32,
    pub offset_r_spec: f32,
    pub is_bev: bool,
    pub is_rev: bool,
    pub is_seam: bool,
    pub visited_rpo: bool,
}
impl Default for EdgeHalf {
    fn default() -> Self {
        EdgeHalf {
            e: NIL,
            fprev: NIL,
            fnext: NIL,
            leftv: None,
            rightv: None,
            profile_index: 0,
            seg: 0,
            offset_l: 0.0,
            offset_r: 0.0,
            offset_l_spec: 0.0,
            offset_r_spec: 0.0,
            is_bev: false,
            is_rev: false,
            is_seam: false,
            visited_rpo: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub super_r: f32,
    pub height: f32,
    pub start: V3,
    pub middle: V3,
    pub end: V3,
    pub plane_no: V3,
    pub plane_co: V3,
    pub proj_dir: V3,
    /// `prof_co` (empty = `nullptr`).
    pub prof_co: Vec<V3>,
    pub prof_co_2: Vec<V3>,
    pub special_params: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ProfileSpacing {
    pub xvals: Vec<f64>,
    pub yvals: Vec<f64>,
    pub xvals_2: Vec<f64>,
    pub yvals_2: Vec<f64>,
    pub seg_2: i32,
    pub fullness: f32,
}

#[derive(Clone, Debug)]
pub struct BoundVert {
    pub next: usize,
    pub prev: usize,
    pub nv: NewVert,
    pub efirst: Option<Eh>,
    pub elast: Option<Eh>,
    pub eon: Option<Eh>,
    pub ebev: Option<Eh>,
    pub index: i32,
    pub sinratio: f32,
    pub adjchain: Option<usize>,
    pub profile: Profile,
    pub any_seam: bool,
    pub visited: bool,
    pub is_arc_start: bool,
    pub is_patch_start: bool,
    pub is_profile_start: bool,
    pub seam_len: i32,
    pub sharp_len: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshKind {
    None,
    Poly,
    Adj,
    TriFan,
    Cutoff,
}

#[derive(Clone, Debug)]
pub struct VMesh {
    pub mesh: Vec<NewVert>,
    pub boundstart: Option<usize>,
    pub count: i32,
    pub seg: i32,
    pub mesh_kind: MeshKind,
}
impl Default for VMesh {
    fn default() -> Self {
        VMesh { mesh: Vec::new(), boundstart: None, count: 0, seg: 0, mesh_kind: MeshKind::None }
    }
}
impl VMesh {
    /// `mesh_vert` index.
    #[inline]
    pub fn idx(&self, i: i32, j: i32, k: i32) -> usize {
        let nj = (self.seg / 2) + 1;
        let nk = self.seg + 1;
        (i * nk * nj + j * nk + k) as usize
    }
    #[inline]
    pub fn mv(&self, i: i32, j: i32, k: i32) -> &NewVert {
        &self.mesh[self.idx(i, j, k)]
    }
    #[inline]
    pub fn mvm(&mut self, i: i32, j: i32, k: i32) -> &mut NewVert {
        let x = self.idx(i, j, k);
        &mut self.mesh[x]
    }
    /// `copy_mesh_vert`.
    pub fn copy_mesh_vert(&mut self, ito: i32, jto: i32, kto: i32, ifrom: i32, jfrom: i32, kfrom: i32) {
        let f = *self.mv(ifrom, jfrom, kfrom);
        *self.mvm(ito, jto, kto) = f;
    }
}

#[derive(Clone, Debug, Default)]
pub struct BevVert {
    pub v: u32,
    pub edgecount: i32,
    pub selcount: i32,
    pub wirecount: i32,
    pub offset: f32,
    pub any_seam: bool,
    pub visited: bool,
    pub edges: Vec<EdgeHalf>,
    pub wire_edges: Vec<u32>,
    pub vmesh: VMesh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FKind {
    None,
    Orig,
    Vert,
    Edge,
    Recon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AngleKind {
    Smaller,
    Straight,
    Larger,
}

#[derive(Clone, Copy, Debug)]
pub struct UVFace {
    pub f: u32,
    pub attached_frep: u32,
}

/// `UVVertMap`: a vertex to its buckets of loops (insert order).
#[derive(Clone, Debug, Default)]
pub struct UVVertMap {
    pub keys: Vec<u32>,
    pub map: HashMap<u32, Vec<Vec<u32>>>,
}
impl UVVertMap {
    fn add(&mut self, v: u32, b: Vec<Vec<u32>>) {
        if !self.map.contains_key(&v) {
            self.keys.push(v);
        }
        self.map.insert(v, b);
    }
    fn pop(&mut self, v: u32) {
        if self.map.remove(&v).is_some() {
            self.keys.retain(|&k| k != v);
        }
    }
}

/// `BevelParams` and the arenas.
#[derive(Debug, Default)]
pub struct Bev {
    pub bvs: Vec<BevVert>,
    pub bnd: Vec<BoundVert>,
    pub vert_hash: HashMap<u32, usize>,
    pub face_hash: Option<HashMap<u32, FKind>>,
    pub uv_face_hash: HashMap<u32, UVFace>,
    pub uv_vert_maps: Vec<UVVertMap>,
    /// The ldata layer index of each UV map (`CD_PROP_FLOAT2` layers in order).
    pub uv_layers: Vec<usize>,
    pub pro_spacing: ProfileSpacing,
    pub pro_spacing_miter: ProfileSpacing,
    pub face_component: Option<Vec<i32>>,
    pub has_math_layers: bool,
    pub offset: f32,
    pub offset_type: i32,
    pub profile_type: i32,
    pub affect_type: i32,
    pub seg: i32,
    pub profile: f32,
    pub pro_super_r: f32,
    pub use_weights: bool,
    pub bweight_offset_vert: Option<usize>,
    pub bweight_offset_edge: Option<usize>,
    pub loop_slide: bool,
    pub limit_offset: bool,
    pub offset_adjust: bool,
    pub mark_seam: bool,
    pub mark_sharp: bool,
    pub harden_normals: bool,
    pub vertex_group: i32,
    pub mat_nr: i32,
    pub face_strength_mode: i32,
    pub miter_outer: i32,
    pub miter_inner: i32,
    pub vmesh_method: i32,
    pub spread: f32,
}

#[inline]
pub fn cd_float(cd: &CustomData, layer: usize, s: u32) -> f32 {
    f32::from_bits(cd.layers[layer].get(s)[0])
}

/// `BM_face_edge_share_loop`.
pub fn face_edge_share_loop(bm: &BMesh, f: u32, e: u32) -> u32 {
    let l0 = bm.e[e].l;
    if l0 == NIL {
        return NIL;
    }
    let mut l = l0;
    loop {
        if bm.l[l].f == f {
            return l;
        }
        l = bm.l[l].radial_next;
        if l == l0 {
            return NIL;
        }
    }
}

#[inline]
pub fn co(bm: &BMesh, v: u32) -> V3 {
    bm.v[v].co
}

/// `nearly_parallel`.
pub fn nearly_parallel(d1: V3, d2: V3) -> bool {
    let ang = angle_v3v3(d1, d2);
    ang.abs() < bevel_epsilon_ang() || (ang - std::f32::consts::PI).abs() < bevel_epsilon_ang()
}
/// `nearly_parallel_normalized`.
pub fn nearly_parallel_normalized(d1: V3, d2: V3) -> bool {
    let direction_dot = dot(d1, d2);
    compare_ff(direction_dot.abs(), 1.0, bevel_epsilon_ang_dot())
}

/// `edge_edge_angle_less_than_180`.
fn edge_edge_angle_less_than_180(bm: &BMesh, e1: u32, e2: u32, f: u32) -> bool {
    let (a1, a2) = bm.edge_verts(e1);
    let (b1, b2) = bm.edge_verts(e2);
    let (v, v1, v2) = if a1 == b1 {
        (a1, a2, b2)
    } else if a1 == b2 {
        (a1, a2, b1)
    } else if a2 == b1 {
        (a2, a1, b2)
    } else if a2 == b2 {
        (a2, a1, b1)
    } else {
        return false;
    };
    let dir1 = sub(co(bm, v1), co(bm, v));
    let dir2 = sub(co(bm, v2), co(bm, v));
    dot(cross(dir1, dir2), bm.f[f].no) > 0.0
}

/// `slide_dist` on a bare edge.
pub fn slide_dist_e(bm: &BMesh, e: u32, v: u32, d: f32) -> V3 {
    let (dir, len) = normalize_len(sub(co(bm, v), co(bm, bm.edge_other_vert(e, v))));
    let mut d = d;
    if d > len {
        d = len - (50.0 * BEVEL_EPSILON_D) as f32;
    }
    madd(co(bm, v), dir, -d)
}

/// `make_unit_square_map`.
pub fn make_unit_square_map(va: V3, vmid: V3, vb: V3) -> Option<M4> {
    let va_vmid = sub(vmid, va);
    let vb_vmid = sub(vmid, vb);
    if is_zero(va_vmid) || is_zero(vb_vmid) {
        return None;
    }
    if (angle_v3v3(va_vmid, vb_vmid) - std::f32::consts::PI).abs() <= bevel_epsilon_ang() {
        return None;
    }
    let vo = sub(va, vb_vmid);
    let vddir = normalize(cross(vb_vmid, va_vmid));
    let vd = add(vo, vddir);
    let mut m = [[0f32; 4]; 4];
    let r0 = sub(vmid, va);
    let r1 = sub(vmid, vb);
    let r2 = sub(sub(add(vmid, vd), va), vb);
    let r3 = sub(add(va, vb), vmid);
    m[0] = [r0[0], r0[1], r0[2], 0.0];
    m[1] = [r1[0], r1[1], r1[2], 0.0];
    m[2] = [r2[0], r2[1], r2[2], 0.0];
    m[3] = [r3[0], r3[1], r3[2], 1.0];
    Some(m)
}

/// `make_unit_cube_map`.
pub fn make_unit_cube_map(va: V3, vb: V3, vc: V3, vd: V3) -> M4 {
    let r0 = mul(add(sub(sub(va, vb), vc), vd), 0.5);
    let r1 = mul(add(sub(sub(vb, va), vc), vd), 0.5);
    let r2 = mul(add(sub(sub(vc, va), vb), vd), 0.5);
    let r3 = mul(sub(add(add(va, vb), vc), vd), 0.5);
    [[r0[0], r0[1], r0[2], 0.0], [r1[0], r1[1], r1[2], 0.0], [r2[0], r2[1], r2[2], 0.0], [r3[0], r3[1], r3[2], 1.0]]
}

/// `bev_ccw_test`.
pub fn bev_ccw_test(bm: &BMesh, a: u32, b: u32, f: u32) -> i32 {
    if f == NIL {
        return 0;
    }
    let la = face_edge_share_loop(bm, f, a);
    let lb = face_edge_share_loop(bm, f, b);
    if la == NIL || lb == NIL {
        return 0;
    }
    if bm.l[lb].next == la {
        1
    } else {
        -1
    }
}

/// `edges_face_connected_at_vert`.
pub fn edges_face_connected_at_vert(bm: &BMesh, bme1: u32, bme2: u32) -> bool {
    for l in bm.edge_loops(bme1) {
        if bm.l[bm.l[l].prev].e == bme2 || bm.l[bm.l[l].next].e == bme2 {
            return true;
        }
    }
    false
}

impl Bev {
    // ---- arena access ----
    #[inline]
    pub fn e(&self, h: Eh) -> &EdgeHalf {
        &self.bvs[h.bv].edges[h.i]
    }
    #[inline]
    pub fn em(&mut self, h: Eh) -> &mut EdgeHalf {
        &mut self.bvs[h.bv].edges[h.i]
    }
    #[inline]
    pub fn enext(&self, h: Eh) -> Eh {
        let n = self.bvs[h.bv].edges.len();
        Eh { bv: h.bv, i: (h.i + 1) % n }
    }
    #[inline]
    pub fn eprev(&self, h: Eh) -> Eh {
        let n = self.bvs[h.bv].edges.len();
        Eh { bv: h.bv, i: (h.i + n - 1) % n }
    }
    #[inline]
    pub fn eh(&self, bv: usize, i: usize) -> Eh {
        Eh { bv, i }
    }

    /// `flag_out_edge`.
    pub fn flag_out_edge(bm: &mut BMesh, e: u32) {
        if bm.use_toolflags {
            bm.eo_enable(e, EDGE_OUT);
        }
    }
    pub fn flag_out_vert(bm: &mut BMesh, v: u32) {
        if bm.use_toolflags {
            bm.vo_enable(v, VERT_OUT);
        }
    }
    pub fn disable_flag_out_edge(bm: &mut BMesh, e: u32) {
        if bm.use_toolflags {
            bm.eo_disable(e, EDGE_OUT);
        }
    }
    pub fn record_face_kind(&mut self, f: u32, k: FKind) {
        if let Some(h) = &mut self.face_hash {
            h.entry(f).or_insert(k);
        }
    }
    pub fn get_face_kind(&self, f: u32) -> FKind {
        self.face_hash.as_ref().and_then(|h| h.get(&f).copied()).unwrap_or(FKind::Orig)
    }

    /// `add_new_bound_vert`.
    pub fn add_new_bound_vert(&mut self, vm: &mut VMesh, co: V3) -> usize {
        let ans = self.bnd.len();
        let mut b = BoundVert {
            next: ans,
            prev: ans,
            nv: NewVert { v: NIL, co },
            efirst: None,
            elast: None,
            eon: None,
            ebev: None,
            index: 0,
            sinratio: 1.0,
            adjchain: None,
            profile: Profile { super_r: PRO_LINE_R, ..Default::default() },
            any_seam: false,
            visited: false,
            is_arc_start: false,
            is_patch_start: false,
            is_profile_start: false,
            seam_len: 0,
            sharp_len: 0,
        };
        match vm.boundstart {
            None => {
                b.index = 0;
                vm.boundstart = Some(ans);
                self.bnd.push(b);
            }
            Some(bs) => {
                let tail = self.bnd[bs].prev;
                b.index = self.bnd[tail].index + 1;
                b.prev = tail;
                b.next = bs;
                self.bnd.push(b);
                self.bnd[tail].next = ans;
                self.bnd[bs].prev = ans;
            }
        }
        vm.count += 1;
        ans
    }
    /// `add_new_bound_vert` on the vmesh of BevVert `bv`.
    pub fn add_bound_vert_bv(&mut self, bv: usize, co: V3) -> usize {
        let mut vm = std::mem::take(&mut self.bvs[bv].vmesh);
        let r = self.add_new_bound_vert(&mut vm, co);
        self.bvs[bv].vmesh = vm;
        r
    }

    /// `create_mesh_bmvert`.
    pub fn create_mesh_bmvert(bm: &mut BMesh, vm: &mut VMesh, i: i32, j: i32, k: i32, eg: u32) {
        let c = vm.mv(i, j, k).co;
        let v = bm.vert_create(c, if eg == NIL { None } else { Some(eg) }, false);
        bm.v[v].hflag &= !TAG;
        Self::flag_out_vert(bm, v);
        vm.mvm(i, j, k).v = v;
    }

    /// `find_edge_half`.
    pub fn find_edge_half(&self, bv: usize, bme: u32) -> Option<Eh> {
        self.bvs[bv].edges.iter().position(|e| e.e == bme).map(|i| Eh { bv, i })
    }
    pub fn find_bevvert(&self, v: u32) -> Option<usize> {
        self.vert_hash.get(&v).copied()
    }
    /// `find_other_end_edge_half`.
    pub fn find_other_end_edge_half(&self, bm: &BMesh, h: Eh) -> Option<(Eh, usize)> {
        let e = self.e(h);
        let (v1, v2) = bm.edge_verts(e.e);
        let bvo = self.find_bevvert(if e.is_rev { v1 } else { v2 })?;
        let eo = self.find_edge_half(bvo, e.e)?;
        Some((eo, bvo))
    }
    /// `next_bev`.
    pub fn next_bev(&self, bv: usize, from_e: Option<Eh>) -> Option<Eh> {
        let from_e = from_e.unwrap_or(Eh { bv, i: self.bvs[bv].edges.len() - 1 });
        let mut e = from_e;
        loop {
            if self.e(e).is_bev {
                return Some(e);
            }
            e = self.enext(e);
            if e == from_e {
                return None;
            }
        }
    }
    /// `count_ccw_edges_between`.
    pub fn count_ccw_edges_between(&self, e1: Eh, e2: Eh) -> i32 {
        let mut count = 0;
        let mut e = e1;
        loop {
            if e == e2 {
                break;
            }
            e = self.enext(e);
            count += 1;
            if e == e1 {
                break;
            }
        }
        count
    }

    // ---- UV maps ----
    /// `register_uv_face`.
    pub fn register_uv_face(&mut self, fnew: u32, frep: u32, frep_arr: Option<&[u32]>) -> Option<UVFace> {
        if fnew == NIL {
            return None;
        }
        let mut uf = UVFace { f: fnew, attached_frep: NIL };
        if let Some(a) = frep_arr.filter(|a| !a.is_empty() && a[0] != NIL) {
            uf.attached_frep = a[0];
        } else if frep != NIL {
            uf.attached_frep = frep;
        }
        self.uv_face_hash.insert(fnew, uf);
        Some(uf)
    }
    /// `update_uv_vert_map`.
    pub fn update_uv_vert_map(&mut self, bm: &BMesh, uv_face: Option<UVFace>, bv: u32, nv_bv_map: Option<&HashMap<u32, u32>>) {
        let uf = match uv_face {
            Some(u) if u.attached_frep != NIL => u,
            _ => return,
        };
        for mi in 0..self.uv_vert_maps.len() {
            for l in bm.face_loops(uf.f) {
                let lv = bm.l[l].v;
                if !self.uv_vert_maps[mi].map.contains_key(&lv) {
                    self.uv_vert_maps[mi].add(lv, vec![vec![l]]);
                    continue;
                }
                let orig_v = match nv_bv_map {
                    Some(m) => *m.get(&lv).expect("nv_bv_map"),
                    None => bv,
                };
                let orig_l = bm.face_vert_share_loop(uf.attached_frep, orig_v);
                let mut is_bucket_found = false;
                for l2 in bm.vert_loops(lv) {
                    if l == l2 {
                        continue;
                    }
                    let uf2 = match self.uv_face_hash.get(&bm.l[l2].f) {
                        Some(u) if u.attached_frep != NIL => *u,
                        _ => continue,
                    };
                    let orig_l2 = bm.face_vert_share_loop(uf2.attached_frep, orig_v);
                    let mut connected = false;
                    if let Some(obs) = self.uv_vert_maps[mi].map.get(&orig_v) {
                        for ob in obs {
                            if ob.contains(&orig_l) && ob.contains(&orig_l2) {
                                connected = true;
                                break;
                            }
                        }
                    }
                    if uf.attached_frep == uf2.attached_frep || connected {
                        let bs = self.uv_vert_maps[mi].map.get_mut(&lv).unwrap();
                        for b in bs.iter_mut() {
                            if b.contains(&l2) {
                                if !b.contains(&l) {
                                    b.push(l);
                                }
                                is_bucket_found = true;
                                break;
                            }
                        }
                    }
                    if is_bucket_found {
                        break;
                    }
                }
                if !is_bucket_found {
                    self.uv_vert_maps[mi].map.get_mut(&lv).unwrap().push(vec![l]);
                }
            }
        }
    }
    /// `determine_uv_vert_connectivity`.
    pub fn determine_uv_vert_connectivity(&mut self, bm: &BMesh, v: u32) {
        for i in 0..self.uv_layers.len() {
            let li = self.uv_layers[i];
            let lay = &bm.ldata.layers[li];
            let uv = |l: u32| {
                let d = lay.get(l);
                [f32::from_bits(d[0]), f32::from_bits(d[1])]
            };
            let mut buckets: Vec<Vec<u32>> = Vec::new();
            for l in bm.vert_loops(v) {
                let luv = uv(l);
                let mut found = false;
                for b in buckets.iter_mut() {
                    for &l2 in b.iter() {
                        let luv2 = uv(l2);
                        if compare_ff(luv[0], luv2[0], STD_UV_CONNECT_LIMIT) && compare_ff(luv[1], luv2[1], STD_UV_CONNECT_LIMIT) {
                            found = true;
                            break;
                        }
                    }
                    if found {
                        b.push(l);
                        break;
                    }
                }
                if !found {
                    buckets.push(vec![l]);
                }
            }
            self.uv_vert_maps[i].add(v, buckets);
        }
    }
    /// `bevel_merge_uvs`.
    pub fn bevel_merge_uvs(&self, bm: &mut BMesh) {
        for i in 0..self.uv_layers.len() {
            let li = self.uv_layers[i];
            let m = &self.uv_vert_maps[i];
            for k in &m.keys {
                for b in &m.map[k] {
                    let n = b.len();
                    if n <= 1 {
                        continue;
                    }
                    let mut uv = [0f32; 2];
                    for &l in b {
                        let d = bm.ldata.layers[li].get(l);
                        uv[0] += f32::from_bits(d[0]);
                        uv[1] += f32::from_bits(d[1]);
                    }
                    let f = 1.0 / n as f32;
                    uv = [uv[0] * f, uv[1] * f];
                    for &l in b {
                        bm.ldata.layers[li].set(l, &[uv[0].to_bits(), uv[1].to_bits()]);
                    }
                }
            }
        }
    }
    pub fn uv_vert_map_pop(&mut self, v: u32) {
        for m in self.uv_vert_maps.iter_mut() {
            m.pop(v);
        }
    }

    /// `boundvert_rep_face`: (frep, frep2).
    pub fn boundvert_rep_face(&self, v: usize) -> (u32, u32) {
        let b = &self.bnd[v];
        let mut frep;
        let mut frep2 = NIL;
        if let Some(eb) = b.ebev {
            frep = self.e(eb).fprev;
            let ef = self.e(b.efirst.unwrap());
            if ef.fprev != frep {
                frep2 = ef.fprev;
            }
        } else if let Some(ef) = b.efirst {
            let ef = self.e(ef);
            let el = self.e(b.elast.unwrap());
            frep = ef.fprev;
            if frep != NIL {
                if el.fnext != frep {
                    frep2 = el.fnext;
                } else if ef.fnext != frep {
                    frep2 = ef.fnext;
                } else if el.fprev != frep {
                    frep2 = ef.fprev;
                }
            } else if ef.fnext != NIL {
                frep = ef.fnext;
                if el.fnext != frep {
                    frep2 = el.fnext;
                }
            } else if el.fprev != NIL {
                frep = el.fprev;
            }
        } else if let Some(pel) = self.bnd[b.prev].elast {
            frep = self.e(pel).fnext;
            if let Some(nef) = self.bnd[b.next].efirst {
                if frep != NIL {
                    frep2 = self.e(nef).fprev;
                } else {
                    frep = self.e(nef).fprev;
                }
            }
        } else {
            frep = NIL;
        }
        (frep, frep2)
    }

    /// `bev_create_ngon`.
    #[allow(clippy::too_many_arguments)]
    pub fn bev_create_ngon(
        &mut self,
        bm: &mut BMesh,
        vert_arr: &[u32],
        face_arr: Option<&[u32]>,
        facerep: u32,
        snap_edge_arr: Option<&[u32]>,
        bv: u32,
        nv_bv_map: Option<&HashMap<u32, u32>>,
        mat_nr: i32,
        do_interp: bool,
    ) -> u32 {
        let f = bm.face_create_verts(vert_arr, if facerep == NIL { None } else { Some(facerep) }, false, true);
        if f == NIL {
            return NIL;
        }
        let fa0 = face_arr.map(|a| a[0]).unwrap_or(NIL);
        if facerep != NIL || fa0 != NIL {
            bm.face_attrs_copy(if facerep != NIL { facerep } else { fa0 }, f);
            if do_interp {
                for (i, l) in bm.face_loops(f).into_iter().enumerate() {
                    let interp_f = match face_arr {
                        Some(a) => a[i],
                        None => facerep,
                    };
                    if interp_f != NIL {
                        let bme = snap_edge_arr.map(|a| a[i]).unwrap_or(NIL);
                        let lv = bm.l[l].v;
                        let save_co = bm.v[lv].co;
                        if bme != NIL {
                            let (a, b) = bm.edge_verts(bme);
                            bm.v[lv].co = closest_to_line_segment_v3(save_co, co(bm, a), co(bm, b));
                        }
                        crate::bm::ops_b::ops_b_kernel::loop_interp_from_face(bm, l, interp_f, true);
                        if bme != NIL {
                            bm.v[lv].co = save_co;
                        }
                    }
                }
            }
        }
        bm.f[f].hflag |= TAG;
        for e in bm.face_edges(f) {
            Self::flag_out_edge(bm, e);
        }
        if mat_nr >= 0 {
            bm.f[f].mat_nr = mat_nr as i16;
        }
        let uf = self.register_uv_face(f, facerep, face_arr);
        self.update_uv_vert_map(bm, uf, bv, nv_bv_map);
        f
    }

    // ---- math layers ----
    /// `math_layer_info_init`.
    pub fn math_layer_info_init(&mut self, bm: &mut BMesh) {
        self.has_math_layers = false;
        self.face_component = None;
        if !bm.ldata.layers.is_empty() && bm.ldata.layers.iter().any(|l| l.role.cd_type() == CdType::Float2) {
            self.has_math_layers = true;
        }
        if !self.has_math_layers || (self.seg % 2) == 0 {
            return;
        }
        bm.index_ensure(DIRTY_FACE);
        let ftable = bm.faces();
        let totface = ftable.len();
        let mut fc = vec![-1i32; totface];
        let mut in_stack = vec![false; totface];
        let mut stack: Vec<u32> = Vec::with_capacity(totface);
        let mut current_component = -1;
        for f in 0..totface {
            if fc[f] == -1 && !in_stack[f] {
                current_component += 1;
                stack.clear();
                stack.push(ftable[f]);
                in_stack[f] = true;
                while let Some(bmf) = stack.pop() {
                    let bi = bm.f[bmf].index as usize;
                    in_stack[bi] = false;
                    if fc[bi] != -1 {
                        continue;
                    }
                    fc[bi] = current_component;
                    for bme in bm.face_edges(bmf) {
                        for bmf_other in bm.edge_faces(bme) {
                            if bmf_other != bmf {
                                let oi = bm.f[bmf_other].index as usize;
                                if fc[oi] != -1 || in_stack[oi] {
                                    continue;
                                }
                                if contig_ldata_across_edge(bm, bme, bmf, bmf_other) {
                                    stack.push(bmf_other);
                                    in_stack[oi] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if current_component <= 0 {
            self.face_component = Some(fc);
            return;
        }
        let mut top_face_z = -1e30f32;
        let mut top_c = -1;
        let mut bot_face_z = 1e30f32;
        let mut bot_c = -1;
        for f in 0..totface {
            let cent = crate::bm::ops_b::ops_b_kernel::face_calc_center_bounds(bm, ftable[f]);
            let fz = cent[2];
            if fz > top_face_z {
                top_face_z = fz;
                top_c = fc[f];
            }
            if fz < bot_face_z {
                bot_face_z = fz;
                bot_c = fc[f];
            }
        }
        let f0 = fc[0];
        swap_face_components(&mut fc, f0, top_c);
        if bot_c != top_c {
            if bot_c == 0 {
                bot_c = top_c;
            }
            let f1 = fc[1];
            swap_face_components(&mut fc, f1, bot_c);
        }
        self.face_component = Some(fc);
    }

    /// `choose_rep_face`.
    pub fn choose_rep_face(&self, bm: &BMesh, face: &[u32]) -> u32 {
        let nfaces = face.len();
        let mut vals = vec![[0f32; 6]; nfaces];
        let mut still = vec![false; nfaces];
        let mut num_viable = 0;
        for f in 0..nfaces {
            let bmf = face[f];
            if bmf == NIL {
                continue;
            }
            still[f] = true;
            num_viable += 1;
            let idx = bm.f[bmf].index;
            vals[f][0] = match &self.face_component {
                Some(fc) => {
                    if idx >= 0 && (idx as usize) < fc.len() {
                        fc[idx as usize] as f32
                    } else {
                        0.0
                    }
                }
                None => 0.0,
            };
            vals[f][1] = if bm.f[bmf].hflag & SELECT != 0 { 0.0 } else { 1.0 };
            vals[f][2] = if bm.f[bmf].mat_nr >= 0 { bm.f[bmf].mat_nr as f32 } else { 0.0 };
            let cent = crate::bm::ops_b::ops_b_kernel::face_calc_center_bounds(bm, bmf);
            vals[f][3] = cent[2];
            vals[f][4] = cent[0];
            vals[f][5] = cent[1];
        }
        let mut best_f: i32 = -1;
        let mut vi = 0;
        while num_viable > 1 && vi < 6 {
            for f in 0..nfaces {
                if !still[f] || f as i32 == best_f {
                    continue;
                }
                if best_f == -1 {
                    best_f = f as i32;
                    continue;
                }
                let b = best_f as usize;
                if vals[f][vi] < vals[b][vi] {
                    best_f = f as i32;
                    for i in (0..f).rev() {
                        if still[i] {
                            still[i] = false;
                            num_viable -= 1;
                        }
                    }
                } else if vals[f][vi] > vals[b][vi] {
                    still[f] = false;
                    num_viable -= 1;
                }
            }
            vi += 1;
        }
        if best_f == -1 {
            best_f = 0;
        }
        face[best_f as usize]
    }

    // ---- offsets ----
    /// `slide_dist`.
    pub fn slide_dist(&self, bm: &BMesh, e: Eh, v: u32, d: f32) -> V3 {
        slide_dist_e(bm, self.e(e).e, v, d)
    }
    /// `is_outside_edge`: the closer vertex if `co` is outside.
    pub fn is_outside_edge(&self, bm: &BMesh, e: Eh, c: V3) -> Option<u32> {
        let (v1, v2) = bm.edge_verts(self.e(e).e);
        let l1 = co(bm, v1);
        let (u, lenu) = normalize_len(sub(co(bm, v2), l1));
        let h = sub(c, l1);
        let lambda = dot(u, h);
        if lambda <= -BEVEL_EPSILON_BIG * lenu {
            return Some(v1);
        }
        if lambda >= (1.0 + BEVEL_EPSILON_BIG) * lenu {
            return Some(v2);
        }
        None
    }
    /// `edges_angle_kind`.
    pub fn edges_angle_kind(&self, bm: &BMesh, e1: Eh, e2: Eh, v: u32) -> AngleKind {
        let v1 = bm.edge_other_vert(self.e(e1).e, v);
        let v2 = bm.edge_other_vert(self.e(e2).e, v);
        let dir1 = normalize(sub(co(bm, v), co(bm, v1)));
        let dir2 = normalize(sub(co(bm, v), co(bm, v2)));
        if nearly_parallel_normalized(dir1, dir2) {
            return AngleKind::Straight;
        }
        let cr = normalize(cross(dir1, dir2));
        let no = if self.e(e1).fnext != NIL {
            bm.f[self.e(e1).fnext].no
        } else if self.e(e2).fprev != NIL {
            bm.f[self.e(e2).fprev].no
        } else {
            bm.v[v].no
        };
        if dot(cr, no) < 0.0 {
            AngleKind::Larger
        } else {
            AngleKind::Smaller
        }
    }
    /// `point_between_edges`.
    pub fn point_between_edges(&self, bm: &BMesh, c: V3, v: u32, f: u32, e1: Eh, e2: Eh) -> bool {
        let v1 = bm.edge_other_vert(self.e(e1).e, v);
        let v2 = bm.edge_other_vert(self.e(e2).e, v);
        let dir1 = normalize(sub(co(bm, v), co(bm, v1)));
        let dir2 = normalize(sub(co(bm, v), co(bm, v2)));
        let dirco = normalize(sub(co(bm, v), c));
        let mut ang11 = angle_normalized_v3v3(dir1, dir2);
        let mut ang1co = angle_normalized_v3v3(dir1, dirco);
        let fno = bm.f[f].no;
        if dot(cross(dir1, dir2), fno) < 0.0 {
            ang11 = (std::f64::consts::PI * 2.0) as f32 - ang11;
        }
        if dot(cross(dir1, dirco), fno) < 0.0 {
            ang1co = (std::f64::consts::PI * 2.0) as f32 - ang1co;
        }
        ang11 - ang1co > -bevel_epsilon_ang()
    }

    /// `offset_meet_lines_percent_or_absolute`: (l1a, l1b, l2a, l2b).
    pub fn offset_meet_lines_percent_or_absolute(&self, bm: &BMesh, e1: Eh, e2: Eh, v: u32) -> (V3, V3, V3, V3) {
        let be1 = self.e(e1).e;
        let be2 = self.e(e2).e;
        let v1 = bm.edge_other_vert(be1, v);
        let v2 = bm.edge_other_vert(be2, v);
        let f1 = self.e(e1).fnext;
        let f2 = self.e(e2).fprev;
        let mut no_offsets = f1 == NIL || f2 == NIL;
        if !no_offsets {
            let e0 = bm.l[bm.face_vert_share_loop(f1, v1)].e;
            let e3 = bm.l[bm.l[bm.face_vert_share_loop(f2, v2)].prev].e;
            let e4 = bm.l[bm.l[bm.face_vert_share_loop(f1, v)].prev].e;
            let e5 = bm.l[bm.face_vert_share_loop(f2, v)].e;
            no_offsets = !edge_edge_angle_less_than_180(bm, e0, be1, f1)
                || !edge_edge_angle_less_than_180(bm, be1, e4, f1)
                || !edge_edge_angle_less_than_180(bm, be2, e3, f2)
                || !edge_edge_angle_less_than_180(bm, e5, be2, f1);
            if !no_offsets {
                let (d0, d3, d4, d5);
                if self.offset_type == AMT_ABSOLUTE {
                    d0 = self.offset;
                    d3 = self.offset;
                    d4 = self.offset;
                    d5 = self.offset;
                } else {
                    d0 = self.offset * bm.edge_calc_length(e0) / 100.0;
                    d3 = self.offset * bm.edge_calc_length(e3) / 100.0;
                    d4 = self.offset * bm.edge_calc_length(e4) / 100.0;
                    d5 = self.offset * bm.edge_calc_length(e5) / 100.0;
                }
                let (e1_wt, e2_wt) = if self.use_weights {
                    match self.bweight_offset_edge {
                        None => (0.0, 0.0),
                        Some(li) => (cd_float(&bm.edata, li, be1), cd_float(&bm.edata, li, be2)),
                    }
                } else {
                    (1.0, 1.0)
                };
                return (
                    slide_dist_e(bm, e4, v, d4 * e1_wt),
                    slide_dist_e(bm, e0, v1, d0 * e1_wt),
                    slide_dist_e(bm, e5, v, d5 * e2_wt),
                    slide_dist_e(bm, e3, v2, d3 * e2_wt),
                );
            }
        }
        (co(bm, v), co(bm, v1), co(bm, v), co(bm, v2))
    }

    /// `offset_meet`.
    #[allow(clippy::too_many_arguments)]
    pub fn offset_meet(&self, bm: &BMesh, e1: Eh, e2: Eh, v: u32, f: u32, edges_between: bool, e_in_plane: Option<Eh>) -> V3 {
        let vco = co(bm, v);
        let mut dir1 = sub(vco, co(bm, bm.edge_other_vert(self.e(e1).e, v)));
        let dir2 = sub(co(bm, bm.edge_other_vert(self.e(e2).e, v)), vco);
        let (dir1n, dir2p) = if edges_between {
            let e1next = self.enext(e1);
            let e2prev = self.eprev(e2);
            (sub(co(bm, bm.edge_other_vert(self.e(e1next).e, v)), vco), sub(vco, co(bm, bm.edge_other_vert(self.e(e2prev).e, v))))
        } else {
            ([0.0; 3], [0.0; 3])
        };
        let mut ang = angle_v3v3(dir1, dir2);
        let mut meetco;
        let (o1r, o2l) = (self.e(e1).offset_r, self.e(e2).offset_l);
        if ang < bevel_epsilon_ang() {
            let mut norm_v;
            if f != NIL {
                norm_v = bm.f[f].no;
            } else {
                let mut fcount = 0;
                norm_v = [0.0; 3];
                let mut el = e1;
                while el != e2 {
                    let fnx = self.e(el).fnext;
                    if fnx != NIL {
                        norm_v = add(norm_v, bm.f[fnx].no);
                        fcount += 1;
                    }
                    el = self.enext(el);
                }
                if fcount == 0 {
                    norm_v = bm.v[v].no;
                } else {
                    norm_v = mul(norm_v, 1.0 / fcount as f32);
                }
            }
            dir1 = add(dir1, dir2);
            let norm_perp1 = normalize(cross(dir1, norm_v));
            let mut d = o1r.max(o2l);
            d /= (ang / 2.0).cos();
            meetco = madd(vco, norm_perp1, d);
        } else if (ang - std::f32::consts::PI).abs() < bevel_epsilon_ang() {
            let d = o1r.max(o2l);
            meetco = self.slide_dist(bm, e2, v, d);
        } else {
            let (mut norm_v1, mut norm_v2);
            let mut f = f;
            if f != NIL && ang < bevel_small_ang() {
                norm_v1 = bm.f[f].no;
                norm_v2 = bm.f[f].no;
            } else if !edges_between {
                norm_v1 = normalize(cross(dir2, dir1));
                if dot(norm_v1, if f != NIL { bm.f[f].no } else { bm.v[v].no }) < 0.0 {
                    norm_v1 = neg(norm_v1);
                }
                norm_v2 = norm_v1;
            } else {
                norm_v1 = normalize(cross(dir1n, dir1));
                f = self.e(e1).fnext;
                if dot(norm_v1, if f != NIL { bm.f[f].no } else { bm.v[v].no }) < 0.0 {
                    norm_v1 = neg(norm_v1);
                }
                norm_v2 = normalize(cross(dir2, dir2p));
                f = self.e(e2).fprev;
                if dot(norm_v2, if f != NIL { bm.f[f].no } else { bm.v[v].no }) < 0.0 {
                    norm_v2 = neg(norm_v2);
                }
            }
            let norm_perp1 = normalize(cross(dir1, norm_v1));
            let norm_perp2 = normalize(cross(dir2, norm_v2));
            let (off1a, off1b, off2a, off2b);
            if self.offset_type == AMT_PERCENT || self.offset_type == AMT_ABSOLUTE {
                (off1a, off1b, off2a, off2b) = self.offset_meet_lines_percent_or_absolute(bm, e1, e2, v);
            } else {
                off1a = madd(vco, norm_perp1, o1r);
                off1b = add(off1a, dir1);
                off2a = madd(vco, norm_perp2, o2l);
                off2b = add(off2a, dir2);
            }
            let (isect_kind, m1, isect2) = isect_line_line_v3(off1a, off1b, off2a, off2b);
            meetco = m1;
            if isect_kind == 0 {
                meetco = off1a;
            } else {
                if o1r == 0.0 {
                    if let Some(cv) = self.is_outside_edge(bm, e1, meetco) {
                        meetco = co(bm, cv);
                    }
                }
                if o2l == 0.0 {
                    if let Some(cv) = self.is_outside_edge(bm, e2, meetco) {
                        meetco = co(bm, cv);
                    }
                }
                if edges_between && o1r > 0.0 && o2l > 0.0 {
                    if isect_kind == 2 {
                        meetco = mid(meetco, isect2);
                    }
                    let mut e = e1;
                    while e != e2 {
                        let fnext = self.e(e).fnext;
                        if fnext == NIL {
                            e = self.enext(e);
                            continue;
                        }
                        let plane = plane_from_point_normal_v3(vco, bm.f[fnext].no);
                        let dropco = closest_to_plane_normalized_v3(&plane, meetco);
                        if let Some(eip) = e_in_plane {
                            ang = angle_v3v3(bm.f[fnext].no, bm.f[self.e(eip).fnext].no);
                            if ang.abs() < bevel_small_ang() || (ang - std::f32::consts::PI).abs() < bevel_small_ang() {
                                e = self.enext(e);
                                continue;
                            }
                        }
                        if self.point_between_edges(bm, dropco, v, fnext, e, self.enext(e)) {
                            meetco = dropco;
                            break;
                        }
                        e = self.enext(e);
                    }
                }
            }
        }
        meetco
    }

    /// `offset_meet_edge`: (ok, meetco, angle).
    pub fn offset_meet_edge(&self, bm: &BMesh, e1: Eh, e2: Eh, v: u32) -> (bool, V3, f32) {
        let vco = co(bm, v);
        let dir1 = normalize(sub(co(bm, bm.edge_other_vert(self.e(e1).e, v)), vco));
        let dir2 = normalize(sub(co(bm, bm.edge_other_vert(self.e(e2).e, v)), vco));
        let mut ang = angle_normalized_v3v3(dir1, dir2);
        if ang.abs() < BEVEL_GOOD_ANGLE {
            return (false, [0.0; 3], 0.0);
        }
        let fno = cross(dir1, dir2);
        if dot(fno, bm.v[v].no) < 0.0 {
            ang = 2.0 * std::f32::consts::PI - ang;
            return (false, [0.0; 3], ang);
        }
        if (ang - std::f32::consts::PI).abs() < BEVEL_GOOD_ANGLE {
            return (false, [0.0; 3], ang);
        }
        let sinang = ang.sin();
        let meetco = if self.e(e1).offset_r == 0.0 {
            madd(vco, dir1, self.e(e2).offset_l / sinang)
        } else {
            madd(vco, dir2, self.e(e1).offset_r / sinang)
        };
        (true, meetco, ang)
    }
    /// `good_offset_on_edge_between`.
    pub fn good_offset_on_edge_between(&self, bm: &BMesh, e1: Eh, e2: Eh, emid: Eh, v: u32) -> bool {
        self.offset_meet_edge(bm, e1, emid, v).0 && self.offset_meet_edge(bm, emid, e2, v).0
    }
    /// `offset_on_edge_between`: (retval, meetco, sinratio if set).
    pub fn offset_on_edge_between(&self, bm: &BMesh, e1: Eh, e2: Eh, emid: Eh, v: u32) -> (bool, V3, Option<f32>) {
        let (ok1, meet1, ang1) = self.offset_meet_edge(bm, e1, emid, v);
        let (ok2, meet2, ang2) = self.offset_meet_edge(bm, emid, e2, v);
        let sr = || if ang1 == 0.0 { 1.0 } else { ang2.sin() / ang1.sin() };
        if self.offset_type == AMT_PERCENT || self.offset_type == AMT_ABSOLUTE {
            let v2 = bm.edge_other_vert(self.e(emid).e, v);
            let meetco;
            if self.offset_type == AMT_PERCENT {
                let mut wt = 1.0f32;
                if self.use_weights {
                    wt = match self.bweight_offset_edge {
                        None => 0.0,
                        Some(li) => 0.5 * (cd_float(&bm.edata, li, self.e(e1).e) + cd_float(&bm.edata, li, self.e(e2).e)),
                    };
                }
                meetco = interp(co(bm, v), co(bm, v2), wt * self.offset / 100.0);
            } else {
                let dir = normalize(sub(co(bm, v2), co(bm, v)));
                meetco = madd(co(bm, v), dir, self.offset);
            }
            return (true, meetco, Some(sr()));
        }
        if ok1 && ok2 {
            (true, mid(meet1, meet2), Some(sr()))
        } else if ok1 && !ok2 {
            (false, meet1, None)
        } else if !ok1 && ok2 {
            (false, meet2, None)
        } else {
            (false, self.slide_dist(bm, emid, v, self.e(e1).offset_r), None)
        }
    }

    /// `offset_in_plane`.
    pub fn offset_in_plane(&self, bm: &BMesh, e: Eh, plane_no: Option<V3>, left: bool) -> V3 {
        let eh = self.e(e);
        let (v1, v2) = bm.edge_verts(eh.e);
        let v = if eh.is_rev { v2 } else { v1 };
        let dir = normalize(sub(co(bm, bm.edge_other_vert(eh.e, v)), co(bm, v)));
        let no = match plane_no {
            Some(n) => n,
            None => {
                let mut no = [0.0f32; 3];
                if dir[0].abs() < dir[1].abs() {
                    no[0] = 1.0;
                } else {
                    no[1] = 1.0;
                }
                no
            }
        };
        let fdir = normalize(if left { cross(dir, no) } else { cross(no, dir) });
        madd(co(bm, v), fdir, if left { eh.offset_l } else { eh.offset_r })
    }

    /// `set_profile_params`.
    pub fn set_profile_params(&mut self, bm: &BMesh, bv: usize, bndv: usize) {
        let mut do_linear_interp = true;
        let e = self.bnd[bndv].ebev;
        let start = self.bnd[bndv].nv.co;
        let end = self.bnd[self.bnd[bndv].next].nv.co;
        let bvco = co(bm, self.bvs[bv].v);
        let mut pro = std::mem::take(&mut self.bnd[bndv].profile);
        if let Some(e) = e {
            do_linear_interp = false;
            pro.super_r = self.pro_super_r;
            let be = self.e(e).e;
            let (ev1, ev2) = bm.edge_verts(be);
            pro.proj_dir = sub(co(bm, ev1), co(bm, ev2));
            if self.e(e).is_rev {
                pro.proj_dir = neg(pro.proj_dir);
            }
            pro.proj_dir = normalize(pro.proj_dir);
            pro.middle = project_to_edge(bm, be, start, end);
            pro.start = start;
            pro.end = end;
            let mut d1 = normalize(sub(pro.middle, start));
            let mut d2 = normalize(sub(pro.middle, end));
            pro.plane_no = normalize(cross(d1, d2));
            if nearly_parallel(d1, d2) {
                pro.middle = bvco;
                let ep = self.eprev(e);
                let en = self.enext(e);
                if self.e(ep).is_bev && self.e(en).is_bev && self.bvs[bv].selcount >= 3 {
                    let (p1, p2) = bm.edge_verts(self.e(ep).e);
                    let (n1, n2) = bm.edge_verts(self.e(en).e);
                    let d3 = normalize(sub(co(bm, p1), co(bm, p2)));
                    let d4 = normalize(sub(co(bm, n1), co(bm, n2)));
                    if nearly_parallel(d3, d4) {
                        pro.middle = mid(start, end);
                        do_linear_interp = true;
                    } else {
                        let co3 = add(start, d3);
                        let co4 = add(end, d4);
                        let (k, meetco, _) = isect_line_line_v3(start, co3, end, co4);
                        if k != 0 {
                            pro.middle = meetco;
                        } else {
                            pro.middle = mid(start, end);
                            do_linear_interp = true;
                        }
                    }
                }
                pro.end = end;
                d1 = normalize(sub(pro.middle, start));
                d2 = normalize(sub(pro.middle, end));
                pro.plane_no = normalize(cross(d1, d2));
                if nearly_parallel(d1, d2) {
                    do_linear_interp = true;
                } else {
                    pro.plane_co = bvco;
                    pro.proj_dir = pro.plane_no;
                }
            }
            pro.plane_co = start;
        } else if self.bnd[bndv].is_arc_start {
            pro.start = start;
            pro.end = end;
            pro.super_r = PRO_CIRCLE_R;
            pro.plane_co = [0.0; 3];
            pro.plane_no = [0.0; 3];
            pro.proj_dir = [0.0; 3];
            do_linear_interp = false;
        } else if self.affect_type == AFFECT_VERTICES {
            pro.start = start;
            pro.middle = bvco;
            pro.end = end;
            pro.super_r = self.pro_super_r;
            pro.plane_co = [0.0; 3];
            pro.plane_no = [0.0; 3];
            pro.proj_dir = [0.0; 3];
            do_linear_interp = false;
        }
        if do_linear_interp {
            pro.super_r = PRO_LINE_R;
            pro.start = start;
            pro.end = end;
            pro.middle = mid(start, end);
            pro.plane_co = [0.0; 3];
            pro.plane_no = [0.0; 3];
            pro.proj_dir = [0.0; 3];
        }
        self.bnd[bndv].profile = pro;
    }

    /// `move_profile_plane`.
    pub fn move_profile_plane(&mut self, bndv: usize, bmvert_co: V3) {
        let pro = &mut self.bnd[bndv].profile;
        if is_zero(pro.proj_dir) {
            return;
        }
        let d1 = normalize(sub(bmvert_co, pro.start));
        let d2 = normalize(sub(bmvert_co, pro.end));
        let (no, l1) = normalize_len(cross(d1, d2));
        let (no2, l2) = normalize_len(cross(d1, pro.proj_dir));
        let (no3, l3) = normalize_len(cross(d2, pro.proj_dir));
        if l1 > BEVEL_EPSILON_BIG && l2 > BEVEL_EPSILON_BIG && l3 > BEVEL_EPSILON_BIG {
            let dot2 = dot(no, no2);
            let dot3 = dot(no, no3);
            if dot2.abs() < (1.0 - BEVEL_EPSILON_BIG) && dot3.abs() < (1.0 - BEVEL_EPSILON_BIG) {
                pro.plane_no = no;
            }
        }
        pro.special_params = true;
    }
    /// `move_weld_profile_planes`.
    pub fn move_weld_profile_planes(&mut self, bvco: V3, bndv1: usize, bndv2: usize) {
        if is_zero(self.bnd[bndv1].profile.proj_dir) || is_zero(self.bnd[bndv2].profile.proj_dir) {
            return;
        }
        let d1 = sub(bvco, self.bnd[bndv1].nv.co);
        let d2 = sub(bvco, self.bnd[bndv2].nv.co);
        let (no, l1) = normalize_len(cross(d1, d2));
        let (no2, l2) = normalize_len(cross(d1, self.bnd[bndv1].profile.proj_dir));
        let (no3, l3) = normalize_len(cross(d2, self.bnd[bndv2].profile.proj_dir));
        if l1 != 0.0 && (l2 != 0.0 || l3 != 0.0) {
            let dot1 = dot(no, no2).abs();
            let dot2 = dot(no, no3).abs();
            if (dot1 - 1.0).abs() > BEVEL_EPSILON {
                self.bnd[bndv1].profile.plane_no = no;
            }
            if (dot2 - 1.0).abs() > BEVEL_EPSILON {
                self.bnd[bndv2].profile.plane_no = no;
            }
        }
        self.bnd[bndv1].profile.special_params = true;
        self.bnd[bndv2].profile.special_params = true;
    }
}

/// `project_to_edge`.
pub fn project_to_edge(bm: &BMesh, e: u32, co_a: V3, co_b: V3) -> V3 {
    let (v1, v2) = bm.edge_verts(e);
    let (k, p, _) = isect_line_line_v3(co(bm, v1), co(bm, v2), co_a, co_b);
    if k == 0 {
        return co(bm, v1);
    }
    p
}

fn swap_face_components(fc: &mut [i32], c1: i32, c2: i32) {
    if c1 == c2 {
        return;
    }
    for x in fc.iter_mut() {
        if *x == c1 {
            *x = c2;
        } else if *x == c2 {
            *x = c1;
        }
    }
}

fn ldata_has_math(bm: &BMesh, i: usize) -> bool {
    bm.ldata.layers[i].role.cd_type().has_math()
}
fn contig_ldata_across_loops(bm: &BMesh, l1: u32, l2: u32, i: usize) -> bool {
    let lay = &bm.ldata.layers[i];
    crate::bm::walkers::cd_equals(lay.role.cd_type(), lay.get(l1), lay.get(l2))
}
/// `contig_ldata_across_edge`.
pub fn contig_ldata_across_edge(bm: &BMesh, e: u32, f1: u32, f2: u32) -> bool {
    if bm.ldata.layers.is_empty() {
        return true;
    }
    let (mut lef1, mut lef2) = match bm.edge_loop_pair(e) {
        Some(p) => p,
        None => return false,
    };
    if bm.l[lef1].f == f2 {
        std::mem::swap(&mut lef1, &mut lef2);
    }
    if bm.l[lef1].f != f1 || bm.l[lef2].f != f2 {
        return false;
    }
    if bm.l[lef1].v == bm.l[lef2].v {
        return false;
    }
    let lv1f1 = lef1;
    let lv2f1 = bm.l[lef1].next;
    let lv1f2 = bm.l[lef2].next;
    let lv2f2 = lef2;
    for i in 0..bm.ldata.layers.len() {
        if ldata_has_math(bm, i) && (!contig_ldata_across_loops(bm, lv1f1, lv1f2, i) || !contig_ldata_across_loops(bm, lv2f1, lv2f2, i)) {
            return false;
        }
    }
    true
}
/// `contig_ldata_around_vert`.
pub fn contig_ldata_around_vert(bm: &BMesh, v: u32) -> bool {
    if bm.ldata.layers.is_empty() {
        return true;
    }
    let ls = bm.vert_loops(v);
    let mut l_first = NIL;
    for l in ls {
        if l_first == NIL {
            l_first = l;
            continue;
        }
        for i in 0..bm.ldata.layers.len() {
            if ldata_has_math(bm, i) && !contig_ldata_across_loops(bm, l_first, l, i) {
                return false;
            }
        }
    }
    true
}

/// An enum slot: a name (the Python form) or the integer value.
fn arg_enum(args: &Value, key: &str, names: &[&str]) -> Result<i32, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(Value::String(s)) => names.iter().position(|n| n == s).map(|i| i as i32).ok_or_else(|| format!("bevel: {key}: unknown value {s:?} (use one of {names:?})")),
        Some(Value::Number(n)) => Ok(n.as_i64().unwrap_or(0) as i32),
        Some(x) => Err(format!("bevel: {key}: bad value {x}")),
    }
}
fn arg_i32(args: &Value, key: &str) -> i32 {
    args.get(key).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64))).unwrap_or(0) as i32
}

/// `bmo_bevel_exec`.
pub fn op_bevel(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    use super::super::{arg_bool, arg_f32};
    let offset = arg_f32(args, "offset", 0.0);
    let offset_type = arg_enum(args, "offset_type", &["OFFSET", "WIDTH", "DEPTH", "PERCENT", "ABSOLUTE"])?;
    let profile_type = arg_enum(args, "profile_type", &["SUPERELLIPSE", "CUSTOM"])?;
    let seg = arg_i32(args, "segments");
    let affect_type = arg_enum(args, "affect", &["VERTICES", "EDGES"])?;
    let profile = arg_f32(args, "profile", 0.0);
    let clamp_overlap = arg_bool(args, "clamp_overlap", false);
    let material = arg_i32(args, "material");
    let loop_slide = arg_bool(args, "loop_slide", false);
    let mark_seam = arg_bool(args, "mark_seam", false);
    let mark_sharp = arg_bool(args, "mark_sharp", false);
    let harden_normals = arg_bool(args, "harden_normals", false);
    let face_strength_mode = arg_enum(args, "face_strength_mode", &["NONE", "NEW", "AFFECTED", "ALL"])?;
    let miter_outer = arg_enum(args, "miter_outer", &["SHARP", "PATCH", "ARC"])?;
    let miter_inner = arg_enum(args, "miter_inner", &["SHARP", "PATCH", "ARC"])?;
    let spread = arg_f32(args, "spread", 0.0);
    let vmesh_method = arg_enum(args, "vmesh_method", &["ADJ", "CUTOFF"])?;
    if profile_type == PROFILE_CUSTOM && offset > 0.0 {
        return Err("bevel: profile_type CUSTOM needs a CurveProfile (custom_profile), which hcsmith does not have".into());
    }
    let geom = geom_slots(bm, args, "geom");
    exec(bm, crate::bm::ops_a::NORMALS_CALC, |bm| {
        let mut out = json!({ "faces": [], "edges": [], "verts": [] });
        if offset > 0.0 {
            crate::bm::ops_b::ops_b_kernel::hflag_disable_all(bm, true, true, true, TAG);
            for &(k, s) in &geom {
                if k == 'v' {
                    bm.v[s].hflag |= TAG;
                }
            }
            for &(k, s) in &geom {
                if k == 'e' && bm.edge_is_manifold(s) {
                    bm.e[s].hflag |= TAG;
                    let (a, b) = bm.edge_verts(s);
                    bm.v[a].hflag |= TAG;
                    bm.v[b].hflag |= TAG;
                }
            }
            let find = |cd: &CustomData, name: &str| cd.find(&Role::Attr(name.to_string(), crate::topomesh::AttrType::Float));
            let seg = seg.max(1);
            let mut bp = Bev {
                offset,
                offset_type,
                profile_type,
                affect_type,
                seg,
                profile,
                pro_super_r: -(2.0f32.ln()) / profile.sqrt().ln(),
                use_weights: false,
                bweight_offset_vert: find(&bm.vdata, "bevel_weight_vert"),
                bweight_offset_edge: find(&bm.edata, "bevel_weight_edge"),
                loop_slide,
                limit_offset: clamp_overlap,
                offset_adjust: affect_type != AFFECT_VERTICES && offset_type != AMT_PERCENT && offset_type != AMT_ABSOLUTE,
                mark_seam,
                mark_sharp,
                harden_normals,
                vertex_group: -1,
                mat_nr: material,
                face_strength_mode,
                miter_outer,
                miter_inner,
                vmesh_method,
                spread,
                ..Default::default()
            };
            bp.mesh_bevel(bm)?;
            let pick = |bm: &BMesh, kind: char| -> Vec<u32> {
                match kind {
                    'f' => bm.faces().into_iter().filter(|&f| bm.f[f].hflag & TAG != 0).collect(),
                    'e' => bm.edges().into_iter().filter(|&e| bm.e[e].hflag & TAG != 0).collect(),
                    _ => bm.verts().into_iter().filter(|&v| bm.v[v].hflag & TAG != 0).collect(),
                }
            };
            out = json!({
                "faces": super::super::out_elems("f", &pick(bm, 'f')),
                "edges": super::super::out_elems("e", &pick(bm, 'e')),
                "verts": super::super::out_elems("v", &pick(bm, 'v')),
            });
        }
        Ok(out)
    })
}

/// `_mod_bevel`: the Bevel modifier (`MOD_bevel.cc` `modify_mesh`) on a BMesh: the edge or vertex
/// selection of `limit_method` (NONE, ANGLE, WEIGHT, VGROUP), then `BM_mesh_bevel` with the
/// modifier parameters. The defaults are the DNA defaults of `BevelModifierData`.
pub fn op_mod_bevel(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    use super::super::{arg_bool, arg_f32, arg_str};
    // The modifier RNA enums have prefixes (`MITER_SHARP`, `FSTR_NONE`); the BMesh op names do not.
    let mut a = args.clone();
    for (key, prefix) in [("miter_outer", "MITER_"), ("miter_inner", "MITER_"), ("face_strength_mode", "FSTR_")] {
        if let Some(Value::String(x)) = a.get(key) {
            if let Some(rest) = x.strip_prefix(prefix) {
                let rest = rest.to_string();
                a[key] = Value::String(rest);
            }
        }
    }
    let args = &a;
    let value = arg_f32(args, "width", 0.1);
    let offset_type = arg_enum(args, "offset_type", &["OFFSET", "WIDTH", "DEPTH", "PERCENT", "ABSOLUTE"])?;
    let res = args.get("segments").map(|_| arg_i32(args, "segments")).unwrap_or(1);
    let profile = arg_f32(args, "profile", 0.5);
    let affect_type = match args.get("affect") {
        None => AFFECT_EDGES,
        Some(_) => arg_enum(args, "affect", &["VERTICES", "EDGES"])?,
    };
    let limit_method = arg_str(args, "limit_method", "ANGLE");
    let bevel_angle = arg_f32(args, "angle_limit", 30.0f32 * (std::f32::consts::PI / 180.0));
    let do_clamp = arg_bool(args, "use_clamp_overlap", true);
    let loop_slide = arg_bool(args, "loop_slide", true);
    let mark_seam = arg_bool(args, "mark_seam", false);
    let mark_sharp = arg_bool(args, "mark_sharp", false);
    let harden_normals = arg_bool(args, "harden_normals", false);
    // `std::clamp(int(bmd->mat), -1, ctx->object->totcol - 1)`: the material slots of the mesh.
    let totcol = bm.meta.materials.len() as i32;
    let mat = args.get("material").map(|_| arg_i32(args, "material")).unwrap_or(-1).max(-1).min(totcol - 1);
    let face_strength_mode = arg_enum(args, "face_strength_mode", &["NONE", "NEW", "AFFECTED", "ALL"])?;
    let miter_outer = arg_enum(args, "miter_outer", &["SHARP", "PATCH", "ARC"])?;
    let miter_inner = arg_enum(args, "miter_inner", &["SHARP", "PATCH", "ARC"])?;
    let spread = arg_f32(args, "spread", 0.1);
    let vmesh_method = arg_enum(args, "vmesh_method", &["ADJ", "CUTOFF"])?;
    let profile_type = arg_enum(args, "profile_type", &["SUPERELLIPSE", "CUSTOM"])?;
    let vertex_group = arg_str(args, "vertex_group", "");
    let invert_vgroup = arg_bool(args, "invert_vertex_group", false);
    let vert_weight_name = arg_str(args, "vertex_weight", "bevel_weight_vert").to_string();
    let edge_weight_name = arg_str(args, "edge_weight", "bevel_weight_edge").to_string();
    if profile_type == PROFILE_CUSTOM {
        return Err("_mod_bevel: profile_type CUSTOM needs a CurveProfile, which hcsmith does not have".into());
    }
    let use_weight = limit_method == "WEIGHT";
    if !["NONE", "ANGLE", "WEIGHT", "VGROUP"].contains(&limit_method) {
        return Err(format!("_mod_bevel: limit_method {limit_method:?}: use NONE, ANGLE, WEIGHT or VGROUP"));
    }
    let vgroup: i32 = if limit_method == "VGROUP" && !vertex_group.is_empty() {
        bm.meta.vertex_groups.iter().position(|n| n == vertex_group).map(|i| i as i32).unwrap_or(-1)
    } else {
        -1
    };
    // `BKE_defvert_array_find_weight_safe`.
    let vg_weight = |bm: &BMesh, v: u32| -> f32 {
        if vgroup == -1 {
            return 1.0;
        }
        match &bm.vdata.dvert {
            None => {
                if invert_vgroup {
                    1.0
                } else {
                    0.0
                }
            }
            Some(d) => {
                let w = d[v as usize].iter().find(|x| x.0 as i32 == vgroup).map(|x| x.1).unwrap_or(0.0);
                if invert_vgroup {
                    1.0 - w
                } else {
                    w
                }
            }
        }
    };
    let find = |cd: &CustomData, name: &str| cd.find(&Role::Attr(name.to_string(), crate::topomesh::AttrType::Float));
    let bw_vert = find(&bm.vdata, &vert_weight_name);
    let bw_edge = find(&bm.edata, &edge_weight_name);
    let threshold = (bevel_angle + 0.000000175f32).cos();
    if bm.totvert() == 0 {
        return Ok(json!({}));
    }
    // NORMALS_CALC: the modifier result is a new Mesh, so its normals are new.
    exec(bm, crate::bm::ops_a::NORMALS_CALC, |bm| {
        crate::bm::ops_b::ops_b_kernel::hflag_disable_all(bm, true, true, true, TAG);
        if affect_type == AFFECT_VERTICES {
            for v in bm.verts() {
                if use_weight {
                    let w = bw_vert.map(|li| cd_float(&bm.vdata, li, v)).unwrap_or(0.0);
                    if w == 0.0 {
                        continue;
                    }
                } else if vg_weight(bm, v) < 0.5 {
                    continue;
                }
                bm.v[v].hflag |= TAG;
            }
        } else if limit_method == "ANGLE" {
            for e in bm.edges() {
                if let Some((la, lb)) = bm.edge_loop_pair(e) {
                    if dot(bm.f[bm.l[la].f].no, bm.f[bm.l[lb].f].no) < threshold {
                        bm.e[e].hflag |= TAG;
                        let (a, b) = bm.edge_verts(e);
                        bm.v[a].hflag |= TAG;
                        bm.v[b].hflag |= TAG;
                    }
                }
            }
        } else {
            for e in bm.edges() {
                if bm.edge_is_manifold(e) {
                    let (a, b) = bm.edge_verts(e);
                    if use_weight {
                        let w = bw_edge.map(|li| cd_float(&bm.edata, li, e)).unwrap_or(0.0);
                        if w == 0.0 {
                            continue;
                        }
                    } else if vg_weight(bm, a) < 0.5 || vg_weight(bm, b) < 0.5 {
                        continue;
                    }
                    bm.e[e].hflag |= TAG;
                    bm.v[a].hflag |= TAG;
                    bm.v[b].hflag |= TAG;
                }
            }
        }
        let seg = res.max(1);
        let mut bp = Bev {
            offset: value,
            offset_type,
            profile_type,
            affect_type,
            seg,
            profile,
            pro_super_r: -(2.0f32.ln()) / profile.sqrt().ln(),
            use_weights: use_weight,
            bweight_offset_vert: bw_vert,
            bweight_offset_edge: bw_edge,
            loop_slide,
            limit_offset: do_clamp,
            offset_adjust: affect_type != AFFECT_VERTICES && offset_type != AMT_PERCENT && offset_type != AMT_ABSOLUTE,
            mark_seam,
            mark_sharp,
            harden_normals,
            vertex_group: vgroup,
            mat_nr: mat,
            face_strength_mode,
            miter_outer,
            miter_inner,
            vmesh_method,
            spread,
            ..Default::default()
        };
        bp.mesh_bevel(bm)?;
        crate::bm::ops_b::ops_b_kernel::hflag_disable_all(bm, true, true, true, TAG);
        Ok(json!({}))
    })
}
