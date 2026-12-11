//! The hcsmith BMesh: a port of the Blender 5.2 BMesh core (bmesh_core.cc, bmesh_structure.cc,
//! bmesh_query.cc, bmesh_mesh_convert.cc) with the element pools of `BLI_mempool` (rule
//! R-BMESH-POOL, see `mempool.rs`).
//!
//! Elements are slot ids (`u32`) in 4 pools. A slot id is stable while the element lives, like a
//! `BMVert *` in Blender. `NIL` is the null pointer. Iteration and `to_topo` (`BM_mesh_bm_to_me`)
//! go in slot order. Custom data (attributes, UV maps, colors, weights, shape keys) is stored per
//! slot in `CustomData` layers.

use super::mempool::{MpIter, Pool, PCHUNK_NO_TOOLFLAGS, PCHUNK_TOOLFLAGS};
use crate::topomesh::{normal_poly, normal_quad, normal_tri, AttrDomain, AttrType, ColorLayer, Domain, GenericAttr, ShapeKey, SkinSet, TopoMesh, UvLayer};
use serde_json::Value;

/// The null element.
pub const NIL: u32 = u32::MAX;

// BMHeader.hflag (bmesh_class.hh).
pub const SELECT: u8 = 1 << 0;
pub const HIDDEN: u8 = 1 << 1;
pub const SEAM: u8 = 1 << 2;
pub const SMOOTH: u8 = 1 << 3;
pub const TAG: u8 = 1 << 4;
pub const SELECT_UV: u8 = 1 << 5;
pub const TAG_ALT: u8 = 1 << 6;
pub const INTERNAL_TAG: u8 = 1 << 7;

// BMHeader.api_flag (bmesh_private.hh).
pub const API_FLAG_OVERLAP: u8 = 1 << 1;
pub const API_FLAG_WALK: u8 = 1 << 2;
pub const API_FLAG_JF: u8 = 1 << 3;
pub const API_FLAG_MF: u8 = 1 << 4;
/// `_FLAG_MV` (vertices; the same bit as `_FLAG_MF` in Blender).
pub const API_FLAG_MV: u8 = 1 << 4;
pub const API_FLAG_WALK_ALT: u8 = 1 << 5;

/// Depth of the BMO tool flag stack (`BMO_push`/`BMO_pop`).
pub const OFLAG_LAYERS: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct DiskLink {
    pub next: u32,
    pub prev: u32,
}
impl Default for DiskLink {
    fn default() -> Self {
        DiskLink { next: NIL, prev: NIL }
    }
}

#[derive(Clone, Debug)]
pub struct BMVert {
    pub co: [f32; 3],
    pub no: [f32; 3],
    pub e: u32,
    pub index: i32,
    pub hflag: u8,
    pub api_flag: u8,
    pub oflags: [u16; OFLAG_LAYERS],
}
impl Default for BMVert {
    fn default() -> Self {
        BMVert { co: [0.0; 3], no: [0.0; 3], e: NIL, index: -1, hflag: 0, api_flag: 0, oflags: [0; OFLAG_LAYERS] }
    }
}

#[derive(Clone, Debug)]
pub struct BMEdge {
    pub v1: u32,
    pub v2: u32,
    pub v1_disk: DiskLink,
    pub v2_disk: DiskLink,
    pub l: u32,
    pub index: i32,
    pub hflag: u8,
    pub api_flag: u8,
    pub oflags: [u16; OFLAG_LAYERS],
}
impl Default for BMEdge {
    fn default() -> Self {
        BMEdge { v1: NIL, v2: NIL, v1_disk: DiskLink::default(), v2_disk: DiskLink::default(), l: NIL, index: -1, hflag: 0, api_flag: 0, oflags: [0; OFLAG_LAYERS] }
    }
}

#[derive(Clone, Debug)]
pub struct BMLoop {
    pub v: u32,
    pub e: u32,
    pub f: u32,
    pub next: u32,
    pub prev: u32,
    pub radial_next: u32,
    pub radial_prev: u32,
    pub index: i32,
    pub hflag: u8,
    pub api_flag: u8,
}
impl Default for BMLoop {
    fn default() -> Self {
        BMLoop { v: NIL, e: NIL, f: NIL, next: NIL, prev: NIL, radial_next: NIL, radial_prev: NIL, index: -1, hflag: 0, api_flag: 0 }
    }
}

#[derive(Clone, Debug)]
pub struct BMFace {
    pub l_first: u32,
    pub len: u32,
    pub no: [f32; 3],
    pub mat_nr: i16,
    pub index: i32,
    pub hflag: u8,
    pub api_flag: u8,
    pub oflags: [u16; OFLAG_LAYERS],
}
impl Default for BMFace {
    fn default() -> Self {
        BMFace { l_first: NIL, len: 0, no: [0.0; 3], mat_nr: 0, index: -1, hflag: 0, api_flag: 0, oflags: [0; OFLAG_LAYERS] }
    }
}

/// The element kinds (`BM_VERT`, `BM_EDGE`, `BM_LOOP`, `BM_FACE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Vert,
    Edge,
    Loop,
    Face,
}

/// What a custom data layer holds in the `TopoMesh` (for `to_topo`).
#[derive(Clone, Debug, PartialEq)]
pub enum Role {
    /// A generic attribute (`Mesh.attributes`) of the layer's domain.
    Attr(String, AttrType),
    /// A UV map (corner, float2).
    Uv(String),
    /// A color attribute (point or corner, linear float4).
    Color(String),
    /// Custom normals (corner, short2 stored as i32).
    CustomNormal,
    /// The glTF NORMAL of each vertex (hcsmith import data).
    ImportNormal,
    /// A shape key (point, float3 absolute positions).
    ShapeKey(String),
    /// glTF skin set k: joints (int4) or weights (float4).
    SkinJoints(usize),
    SkinWeights(usize),
}

/// The Blender custom data type class of a layer (`LayerTypeInfo` functions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdType {
    /// `CD_PROP_FLOAT`.
    Float,
    /// `CD_PROP_INT32`.
    Int,
    /// `CD_PROP_FLOAT2` (UV maps too): interp and math.
    Float2,
    /// `CD_PROP_FLOAT3`, `CD_SHAPEKEY`.
    Float3,
    /// `CD_PROP_FLOAT4`.
    Float4,
    /// `CD_PROP_COLOR`: interp and math.
    Color,
    /// `CD_PROP_BYTE_COLOR`: interp and math (components 0..255).
    ByteColor,
    /// `CD_PROP_BOOL`.
    Bool,
    /// `CD_PROP_QUATERNION`.
    Quaternion,
    /// No `interp` function (`CD_PROP_INT8`, `CD_PROP_INT32_2D`, `CD_PROP_INT16_2D`, ...).
    NoInterp,
}

impl CdType {
    pub fn has_math(self) -> bool {
        matches!(self, CdType::Float2 | CdType::Color | CdType::ByteColor)
    }
}

/// `round_fl_to_uchar_clamp`.
pub fn round_fl_to_uchar_clamp(a: f32) -> u8 {
    let r = (a + 0.5).floor();
    if r <= 0.0 {
        0
    } else if r >= 255.0 {
        255
    } else {
        r as u8
    }
}

impl Role {
    /// The Blender layer type of this layer.
    pub fn cd_type(&self) -> CdType {
        match self {
            Role::Attr(_, t) => match t {
                AttrType::Float => CdType::Float,
                AttrType::Int => CdType::Int,
                AttrType::FloatVector => CdType::Float3,
                AttrType::FloatColor => CdType::Color,
                AttrType::ByteColor => CdType::ByteColor,
                AttrType::Bool => CdType::Bool,
                AttrType::Float2 => CdType::Float2,
                AttrType::Quaternion => CdType::Quaternion,
                AttrType::Int8 | AttrType::Int2 | AttrType::Float4x4 => CdType::NoInterp,
            },
            Role::Uv(_) => CdType::Float2,
            Role::Color(_) => CdType::Color,
            Role::CustomNormal => CdType::NoInterp,
            Role::ImportNormal | Role::ShapeKey(_) => CdType::Float3,
            Role::SkinWeights(_) => CdType::Float4,
            Role::SkinJoints(_) => CdType::NoInterp,
        }
    }
    /// Interpolation class of the components.
    fn is_float(&self) -> bool {
        match self {
            Role::Attr(_, t) => t.is_float(),
            Role::Uv(_) | Role::Color(_) | Role::ImportNormal | Role::ShapeKey(_) | Role::SkinWeights(_) => true,
            Role::CustomNormal | Role::SkinJoints(_) => false,
        }
    }
}

/// One custom data layer: `comps` u32 items for each slot (f32 bits for float data).
#[derive(Clone, Debug)]
pub struct CdLayer {
    pub role: Role,
    pub comps: usize,
    pub default: Vec<u32>,
    pub data: Vec<u32>,
}

impl CdLayer {
    pub fn new(role: Role, default: Vec<u32>) -> CdLayer {
        CdLayer { role, comps: default.len(), default, data: Vec::new() }
    }
    pub fn get(&self, s: u32) -> &[u32] {
        let c = self.comps;
        &self.data[s as usize * c..(s as usize + 1) * c]
    }
    pub fn set(&mut self, s: u32, v: &[u32]) {
        let c = self.comps;
        self.data[s as usize * c..(s as usize + 1) * c].copy_from_slice(v);
    }
    pub fn is_float(&self) -> bool {
        self.role.is_float()
    }
}

/// The custom data of one domain (`bm->vdata`, ...), per slot.
#[derive(Clone, Debug, Default)]
pub struct CustomData {
    pub layers: Vec<CdLayer>,
    /// Deform weights (`CD_MDEFORMVERT`, vertex domain only): (group, weight) per slot.
    pub dvert: Option<Vec<Vec<(u32, f32)>>>,
}

impl CustomData {
    fn ensure(&mut self, cap: usize) {
        for l in self.layers.iter_mut() {
            let n = cap * l.comps;
            if l.data.len() < n {
                l.data.resize(n, 0);
            }
        }
        if let Some(d) = &mut self.dvert {
            if d.len() < cap {
                d.resize(cap, Vec::new());
            }
        }
    }
    /// `CustomData_bmesh_set_default`.
    pub fn set_default(&mut self, s: u32) {
        for l in self.layers.iter_mut() {
            let d = l.default.clone();
            l.set(s, &d);
        }
        if let Some(d) = &mut self.dvert {
            d[s as usize].clear();
        }
    }
    /// `CustomData_bmesh_copy_block` (same layout).
    pub fn copy(&mut self, src: u32, dst: u32) {
        if src == dst {
            return;
        }
        for l in self.layers.iter_mut() {
            let c = l.comps;
            let (a, b) = (src as usize * c, dst as usize * c);
            l.data.copy_within(a..a + c, b);
        }
        if let Some(d) = &mut self.dvert {
            d[dst as usize] = d[src as usize].clone();
        }
    }
    /// `CustomData_bmesh_interp` (weights `None` = `1 / n` each). Each layer uses the `interp`
    /// function of its Blender type (`CdType`); a layer type without `interp` keeps the value
    /// that `dst` has. The result is computed before it is written, so `dst` can be a source.
    pub fn interp(&mut self, srcs: &[u32], weights: Option<&[f32]>, dst: u32) {
        let n = srcs.len();
        if n == 0 {
            return;
        }
        let w: Vec<f32> = match weights {
            Some(w) => w.to_vec(),
            None => vec![1.0 / n as f32; n],
        };
        for l in self.layers.iter_mut() {
            let c = l.comps;
            let t = l.role.cd_type();
            let get = |l: &CdLayer, s: u32, k: usize| l.data[s as usize * c + k];
            let out: Vec<u32> = match t {
                CdType::NoInterp => continue,
                CdType::Float | CdType::Float2 | CdType::Float3 | CdType::Float4 | CdType::Color => (0..c)
                    .map(|k| {
                        let mut acc = 0f32;
                        for (i, &s) in srcs.iter().enumerate() {
                            acc += f32::from_bits(get(l, s, k)) * w[i];
                        }
                        acc.to_bits()
                    })
                    .collect(),
                CdType::Int => (0..c)
                    .map(|k| {
                        // layerInterp_propInt: float sum, then round() (half away from zero).
                        let mut acc = 0f32;
                        for (i, &s) in srcs.iter().enumerate() {
                            acc += get(l, s, k) as i32 as f32 * w[i];
                        }
                        ((acc as f64).round() as i32) as u32
                    })
                    .collect(),
                CdType::ByteColor => (0..c)
                    .map(|k| {
                        // layerInterp_mloopcol: float sum, round_fl_to_uchar_clamp.
                        let mut acc = 0f32;
                        for (i, &s) in srcs.iter().enumerate() {
                            acc += get(l, s, k) as f32 * w[i];
                        }
                        round_fl_to_uchar_clamp(acc) as u32
                    })
                    .collect(),
                CdType::Bool => (0..c)
                    .map(|k| srcs.iter().enumerate().any(|(i, &s)| get(l, s, k) != 0 && w[i] > 0.0) as u32)
                    .collect(),
                CdType::Quaternion => {
                    // DefaultMixer<Quaternion>: weighted sum, then normalized (identity if zero).
                    let mut q = [0f32; 4];
                    let mut tw = 0f32;
                    for (i, &s) in srcs.iter().enumerate() {
                        for k in 0..4 {
                            q[k] += f32::from_bits(get(l, s, k)) * w[i];
                        }
                        tw += w[i];
                    }
                    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                    if tw > 0.0 && len > 0.0 {
                        q.iter().map(|x| (x / len).to_bits()).collect()
                    } else {
                        vec![1f32.to_bits(), 0, 0, 0]
                    }
                }
            };
            l.set(dst, &out);
        }
        if let Some(d) = &mut self.dvert {
            // layerInterp_mdeformvert: a list where a new group goes to the head (so the result
            // has the reverse order of the first use); zero products are skipped; each weight is
            // clamped to 1.
            let mut acc: Vec<(u32, f32)> = Vec::new();
            for (i, &s) in srcs.iter().enumerate() {
                for &(g, wt) in &d[s as usize] {
                    let x = wt * w[i];
                    if x == 0.0 {
                        continue;
                    }
                    match acc.iter_mut().find(|y| y.0 == g) {
                        Some(y) => y.1 += x,
                        None => acc.insert(0, (g, x)),
                    }
                }
            }
            for y in acc.iter_mut() {
                y.1 = y.1.min(1.0);
            }
            d[dst as usize] = acc;
        }
    }
    /// The layers that have math functions (`CustomData_layer_has_math`): float2 (UV), color,
    /// byte color.
    pub fn math_layers(&self) -> Vec<usize> {
        (0..self.layers.len()).filter(|&i| self.layers[i].role.cd_type().has_math()).collect()
    }
    pub fn find(&self, role: &Role) -> Option<usize> {
        self.layers.iter().position(|l| &l.role == role)
    }
}

/// Mesh-level data that the BMesh keeps for `to_topo` (Blender keeps it in the `Mesh`).
#[derive(Clone, Debug, Default)]
pub struct MeshMeta {
    pub name: String,
    pub materials: Vec<Option<usize>>,
    pub vertex_groups: Vec<String>,
    pub extras: Option<Value>,
    /// Generic attributes in `TopoMesh.attrs` order: (name, domain).
    pub attr_order: Vec<(String, AttrDomain)>,
    /// Color layers in `TopoMesh.color_layers` order: (name, domain, `ColorLayer.byte`).
    pub color_order: Vec<(String, Domain, bool)>,
    /// `TopoMesh.uv_active` and `uv_default` (Blender keeps them in the `Mesh`).
    pub uv_active: Option<String>,
    pub uv_default: Option<String>,
}

/// `BMesh`.
#[derive(Clone, Debug)]
pub struct BMesh {
    /// The number of `replace` calls: a Python element iterator stops when it changes.
    pub epoch: u32,
    pub v: Pool<BMVert>,
    pub e: Pool<BMEdge>,
    pub l: Pool<BMLoop>,
    pub f: Pool<BMFace>,
    pub vdata: CustomData,
    pub edata: CustomData,
    pub ldata: CustomData,
    pub pdata: CustomData,
    pub use_toolflags: bool,
    /// Current BMO tool flag layer (`bm->toolflag_index` / the operator stack depth).
    pub oflag_layer: usize,
    /// `bm->elem_index_dirty` bits: 1 vert, 2 edge, 4 loop, 8 face.
    pub index_dirty: u8,
    pub meta: MeshMeta,
}

impl Default for BMesh {
    fn default() -> Self {
        BMesh::new(true)
    }
}

pub const DIRTY_VERT: u8 = 1;
pub const DIRTY_EDGE: u8 = 2;
pub const DIRTY_LOOP: u8 = 4;
pub const DIRTY_FACE: u8 = 8;

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn len_squared_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

impl BMesh {
    /// `BM_mesh_create` (`bmesh.new(use_operators)`).
    pub fn new(use_toolflags: bool) -> BMesh {
        let p = if use_toolflags { PCHUNK_TOOLFLAGS } else { PCHUNK_NO_TOOLFLAGS };
        BMesh {
            epoch: 0,
            v: Pool::new(p[0]),
            e: Pool::new(p[1]),
            l: Pool::new(p[2]),
            f: Pool::new(p[3]),
            vdata: CustomData::default(),
            edata: CustomData::default(),
            ldata: CustomData::default(),
            pdata: CustomData::default(),
            use_toolflags,
            oflag_layer: 0,
            index_dirty: 0,
            meta: MeshMeta::default(),
        }
    }

    /// `BM_mesh_clear`: no elements and no layers; new pools.
    pub fn clear(&mut self) {
        self.replace(BMesh::new(self.use_toolflags));
    }

    /// `*self = nb`, and the slot stamps of `nb` continue those of `self` (`Pool::follow`): a Python
    /// element handle of `self` does not match an element of `nb`. Use it for each replacement of a
    /// mesh that Python can see.
    pub fn replace(&mut self, mut nb: BMesh) {
        nb.v.follow(&self.v);
        nb.e.follow(&self.e);
        nb.l.follow(&self.l);
        nb.f.follow(&self.f);
        nb.epoch = self.epoch.wrapping_add(1);
        *self = nb;
    }

    /// `replace` with a new mesh of `m` (the result of a modifier op). All element handles of
    /// Python become removed, also when the op keeps the topology (DATA_TRANSFER): the new slots do
    /// not always hold the same elements (`to_topo` packs the slots and orders edges and loops anew).
    pub fn replace_topo(&mut self, m: &TopoMesh) {
        let mut nb = BMesh::new(self.use_toolflags);
        nb.from_topo(m);
        self.replace(nb);
    }

    /// The slot stamp of slot `s` of the pool of kind `k` (`Pool::stamp`).
    pub fn stamp(&self, k: Kind, s: u32) -> u32 {
        match k {
            Kind::Vert => self.v.stamp(s),
            Kind::Edge => self.e.stamp(s),
            Kind::Loop => self.l.stamp(s),
            Kind::Face => self.f.stamp(s),
        }
    }
    /// `true` when slot `s` of the pool of kind `k` holds an element (`Pool::is_used`).
    pub fn is_used(&self, k: Kind, s: u32) -> bool {
        super::mempool::stamp_used(self.stamp(k, s))
    }
    /// The used slots of kind `k` in iteration order (a snapshot).
    pub fn slots(&self, k: Kind) -> Vec<u32> {
        match k {
            Kind::Vert => self.verts(),
            Kind::Edge => self.edges(),
            Kind::Loop => self.loops(),
            Kind::Face => self.faces(),
        }
    }

    pub fn totvert(&self) -> usize {
        self.v.len()
    }
    pub fn totedge(&self) -> usize {
        self.e.len()
    }
    pub fn totloop(&self) -> usize {
        self.l.len()
    }
    pub fn totface(&self) -> usize {
        self.f.len()
    }

    // ------------------------------------------------------------------ BMO tool flags

    /// `BMO_push`: a new tool flag layer with all flags clear.
    pub fn op_push(&mut self) {
        self.oflag_layer += 1;
        assert!(self.oflag_layer < OFLAG_LAYERS, "bmesh op stack too deep");
        let k = self.oflag_layer;
        for s in self.v.slots() {
            self.v[s].oflags[k] = 0;
        }
        for s in self.e.slots() {
            self.e[s].oflags[k] = 0;
        }
        for s in self.f.slots() {
            self.f[s].oflags[k] = 0;
        }
    }
    /// `BMO_pop`.
    pub fn op_pop(&mut self) {
        self.oflag_layer -= 1;
    }
    #[inline]
    pub fn vo_test(&self, v: u32, fl: u16) -> bool {
        self.v[v].oflags[self.oflag_layer] & fl != 0
    }
    #[inline]
    pub fn vo_enable(&mut self, v: u32, fl: u16) {
        let k = self.oflag_layer;
        self.v[v].oflags[k] |= fl;
    }
    #[inline]
    pub fn vo_disable(&mut self, v: u32, fl: u16) {
        let k = self.oflag_layer;
        self.v[v].oflags[k] &= !fl;
    }
    #[inline]
    pub fn eo_test(&self, e: u32, fl: u16) -> bool {
        self.e[e].oflags[self.oflag_layer] & fl != 0
    }
    #[inline]
    pub fn eo_enable(&mut self, e: u32, fl: u16) {
        let k = self.oflag_layer;
        self.e[e].oflags[k] |= fl;
    }
    #[inline]
    pub fn eo_disable(&mut self, e: u32, fl: u16) {
        let k = self.oflag_layer;
        self.e[e].oflags[k] &= !fl;
    }
    #[inline]
    pub fn fo_test(&self, f: u32, fl: u16) -> bool {
        self.f[f].oflags[self.oflag_layer] & fl != 0
    }
    #[inline]
    pub fn fo_enable(&mut self, f: u32, fl: u16) {
        let k = self.oflag_layer;
        self.f[f].oflags[k] |= fl;
    }
    #[inline]
    pub fn fo_disable(&mut self, f: u32, fl: u16) {
        let k = self.oflag_layer;
        self.f[f].oflags[k] &= !fl;
    }

    // ------------------------------------------------------------------ iteration

    /// Used vertex slots in iteration order (`BM_ITER_MESH(.., BM_VERTS_OF_MESH)`, a snapshot).
    pub fn verts(&self) -> Vec<u32> {
        self.v.slots()
    }
    pub fn edges(&self) -> Vec<u32> {
        self.e.slots()
    }
    pub fn faces(&self) -> Vec<u32> {
        self.f.slots()
    }
    pub fn loops(&self) -> Vec<u32> {
        self.l.slots()
    }
    /// Live iterators (`BLI_mempool_iterstep`): use `step_v` and so on.
    pub fn iter_v(&self) -> MpIter {
        self.v.iter_start()
    }
    pub fn step_v(&self, it: &mut MpIter) -> Option<u32> {
        it.step(&self.v)
    }
    pub fn iter_e(&self) -> MpIter {
        self.e.iter_start()
    }
    pub fn step_e(&self, it: &mut MpIter) -> Option<u32> {
        it.step(&self.e)
    }
    pub fn iter_f(&self) -> MpIter {
        self.f.iter_start()
    }
    pub fn step_f(&self, it: &mut MpIter) -> Option<u32> {
        it.step(&self.f)
    }

    /// Loops of a face from `l_first` (`BM_LOOPS_OF_FACE`).
    pub fn face_loops(&self, f: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.f[f].len as usize);
        let first = self.f[f].l_first;
        if first == NIL {
            return out;
        }
        let mut l = first;
        loop {
            out.push(l);
            l = self.l[l].next;
            if l == first {
                break;
            }
        }
        out
    }
    pub fn face_verts(&self, f: u32) -> Vec<u32> {
        self.face_loops(f).into_iter().map(|l| self.l[l].v).collect()
    }
    pub fn face_edges(&self, f: u32) -> Vec<u32> {
        self.face_loops(f).into_iter().map(|l| self.l[l].e).collect()
    }
    /// Edges around a vertex from `v->e` (`BM_EDGES_OF_VERT`).
    pub fn vert_edges(&self, v: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let first = self.v[v].e;
        if first == NIL {
            return out;
        }
        let mut e = first;
        loop {
            out.push(e);
            e = self.disk_edge_next(e, v);
            if e == first {
                break;
            }
        }
        out
    }
    /// Loops of an edge from `e->l` (`BM_LOOPS_OF_EDGE`).
    pub fn edge_loops(&self, e: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let first = self.e[e].l;
        if first == NIL {
            return out;
        }
        let mut l = first;
        loop {
            out.push(l);
            l = self.l[l].radial_next;
            if l == first {
                break;
            }
        }
        out
    }
    pub fn edge_faces(&self, e: u32) -> Vec<u32> {
        self.edge_loops(e).into_iter().map(|l| self.l[l].f).collect()
    }
    /// `BM_LOOPS_OF_VERT` (`bmiter__loop_of_vert_*`).
    pub fn vert_loops(&self, v: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut count = self.disk_facevert_count(v);
        if count == 0 {
            return out;
        }
        let mut l_first = self.disk_faceloop_find_first(self.v[v].e, v);
        let mut e_next = self.l[l_first].e;
        let mut l_next = l_first;
        while l_next != NIL {
            let l_curr = l_next;
            if count > 0 {
                count -= 1;
                l_next = self.radial_faceloop_find_next(l_next, v);
                if l_next == l_first {
                    e_next = self.disk_faceedge_find_next(e_next, v);
                    l_first = self.radial_faceloop_find_first(self.e[e_next].l, v);
                    l_next = l_first;
                }
            }
            if count == 0 {
                l_next = NIL;
            }
            out.push(l_curr);
        }
        out
    }
    /// `BM_FACES_OF_VERT`.
    pub fn vert_faces(&self, v: u32) -> Vec<u32> {
        self.vert_loops(v).into_iter().map(|l| self.l[l].f).collect()
    }

    // ------------------------------------------------------------------ disk and radial cycles

    #[inline]
    fn disk_link(&mut self, e: u32, v: u32) -> &mut DiskLink {
        let ed = &mut self.e[e];
        if v == ed.v2 {
            &mut ed.v2_disk
        } else {
            &mut ed.v1_disk
        }
    }
    #[inline]
    fn disk_link_ref(&self, e: u32, v: u32) -> &DiskLink {
        let ed = &self.e[e];
        if v == ed.v2 {
            &ed.v2_disk
        } else {
            &ed.v1_disk
        }
    }
    /// `BM_DISK_EDGE_NEXT`.
    #[inline]
    pub fn disk_edge_next(&self, e: u32, v: u32) -> u32 {
        self.disk_link_ref(e, v).next
    }
    #[inline]
    pub fn disk_edge_prev(&self, e: u32, v: u32) -> u32 {
        self.disk_link_ref(e, v).prev
    }
    /// `bmesh_disk_edge_append`.
    pub fn disk_edge_append(&mut self, e: u32, v: u32) {
        let ve = self.v[v].e;
        if ve == NIL {
            self.v[v].e = e;
            let dl1 = self.disk_link(e, v);
            dl1.next = e;
            dl1.prev = e;
        } else {
            let dl2_prev = self.disk_link_ref(ve, v).prev;
            {
                let dl1 = self.disk_link(e, v);
                dl1.next = ve;
                dl1.prev = dl2_prev;
            }
            self.disk_link(ve, v).prev = e;
            if dl2_prev != NIL {
                self.disk_link(dl2_prev, v).next = e;
            }
        }
    }
    /// `bmesh_disk_edge_remove`.
    pub fn disk_edge_remove(&mut self, e: u32, v: u32) {
        let DiskLink { next, prev } = *self.disk_link_ref(e, v);
        if prev != NIL {
            self.disk_link(prev, v).next = next;
        }
        if next != NIL {
            self.disk_link(next, v).prev = prev;
        }
        if self.v[v].e == e {
            self.v[v].e = if e != next { next } else { NIL };
        }
        let dl1 = self.disk_link(e, v);
        dl1.next = NIL;
        dl1.prev = NIL;
    }
    /// `bmesh_radial_loop_append`.
    pub fn radial_loop_append(&mut self, e: u32, l: u32) {
        let el = self.e[e].l;
        if el == NIL {
            self.e[e].l = l;
            self.l[l].radial_next = l;
            self.l[l].radial_prev = l;
        } else {
            let rn = self.l[el].radial_next;
            self.l[l].radial_prev = el;
            self.l[l].radial_next = rn;
            self.l[rn].radial_prev = l;
            self.l[el].radial_next = l;
            self.e[e].l = l;
        }
        self.l[l].e = e;
    }
    /// `bmesh_radial_loop_remove`.
    pub fn radial_loop_remove(&mut self, e: u32, l: u32) {
        let (rn, rp) = (self.l[l].radial_next, self.l[l].radial_prev);
        if rn != l {
            if l == self.e[e].l {
                self.e[e].l = rn;
            }
            self.l[rn].radial_prev = rp;
            self.l[rp].radial_next = rn;
        } else if l == self.e[e].l {
            self.e[e].l = NIL;
        }
        self.l[l].radial_next = NIL;
        self.l[l].radial_prev = NIL;
        self.l[l].e = NIL;
    }
    /// `bmesh_radial_loop_unlink`.
    pub fn radial_loop_unlink(&mut self, l: u32) {
        let (rn, rp) = (self.l[l].radial_next, self.l[l].radial_prev);
        if rn != l {
            self.l[rn].radial_prev = rp;
            self.l[rp].radial_next = rn;
        }
        self.l[l].radial_next = NIL;
        self.l[l].radial_prev = NIL;
        self.l[l].e = NIL;
    }
    fn radial_facevert_count(&self, l: u32, v: u32) -> usize {
        let mut c = 0;
        let mut it = l;
        loop {
            if self.l[it].v == v {
                c += 1;
            }
            it = self.l[it].radial_next;
            if it == l {
                break;
            }
        }
        c
    }
    fn radial_facevert_check(&self, l: u32, v: u32) -> bool {
        let mut it = l;
        loop {
            if self.l[it].v == v {
                return true;
            }
            it = self.l[it].radial_next;
            if it == l {
                return false;
            }
        }
    }
    /// `bmesh_disk_facevert_count`.
    pub fn disk_facevert_count(&self, v: u32) -> usize {
        let first = self.v[v].e;
        if first == NIL {
            return 0;
        }
        let mut c = 0;
        let mut e = first;
        loop {
            if self.e[e].l != NIL {
                c += self.radial_facevert_count(self.e[e].l, v);
            }
            e = self.disk_edge_next(e, v);
            if e == first {
                break;
            }
        }
        c
    }
    /// `bmesh_disk_faceloop_find_first`.
    pub fn disk_faceloop_find_first(&self, e: u32, v: u32) -> u32 {
        let mut it = e;
        loop {
            let l = self.e[it].l;
            if l != NIL {
                return if self.l[l].v == v { l } else { self.l[l].next };
            }
            it = self.disk_edge_next(it, v);
            if it == e {
                return NIL;
            }
        }
    }
    /// `bmesh_disk_faceedge_find_next`.
    pub fn disk_faceedge_find_next(&self, e: u32, v: u32) -> u32 {
        let mut f = self.disk_edge_next(e, v);
        loop {
            if self.e[f].l != NIL && self.radial_facevert_check(self.e[f].l, v) {
                return f;
            }
            f = self.disk_edge_next(f, v);
            if f == e {
                return e;
            }
        }
    }
    /// `bmesh_radial_faceloop_find_first`.
    pub fn radial_faceloop_find_first(&self, l: u32, v: u32) -> u32 {
        let mut it = l;
        loop {
            if self.l[it].v == v {
                return it;
            }
            it = self.l[it].radial_next;
            if it == l {
                return NIL;
            }
        }
    }
    /// `bmesh_radial_faceloop_find_next`.
    pub fn radial_faceloop_find_next(&self, l: u32, v: u32) -> u32 {
        let mut it = self.l[l].radial_next;
        loop {
            if self.l[it].v == v {
                return it;
            }
            it = self.l[it].radial_next;
            if it == l {
                return l;
            }
        }
    }

    // ------------------------------------------------------------------ queries

    #[inline]
    pub fn vert_in_edge(&self, e: u32, v: u32) -> bool {
        self.e[e].v1 == v || self.e[e].v2 == v
    }
    #[inline]
    pub fn edge_other_vert(&self, e: u32, v: u32) -> u32 {
        if self.e[e].v1 == v {
            self.e[e].v2
        } else {
            self.e[e].v1
        }
    }
    /// `BM_edge_exists` (bmesh_query.cc: both disk cycles at the same time).
    pub fn edge_exists(&self, a: u32, b: u32) -> u32 {
        let (ea, eb) = (self.v[a].e, self.v[b].e);
        if ea == NIL || eb == NIL {
            return NIL;
        }
        let (mut ia, mut ib) = (ea, eb);
        loop {
            if self.vert_in_edge(ia, b) {
                return ia;
            }
            if self.vert_in_edge(ib, a) {
                return ib;
            }
            ia = self.disk_edge_next(ia, a);
            if ia == ea {
                return NIL;
            }
            ib = self.disk_edge_next(ib, b);
            if ib == eb {
                return NIL;
            }
        }
    }
    /// `BM_face_exists`.
    pub fn face_exists(&self, varr: &[u32]) -> u32 {
        let len = varr.len() as u32;
        let first = self.v[varr[0]].e;
        if first == NIL {
            return NIL;
        }
        let mut e = first;
        loop {
            let el = self.e[e].l;
            if el != NIL {
                let mut lr = el;
                loop {
                    let lrd = &self.l[lr];
                    if lrd.v == varr[0] && self.f[lrd.f].len == len {
                        let mut i_walk = 2usize;
                        if self.l[lrd.next].v == varr[1] {
                            let mut lw = self.l[lrd.next].next;
                            loop {
                                if i_walk >= varr.len() || self.l[lw].v != varr[i_walk] {
                                    break;
                                }
                                lw = self.l[lw].next;
                                i_walk += 1;
                                if i_walk == varr.len() {
                                    break;
                                }
                            }
                        } else if self.l[lrd.prev].v == varr[1] {
                            let mut lw = self.l[lrd.prev].prev;
                            loop {
                                if i_walk >= varr.len() || self.l[lw].v != varr[i_walk] {
                                    break;
                                }
                                lw = self.l[lw].prev;
                                i_walk += 1;
                                if i_walk == varr.len() {
                                    break;
                                }
                            }
                        }
                        if i_walk == varr.len() {
                            return lrd.f;
                        }
                    }
                    lr = self.l[lr].radial_next;
                    if lr == el {
                        break;
                    }
                }
            }
            e = self.disk_edge_next(e, varr[0]);
            if e == first {
                break;
            }
        }
        NIL
    }
    /// `BM_face_vert_share_loop`: the loop of `f` at `v`, or NIL.
    pub fn face_vert_share_loop(&self, f: u32, v: u32) -> u32 {
        self.face_loops(f).into_iter().find(|&l| self.l[l].v == v).unwrap_or(NIL)
    }
    /// `BM_loop_is_adjacent`.
    pub fn loop_is_adjacent(&self, a: u32, b: u32) -> bool {
        self.l[a].next == b || self.l[a].prev == b
    }
    /// `BM_edge_face_count`.
    pub fn edge_face_count(&self, e: u32) -> usize {
        self.edge_loops(e).len()
    }
    /// `BM_vert_face_count` (`bmesh_disk_facevert_count`).
    pub fn vert_face_count(&self, v: u32) -> usize {
        self.disk_facevert_count(v)
    }
    pub fn vert_edge_count(&self, v: u32) -> usize {
        self.vert_edges(v).len()
    }
    /// `BM_edge_is_wire`.
    pub fn edge_is_wire(&self, e: u32) -> bool {
        self.e[e].l == NIL
    }
    /// `BM_edge_is_boundary`.
    pub fn edge_is_boundary(&self, e: u32) -> bool {
        let l = self.e[e].l;
        l != NIL && self.l[l].radial_next == l
    }
    /// `BM_edge_is_manifold`.
    pub fn edge_is_manifold(&self, e: u32) -> bool {
        let l = self.e[e].l;
        l != NIL && self.l[l].radial_next != l && self.l[self.l[l].radial_next].radial_next == l
    }
    /// `BM_vert_is_wire`.
    pub fn vert_is_wire(&self, v: u32) -> bool {
        let first = self.v[v].e;
        if first == NIL {
            return false;
        }
        self.vert_edges(v).iter().all(|&e| self.e[e].l == NIL)
    }
    /// `BM_vert_is_boundary`.
    pub fn vert_is_boundary(&self, v: u32) -> bool {
        self.vert_edges(v).iter().any(|&e| self.edge_is_boundary(e))
    }
    /// `BM_vert_is_manifold` (bmesh_query.cc).
    pub fn vert_is_manifold(&self, v: u32) -> bool {
        let e_first = self.v[v].e;
        if e_first == NIL {
            return false;
        }
        let (mut loop_num, mut boundary_num) = (0usize, 0usize);
        let mut l_first = self.e[e_first].l;
        let mut e_iter = e_first;
        loop {
            let l = self.e[e_iter].l;
            if l == NIL || l != self.l[self.l[l].radial_next].radial_next {
                return false;
            }
            if self.l[l].v == v {
                loop_num += 1;
            }
            if !self.edge_is_boundary(e_iter) {
                if self.l[self.l[l].radial_next].v == v {
                    loop_num += 1;
                }
            } else {
                l_first = l;
                boundary_num += 1;
                if boundary_num == 3 {
                    return false;
                }
            }
            e_iter = self.disk_edge_next(e_iter, v);
            if e_iter == e_first {
                break;
            }
        }
        let mut e_prev = self.l[l_first].e;
        let l_first = if self.l[l_first].v == v { l_first } else { self.l[l_first].next };
        let mut l_iter = l_first;
        let mut loop_num_region = 0usize;
        loop {
            loop_num_region += 1;
            match self.vert_step_fan_loop(l_iter, &mut e_prev) {
                Some(l) if l != l_first => l_iter = l,
                _ => break,
            }
        }
        loop_num == loop_num_region
    }
    /// `BM_vert_step_fan_loop`.
    pub fn vert_step_fan_loop(&self, l: u32, e_step: &mut u32) -> Option<u32> {
        let e_prev = *e_step;
        let e_next = if self.l[l].e == e_prev {
            self.l[self.l[l].prev].e
        } else if self.l[self.l[l].prev].e == e_prev {
            self.l[l].e
        } else {
            return None;
        };
        if self.edge_is_manifold(e_next) {
            *e_step = e_next;
            Some(self.edge_other_loop(e_next, l))
        } else {
            None
        }
    }
    /// `BM_edge_other_loop`.
    pub fn edge_other_loop(&self, e: u32, l: u32) -> u32 {
        let mut lo = if self.l[l].e == e { l } else { self.l[l].prev };
        lo = self.l[lo].radial_next;
        if self.l[lo].v == self.l[l].v {
            lo
        } else {
            self.l[lo].next
        }
    }

    // ------------------------------------------------------------------ geometry

    /// `BM_face_calc_normal`.
    pub fn face_calc_normal(&self, f: u32) -> [f32; 3] {
        let vs = self.face_verts(f);
        let p = |i: usize| self.v[vs[i]].co;
        match vs.len() {
            3 => normal_tri(p(0), p(1), p(2)),
            4 => normal_quad(p(0), p(1), p(2), p(3)),
            _ => {
                // bm_face_calc_poly_normal: Newell from (l_first->prev, l_first).
                let pts: Vec<[f32; 3]> = vs.iter().map(|&v| self.v[v].co).collect();
                normal_poly(&pts)
            }
        }
    }
    /// `BM_face_normal_update`.
    pub fn face_normal_update(&mut self, f: u32) {
        self.f[f].no = self.face_calc_normal(f);
    }
    /// `BM_face_calc_area`.
    pub fn face_calc_area(&self, f: u32) -> f32 {
        let vs = self.face_verts(f);
        let k = vs.len();
        let mut n = [0f32; 3];
        for i in 0..k {
            crate::topomesh::add_newell(&mut n, self.v[vs[i]].co, self.v[vs[(i + 1) % k]].co);
        }
        dot3(n, n).sqrt() * 0.5
    }
    /// `BM_face_calc_center_median`.
    pub fn face_calc_center_median(&self, f: u32) -> [f32; 3] {
        let vs = self.face_verts(f);
        let mut c = [0f32; 3];
        for &v in &vs {
            let q = self.v[v].co;
            c[0] += q[0];
            c[1] += q[1];
            c[2] += q[2];
        }
        let w = 1.0f32 / vs.len().max(1) as f32;
        [c[0] * w, c[1] * w, c[2] * w]
    }
    /// `BM_edge_calc_length`.
    pub fn edge_calc_length(&self, e: u32) -> f32 {
        len_squared_v3v3(self.v[self.e[e].v1].co, self.v[self.e[e].v2].co).sqrt()
    }

    // ------------------------------------------------------------------ attribute copy

    /// `BM_elem_attrs_copy` (vertex).
    pub fn vert_attrs_copy(&mut self, src: u32, dst: u32) {
        self.vdata.copy(src, dst);
        let (h, no) = (self.v[src].hflag, self.v[src].no);
        let d = &mut self.v[dst];
        d.hflag = (d.hflag & SELECT) | (h & !SELECT);
        d.no = no;
    }
    pub fn edge_attrs_copy(&mut self, src: u32, dst: u32) {
        self.edata.copy(src, dst);
        let h = self.e[src].hflag;
        let d = &mut self.e[dst];
        d.hflag = (d.hflag & SELECT) | (h & !SELECT);
    }
    pub fn face_attrs_copy(&mut self, src: u32, dst: u32) {
        self.pdata.copy(src, dst);
        let (h, no, m) = (self.f[src].hflag, self.f[src].no, self.f[src].mat_nr);
        let mask = SELECT | SELECT_UV;
        let d = &mut self.f[dst];
        d.hflag = (d.hflag & mask) | (h & !mask);
        d.no = no;
        d.mat_nr = m;
    }
    pub fn loop_attrs_copy(&mut self, src: u32, dst: u32) {
        self.ldata.copy(src, dst);
        let h = self.l[src].hflag;
        let mask = SELECT | SELECT_UV;
        let d = &mut self.l[dst];
        d.hflag = (d.hflag & mask) | (h & !mask);
    }

    // ------------------------------------------------------------------ create

    /// `BM_vert_create`. `example` copies attributes; `skip_cd` leaves the custom data unset
    /// (the caller sets it).
    pub fn vert_create(&mut self, co: [f32; 3], example: Option<u32>, skip_cd: bool) -> u32 {
        let v = self.v.alloc();
        self.vdata.ensure(self.v.capacity());
        self.v[v].co = co;
        self.index_dirty |= DIRTY_VERT;
        if !skip_cd {
            match example {
                Some(x) => self.vert_attrs_copy(x, v),
                None => {
                    self.vdata.set_default(v);
                    self.v[v].no = [0.0; 3];
                }
            }
        } else if let Some(x) = example {
            self.v[v].no = self.v[x].no;
        }
        v
    }
    /// `BM_edge_create`. `no_double`: return an edge that exists (`BM_CREATE_NO_DOUBLE`).
    pub fn edge_create(&mut self, v1: u32, v2: u32, example: Option<u32>, no_double: bool) -> u32 {
        if no_double {
            let e = self.edge_exists(v1, v2);
            if e != NIL {
                return e;
            }
        }
        let e = self.e.alloc();
        self.edata.ensure(self.e.capacity());
        {
            let ed = &mut self.e[e];
            ed.hflag = SMOOTH;
            ed.v1 = v1;
            ed.v2 = v2;
        }
        self.disk_edge_append(e, v1);
        self.disk_edge_append(e, v2);
        self.index_dirty |= DIRTY_EDGE;
        match example {
            Some(x) => self.edge_attrs_copy(x, e),
            None => self.edata.set_default(e),
        }
        e
    }
    /// `BM_edge_create` with `BM_CREATE_SKIP_CD` (the caller sets the custom data).
    pub fn edge_create_skip_cd(&mut self, v1: u32, v2: u32) -> u32 {
        let e = self.e.alloc();
        self.edata.ensure(self.e.capacity());
        {
            let ed = &mut self.e[e];
            ed.hflag = SMOOTH;
            ed.v1 = v1;
            ed.v2 = v2;
        }
        self.disk_edge_append(e, v1);
        self.disk_edge_append(e, v2);
        self.index_dirty |= DIRTY_EDGE;
        e
    }
    /// `bm_loop_create`.
    pub(crate) fn loop_create(&mut self, v: u32, e: u32, f: u32, example: Option<u32>, skip_cd: bool) -> u32 {
        let l = self.l.alloc();
        self.ldata.ensure(self.l.capacity());
        {
            let ld = &mut self.l[l];
            ld.v = v;
            ld.e = e;
            ld.f = f;
        }
        self.index_dirty |= DIRTY_LOOP;
        if !skip_cd {
            match example {
                Some(x) => self.ldata.copy(x, l),
                None => self.ldata.set_default(l),
            }
        }
        l
    }
    /// `bm_face_create__internal`.
    pub(crate) fn face_create_internal(&mut self) -> u32 {
        let f = self.f.alloc();
        self.pdata.ensure(self.f.capacity());
        self.index_dirty |= DIRTY_FACE;
        f
    }
    /// `BM_face_create`: loops in the order of `verts`; loop i uses `edges[i]`.
    pub fn face_create(&mut self, verts: &[u32], edges: &[u32], example: Option<u32>, no_double: bool) -> u32 {
        self.face_create_ex(verts, edges, example, no_double, false)
    }
    /// `BM_face_create` with the `BM_CREATE_SKIP_CD` choice.
    pub fn face_create_ex(&mut self, verts: &[u32], edges: &[u32], example: Option<u32>, no_double: bool, skip_cd: bool) -> u32 {
        let len = verts.len();
        if len == 0 {
            return NIL;
        }
        if no_double {
            let f = self.face_exists(verts);
            if f != NIL {
                return f;
            }
        }
        let f = self.face_create_internal();
        let startl = self.loop_create(verts[0], edges[0], f, None, skip_cd);
        self.l[startl].e = NIL;
        self.radial_loop_append(edges[0], startl);
        self.f[f].l_first = startl;
        let mut lastl = startl;
        for i in 1..len {
            let l = self.loop_create(verts[i], edges[i], f, None, skip_cd);
            self.l[l].e = NIL;
            self.radial_loop_append(edges[i], l);
            self.l[l].prev = lastl;
            self.l[lastl].next = l;
            lastl = l;
        }
        self.l[startl].prev = lastl;
        self.l[lastl].next = startl;
        self.f[f].len = len as u32;
        if !skip_cd {
            match example {
                Some(x) => self.face_attrs_copy(x, f),
                None => {
                    self.pdata.set_default(f);
                    self.f[f].no = [0.0; 3];
                }
            }
        } else if let Some(x) = example {
            self.f[f].no = self.f[x].no;
        }
        f
    }
    /// `BM_edges_from_verts_ensure`: `edges[i]` joins `verts[i]` and `verts[i + 1]`; edges are made
    /// in the order (last, 0), (0, 1), (1, 2), ...
    pub fn edges_from_verts_ensure(&mut self, verts: &[u32]) -> Vec<u32> {
        let len = verts.len();
        let mut out = vec![NIL; len];
        let mut i_prev = len - 1;
        for i in 0..len {
            out[i_prev] = self.edge_create(verts[i_prev], verts[i], None, true);
            i_prev = i;
        }
        out
    }
    /// `BM_edges_from_verts`: false when an edge does not exist.
    pub fn edges_from_verts(&self, verts: &[u32]) -> Option<Vec<u32>> {
        let len = verts.len();
        let mut out = vec![NIL; len];
        let mut i_prev = len - 1;
        for i in 0..len {
            let e = self.edge_exists(verts[i_prev], verts[i]);
            if e == NIL {
                return None;
            }
            out[i_prev] = e;
            i_prev = i;
        }
        Some(out)
    }
    /// `BM_face_create_verts`.
    pub fn face_create_verts(&mut self, verts: &[u32], example: Option<u32>, no_double: bool, create_edges: bool) -> u32 {
        let edges = if create_edges {
            self.edges_from_verts_ensure(verts)
        } else {
            match self.edges_from_verts(verts) {
                Some(e) => e,
                None => return NIL,
            }
        };
        self.face_create(verts, &edges, example, no_double)
    }

    // ------------------------------------------------------------------ kill

    pub(crate) fn kill_only_vert(&mut self, v: u32) {
        self.index_dirty |= DIRTY_VERT;
        self.v.free(v);
    }
    pub(crate) fn kill_only_edge(&mut self, e: u32) {
        self.index_dirty |= DIRTY_EDGE;
        self.e.free(e);
    }
    pub(crate) fn kill_only_face(&mut self, f: u32) {
        self.index_dirty |= DIRTY_FACE;
        self.f.free(f);
    }
    pub(crate) fn kill_only_loop(&mut self, l: u32) {
        self.index_dirty |= DIRTY_LOOP;
        self.l.free(l);
    }
    /// `BM_face_kill`: the loops from `l_first` in order, then the face.
    pub fn face_kill(&mut self, f: u32) {
        let first = self.f[f].l_first;
        if first != NIL {
            let mut it = first;
            loop {
                let next = self.l[it].next;
                let e = self.l[it].e;
                self.radial_loop_remove(e, it);
                self.kill_only_loop(it);
                it = next;
                if it == first {
                    break;
                }
            }
        }
        self.kill_only_face(f);
    }
    /// `BM_face_kill_loose`: also the edges and vertices that the face leaves without users.
    pub fn face_kill_loose(&mut self, f: u32) {
        let first = self.f[f].l_first;
        if first != NIL {
            let mut it = first;
            loop {
                let next = self.l[it].next;
                let e = self.l[it].e;
                self.radial_loop_remove(e, it);
                self.kill_only_loop(it);
                if self.e[e].l == NIL {
                    let (v1, v2) = (self.e[e].v1, self.e[e].v2);
                    self.disk_edge_remove(e, v1);
                    self.disk_edge_remove(e, v2);
                    self.kill_only_edge(e);
                    if self.v[v1].e == NIL {
                        self.kill_only_vert(v1);
                    }
                    if self.v[v2].e == NIL {
                        self.kill_only_vert(v2);
                    }
                }
                it = next;
                if it == first {
                    break;
                }
            }
        }
        self.kill_only_face(f);
    }
    /// `BM_edge_kill`: the faces of the edge (`e->l->f` each time), then the edge.
    pub fn edge_kill(&mut self, e: u32) {
        while self.e[e].l != NIL {
            let f = self.l[self.e[e].l].f;
            self.face_kill(f);
        }
        let (v1, v2) = (self.e[e].v1, self.e[e].v2);
        self.disk_edge_remove(e, v1);
        self.disk_edge_remove(e, v2);
        self.kill_only_edge(e);
    }
    /// `BM_vert_kill`: the edges of the vertex (`v->e` each time), then the vertex.
    pub fn vert_kill(&mut self, v: u32) {
        while self.v[v].e != NIL {
            let e = self.v[v].e;
            self.edge_kill(e);
        }
        self.kill_only_vert(v);
    }
    /// `BM_face_edges_kill`.
    pub fn face_edges_kill(&mut self, f: u32) {
        for e in self.face_edges(f) {
            if self.e.is_used(e) {
                self.edge_kill(e);
            }
        }
    }
    /// `BM_face_verts_kill`.
    pub fn face_verts_kill(&mut self, f: u32) {
        for v in self.face_verts(f) {
            if self.v.is_used(v) {
                self.vert_kill(v);
            }
        }
    }

    // ------------------------------------------------------------------ kernel

    /// `bmesh_face_swap_data`: the faces swap their loops, length, normal, material and flags;
    /// custom data, index and tool flags stay.
    pub fn face_swap_data(&mut self, fa: u32, fb: u32) {
        for l in self.face_loops(fa) {
            self.l[l].f = fb;
        }
        for l in self.face_loops(fb) {
            self.l[l].f = fa;
        }
        let a = self.f[fa].clone();
        let b = self.f[fb].clone();
        self.f[fa] = BMFace { index: a.index, oflags: a.oflags, ..b };
        self.f[fb] = BMFace { index: b.index, oflags: b.oflags, ..a };
    }
    /// `bmesh_kernel_loop_reverse` (no multires data in hcsmith).
    pub fn loop_reverse(&mut self, f: u32) {
        let l_first = self.f[f].l_first;
        let lp = self.l[l_first].prev;
        let mut e_prev = self.l[lp].e;
        let mut l_prev_radial_next = self.l[lp].radial_next;
        let mut l_prev_radial_prev = self.l[lp].radial_prev;
        let mut is_prev_boundary = l_prev_radial_next == self.l[l_prev_radial_next].radial_next;
        let mut l_iter = l_first;
        loop {
            let e_iter = self.l[l_iter].e;
            let l_iter_radial_next = self.l[l_iter].radial_next;
            let l_iter_radial_prev = self.l[l_iter].radial_prev;
            let is_iter_boundary = l_iter_radial_next == self.l[l_iter_radial_next].radial_next;
            if is_prev_boundary {
                self.l[l_iter].radial_next = l_iter;
                self.l[l_iter].radial_prev = l_iter;
            } else {
                self.l[l_iter].radial_next = l_prev_radial_next;
                self.l[l_iter].radial_prev = l_prev_radial_prev;
                self.l[l_prev_radial_next].radial_prev = l_iter;
                self.l[l_prev_radial_prev].radial_next = l_iter;
            }
            if self.e[e_iter].l == l_iter {
                self.e[e_iter].l = self.l[l_iter].next;
            }
            self.l[l_iter].e = e_prev;
            let ld = &mut self.l[l_iter];
            std::mem::swap(&mut ld.next, &mut ld.prev);
            e_prev = e_iter;
            l_prev_radial_next = l_iter_radial_next;
            l_prev_radial_prev = l_iter_radial_prev;
            is_prev_boundary = is_iter_boundary;
            l_iter = self.l[l_iter].prev;
            if l_iter == l_first {
                break;
            }
        }
        self.index_dirty |= DIRTY_LOOP;
    }
    /// `BM_face_normal_flip`.
    pub fn face_normal_flip(&mut self, f: u32) {
        self.loop_reverse(f);
        let n = &mut self.f[f].no;
        *n = [-n[0], -n[1], -n[2]];
    }

    /// `bmesh_kernel_split_face_make_edge` (no holes): split `f` between the loops `l_v1` and
    /// `l_v2` with a new edge. Returns (new face, the new loop of the new face, at `v1`).
    /// `example_e`: the edge to copy attributes from.
    pub fn kernel_split_face_make_edge(&mut self, f: u32, l_v1: u32, l_v2: u32, example_e: Option<u32>, no_double: bool) -> (u32, u32) {
        let v1 = self.l[l_v1].v;
        let v2 = self.l[l_v2].v;
        let e = self.edge_create(v1, v2, example_e, no_double);
        // bm_face_create__sfme.
        let f2 = self.face_create_internal();
        self.face_attrs_copy(f, f2);
        let l_f1 = self.loop_create(v2, NIL, f, Some(l_v2), false);
        let l_f2 = self.loop_create(v1, NIL, f2, Some(l_v1), false);
        let l_v1_prev = self.l[l_v1].prev;
        let l_v2_prev = self.l[l_v2].prev;
        self.l[l_f1].prev = l_v2_prev;
        self.l[l_f2].prev = l_v1_prev;
        self.l[l_v2_prev].next = l_f1;
        self.l[l_v1_prev].next = l_f2;
        self.l[l_f1].next = l_v1;
        self.l[l_f2].next = l_v2;
        self.l[l_v1].prev = l_f1;
        self.l[l_v2].prev = l_f2;
        // Which face has the original first loop.
        let fl = self.f[f].l_first;
        let mut first_loop_f1 = false;
        let mut it = l_f1;
        loop {
            if it == fl {
                first_loop_f1 = true;
            }
            it = self.l[it].next;
            if it == l_f1 {
                break;
            }
        }
        if first_loop_f1 {
            self.f[f2].l_first = if self.l[fl].prev == l_f1 {
                self.l[l_f2].prev
            } else if self.l[fl].next == l_f1 {
                self.l[l_f2].next
            } else {
                l_f2
            };
        } else {
            self.f[f2].l_first = fl;
            self.f[f].l_first = if self.l[fl].prev == l_f2 {
                self.l[l_f1].prev
            } else if self.l[fl].next == l_f2 {
                self.l[l_f1].next
            } else {
                l_f1
            };
        }
        let first2 = self.f[f2].l_first;
        let mut f2len = 0u32;
        let mut it = first2;
        loop {
            self.l[it].f = f2;
            f2len += 1;
            it = self.l[it].next;
            if it == first2 {
                break;
            }
        }
        self.radial_loop_append(e, l_f1);
        self.radial_loop_append(e, l_f2);
        self.f[f2].len = f2len;
        let first1 = self.f[f].l_first;
        let mut f1len = 0u32;
        let mut it = first1;
        loop {
            f1len += 1;
            it = self.l[it].next;
            if it == first1 {
                break;
            }
        }
        self.f[f].len = f1len;
        (f2, l_f2)
    }
    /// `BM_face_split` (no multires): NIL when the loops are adjacent.
    pub fn face_split(&mut self, f: u32, l_a: u32, l_b: u32, example: Option<u32>, no_double: bool) -> (u32, u32) {
        if self.loop_is_adjacent(l_a, l_b) || self.l[l_a].f != f || self.l[l_b].f != f {
            return (NIL, NIL);
        }
        self.kernel_split_face_make_edge(f, l_a, l_b, example, no_double)
    }

    // ------------------------------------------------------------------ index

    /// `bm.verts.index_update()` and so on: index = iteration position.
    pub fn index_update(&mut self, kind: Kind) {
        match kind {
            Kind::Vert => {
                for (i, s) in self.v.slots().into_iter().enumerate() {
                    self.v[s].index = i as i32;
                }
                self.index_dirty &= !DIRTY_VERT;
            }
            Kind::Edge => {
                for (i, s) in self.e.slots().into_iter().enumerate() {
                    self.e[s].index = i as i32;
                }
                self.index_dirty &= !DIRTY_EDGE;
            }
            Kind::Face => {
                for (i, s) in self.f.slots().into_iter().enumerate() {
                    self.f[s].index = i as i32;
                }
                self.index_dirty &= !DIRTY_FACE;
            }
            Kind::Loop => {
                // BM_mesh_elem_index_ensure for loops: faces in order, loops of each face.
                let mut i = 0;
                for f in self.f.slots() {
                    for l in self.face_loops(f) {
                        self.l[l].index = i;
                        i += 1;
                    }
                }
                self.index_dirty &= !DIRTY_LOOP;
            }
        }
    }
    /// `BM_mesh_elem_index_ensure` for the dirty kinds in `mask` (DIRTY_* bits).
    pub fn index_ensure(&mut self, mask: u8) {
        for (bit, k) in [(DIRTY_VERT, Kind::Vert), (DIRTY_EDGE, Kind::Edge), (DIRTY_LOOP, Kind::Loop), (DIRTY_FACE, Kind::Face)] {
            if mask & bit != 0 && self.index_dirty & bit != 0 {
                self.index_update(k);
            }
        }
    }

    // ------------------------------------------------------------------ Mesh <-> BMesh

    /// `BM_mesh_bm_from_me` (`bm.from_mesh(me)`, face normals on, vertex normals from the mesh).
    /// A BMesh with data gets the mesh appended; the layer layouts merge.
    pub fn from_topo(&mut self, m: &TopoMesh) {
        let is_new = self.v.is_empty() && self.vdata.layers.is_empty() && self.edata.layers.is_empty() && self.pdata.layers.is_empty() && self.ldata.layers.is_empty() && self.vdata.dvert.is_none();
        let nv = m.verts_len();
        if is_new {
            self.meta = MeshMeta {
                name: m.name.clone(),
                materials: m.materials.clone(),
                vertex_groups: m.vertex_groups.clone(),
                extras: m.extras.clone(),
                attr_order: m.attrs.iter().map(|a| (a.name.clone(), a.domain)).collect(),
                color_order: m.color_layers.iter().map(|c| (c.name.clone(), c.domain, c.byte)).collect(),
                uv_active: m.uv_active.clone(),
                uv_default: m.uv_default.clone(),
            };
        }
        if nv == 0 && !is_new {
            return;
        }
        // Layer layout: (domain, role, default, mesh data for each element).
        let white = 1.0f32.to_bits();
        struct Src<'a> {
            role: Role,
            default: Vec<u32>,
            data: Vec<u32>,
            _p: std::marker::PhantomData<&'a ()>,
        }
        let mk = |role: Role, default: Vec<u32>, data: Vec<u32>| Src { role, default, data, _p: std::marker::PhantomData };
        let f32s = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        let mut vsrc: Vec<Src> = Vec::new();
        let mut esrc: Vec<Src> = Vec::new();
        let mut psrc: Vec<Src> = Vec::new();
        let mut lsrc: Vec<Src> = Vec::new();
        for a in &m.attrs {
            let s = mk(Role::Attr(a.name.clone(), a.data_type), a.data_type.default_item(), a.data.clone());
            match a.domain {
                AttrDomain::Point => vsrc.push(s),
                AttrDomain::Edge => esrc.push(s),
                AttrDomain::Face => psrc.push(s),
                AttrDomain::Corner => lsrc.push(s),
            }
        }
        for u in &m.uv_layers {
            lsrc.push(mk(Role::Uv(u.name.clone()), vec![0, 0], f32s(&u.data.iter().flat_map(|x| x.iter().copied()).collect::<Vec<_>>())));
        }
        for c in &m.color_layers {
            let s = mk(Role::Color(c.name.clone()), vec![white; 4], f32s(&c.data.iter().flat_map(|x| x.iter().copied()).collect::<Vec<_>>()));
            match c.domain {
                Domain::Point => vsrc.push(s),
                Domain::Corner => lsrc.push(s),
            }
        }
        if let Some(cn) = &m.custom_normals {
            lsrc.push(mk(Role::CustomNormal, vec![0, 0], cn.iter().flat_map(|x| [x[0] as i32 as u32, x[1] as i32 as u32]).collect()));
        }
        let new_or_has = |cd: &CustomData, r: &Role| is_new || cd.find(r).is_some();
        if let Some(vn) = &m.vertex_normals {
            if new_or_has(&self.vdata, &Role::ImportNormal) {
                vsrc.push(mk(Role::ImportNormal, vec![0; 3], f32s(&vn.iter().flat_map(|x| x.iter().copied()).collect::<Vec<_>>())));
            }
        }
        if is_new {
            for sk in &m.shape_keys {
                vsrc.push(mk(Role::ShapeKey(sk.name.clone()), vec![0; 3], f32s(&sk.co.iter().flat_map(|x| x.iter().copied()).collect::<Vec<_>>())));
            }
            for (k, s) in m.skin.iter().enumerate() {
                vsrc.push(mk(Role::SkinJoints(k), vec![0; 4], s.joints.iter().flat_map(|x| x.iter().copied()).collect()));
                vsrc.push(mk(Role::SkinWeights(k), vec![0; 4], f32s(&s.weights.iter().flat_map(|x| x.iter().copied()).collect::<Vec<_>>())));
            }
        } else {
            // TopoMesh::append_raw: shape keys and skin data stay only for a new BMesh.
            self.vdata.layers.retain(|l| !matches!(l.role, Role::ShapeKey(_) | Role::SkinJoints(_) | Role::SkinWeights(_)));
        }
        // Merge layouts (`CustomData_bmesh_merge_layout`): add missing layers with defaults.
        let merge = |cd: &mut CustomData, srcs: &[Src], cap: usize| -> Vec<Option<usize>> {
            for s in srcs {
                if cd.find(&s.role).is_none() {
                    let mut l = CdLayer::new(s.role.clone(), s.default.clone());
                    l.data = Vec::with_capacity(cap * l.comps);
                    for _ in 0..cap {
                        l.data.extend_from_slice(&s.default);
                    }
                    cd.layers.push(l);
                }
            }
            srcs.iter().map(|s| cd.find(&s.role)).collect()
        };
        let vmap = merge(&mut self.vdata, &vsrc, self.v.capacity());
        let emap = merge(&mut self.edata, &esrc, self.e.capacity());
        let pmap = merge(&mut self.pdata, &psrc, self.f.capacity());
        let lmap = merge(&mut self.ldata, &lsrc, self.l.capacity());
        // Vertex groups: merge by name (object join rule of TopoMesh::append_raw).
        let mut group_remap: Vec<u32> = Vec::new();
        if !m.vertex_groups.is_empty() || self.vdata.dvert.is_some() || !m.dverts.is_empty() {
            for g in &m.vertex_groups {
                let i = match self.meta.vertex_groups.iter().position(|x| x == g) {
                    Some(i) => i,
                    None => {
                        self.meta.vertex_groups.push(g.clone());
                        self.meta.vertex_groups.len() - 1
                    }
                };
                group_remap.push(i as u32);
            }
            if self.vdata.dvert.is_none() {
                self.vdata.dvert = Some(vec![Vec::new(); self.v.capacity()]);
            }
        }
        // Meta lists of a merged mesh.
        if !is_new {
            for a in &m.attrs {
                if !self.meta.attr_order.iter().any(|x| x.0 == a.name) {
                    self.meta.attr_order.push((a.name.clone(), a.domain));
                }
            }
            for c in &m.color_layers {
                if !self.meta.color_order.iter().any(|x| x.0 == c.name && x.1 == c.domain) {
                    self.meta.color_order.push((c.name.clone(), c.domain, c.byte));
                }
            }
        }
        let vnormals = if nv > 0 { m.vertex_normals_blender() } else { Vec::new() };
        let put = |cd: &mut CustomData, srcs: &[Src], map: &[Option<usize>], i: usize, s: u32| {
            cd.set_default(s);
            for (k, src) in srcs.iter().enumerate() {
                if let Some(li) = map[k] {
                    let c = cd.layers[li].comps;
                    if src.data.len() >= (i + 1) * c {
                        let d = src.data[i * c..(i + 1) * c].to_vec();
                        cd.layers[li].set(s, &d);
                    }
                }
            }
        };
        // Vertices.
        let mut vtable = Vec::with_capacity(nv);
        for i in 0..nv {
            let v = self.vert_create(m.positions[i], None, true);
            self.v[v].index = i as i32;
            if let Some(n) = vnormals.get(i) {
                self.v[v].no = *n;
            }
            self.vdata.ensure(self.v.capacity());
            put(&mut self.vdata, &vsrc, &vmap, i, v);
            if let Some(dv) = &mut self.vdata.dvert {
                dv[v as usize] = m.dverts.get(i).map(|w| w.iter().map(|&(g, x)| (*group_remap.get(g as usize).unwrap_or(&g), x)).collect()).unwrap_or_default();
            }
            vtable.push(v);
        }
        if is_new {
            self.index_dirty &= !DIRTY_VERT;
        }
        // Edges.
        let mut etable = Vec::with_capacity(m.edges.len());
        for (i, ed) in m.edges.iter().enumerate() {
            let e = self.edge_create_skip_cd(vtable[ed[0] as usize], vtable[ed[1] as usize]);
            self.e[e].index = i as i32;
            let sharp = m.sharp_edge.get(i).copied().unwrap_or(false);
            self.e[e].hflag = if sharp { 0 } else { SMOOTH };
            put(&mut self.edata, &esrc, &emap, i, e);
            etable.push(e);
        }
        if is_new {
            self.index_dirty &= !DIRTY_EDGE;
        }
        // Faces (bm_face_create_from_mpoly: BM_face_create with SKIP_CD).
        let mut totloops = 0i32;
        for fi in 0..m.faces_len() {
            let r = m.face(fi);
            let verts: Vec<u32> = r.clone().map(|c| vtable[m.corner_verts[c] as usize]).collect();
            let edges: Vec<u32> = r.clone().map(|c| etable[m.corner_edges[c] as usize]).collect();
            let f = self.face_create_ex(&verts, &edges, None, false, true);
            if f == NIL {
                continue;
            }
            self.f[f].index = self.f.len() as i32 - 1;
            let sharp = m.sharp_face.get(fi).copied().unwrap_or(false);
            self.f[f].hflag = if sharp { 0 } else { SMOOTH };
            self.f[f].mat_nr = m.material_index.get(fi).copied().unwrap_or(0) as i16;
            let mut c = r.start;
            for l in self.face_loops(f) {
                self.l[l].index = totloops;
                totloops += 1;
                put(&mut self.ldata, &lsrc, &lmap, c, l);
                c += 1;
            }
            put(&mut self.pdata, &psrc, &pmap, fi, f);
            self.face_normal_update(f);
        }
        if is_new {
            self.index_dirty &= !(DIRTY_FACE | DIRTY_LOOP);
        }
    }

    /// `BM_mesh_bm_to_me`: elements in slot order; sets the index of all elements (like Blender).
    pub fn to_topo(&mut self) -> TopoMesh {
        let vs = self.v.slots();
        let es = self.e.slots();
        let fs = self.f.slots();
        for (i, &v) in vs.iter().enumerate() {
            self.v[v].index = i as i32;
        }
        for (i, &e) in es.iter().enumerate() {
            self.e[e].index = i as i32;
        }
        let mut ls: Vec<u32> = Vec::with_capacity(self.l.len());
        let mut offsets = vec![0u32];
        for (i, &f) in fs.iter().enumerate() {
            self.f[f].index = i as i32;
            for l in self.face_loops(f) {
                self.l[l].index = ls.len() as i32;
                ls.push(l);
            }
            offsets.push(ls.len() as u32);
        }
        self.index_dirty = 0;
        let mut m = TopoMesh::new(&self.meta.name);
        m.positions = vs.iter().map(|&v| self.v[v].co).collect();
        m.edges = es.iter().map(|&e| [self.v[self.e[e].v1].index as u32, self.v[self.e[e].v2].index as u32]).collect();
        m.face_offsets = offsets;
        m.corner_verts = ls.iter().map(|&l| self.v[self.l[l].v].index as u32).collect();
        m.corner_edges = ls.iter().map(|&l| self.e[self.l[l].e].index as u32).collect();
        m.material_index = fs.iter().map(|&f| self.f[f].mat_nr as i32).collect();
        m.sharp_face = fs.iter().map(|&f| self.f[f].hflag & SMOOTH == 0).collect();
        let need_sharp_edge = es.iter().any(|&e| self.e[e].hflag & SMOOTH == 0);
        m.sharp_edge = if need_sharp_edge { es.iter().map(|&e| self.e[e].hflag & SMOOTH == 0).collect() } else { Vec::new() };
        // BM_mesh_bm_to_me writes a builtin layer only when a value is not the default.
        m.builtin_present.set(crate::topomesh::BuiltinLayers::SHARP_EDGE, need_sharp_edge);
        m.builtin_present.set(crate::topomesh::BuiltinLayers::SHARP_FACE, m.sharp_face.iter().any(|&x| x));
        m.builtin_present.set(crate::topomesh::BuiltinLayers::MATERIAL_INDEX, m.material_index.iter().any(|&x| x != 0));
        m.materials = self.meta.materials.clone();
        m.vertex_groups = self.meta.vertex_groups.clone();
        m.extras = self.meta.extras.clone();
        m.uv_active = self.meta.uv_active.clone();
        m.uv_default = self.meta.uv_default.clone();
        let gather = |cd: &CustomData, li: usize, slots: &[u32]| -> Vec<u32> {
            let l = &cd.layers[li];
            let mut out = Vec::with_capacity(slots.len() * l.comps);
            for &s in slots {
                out.extend_from_slice(l.get(s));
            }
            out
        };
        let f2 = |v: Vec<u32>| -> Vec<[f32; 2]> { v.chunks(2).map(|c| [f32::from_bits(c[0]), f32::from_bits(c[1])]).collect() };
        let f3 = |v: Vec<u32>| -> Vec<[f32; 3]> { v.chunks(3).map(|c| [f32::from_bits(c[0]), f32::from_bits(c[1]), f32::from_bits(c[2])]).collect() };
        let f4 = |v: Vec<u32>| -> Vec<[f32; 4]> { v.chunks(4).map(|c| [f32::from_bits(c[0]), f32::from_bits(c[1]), f32::from_bits(c[2]), f32::from_bits(c[3])]).collect() };
        // UV maps in layer order.
        for (li, l) in self.ldata.layers.iter().enumerate() {
            if let Role::Uv(name) = &l.role {
                m.uv_layers.push(UvLayer { name: name.clone(), data: f2(gather(&self.ldata, li, &ls)) });
            }
        }
        // Color layers in mesh order.
        for (name, dom, byte) in &self.meta.color_order {
            let (cd, slots) = match dom {
                Domain::Point => (&self.vdata, &vs),
                Domain::Corner => (&self.ldata, &ls),
            };
            if let Some(li) = cd.find(&Role::Color(name.clone())) {
                m.color_layers.push(ColorLayer { name: name.clone(), domain: *dom, data: f4(gather(cd, li, slots)), byte: *byte });
            }
        }
        if let Some(li) = self.ldata.find(&Role::CustomNormal) {
            m.custom_normals = Some(gather(&self.ldata, li, &ls).chunks(2).map(|c| [c[0] as i32 as i16, c[1] as i32 as i16]).collect());
        }
        if let Some(li) = self.vdata.find(&Role::ImportNormal) {
            m.vertex_normals = Some(f3(gather(&self.vdata, li, &vs)));
        }
        for (name, dom) in &self.meta.attr_order {
            let (cd, slots) = match dom {
                AttrDomain::Point => (&self.vdata, &vs),
                AttrDomain::Edge => (&self.edata, &es),
                AttrDomain::Face => (&self.pdata, &fs),
                AttrDomain::Corner => (&self.ldata, &ls),
            };
            if let Some((li, t)) = cd.layers.iter().enumerate().find_map(|(i, l)| match &l.role {
                Role::Attr(n, t) if n == name => Some((i, *t)),
                _ => None,
            }) {
                m.attrs.push(GenericAttr { name: name.clone(), domain: *dom, data_type: t, data: gather(cd, li, slots) });
            }
        }
        for (li, l) in self.vdata.layers.iter().enumerate() {
            match &l.role {
                Role::ShapeKey(name) => m.shape_keys.push(ShapeKey { name: name.clone(), co: f3(gather(&self.vdata, li, &vs)) }),
                Role::SkinJoints(k) => {
                    while m.skin.len() <= *k {
                        m.skin.push(SkinSet::default());
                    }
                    m.skin[*k].joints = gather(&self.vdata, li, &vs).chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
                }
                Role::SkinWeights(k) => {
                    while m.skin.len() <= *k {
                        m.skin.push(SkinSet::default());
                    }
                    m.skin[*k].weights = f4(gather(&self.vdata, li, &vs));
                }
                _ => {}
            }
        }
        if let Some(dv) = &self.vdata.dvert {
            m.dverts = vs.iter().map(|&v| dv[v as usize].clone()).collect();
        }
        m
    }

    /// Edges of the mesh as `(v1, v2)` slots, in slot order.
    pub fn edge_verts(&self, e: u32) -> (u32, u32) {
        (self.e[e].v1, self.e[e].v2)
    }

    /// Check the links of all elements (for tests): disk and radial cycles, face lengths.
    pub fn validate(&self) -> Result<(), String> {
        for v in self.verts() {
            let e0 = self.v[v].e;
            if e0 == NIL {
                continue;
            }
            if !self.e.is_used(e0) || !self.vert_in_edge(e0, v) {
                return Err(format!("vert {v}: bad edge {e0}"));
            }
            let mut n = 0;
            let mut e = e0;
            loop {
                n += 1;
                if n > self.e.capacity() + 1 {
                    return Err(format!("vert {v}: disk cycle does not close"));
                }
                let nx = self.disk_edge_next(e, v);
                if self.disk_edge_prev(nx, v) != e {
                    return Err(format!("vert {v}: disk prev/next mismatch at edge {e}"));
                }
                e = nx;
                if e == e0 {
                    break;
                }
            }
        }
        for f in self.faces() {
            let ls = self.face_loops(f);
            if ls.len() != self.f[f].len as usize {
                return Err(format!("face {f}: len {} but {} loops", self.f[f].len, ls.len()));
            }
            for &l in &ls {
                let ld = &self.l[l];
                if ld.f != f {
                    return Err(format!("face {f}: loop {l} has face {}", ld.f));
                }
                if !self.vert_in_edge(ld.e, ld.v) || !self.vert_in_edge(ld.e, self.l[ld.next].v) {
                    return Err(format!("face {f}: loop {l} edge does not join its verts"));
                }
                if self.l[ld.radial_next].radial_prev != l {
                    return Err(format!("face {f}: loop {l} radial mismatch"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> TopoMesh {
        // 2x1 quads.
        let verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]];
        TopoMesh::from_pydata("g", &verts, &[], &[vec![0, 1, 4, 3], vec![1, 2, 5, 4]]).unwrap()
    }

    #[test]
    fn round_trip_keeps_order() {
        let m = grid();
        let mut bm = BMesh::new(true);
        bm.from_topo(&m);
        bm.validate().unwrap();
        let t = bm.to_topo();
        assert_eq!(t.positions, m.positions);
        assert_eq!(t.edges, m.edges);
        assert_eq!(t.corner_verts, m.corner_verts);
        assert_eq!(t.corner_edges, m.corner_edges);
    }

    #[test]
    fn kill_order_is_lifo() {
        let m = grid();
        let mut bm = BMesh::new(true);
        bm.from_topo(&m);
        // Kill vertex 1: faces 0 and 1 and edges of vertex 1 go; new elements take the freed
        // slots in LIFO order.
        bm.vert_kill(1);
        bm.validate().unwrap();
        let free_v = bm.v.free_list();
        assert_eq!(free_v[0], 1);
        let nv = bm.vert_create([5.0, 5.0, 5.0], None, false);
        assert_eq!(nv, 1);
    }
}
