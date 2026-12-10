//! Topology mesh: the Blender mesh model for the Python API (`hcsmith.mesh.Mesh`).
//!
//! Vertices, edges, faces with corners (loops), corner and vertex attributes, in Z-up object space
//! and float32 like Blender. The glTF import follows the Blender glTF importer (v5.2.0,
//! `io_scene_gltf2/blender/imp/mesh.py`) and the Blender mesh code that it calls, so vertex, edge,
//! face and corner order are equal to Blender:
//!
//! - one vertex for each index that a primitive uses, sorted by index (`np.unique`), primitives in
//!   order, no merge (`merge_vertices=False` is the importer default);
//! - edges from `BKE::mesh_calc_edges` (`mesh_calc_edges.cc`): insertion order in 1 hash set (fewer
//!   than 1000 faces) or in 2^k sets (`v_low & mask`) that are then put one after the other;
//! - `Mesh.validate()` (`mesh_validate.cc`): faces with a repeated vertex and duplicate faces go away,
//!   edges with two equal vertices go away.
//!
//! The glTF export follows the Blender glTF exporter (`blender/exp/primitive_extract.py`): one
//! primitive for each material slot, corners in loop-triangle order, one glTF vertex for each unique
//! corner record, records sorted like `fast_structured_np_unique`.

use crate::kdtree::KdTree;
use crate::mesh::{Attribute, MeshData};
use crate::scene::Scene;
use crate::{Error, Result};
use serde_json::Value;
use std::collections::HashMap;

/// Domain of a color attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Point,
    Corner,
}

#[derive(Clone, Debug)]
pub struct UvLayer {
    pub name: String,
    /// One UV for each corner (Blender convention: v = 1 - v_glTF).
    pub data: Vec<[f32; 2]>,
}

#[derive(Clone, Debug)]
pub struct ColorLayer {
    pub name: String,
    pub domain: Domain,
    /// Linear RGBA.
    pub data: Vec<[f32; 4]>,
    /// The Blender attribute type: `BYTE_COLOR` (sRGB bytes) when true, `FLOAT_COLOR` when false.
    /// `data` stays linear float; the Python attribute access converts like the RNA of the type.
    pub byte: bool,
}

/// Domain of a generic attribute (Blender `AttrDomain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrDomain {
    Point,
    Edge,
    Face,
    Corner,
}

impl AttrDomain {
    /// Blender RNA name (`POINT`, `EDGE`, `FACE`, `CORNER`).
    pub fn name(self) -> &'static str {
        match self {
            AttrDomain::Point => "POINT",
            AttrDomain::Edge => "EDGE",
            AttrDomain::Face => "FACE",
            AttrDomain::Corner => "CORNER",
        }
    }
    pub fn from_name(s: &str) -> Option<AttrDomain> {
        Some(match s {
            "POINT" => AttrDomain::Point,
            "EDGE" => AttrDomain::Edge,
            "FACE" => AttrDomain::Face,
            "CORNER" => AttrDomain::Corner,
            _ => return None,
        })
    }
}

/// Data type of a generic attribute (Blender `eCustomDataType` through RNA names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrType {
    Float,
    Int,
    FloatVector,
    FloatColor,
    ByteColor,
    Bool,
    Float2,
    Int8,
    Int2,
    Quaternion,
    Float4x4,
}

impl AttrType {
    pub const ALL: [AttrType; 11] = [
        AttrType::Float,
        AttrType::Int,
        AttrType::FloatVector,
        AttrType::FloatColor,
        AttrType::ByteColor,
        AttrType::Bool,
        AttrType::Float2,
        AttrType::Int8,
        AttrType::Int2,
        AttrType::Quaternion,
        AttrType::Float4x4,
    ];
    /// Blender RNA name (`FLOAT`, `INT`, `FLOAT_VECTOR`, ...).
    pub fn name(self) -> &'static str {
        match self {
            AttrType::Float => "FLOAT",
            AttrType::Int => "INT",
            AttrType::FloatVector => "FLOAT_VECTOR",
            AttrType::FloatColor => "FLOAT_COLOR",
            AttrType::ByteColor => "BYTE_COLOR",
            AttrType::Bool => "BOOLEAN",
            AttrType::Float2 => "FLOAT2",
            AttrType::Int8 => "INT8",
            AttrType::Int2 => "INT32_2D",
            AttrType::Quaternion => "QUATERNION",
            AttrType::Float4x4 => "FLOAT4X4",
        }
    }
    pub fn from_name(s: &str) -> Option<AttrType> {
        AttrType::ALL.iter().copied().find(|t| t.name() == s)
    }
    /// Number of components in one item.
    pub fn comps(self) -> usize {
        match self {
            AttrType::Float | AttrType::Int | AttrType::Bool | AttrType::Int8 => 1,
            AttrType::Float2 | AttrType::Int2 => 2,
            AttrType::FloatVector => 3,
            AttrType::FloatColor | AttrType::ByteColor | AttrType::Quaternion => 4,
            AttrType::Float4x4 => 16,
        }
    }
    /// The components are f32 (stored as their bits).
    pub fn is_float(self) -> bool {
        matches!(self, AttrType::Float | AttrType::FloatVector | AttrType::FloatColor | AttrType::Float2 | AttrType::Quaternion | AttrType::Float4x4)
    }
    /// The default item (Blender `CPPType::default_value`): white for colors, identity for
    /// quaternions, zero for all other types (FLOAT4X4 too).
    pub fn default_item(self) -> Vec<u32> {
        let one = 1.0f32.to_bits();
        match self {
            AttrType::FloatColor => vec![one; 4],
            AttrType::ByteColor => vec![255; 4],
            AttrType::Quaternion => vec![one, 0, 0, 0],
            t => vec![0; t.comps()],
        }
    }
    /// The RNA property of one item that `foreach_get`/`foreach_set` use.
    pub fn rna_prop(self) -> &'static str {
        match self {
            AttrType::FloatVector | AttrType::Float2 => "vector",
            AttrType::FloatColor | AttrType::ByteColor => "color",
            _ => "value",
        }
    }
}

/// Blender `srgb_to_linearrgb` (math_color.cc).
pub fn srgb_to_linearrgb(c: f32) -> f32 {
    if c < 0.04045 {
        return if c < 0.0 { 0.0 } else { c * (1.0 / 12.92) };
    }
    ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
}

/// Blender `linearrgb_to_srgb` (math_color.cc).
pub fn linearrgb_to_srgb(c: f32) -> f32 {
    if c < 0.0031308 {
        return if c < 0.0 { 0.0 } else { c * 12.92 };
    }
    1.055 * c.powf(1.0 / 2.4) - 0.055
}

/// Blender `linearrgb_to_srgb_v3_v3` on x86-64 (`linearrgb_to_srgb_v4_simd`): the SSE2 path with
/// the `fastpow512` approximation of `pow(x, 1/2.4)`. `_mm_rsqrt_ps` is a CPU approximation; the
/// same intrinsic is used here, so the result is equal on the same CPU family.
pub fn linearrgb_to_srgb_simd(c: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let fastpow = |exp: u32, e2coeff: u32, arg: __m128| -> __m128 {
            let mut r = _mm_mul_ps(arg, _mm_castsi128_ps(_mm_set1_epi32(e2coeff as i32)));
            r = _mm_cvtepi32_ps(_mm_castps_si128(r));
            r = _mm_mul_ps(r, _mm_castsi128_ps(_mm_set1_epi32(exp as i32)));
            _mm_castsi128_ps(_mm_cvtps_epi32(r))
        };
        let rsqrt = |x: __m128| -> __m128 {
            let r = _mm_rsqrt_ps(x);
            _mm_add_ps(_mm_mul_ps(_mm_set1_ps(1.5), r), _mm_mul_ps(_mm_mul_ps(_mm_mul_ps(x, _mm_set1_ps(-0.5)), r), _mm_mul_ps(r, r)))
        };
        let arg = _mm_set1_ps(c);
        let xf = fastpow(0x3f2aaaab, 0x5eb504f3, arg);
        let xover = _mm_mul_ps(arg, xf);
        let xfm1 = rsqrt(xf);
        let x2 = _mm_mul_ps(arg, arg);
        let xunder = _mm_mul_ps(x2, xfm1);
        let k: f32 = 1.0f32 / (3.0f32 * 0.629960524947437f32) * 0.999852f32;
        let mut xavg = _mm_mul_ps(_mm_set1_ps(k), _mm_add_ps(xover, xunder));
        xavg = _mm_mul_ps(xavg, rsqrt(xavg));
        xavg = _mm_mul_ps(xavg, rsqrt(xavg));
        let gte = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(1.055), xavg), _mm_set1_ps(-0.055));
        let lt = _mm_max_ps(_mm_mul_ps(arg, _mm_set1_ps(12.92)), _mm_set1_ps(0.0));
        let v = if c < 0.0031308 { lt } else { gte };
        _mm_cvtss_f32(v)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        linearrgb_to_srgb(c)
    }
}

/// Blender `unit_float_to_uchar_clamp`.
pub fn unit_float_to_uchar_clamp(v: f32) -> u8 {
    if v <= 0.0 {
        0
    } else if v > 1.0 - 0.5 / 255.0 {
        255
    } else {
        (255.0 * v + 0.5) as u8
    }
}

/// A generic attribute (Blender `Mesh.attributes` entry that hcsmith does not keep in a named
/// field). Each component is one `u32`: f32 bits for float types, the integer (two's complement)
/// for INT, INT8 and INT32_2D, 0/1 for BOOLEAN, and the byte (sRGB, 0..255) for BYTE_COLOR.
#[derive(Clone, Debug)]
pub struct GenericAttr {
    pub name: String,
    pub domain: AttrDomain,
    pub data_type: AttrType,
    pub data: Vec<u32>,
}

impl GenericAttr {
    /// A new attribute with `n` default items.
    pub fn new(name: &str, domain: AttrDomain, data_type: AttrType, n: usize) -> GenericAttr {
        let d = data_type.default_item();
        let mut data = Vec::with_capacity(n * d.len());
        for _ in 0..n {
            data.extend_from_slice(&d);
        }
        GenericAttr { name: name.to_string(), domain, data_type, data }
    }
    pub fn comps(&self) -> usize {
        self.data_type.comps()
    }
    pub fn len(&self) -> usize {
        self.data.len() / self.comps()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    /// Values as the RNA property gives them (`value`, `vector`, `color`) in f64: f32 values,
    /// integers, 0/1, or linear color for BYTE_COLOR (`srgb_to_linearrgb_uchar4`).
    pub fn get_f64(&self) -> Vec<f64> {
        let t = self.data_type;
        match t {
            _ if t.is_float() => self.data.iter().map(|&b| f32::from_bits(b) as f64).collect(),
            AttrType::ByteColor => self
                .data
                .iter()
                .enumerate()
                .map(|(i, &b)| {
                    let f = if i % 4 == 3 { b as f32 * (1.0 / 255.0) } else { srgb_to_linearrgb(b as f32 * (1.0 / 255.0)) };
                    f as f64
                })
                .collect(),
            _ => self.data.iter().map(|&b| b as i32 as f64).collect(),
        }
    }
    /// Set all values from RNA values (the inverse of `get_f64`). Floats are cast to f32;
    /// integers are truncated like the Python int cast; BYTE_COLOR uses `linearrgb_to_srgb_uchar4`
    /// (the SSE2 approximation, `linearrgb_to_srgb_simd`).
    pub fn set_f64(&mut self, v: &[f64]) -> Result<()> {
        if v.len() != self.data.len() {
            return Err(Error::msg(format!("attribute '{}': {} values, expected {}", self.name, v.len(), self.data.len())));
        }
        let t = self.data_type;
        for (i, (d, &x)) in self.data.iter_mut().zip(v).enumerate() {
            *d = match t {
                _ if t.is_float() => (x as f32).to_bits(),
                AttrType::ByteColor => {
                    let f = x as f32;
                    unit_float_to_uchar_clamp(if i % 4 == 3 { f } else { linearrgb_to_srgb_simd(f) }) as u32
                }
                AttrType::Bool => (x != 0.0) as u32,
                AttrType::Int8 => (x as i64).clamp(-128, 127) as i32 as u32,
                _ => (x as i64) as i32 as u32,
            };
        }
        Ok(())
    }
    /// Keep the items `src[i]` (new item i comes from old item `src[i]`).
    pub fn gather(&mut self, src: &[usize]) {
        let c = self.comps();
        let mut out = Vec::with_capacity(src.len() * c);
        for &s in src {
            out.extend_from_slice(&self.data[s * c..(s + 1) * c]);
        }
        self.data = out;
    }
    /// Like `gather`; `None` gives the default item.
    pub fn gather_opt(&mut self, src: &[Option<usize>]) {
        let c = self.comps();
        let d = self.data_type.default_item();
        let mut out = Vec::with_capacity(src.len() * c);
        for s in src {
            match s {
                Some(s) => out.extend_from_slice(&self.data[s * c..(s + 1) * c]),
                None => out.extend_from_slice(&d),
            }
        }
        self.data = out;
    }
    /// Keep the items where `keep[i]`.
    pub fn retain(&mut self, keep: &[bool]) {
        let src: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        self.gather(&src);
    }
    /// Add `n` default items.
    pub fn extend_default(&mut self, n: usize) {
        let d = self.data_type.default_item();
        for _ in 0..n {
            self.data.extend_from_slice(&d);
        }
    }
}

/// glTF skin data on vertices: sets of 4 joints and 4 weights (raw, before vertex groups).
#[derive(Clone, Debug, Default)]
pub struct SkinSet {
    pub joints: Vec<[u32; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[derive(Clone, Debug)]
pub struct ShapeKey {
    pub name: String,
    /// Absolute positions (Blender key block `co`).
    pub co: Vec<[f32; 3]>,
}

#[derive(Clone, Debug, Default)]
pub struct TopoMesh {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[u32; 2]>,
    /// Face start corners; `faces_len() + 1` items, the first is 0.
    pub face_offsets: Vec<u32>,
    pub corner_verts: Vec<u32>,
    pub corner_edges: Vec<u32>,
    pub material_index: Vec<i32>,
    pub sharp_face: Vec<bool>,
    /// Blender `sharp_edge` (one item for each edge), or empty when the mesh has no such attribute.
    pub sharp_edge: Vec<bool>,
    /// Blender `custom_normal` (corner domain, `short2` in the corner fan spaces), or None.
    pub custom_normals: Option<Vec<[i16; 2]>>,
    /// Material slots: scene material index, or None for an empty slot.
    pub materials: Vec<Option<usize>>,
    pub uv_layers: Vec<UvLayer>,
    /// The active UV map (Blender 5.2 keeps it by name): None gives the first map; `Some("")` is
    /// "no active map" (`uv_layers.active = None`). See `uv_active_index`.
    pub uv_active: Option<String>,
    /// The render (default) UV map, with the same rule as `uv_active`.
    pub uv_default: Option<String>,
    pub color_layers: Vec<ColorLayer>,
    /// glTF NORMAL of each vertex (the importer sets custom normals from them).
    pub vertex_normals: Option<Vec<[f32; 3]>>,
    /// Generic attributes (`Mesh.attributes` items that have no named field here).
    pub attrs: Vec<GenericAttr>,
    pub skin: Vec<SkinSet>,
    /// Vertex group names (Blender `Object.vertex_groups`; from the skin joints on import).
    pub vertex_groups: Vec<String>,
    /// Deform weights of each vertex (Blender `MDeformVert`): (group, weight) in insertion order.
    /// Empty when the mesh has no vertex groups.
    pub dverts: Vec<Vec<(u32, f32)>>,
    pub shape_keys: Vec<ShapeKey>,
    pub extras: Option<Value>,
    /// The builtin layers `sharp_edge`, `sharp_face` and `material_index` that exist on the mesh
    /// also with 0 items (a Blender `CustomData` layer stays on an empty domain). A layer with
    /// values for each item of its domain is present also without the flag; see `has_sharp_edge`.
    pub builtin_present: BuiltinLayers,
}

/// Bit set of builtin layers (`TopoMesh::builtin_present`). `Default` = no layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuiltinLayers(pub u8);

impl BuiltinLayers {
    pub const SHARP_EDGE: u8 = 1;
    pub const SHARP_FACE: u8 = 2;
    pub const MATERIAL_INDEX: u8 = 4;
    pub fn has(self, layer: u8) -> bool {
        self.0 & layer != 0
    }
    pub fn set(&mut self, layer: u8, on: bool) {
        if on {
            self.0 |= layer;
        } else {
            self.0 &= !layer;
        }
    }
}

/// How a glTF mesh came into a `TopoMesh` (for byte-identical save of unchanged meshes).
#[derive(Clone, Debug, Default)]
pub struct ImportReport {
    pub removed_faces: usize,
    pub removed_edges: usize,
    pub skinned: bool,
}

fn ordered(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// `power_of_2_min_i`: the largest power of 2 that is not more than n.
fn power_of_2_min(n: u32) -> u32 {
    if n == 0 {
        return 0;
    }
    1u32 << (31 - n.leading_zeros())
}

/// Number of edge hash sets that Blender uses (`get_parallel_maps_count`). Blender uses the
/// thread count of the process (`BLI_system_thread_count`); hcsmith uses the CPU count, or
/// `HCSMITH_BLENDER_THREADS` when set (to match `blender -t N`).
pub fn edge_map_count(faces: usize) -> u32 {
    if faces < 1000 {
        return 1;
    }
    let threads = std::env::var("HCSMITH_BLENDER_THREADS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1));
    power_of_2_min(threads.min(8).max(1))
}

/// Insertion-ordered set of ordered edges (Blender `VectorSet<OrderedEdge>`).
#[derive(Default)]
struct EdgeSet {
    list: Vec<(u32, u32)>,
    map: HashMap<(u32, u32), u32>,
}

impl EdgeSet {
    fn add(&mut self, e: (u32, u32)) -> bool {
        if self.map.contains_key(&e) {
            return false;
        }
        self.map.insert(e, self.list.len() as u32);
        self.list.push(e);
        true
    }
    fn index_of(&self, e: &(u32, u32)) -> Option<u32> {
        self.map.get(e).copied()
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

/// Blender `normalize_v3`: double length check, float scale.
pub fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let d = dot3(a, a);
    if d > 1.0e-35 {
        let l = d.sqrt();
        let f = 1.0 / l;
        [a[0] * f, a[1] * f, a[2] * f]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Blender `area_tri_v3`.
pub fn area_tri(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let n = cross3(sub3(a, b), sub3(b, c));
    len3(n) * 0.5
}

/// Blender `normal_tri_v3`.
pub fn normal_tri(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let n1 = sub3(a, b);
    let n2 = sub3(b, c);
    normalize3(cross3(n1, n2))
}

/// Blender `math::normal_tri` (C++ API): `normalize(cross(v1 - v2, v2 - v3))`, where normalize
/// divides each component by the length.
pub fn normal_tri_math(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let n = cross3(sub3(a, b), sub3(b, c));
    let d = dot3(n, n);
    if d > 1.0e-35 {
        let l = d.sqrt();
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Blender `math::safe_acos_approx` (BLI_math_base.hh).
pub fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    let a = (1.0 - m).sqrt() * (1.5707963267f32 + m * (-0.213300989f32 + m * (0.077980478f32 + m * -0.02164095f32)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

/// Blender `add_newell_cross_v3_v3v3`.
#[inline]
pub fn add_newell(n: &mut [f32; 3], prev: [f32; 3], cur: [f32; 3]) {
    n[0] += (prev[1] - cur[1]) * (prev[2] + cur[2]);
    n[1] += (prev[2] - cur[2]) * (prev[0] + cur[0]);
    n[2] += (prev[0] - cur[0]) * (prev[1] + cur[1]);
}

/// Blender `normal_quad_v3`.
pub fn normal_quad(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> [f32; 3] {
    let d1 = sub3(a, c);
    let d2 = sub3(b, d);
    normalize3(cross3(d1, d2))
}

/// Blender `normal_poly_v3` (Newell's method).
pub fn normal_poly(pts: &[[f32; 3]]) -> [f32; 3] {
    let mut n = [0f32; 3];
    let mut prev = pts[pts.len() - 1];
    for &cur in pts {
        // add_newell_cross_v3_v3v3
        n[0] += (prev[1] - cur[1]) * (prev[2] + cur[2]);
        n[1] += (prev[2] - cur[2]) * (prev[0] + cur[0]);
        n[2] += (prev[0] - cur[0]) * (prev[1] + cur[1]);
        prev = cur;
    }
    normalize3(n)
}

/// Blender `is_quad_flip_v3_first_third_fast`.
fn is_quad_flip_first_third(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], v4: [f32; 3]) -> bool {
    let d12 = sub3(v2, v1);
    let d13 = sub3(v3, v1);
    let d14 = sub3(v4, v1);
    let a = cross3(d12, d13);
    let b = cross3(d14, d13);
    dot3(a, b) > 0.0
}

impl TopoMesh {
    fn uv_named_index(&self, name: &Option<String>) -> Option<usize> {
        match name {
            None => (!self.uv_layers.is_empty()).then_some(0),
            Some(n) if n.is_empty() => None,
            // A name that a layer change removed falls back to the first map.
            Some(n) => self.uv_layers.iter().position(|l| &l.name == n).or((!self.uv_layers.is_empty()).then_some(0)),
        }
    }

    /// Index of the active UV map (`uv_layers.active_index`), or None (-1).
    pub fn uv_active_index(&self) -> Option<usize> {
        self.uv_named_index(&self.uv_active)
    }

    /// Index of the render UV map (`MeshUVLoopLayer.active_render`), or None.
    pub fn uv_default_index(&self) -> Option<usize> {
        self.uv_named_index(&self.uv_default)
    }

    /// Add a UV map (`ED_mesh_uv_add`): `init` copies the active map (else zeros). The new map becomes
    /// the active map and the render map when the mesh has none.
    pub fn uv_add(&mut self, name: &str, init: bool) -> usize {
        let n = self.corners_len();
        let data = match (init, self.uv_active_index()) {
            (true, Some(a)) => self.uv_layers[a].data.clone(),
            (true, None) => self.uv_reset_layout(),
            _ => vec![[0.0; 2]; n],
        };
        let had_active = self.uv_active_index().is_some();
        let had_default = self.uv_default_index().is_some();
        self.uv_layers.push(UvLayer { name: name.to_string(), data });
        if !had_active {
            self.uv_active = Some(name.to_string());
        }
        if !had_default {
            self.uv_default = Some(name.to_string());
        }
        self.uv_layers.len() - 1
    }

    /// `ED_mesh_uv_loop_reset`: the default UVs of a new map that copies no map. Triangles (0,0),
    /// (1,0), (1,1); quads (0,0), (1,0), (1,1), (0,1); larger faces a circle of radius 0.5.
    fn uv_reset_layout(&self) -> Vec<[f32; 2]> {
        let mut out = vec![[0.0f32; 2]; self.corners_len()];
        for f in 0..self.faces_len() {
            let r = self.face(f);
            let len = r.len();
            let fuv = &mut out[r.start..r.start + len];
            match len {
                3 => {
                    fuv[0] = [0.0, 0.0];
                    fuv[1] = [1.0, 0.0];
                    fuv[2] = [1.0, 1.0];
                }
                4 => {
                    fuv[0] = [0.0, 0.0];
                    fuv[1] = [1.0, 0.0];
                    fuv[2] = [1.0, 1.0];
                    fuv[3] = [0.0, 1.0];
                }
                n if n > 4 => {
                    let mut fac = 0.0f32;
                    let dfac = 1.0f32 / n as f32 * (std::f32::consts::PI * 2.0);
                    for uv in fuv.iter_mut() {
                        *uv = [0.5 * fac.sin() + 0.5, 0.5 * fac.cos() + 0.5];
                        fac += dfac;
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Remove a UV map. When it was the active (or render) map, the map at the same index (or the
    /// last map) takes its place (Blender 5.2, measured).
    pub fn uv_remove(&mut self, i: usize) {
        let act = self.uv_active_index();
        let def = self.uv_default_index();
        let explicit_none = |v: &Option<String>| matches!(v, Some(n) if n.is_empty());
        let (act_none, def_none) = (explicit_none(&self.uv_active), explicit_none(&self.uv_default));
        let act_name = act.map(|a| self.uv_layers[a].name.clone());
        let def_name = def.map(|a| self.uv_layers[a].name.clone());
        self.uv_layers.remove(i);
        let n = self.uv_layers.len();
        let next = |old: Option<usize>, name: Option<String>, none: bool| -> Option<String> {
            if none {
                return Some(String::new());
            }
            match old {
                Some(o) if o == i => (n > 0).then(|| self.uv_layers[i.min(n - 1)].name.clone()),
                _ => name,
            }
        };
        self.uv_active = next(act, act_name, act_none);
        self.uv_default = next(def, def_name, def_none);
    }

    pub fn new(name: &str) -> TopoMesh {
        TopoMesh { name: name.to_string(), face_offsets: vec![0], ..Default::default() }
    }

    pub fn verts_len(&self) -> usize {
        self.positions.len()
    }

    /// The mesh has a `sharp_edge` layer: one value for each edge, and the layer is not empty or
    /// has the flag (present on an empty edge domain).
    pub fn has_sharp_edge(&self) -> bool {
        self.sharp_edge.len() == self.edges.len() && (!self.sharp_edge.is_empty() || self.builtin_present.has(BuiltinLayers::SHARP_EDGE))
    }
    /// The mesh has a `sharp_face` layer (as `has_sharp_edge`, on the face domain).
    pub fn has_sharp_face(&self) -> bool {
        self.sharp_face.len() == self.faces_len() && (!self.sharp_face.is_empty() || self.builtin_present.has(BuiltinLayers::SHARP_FACE))
    }
    /// The mesh has a `material_index` layer (as `has_sharp_edge`, on the face domain).
    pub fn has_material_index(&self) -> bool {
        self.material_index.len() == self.faces_len() && (!self.material_index.is_empty() || self.builtin_present.has(BuiltinLayers::MATERIAL_INDEX))
    }
    /// Set the `sharp_edge` layer and its flag.
    pub fn set_sharp_edge(&mut self, v: Vec<bool>) {
        self.sharp_edge = v;
        self.builtin_present.set(BuiltinLayers::SHARP_EDGE, true);
    }
    /// Remove the `sharp_edge` layer and its flag.
    pub fn remove_sharp_edge(&mut self) {
        self.sharp_edge.clear();
        self.builtin_present.set(BuiltinLayers::SHARP_EDGE, false);
    }
    /// Importers: set the flag of each builtin layer that has a value other than the default
    /// (the layers that `Mesh.attributes` lists for a mesh with items).
    pub fn mark_builtin_present_from_values(&mut self) {
        let nf = self.faces_len();
        if self.sharp_edge.len() == self.edges.len() && !self.sharp_edge.is_empty() {
            self.builtin_present.set(BuiltinLayers::SHARP_EDGE, true);
        }
        if self.sharp_face.len() == nf && self.sharp_face.iter().any(|&x| x) {
            self.builtin_present.set(BuiltinLayers::SHARP_FACE, true);
        }
        if self.material_index.len() == nf && self.material_index.iter().any(|&x| x != 0) {
            self.builtin_present.set(BuiltinLayers::MATERIAL_INDEX, true);
        }
    }
    pub fn faces_len(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }
    pub fn corners_len(&self) -> usize {
        self.corner_verts.len()
    }
    pub fn face(&self, f: usize) -> std::ops::Range<usize> {
        self.face_offsets[f] as usize..self.face_offsets[f + 1] as usize
    }
    pub fn face_verts(&self, f: usize) -> &[u32] {
        &self.corner_verts[self.face(f)]
    }

    /// Blender `Mesh.from_pydata(vertices, edges, faces)` (shade flat, then `update(calc_edges)`).
    pub fn from_pydata(name: &str, verts: &[[f32; 3]], edges: &[[u32; 2]], faces: &[Vec<u32>]) -> Result<TopoMesh> {
        let mut m = TopoMesh::new(name);
        m.positions = verts.to_vec();
        let nv = verts.len() as u32;
        for e in edges {
            if e[0] >= nv || e[1] >= nv {
                return Err(Error::msg(format!("edge {:?} uses a vertex index out of range ({nv} vertices)", e)));
            }
        }
        m.edges = edges.to_vec();
        for f in faces {
            if f.len() < 3 {
                return Err(Error::msg(format!("a face needs 3 or more vertices; got {:?}", f)));
            }
            for &v in f {
                if v >= nv {
                    return Err(Error::msg(format!("face {:?} uses a vertex index out of range ({nv} vertices)", f)));
                }
            }
            m.corner_verts.extend_from_slice(f);
            m.face_offsets.push(m.corner_verts.len() as u32);
        }
        m.material_index = vec![0; faces.len()];
        m.sharp_face = vec![true; faces.len()];
        if !edges.is_empty() || !faces.is_empty() {
            m.calc_edges(true);
        }
        Ok(m)
    }

    /// Blender `bke::mesh_calc_edges(mesh, keep_existing_edges, ...)`.
    pub fn calc_edges(&mut self, keep_existing: bool) {
        let old_sharp: Option<HashMap<(u32, u32), bool>> = if keep_existing && self.sharp_edge.len() == self.edges.len() && !self.sharp_edge.is_empty() {
            let mut m = HashMap::new();
            for (e, &sh) in self.edges.iter().zip(&self.sharp_edge) {
                m.entry(ordered(e[0], e[1])).or_insert(sh);
            }
            Some(m)
        } else {
            None
        };
        let had_sharp = !self.sharp_edge.is_empty() || self.has_sharp_edge();
        let nmaps = edge_map_count(self.faces_len());
        let mask = nmaps - 1;
        let mut maps: Vec<EdgeSet> = (0..nmaps).map(|_| EdgeSet::default()).collect();
        let orig: Vec<(u32, u32)> = if keep_existing { self.edges.iter().map(|e| ordered(e[0], e[1])).collect() } else { vec![] };
        for &e in &orig {
            maps[(e.0 & mask) as usize].add(e);
        }
        let prefix: Vec<usize> = maps.iter().map(|m| m.list.len()).collect();
        let orig_unique: usize = prefix.iter().sum();
        let distinct = orig_unique == orig.len();
        for f in 0..self.faces_len() {
            let r = self.face(f);
            let n = r.len();
            for k in 0..n {
                let c = r.start + k;
                let prev = r.start + (k + n - 1) % n;
                let e = ordered(self.corner_verts[prev], self.corner_verts[c]);
                maps[(e.0 & mask) as usize].add(e);
            }
        }
        // Result order: kept original edges first (the first of equal ones), then the new edges of
        // map 0, map 1, ... in insertion order.
        let mut result: Vec<[u32; 2]> = Vec::new();
        // map index -> position in map -> result index
        let mut to_result: Vec<Vec<u32>> = maps.iter().map(|m| vec![u32::MAX; m.list.len()]).collect();
        if keep_existing {
            if distinct {
                for (i, e) in self.edges.iter().enumerate() {
                    let oe = ordered(e[0], e[1]);
                    let mi = (oe.0 & mask) as usize;
                    let pos = maps[mi].index_of(&oe).unwrap() as usize;
                    to_result[mi][pos] = i as u32;
                    result.push(*e);
                }
            } else {
                let mut seen = std::collections::HashSet::new();
                for e in self.edges.iter() {
                    let oe = ordered(e[0], e[1]);
                    if seen.insert(oe) {
                        let mi = (oe.0 & mask) as usize;
                        let pos = maps[mi].index_of(&oe).unwrap() as usize;
                        to_result[mi][pos] = result.len() as u32;
                        result.push(*e);
                    }
                }
            }
        }
        for (mi, m) in maps.iter().enumerate() {
            for pos in prefix_or_zero(&prefix, mi, keep_existing)..m.list.len() {
                let e = m.list[pos];
                to_result[mi][pos] = result.len() as u32;
                result.push([e.0, e.1]);
            }
        }
        self.sharp_edge = match &old_sharp {
            Some(m) => result.iter().map(|e| *m.get(&ordered(e[0], e[1])).unwrap_or(&false)).collect(),
            None if had_sharp => vec![false; result.len()],
            None => Vec::new(),
        };
        if self.attrs.iter().any(|a| a.domain == AttrDomain::Edge) {
            // Kept edges keep their items (the first of equal edges); new edges get the default.
            let mut old: HashMap<(u32, u32), usize> = HashMap::new();
            if keep_existing {
                for (i, e) in self.edges.iter().enumerate() {
                    old.entry(ordered(e[0], e[1])).or_insert(i);
                }
            }
            let src: Vec<Option<usize>> = result.iter().map(|e| old.get(&ordered(e[0], e[1])).copied()).collect();
            self.gather_edge_attrs(&src);
        }
        self.edges = result;
        self.corner_edges = vec![0; self.corner_verts.len()];
        for f in 0..self.faces_len() {
            let r = self.face(f);
            let n = r.len();
            for k in 0..n {
                let c = r.start + k;
                let next = r.start + (k + 1) % n;
                let e = ordered(self.corner_verts[c], self.corner_verts[next]);
                let mi = (e.0 & mask) as usize;
                let pos = maps[mi].index_of(&e).unwrap() as usize;
                self.corner_edges[c] = to_result[mi][pos];
            }
        }
    }

    /// Blender `Mesh.validate()` for the cases that glTF data can have. Returns (faces removed,
    /// edges removed).
    pub fn validate(&mut self) -> (usize, usize) {
        let ne = self.edges.len();
        let nv = self.positions.len() as u32;
        let mut edge_ok: Vec<bool> = self.edges.iter().map(|e| e[0] != e[1] && e[0] < nv && e[1] < nv).collect();
        {
            let mut seen = std::collections::HashSet::new();
            for (i, e) in self.edges.iter().enumerate() {
                if edge_ok[i] && !seen.insert(ordered(e[0], e[1])) {
                    edge_ok[i] = false;
                }
            }
        }
        let nf = self.faces_len();
        let mut face_ok = vec![true; nf];
        for f in 0..nf {
            let vs = self.face_verts(f);
            let mut set = std::collections::HashSet::new();
            if vs.iter().any(|&v| v >= nv || !set.insert(v)) {
                face_ok[f] = false;
            }
        }
        // Duplicate faces: rotate to the smallest index, walk toward the smaller neighbour.
        let mut seen_faces: HashMap<Vec<u32>, usize> = HashMap::new();
        for f in 0..nf {
            if !face_ok[f] {
                continue;
            }
            let vs = self.face_verts(f);
            let n = vs.len();
            let mut i_min = 0;
            for i in 1..n {
                if vs[i] < vs[i_min] {
                    i_min = i;
                }
            }
            let prev = vs[(i_min + n - 1) % n];
            let next = vs[(i_min + 1) % n];
            let key: Vec<u32> = if next < prev {
                (0..n).map(|i| vs[(i_min + i) % n]).collect()
            } else {
                (0..n).map(|i| vs[(i_min + n - i) % n]).collect()
            };
            if seen_faces.contains_key(&key) {
                face_ok[f] = false;
            } else {
                seen_faces.insert(key, f);
            }
        }
        let faces_removed = face_ok.iter().filter(|&&k| !k).count();
        if faces_removed > 0 {
            self.keep_faces(&face_ok);
        }
        let edges_removed = edge_ok.iter().filter(|&&k| !k).count();
        if edges_removed > 0 {
            self.retain_edge_attrs(&edge_ok);
            if self.sharp_edge.len() == edge_ok.len() {
                let mut i = 0;
                self.sharp_edge.retain(|_| {
                    let k = edge_ok[i];
                    i += 1;
                    k
                });
            }
            let mut i = 0;
            self.edges.retain(|_| {
                let k = edge_ok[i];
                i += 1;
                k
            });
        }
        // Faces may now miss edges (they used a removed edge) or have stale corner edges.
        if faces_removed > 0 || edges_removed > 0 || ne != self.edges.len() {
            self.calc_edges(true);
        }
        (faces_removed, edges_removed)
    }

    /// Keep only the faces where `keep[f]` (face and corner data follow). Edges stay.
    pub fn keep_faces(&mut self, keep: &[bool]) {
        let nf = self.faces_len();
        let mut offs = vec![0u32];
        let mut cv = Vec::new();
        let mut ce = Vec::new();
        let mut corner_map = Vec::new();
        let mut mi = Vec::new();
        let mut sh = Vec::new();
        let mut fsrc = Vec::new();
        for f in 0..nf {
            if !keep[f] {
                continue;
            }
            fsrc.push(f);
            for c in self.face(f) {
                cv.push(self.corner_verts[c]);
                if c < self.corner_edges.len() {
                    ce.push(self.corner_edges[c]);
                }
                corner_map.push(c);
            }
            offs.push(cv.len() as u32);
            mi.push(*self.material_index.get(f).unwrap_or(&0));
            sh.push(*self.sharp_face.get(f).unwrap_or(&false));
        }
        self.gather_corner_data(&corner_map);
        self.gather_face_attrs(&fsrc);
        self.face_offsets = offs;
        self.corner_verts = cv;
        self.corner_edges = ce;
        self.material_index = mi;
        self.sharp_face = sh;
    }

    /// New corner data from source corners (UV, corner colors, custom normals).
    pub fn gather_corner_data(&mut self, src: &[usize]) {
        for l in self.uv_layers.iter_mut() {
            l.data = src.iter().map(|&c| l.data[c]).collect();
        }
        for l in self.color_layers.iter_mut() {
            if l.domain == Domain::Corner {
                l.data = src.iter().map(|&c| l.data[c]).collect();
            }
        }
        if let Some(cn) = self.custom_normals.as_mut() {
            *cn = src.iter().map(|&c| cn[c]).collect();
        }
        for a in self.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Corner) {
            a.gather(src);
        }
    }

    /// New face data of the generic attributes from source faces.
    pub fn gather_face_attrs(&mut self, src: &[usize]) {
        for a in self.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Face) {
            a.gather(src);
        }
    }

    /// New edge data of the generic attributes from source edges (`None` = default item).
    pub fn gather_edge_attrs(&mut self, src: &[Option<usize>]) {
        for a in self.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Edge) {
            a.gather_opt(src);
        }
    }

    /// Keep the generic edge items where `keep[e]`.
    fn retain_edge_attrs(&mut self, keep: &[bool]) {
        for a in self.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Edge) {
            a.retain(keep);
        }
    }

    /// Generic attribute by name.
    pub fn attr(&self, name: &str) -> Option<&GenericAttr> {
        self.attrs.iter().find(|a| a.name == name)
    }

    /// Number of items in a domain.
    pub fn domain_len(&self, d: AttrDomain) -> usize {
        match d {
            AttrDomain::Point => self.positions.len(),
            AttrDomain::Edge => self.edges.len(),
            AttrDomain::Face => self.faces_len(),
            AttrDomain::Corner => self.corner_verts.len(),
        }
    }

    /// Loop triangles (Blender `Mesh.loop_triangles` / `corner_tris`, `mesh_tessellate.cc`): corner
    /// indices and the face of each triangle. Quads use the 0-2 split unless it is degenerate;
    /// n-gons use `BLI_polyfill_calc` on the projected corners (crate::polyfill).
    pub fn loop_triangles(&self) -> (Vec<[u32; 3]>, Vec<u32>) {
        let mut tris = Vec::new();
        let mut owner = Vec::new();
        for f in 0..self.faces_len() {
            let r = self.face(f);
            let s = r.start as u32;
            match r.len() {
                3 => {
                    tris.push([s, s + 1, s + 2]);
                    owner.push(f as u32);
                }
                4 => {
                    let p = |k: u32| self.positions[self.corner_verts[(s + k) as usize] as usize];
                    if is_quad_flip_first_third(p(0), p(1), p(2), p(3)) {
                        tris.push([s, s + 1, s + 3]);
                        tris.push([s + 1, s + 2, s + 3]);
                    } else {
                        tris.push([s, s + 1, s + 2]);
                        tris.push([s, s + 2, s + 3]);
                    }
                    owner.push(f as u32);
                    owner.push(f as u32);
                }
                _ => {
                    // mesh_calc_tessellation_for_face_impl: Newell normal (zero -> +Z), then
                    // axis_dominant_v3_to_m3_negate projection and BLI_polyfill_calc.
                    let pts: Vec<[f32; 3]> = self.face_verts(f).iter().map(|&v| self.positions[v as usize]).collect();
                    for t in crate::polyfill::polyfill_calc_poly_v3(&pts, self.face_normal_true(f)) {
                        tris.push([s + t[0], s + t[1], s + t[2]]);
                        owner.push(f as u32);
                    }
                }
            }
        }
        (tris, owner)
    }

    /// Face normal (Blender `bke::mesh::face_normal_calc`: triangles use `math::normal_tri`, which
    /// divides by the length; a zero normal becomes (0, 0, 1)).
    pub fn face_normal(&self, f: usize) -> [f32; 3] {
        let vs = self.face_verts(f);
        let p = |k: usize| self.positions[vs[k] as usize];
        let mut n = match vs.len() {
            3 => normal_tri_math(p(0), p(1), p(2)),
            4 => normal_quad(p(0), p(1), p(2), p(3)),
            _ => normal_poly(&vs.iter().map(|&v| self.positions[v as usize]).collect::<Vec<_>>()),
        };
        if n == [0.0, 0.0, 0.0] {
            n[2] = 1.0;
        }
        n
    }

    /// Cached face normal of a Blender mesh (`Mesh::face_normals_true`, `normals_calc_faces`):
    /// Newell's method for all face sizes; a zero normal becomes (0, 0, 1). The importer, the
    /// vertex normals and the corner normals use this one; `MeshPolygon.normal` uses `face_normal`.
    pub fn face_normal_true(&self, f: usize) -> [f32; 3] {
        let vs = self.face_verts(f);
        let mut n = [0f32; 3];
        let mut prev = self.positions[vs[vs.len() - 1] as usize];
        for &v in vs {
            let cur = self.positions[v as usize];
            add_newell(&mut n, prev, cur);
            prev = cur;
        }
        let mut r = normalize3(n);
        if r == [0.0, 0.0, 0.0] {
            r[2] = 1.0;
        }
        r
    }

    /// BMesh face area (`BM_face_calc_area`: Newell sum from the first corner, all face sizes).
    /// Blender `bke::mesh::face_center_calc` (`MeshPolygon.center`): tri and quad with
    /// `mid_v3_v3v3v3(v3)` (sum, then divide by 3 or 4); larger faces add `position * (1.0f / n)`
    /// in corner order (`face_center_calc_ngon`).
    pub fn face_center_calc(&self, f: usize) -> [f32; 3] {
        let vs = self.face_verts(f);
        let p = |i: usize| self.positions[vs[i] as usize];
        match vs.len() {
            3 => {
                let (a, b, c) = (p(0), p(1), p(2));
                [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
            }
            4 => {
                let (a, b, c, d) = (p(0), p(1), p(2), p(3));
                [(a[0] + b[0] + c[0] + d[0]) / 4.0, (a[1] + b[1] + c[1] + d[1]) / 4.0, (a[2] + b[2] + c[2] + d[2]) / 4.0]
            }
            n => {
                let w = 1.0f32 / n as f32;
                let mut c = [0f32; 3];
                for i in 0..n {
                    let q = p(i);
                    c[0] += q[0] * w;
                    c[1] += q[1] * w;
                    c[2] += q[2] * w;
                }
                c
            }
        }
    }

    /// Blender `BM_face_calc_center_median` (`BMFace.calc_center_median`): sum in corner order,
    /// then multiply by `1.0f / n`.
    pub fn face_center_median_bmesh(&self, f: usize) -> [f32; 3] {
        let vs = self.face_verts(f);
        let mut c = [0f32; 3];
        for &v in vs {
            let q = self.positions[v as usize];
            c[0] += q[0];
            c[1] += q[1];
            c[2] += q[2];
        }
        let w = 1.0f32 / vs.len().max(1) as f32;
        [c[0] * w, c[1] * w, c[2] * w]
    }

    pub fn face_area_bmesh(&self, f: usize) -> f32 {
        let vs = self.face_verts(f);
        let k = vs.len();
        let mut n = [0f32; 3];
        for i in 0..k {
            add_newell(&mut n, self.positions[vs[i] as usize], self.positions[vs[(i + 1) % k] as usize]);
        }
        len3(n) * 0.5
    }

    /// Face area (Blender `BM_face_calc_area` for triangles; `area_poly_v3` otherwise).
    pub fn face_area(&self, f: usize) -> f32 {
        let vs = self.face_verts(f);
        let p = |k: usize| self.positions[vs[k] as usize];
        if vs.len() == 3 {
            return area_tri(p(0), p(1), p(2));
        }
        // area_poly_v3: cross_poly_v3 (Newell, from the last corner), len * 0.5
        let mut n = [0f32; 3];
        let mut prev = p(vs.len() - 1);
        for k in 0..vs.len() {
            let cur = p(k);
            add_newell(&mut n, prev, cur);
            prev = cur;
        }
        len3(n) * 0.5
    }

    /// Number of faces that use each edge.
    pub fn edge_face_counts(&self) -> Vec<u32> {
        let mut c = vec![0u32; self.edges.len()];
        for &e in &self.corner_edges {
            if (e as usize) < c.len() {
                c[e as usize] += 1;
            }
        }
        c
    }

    /// Faces that use each vertex (count).
    pub fn vert_face_counts(&self) -> Vec<u32> {
        let mut c = vec![0u32; self.positions.len()];
        for f in 0..self.faces_len() {
            for &v in self.face_verts(f) {
                c[v as usize] += 1;
            }
        }
        c
    }

    /// Blender `Mesh.transform(matrix)`: p' = M p (column-major 4x4, float math as
    /// `math::transform_point`). Shape keys follow. Custom normals turn with the 3x3 part.
    pub fn transform(&mut self, m: &[[f32; 4]; 4]) {
        self.transform_keys(m, true)
    }

    /// `BKE_mesh_transform(mesh, mat, do_keys)`: with `keys` false the shape key blocks do not move.
    /// The reference key is the mesh positions in hcsmith, so it moves with the mesh (Blender keeps
    /// the reference key block data).
    pub fn transform_keys(&mut self, m: &[[f32; 4]; 4], keys: bool) {
        let tp = |p: [f32; 3]| -> [f32; 3] {
            let mut r = [0f32; 3];
            for i in 0..3 {
                r[i] = p[0] * m[0][i] + p[1] * m[1][i] + p[2] * m[2][i] + m[3][i];
            }
            r
        };
        for p in self.positions.iter_mut() {
            *p = tp(*p);
        }
        if keys {
            for k in self.shape_keys.iter_mut() {
                for p in k.co.iter_mut() {
                    *p = tp(*p);
                }
            }
        }
        if let Some(ns) = self.vertex_normals.as_mut() {
            // Inverse transpose of the 3x3 part.
            let a = [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]];
            let inv_t = inv_transpose3(&a);
            for n in ns.iter_mut() {
                let mut r = [0f32; 3];
                for i in 0..3 {
                    r[i] = n[0] * inv_t[0][i] + n[1] * inv_t[1][i] + n[2] * inv_t[2][i];
                }
                *n = normalize3(r);
            }
        }
    }

    /// Blender `Mesh.flip_normals()` (`bke::mesh_flip_faces`): each face keeps its first corner and
    /// reverses the others.
    pub fn flip_normals(&mut self) {
        for f in 0..self.faces_len() {
            let r = self.face(f);
            if r.len() < 2 {
                continue;
            }
            self.corner_verts[r.start + 1..r.end].reverse();
            if self.corner_edges.len() == self.corner_verts.len() {
                self.corner_edges[r.clone()].reverse();
            }
            for l in self.uv_layers.iter_mut() {
                l.data[r.start + 1..r.end].reverse();
            }
            for l in self.color_layers.iter_mut() {
                if l.domain == Domain::Corner {
                    l.data[r.start + 1..r.end].reverse();
                }
            }
            if let Some(cn) = self.custom_normals.as_mut() {
                cn[r.start + 1..r.end].reverse();
            }
            for a in self.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Corner) {
                let c = a.comps();
                let rows: Vec<u32> = a.data[(r.start + 1) * c..r.end * c].to_vec();
                let n = rows.len() / c;
                for k in 0..n {
                    let dst = (r.start + 1 + k) * c;
                    a.data[dst..dst + c].copy_from_slice(&rows[(n - 1 - k) * c..(n - k) * c]);
                }
            }
        }
    }

    /// Append another mesh (like `bmesh.from_mesh` on a non-empty BMesh). Layers are merged by name;
    /// a layer that one mesh does not have gets zeros (UV) or white (color). Material slots are
    /// merged (like an object join); `append_raw` keeps the material indices as they are.
    pub fn append(&mut self, o: &TopoMesh) {
        self.append_with(o, true)
    }

    /// `bmesh.from_mesh`: material indices are copied without a change, slots do not change.
    pub fn append_raw(&mut self, o: &TopoMesh) {
        self.append_with(o, false)
    }

    fn append_with(&mut self, o: &TopoMesh, merge_slots: bool) {
        // A mesh without UV maps takes the active and render map names of the appended mesh.
        if self.uv_layers.is_empty() {
            self.uv_active = o.uv_active.clone();
            self.uv_default = o.uv_default.clone();
        }
        let vo = self.positions.len() as u32;
        let eo = self.edges.len() as u32;
        let co = self.corner_verts.len() as u32;
        let ncorner_self = self.corner_verts.len();
        let ncorner_o = o.corner_verts.len();
        let nv_self = self.positions.len();
        let nf_self = self.faces_len();
        // The joined mesh has the builtin layers of both meshes (copies keep the flags).
        self.builtin_present.0 |= o.builtin_present.0;
        self.positions.extend_from_slice(&o.positions);
        let ne_self = self.edges.len();
        if !self.sharp_edge.is_empty() || !o.sharp_edge.is_empty() || self.has_sharp_edge() || o.has_sharp_edge() {
            if self.sharp_edge.len() != ne_self {
                self.sharp_edge = vec![false; ne_self];
            }
            if o.sharp_edge.len() == o.edges.len() {
                self.sharp_edge.extend_from_slice(&o.sharp_edge);
            } else {
                self.sharp_edge.extend(std::iter::repeat_n(false, o.edges.len()));
            }
        }
        match (&mut self.custom_normals, &o.custom_normals) {
            (Some(a), Some(b)) => a.extend_from_slice(b),
            (Some(a), None) => a.extend(std::iter::repeat_n([0i16; 2], ncorner_o)),
            (None, Some(b)) => {
                let mut v = vec![[0i16; 2]; ncorner_self];
                v.extend_from_slice(b);
                self.custom_normals = Some(v);
            }
            (None, None) => {}
        }
        self.edges.extend(o.edges.iter().map(|e| [e[0] + vo, e[1] + vo]));
        self.corner_verts.extend(o.corner_verts.iter().map(|v| v + vo));
        self.corner_edges.extend(o.corner_edges.iter().map(|e| e + eo));
        for &off in &o.face_offsets[1..] {
            self.face_offsets.push(off + co);
        }
        // Material slots: append the other slots that are not here (by value), remap indices.
        if !merge_slots {
            let nf_o = o.face_offsets.len().saturating_sub(1);
            self.material_index.extend((0..nf_o).map(|f| *o.material_index.get(f).unwrap_or(&0)));
        }
        let mut slot_map = Vec::new();
        for s in o.materials.iter().filter(|_| merge_slots) {
            let i = match self.materials.iter().position(|x| x == s) {
                Some(i) => i,
                None => {
                    self.materials.push(*s);
                    self.materials.len() - 1
                }
            };
            slot_map.push(i as i32);
        }
        if merge_slots {
            self.material_index.extend(o.material_index.iter().map(|&m| *slot_map.get(m.max(0) as usize).unwrap_or(&0)));
        }
        self.sharp_face.extend_from_slice(&o.sharp_face);
        // UV layers by name.
        let mut names: Vec<String> = self.uv_layers.iter().map(|l| l.name.clone()).collect();
        for l in &o.uv_layers {
            if !names.contains(&l.name) {
                names.push(l.name.clone());
                self.uv_layers.push(UvLayer { name: l.name.clone(), data: vec![[0.0, 0.0]; ncorner_self] });
            }
        }
        for l in self.uv_layers.iter_mut() {
            match o.uv_layers.iter().find(|x| x.name == l.name) {
                Some(x) => l.data.extend_from_slice(&x.data),
                None => l.data.extend(std::iter::repeat_n([0.0, 0.0], ncorner_o)),
            }
        }
        let mut cnames: Vec<String> = self.color_layers.iter().map(|l| l.name.clone()).collect();
        for l in &o.color_layers {
            if !cnames.contains(&l.name) {
                cnames.push(l.name.clone());
                let n = if l.domain == Domain::Corner { ncorner_self } else { nv_self };
                self.color_layers.push(ColorLayer { name: l.name.clone(), domain: l.domain, data: vec![[1.0; 4]; n], byte: l.byte });
            }
        }
        for l in self.color_layers.iter_mut() {
            let n = if l.domain == Domain::Corner { ncorner_o } else { o.positions.len() };
            match o.color_layers.iter().find(|x| x.name == l.name && x.domain == l.domain) {
                Some(x) => l.data.extend_from_slice(&x.data),
                None => l.data.extend(std::iter::repeat_n([1.0; 4], n)),
            }
        }
        match (&mut self.vertex_normals, &o.vertex_normals) {
            (Some(a), Some(b)) => a.extend_from_slice(b),
            (Some(a), None) => a.extend(std::iter::repeat_n([0.0; 3], o.positions.len())),
            (None, Some(b)) if nv_self == 0 => self.vertex_normals = Some(b.clone()),
            (None, Some(_)) => self.vertex_normals = None,
            (None, None) => {}
        }
        // Generic attributes: merged by name (domain and type must match); the missing part gets
        // default items (like an object join).
        let sizes_o = [o.positions.len(), o.edges.len(), o.faces_len(), ncorner_o];
        let sizes_self = [nv_self, ne_self, nf_self, ncorner_self];
        let di = |d: AttrDomain| match d {
            AttrDomain::Point => 0,
            AttrDomain::Edge => 1,
            AttrDomain::Face => 2,
            AttrDomain::Corner => 3,
        };
        for a in self.attrs.iter_mut() {
            match o.attrs.iter().find(|x| x.name == a.name && x.domain == a.domain && x.data_type == a.data_type) {
                Some(x) => a.data.extend_from_slice(&x.data),
                None => a.extend_default(sizes_o[di(a.domain)]),
            }
        }
        for x in &o.attrs {
            if !self.attrs.iter().any(|a| a.name == x.name) {
                let mut a = GenericAttr::new(&x.name, x.domain, x.data_type, sizes_self[di(x.domain)]);
                a.data.extend_from_slice(&x.data);
                self.attrs.push(a);
            }
        }
        // Vertex groups: merged by name (object join); the weights of `o` get the new indices.
        if !o.vertex_groups.is_empty() || !self.vertex_groups.is_empty() {
            let remap: Vec<u32> = o
                .vertex_groups
                .iter()
                .map(|g| match self.vertex_groups.iter().position(|x| x == g) {
                    Some(i) => i as u32,
                    None => {
                        self.vertex_groups.push(g.clone());
                        (self.vertex_groups.len() - 1) as u32
                    }
                })
                .collect();
            if self.dverts.len() != nv_self {
                self.dverts = vec![Vec::new(); nv_self];
            }
            if o.dverts.len() == o.positions.len() {
                self.dverts.extend(o.dverts.iter().map(|dv| dv.iter().map(|&(g, w)| (remap[g as usize], w)).collect::<Vec<_>>()));
            } else {
                self.dverts.extend(std::iter::repeat_n(Vec::new(), o.positions.len()));
            }
        }
        // Shape keys and skin data stay only when `self` was empty (bmesh.from_mesh into a new
        // BMesh, then to_mesh).
        if nv_self == 0 {
            self.shape_keys = o.shape_keys.clone();
            self.skin = o.skin.clone();
        } else {
            self.skin.clear();
            self.shape_keys.clear();
        }
    }

    /// `bmesh.ops.remove_doubles(bm, verts=all, dist)`: Blender's duplicate search (KD-tree, the
    /// target rule of `bmesh_find_doubles_by_distance_impl`) and `weld_verts`. Returns the number of
    /// removed vertices. Vertex and face order stay (removed items drop out); edges that welding
    /// makes are added after the kept edges.
    pub fn remove_doubles(&mut self, dist: f32) -> usize {
        let targets = self.find_doubles(dist);
        self.weld(&targets)
    }

    /// Target of each vertex (`None` = keeps itself) for `remove_doubles`.
    pub fn find_doubles(&self, dist: f32) -> Vec<Option<u32>> {
        let all: Vec<u32> = (0..self.positions.len() as u32).collect();
        self.find_doubles_in(&all, dist)
    }

    /// `bmesh.ops.find_doubles(bm, verts=verts, dist)`: only the given vertices (in the given order,
    /// like the operator slot) take part; the KD-tree indices and the "lowest index" rule of
    /// `bmesh_find_doubles_by_distance_impl` use the position in `verts`. Returns the target of each
    /// mesh vertex (`None` = no change).
    pub fn find_doubles_in(&self, verts: &[u32], dist: f32) -> Vec<Option<u32>> {
        let n = verts.len();
        let mut tree = KdTree::new(n);
        for (i, &v) in verts.iter().enumerate() {
            tree.insert(i as i32, self.positions[v as usize]);
        }
        tree.balance();
        let mut dup = vec![-1i32; n];
        tree.calc_duplicates_bmesh(dist, &mut dup, false);
        let mut out = vec![None; self.positions.len()];
        for i in 0..n {
            if dup[i] != -1 && dup[i] != i as i32 {
                out[verts[i] as usize] = Some(verts[dup[i] as usize]);
            }
        }
        out
    }

    /// `bmesh.ops.remove_doubles(bm, verts=verts, dist)` on a vertex subset. Returns the number of
    /// removed vertices.
    pub fn remove_doubles_in(&mut self, verts: &[u32], dist: f32) -> usize {
        let targets = self.find_doubles_in(verts, dist);
        self.weld(&targets)
    }

    /// bmesh `weld_verts` with a target map. Returns the number of removed vertices.
    pub fn weld(&mut self, target: &[Option<u32>]) -> usize {
        let nv = self.positions.len();
        let del: Vec<bool> = target.iter().map(|t| t.is_some()).collect();
        let removed = del.iter().filter(|&&d| d).count();
        if removed == 0 {
            return 0;
        }
        let map = |v: u32| -> u32 { target[v as usize].unwrap_or(v) };
        // Edges: kept edges in order, then new edges in creation order. Old edges with a deleted
        // vertex go; collapsed ones too.
        let mut edge_set: HashMap<(u32, u32), u32> = HashMap::new();
        let mut new_edges: Vec<[u32; 2]> = Vec::new();
        let mut keep_edge = vec![true; self.edges.len()];
        for (i, e) in self.edges.iter().enumerate() {
            edge_set.insert(ordered(e[0], e[1]), i as u32);
            if del[e[0] as usize] || del[e[1] as usize] {
                keep_edge[i] = false;
            }
        }
        let mut created: Vec<(u32, u32)> = Vec::new();
        for e in self.edges.iter() {
            if del[e[0] as usize] || del[e[1] as usize] {
                let (a, b) = (map(e[0]), map(e[1]));
                if a != b {
                    let k = ordered(a, b);
                    if !edge_set.contains_key(&k) {
                        edge_set.insert(k, u32::MAX);
                        created.push(k);
                        new_edges.push([a, b]);
                    }
                }
            }
        }
        // Faces: rebuild faces that use a deleted vertex (skip collapsed corners). Faces with fewer
        // than 3 corners go; a face equal (same vertex set) to an existing face goes.
        let nf = self.faces_len();
        let mut face_keep = vec![true; nf];
        let mut new_corners: Vec<Option<Vec<usize>>> = vec![None; nf];
        let mut face_sets: HashMap<Vec<u32>, Vec<usize>> = HashMap::new();
        let key_of = |vs: &[u32]| -> Vec<u32> {
            let mut k = vs.to_vec();
            k.sort_unstable();
            k
        };
        for f in 0..nf {
            face_sets.entry(key_of(self.face_verts(f))).or_default().push(f);
        }
        let mut face_merge: Vec<(usize, usize)> = Vec::new();
        for f in 0..nf {
            let r = self.face(f);
            if !self.corner_verts[r.clone()].iter().any(|&v| del[v as usize]) {
                continue;
            }
            let n = r.len();
            let mut corners = Vec::new();
            let mut verts = Vec::new();
            let mut bail = false;
            for k in 0..n {
                let c = r.start + k;
                let nx = r.start + (k + 1) % n;
                let (vc, vn) = (map(self.corner_verts[c]), map(self.corner_verts[nx]));
                if vc == vn {
                    continue;
                }
                if verts.contains(&vc) {
                    bail = true;
                    break;
                }
                verts.push(vc);
                corners.push(c);
            }
            if bail || corners.len() < 3 {
                face_keep[f] = false;
                continue;
            }
            let key = key_of(&verts);
            // `BM_face_exists`: a kept face (not this one) with the same vertex cycle (either
            // direction) wins; its flags merge with this face (`BM_elem_flag_merge_ex`: smooth is
            // OR, so `sharp_face` is AND).
            let found = face_sets.get(&key).and_then(|v| {
                v.iter().copied().find(|&g| {
                    if g == f || !face_keep[g] {
                        return false;
                    }
                    let cur: Vec<u32> = match &new_corners[g] {
                        Some(cs) => cs.iter().map(|&c| map(self.corner_verts[c])).collect(),
                        None => self.face_verts(g).to_vec(),
                    };
                    same_cycle(&verts, &cur)
                })
            });
            if let Some(g) = found {
                face_keep[f] = false;
                face_merge.push((g, f));
                continue;
            }
            face_sets.entry(key).or_default().push(f);
            new_corners[f] = Some(corners);
        }
        // Old face sets keyed by their original vertices also contain faces that we just rebuilt;
        // that is harmless because a rebuilt face never has a deleted vertex in its new key.
        if self.sharp_face.len() == nf {
            for &(g, f) in &face_merge {
                self.sharp_face[g] = self.sharp_face[g] && self.sharp_face[f];
            }
        }
        let mut offs = vec![0u32];
        let mut cv = Vec::new();
        let mut corner_src = Vec::new();
        let mut mi = Vec::new();
        let mut sh = Vec::new();
        let mut fsrc = Vec::new();
        for f in 0..nf {
            if !face_keep[f] {
                continue;
            }
            fsrc.push(f);
            let cs: Vec<usize> = match &new_corners[f] {
                Some(c) => c.clone(),
                None => self.face(f).collect(),
            };
            for c in cs {
                cv.push(map(self.corner_verts[c]));
                corner_src.push(c);
            }
            offs.push(cv.len() as u32);
            mi.push(*self.material_index.get(f).unwrap_or(&0));
            sh.push(*self.sharp_face.get(f).unwrap_or(&false));
        }
        self.gather_corner_data(&corner_src);
        self.gather_face_attrs(&fsrc);
        self.face_offsets = offs;
        self.corner_verts = cv;
        self.material_index = mi;
        self.sharp_face = sh;
        // Edges: kept old, then created.
        let mut edges: Vec<[u32; 2]> = self.edges.iter().zip(&keep_edge).filter(|(_, k)| **k).map(|(e, _)| *e).collect();
        if self.sharp_edge.len() == keep_edge.len() && !self.sharp_edge.is_empty() {
            // A created edge copies the flags of the old edge that made it; then the flags of
            // each old edge merge into its new edge (`BM_elem_flag_merge_ex`: smooth is OR, so
            // `sharp_edge` is AND). This also changes kept edges that a merged edge finds.
            let mut sh: Vec<bool> = self.sharp_edge.iter().zip(&keep_edge).filter(|(_, k)| **k).map(|(s, _)| *s).collect();
            let nkept = sh.len();
            let mut newidx = vec![u32::MAX; keep_edge.len()];
            let mut k = 0u32;
            for i in 0..keep_edge.len() {
                if keep_edge[i] {
                    newidx[i] = k;
                    k += 1;
                }
            }
            let created_pos: HashMap<(u32, u32), usize> = new_edges.iter().enumerate().map(|(j, e)| (ordered(e[0], e[1]), nkept + j)).collect();
            sh.extend(std::iter::repeat_n(false, new_edges.len()));
            let mut first = vec![true; new_edges.len()];
            for (i, e) in self.edges.iter().enumerate() {
                if keep_edge[i] {
                    continue;
                }
                let (a, b) = (map(e[0]), map(e[1]));
                if a == b {
                    continue;
                }
                let key = ordered(a, b);
                let t = match edge_set.get(&key) {
                    Some(&ix) if ix != u32::MAX && keep_edge[ix as usize] => newidx[ix as usize] as usize,
                    _ => match created_pos.get(&key) {
                        Some(&t) => t,
                        None => continue,
                    },
                };
                if t >= nkept && first[t - nkept] {
                    first[t - nkept] = false;
                    sh[t] = self.sharp_edge[i];
                } else {
                    sh[t] = sh[t] && self.sharp_edge[i];
                }
            }
            self.sharp_edge = sh;
        }
        if self.attrs.iter().any(|a| a.domain == AttrDomain::Edge) {
            // Kept edges keep their items; a merged edge takes the item of the old edge that it
            // came from (the first one).
            let mut src: Vec<Option<usize>> = (0..keep_edge.len()).filter(|&i| keep_edge[i]).map(Some).collect();
            let mut from: HashMap<(u32, u32), usize> = HashMap::new();
            for (i, e) in self.edges.iter().enumerate() {
                if !keep_edge[i] {
                    let (a, b) = (map(e[0]), map(e[1]));
                    from.entry(ordered(a, b)).or_insert(i);
                }
            }
            src.extend(new_edges.iter().map(|e| from.get(&ordered(e[0], e[1])).copied()));
            self.gather_edge_attrs(&src);
        }
        edges.extend(new_edges);
        self.edges = edges;
        let _ = created;
        // Vertices: compact.
        let mut vmap = vec![u32::MAX; nv];
        let mut k = 0u32;
        for i in 0..nv {
            if !del[i] {
                vmap[i] = k;
                k += 1;
            }
        }
        self.compact_verts(&vmap);
        self.recalc_corner_edges();
        removed
    }

    /// Remove vertices whose new index is `u32::MAX`; remap the others. The caller must make sure
    /// that no edge or face uses a removed vertex.
    fn compact_verts(&mut self, vmap: &[u32]) {
        let keep: Vec<bool> = vmap.iter().map(|&m| m != u32::MAX).collect();
        let filt3 = |v: &Vec<[f32; 3]>| -> Vec<[f32; 3]> { v.iter().zip(&keep).filter(|(_, k)| **k).map(|(x, _)| *x).collect() };
        self.positions = filt3(&self.positions);
        if let Some(n) = &self.vertex_normals {
            self.vertex_normals = Some(filt3(n));
        }
        for sk in self.shape_keys.iter_mut() {
            sk.co = sk.co.iter().zip(&keep).filter(|(_, k)| **k).map(|(x, _)| *x).collect();
        }
        for l in self.color_layers.iter_mut() {
            if l.domain == Domain::Point {
                l.data = l.data.iter().zip(&keep).filter(|(_, k)| **k).map(|(x, _)| *x).collect();
            }
        }
        for a in self.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Point) {
            a.retain(&keep);
        }
        if self.dverts.len() == keep.len() {
            self.dverts = std::mem::take(&mut self.dverts).into_iter().zip(&keep).filter(|(_, k)| **k).map(|(x, _)| x).collect();
        }
        for s in self.skin.iter_mut() {
            s.joints = s.joints.iter().zip(&keep).filter(|(_, k)| **k).map(|(x, _)| *x).collect();
            s.weights = s.weights.iter().zip(&keep).filter(|(_, k)| **k).map(|(x, _)| *x).collect();
        }
        for e in self.edges.iter_mut() {
            *e = [vmap[e[0] as usize], vmap[e[1] as usize]];
        }
        for v in self.corner_verts.iter_mut() {
            *v = vmap[*v as usize];
        }
    }

    /// Corner edges from the current edge list (each corner edge must exist).
    pub fn recalc_corner_edges(&mut self) {
        let mut idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(self.edges.len());
        for (i, e) in self.edges.iter().enumerate() {
            idx.entry(ordered(e[0], e[1])).or_insert(i as u32);
        }
        let mut missing = false;
        self.corner_edges = vec![0; self.corner_verts.len()];
        for f in 0..self.faces_len() {
            let r = self.face(f);
            let n = r.len();
            for k in 0..n {
                let c = r.start + k;
                let nx = r.start + (k + 1) % n;
                match idx.get(&ordered(self.corner_verts[c], self.corner_verts[nx])) {
                    Some(&e) => self.corner_edges[c] = e,
                    None => missing = true,
                }
            }
        }
        if missing {
            self.calc_edges(true);
        }
    }

    /// `bmesh.ops.delete(context='VERTS')`: remove the vertices, their edges and their faces.
    pub fn delete_verts(&mut self, remove: &[bool]) {
        let nf = self.faces_len();
        let keep_f: Vec<bool> = (0..nf).map(|f| !self.face_verts(f).iter().any(|&v| remove[v as usize])).collect();
        self.keep_faces(&keep_f);
        let keep_e: Vec<bool> = self.edges.iter().map(|e| !remove[e[0] as usize] && !remove[e[1] as usize]).collect();
        self.retain_edge_attrs(&keep_e);
        if self.sharp_edge.len() == self.edges.len() && !self.sharp_edge.is_empty() {
            let keep: Vec<bool> = keep_e.clone();
            let mut i = 0;
            self.sharp_edge.retain(|_| {
                let k = keep[i];
                i += 1;
                k
            });
        }
        self.edges.retain(|e| !remove[e[0] as usize] && !remove[e[1] as usize]);
        let mut vmap = vec![u32::MAX; self.positions.len()];
        let mut k = 0;
        for (i, &r) in remove.iter().enumerate() {
            if !r {
                vmap[i] = k;
                k += 1;
            }
        }
        self.compact_verts(&vmap);
        self.recalc_corner_edges();
    }

    /// `bmesh.ops.delete(context='FACES_ONLY')`: remove the faces; edges and vertices stay.
    pub fn delete_faces_only(&mut self, remove: &[bool]) {
        let keep: Vec<bool> = remove.iter().map(|r| !r).collect();
        self.keep_faces(&keep);
        self.recalc_corner_edges();
    }

    /// `bmesh.ops.delete(context='FACES')`: remove the faces, then edges and vertices that no other
    /// face uses (loose edges and vertices that were loose before stay).
    pub fn delete_faces(&mut self, remove: &[bool]) {
        let nv = self.positions.len();
        let mut used_before_v = vec![false; nv];
        let mut used_before_e = vec![false; self.edges.len()];
        for f in 0..self.faces_len() {
            for c in self.face(f) {
                used_before_v[self.corner_verts[c] as usize] = true;
                if let Some(&e) = self.corner_edges.get(c) {
                    used_before_e[e as usize] = true;
                }
            }
        }
        let keep: Vec<bool> = remove.iter().map(|r| !r).collect();
        self.keep_faces(&keep);
        let mut used_v = vec![false; nv];
        let mut used_e = vec![false; self.edges.len()];
        for c in 0..self.corner_verts.len() {
            used_v[self.corner_verts[c] as usize] = true;
            if let Some(&e) = self.corner_edges.get(c) {
                used_e[e as usize] = true;
            }
        }
        let keep_e: Vec<bool> = (0..used_e.len()).map(|i| used_e[i] || !used_before_e[i]).collect();
        self.retain_edge_attrs(&keep_e);
        if self.sharp_edge.len() == used_e.len() && !self.sharp_edge.is_empty() {
            let mut i = 0;
            self.sharp_edge.retain(|_| {
                let k = used_e[i] || !used_before_e[i];
                i += 1;
                k
            });
        }
        let mut i = 0;
        self.edges.retain(|_| {
            let k = used_e[i] || !used_before_e[i];
            i += 1;
            k
        });
        for e in &self.edges {
            used_v[e[0] as usize] = true;
            used_v[e[1] as usize] = true;
        }
        let mut vmap = vec![u32::MAX; nv];
        let mut k = 0;
        for v in 0..nv {
            if used_v[v] || !used_before_v[v] {
                vmap[v] = k;
                k += 1;
            }
        }
        self.compact_verts(&vmap);
        self.recalc_corner_edges();
    }

    /// `bmesh.ops.triangulate(bm, faces=all, quad_method='BEAUTY', ngon_method='BEAUTY')`.
    pub fn triangulate(&mut self) {
        self.triangulate_bmesh(None, QuadMethod::Beauty, NgonMethod::Beauty);
    }

    /// `bmesh.ops.triangulate` (`BM_mesh_triangulate` / `BM_face_triangulate`) on the faces where
    /// `faces[f]` (all faces when None), then `bm.to_mesh`. Order rules of the BMesh pools:
    /// - A triangulated face keeps its place and gets its last triangle (`bmesh_face_swap_data`).
    /// - The other triangles go after all old faces, in creation order.
    /// - New edges go after the old edges in creation order (`BM_edges_from_verts_ensure`), with
    ///   default edge data. Corner data comes from the source corners; face data from the face.
    pub fn triangulate_bmesh(&mut self, faces: Option<&[bool]>, quad: QuadMethod, ngon: NgonMethod) {
        let nf = self.faces_len();
        let mut edge_set: std::collections::HashSet<(u32, u32)> = self.edges.iter().map(|e| ordered(e[0], e[1])).collect();
        let ne_old = self.edges.len();
        let mut new_edges: Vec<[u32; 2]> = Vec::new();
        let mut face_corners: Vec<Vec<usize>> = Vec::with_capacity(nf);
        let mut extra: Vec<(Vec<usize>, usize)> = Vec::new();
        let mut changed = false;
        for f in 0..nf {
            let r = self.face(f);
            let n = r.len();
            if n < 4 || !faces.map(|m| m[f]).unwrap_or(true) {
                face_corners.push(r.collect());
                continue;
            }
            changed = true;
            let pos = |c: usize| self.positions[self.corner_verts[c] as usize];
            let (loops, tris): (Vec<usize>, Vec<[u32; 3]>) = if n == 4 {
                let c = [r.start, r.start + 1, r.start + 2, r.start + 3];
                let split_24 = match quad {
                    QuadMethod::Fixed => true,
                    QuadMethod::Alternate => false,
                    QuadMethod::ShortEdge | QuadMethod::LongEdge => {
                        let l2 = |a: [f32; 3], b: [f32; 3]| {
                            let d = sub3(a, b);
                            dot3(d, d)
                        };
                        let d1 = l2(pos(c[0]), pos(c[2]));
                        let d2 = l2(pos(c[1]), pos(c[3]));
                        if quad == QuadMethod::ShortEdge { (d2 - d1) > 0.0 } else { (d2 - d1) < 0.0 }
                    }
                    QuadMethod::Beauty => {
                        let flip = is_quad_flip_v3(pos(c[1]), pos(c[2]), pos(c[3]), pos(c[0]));
                        if flip & 1 != 0 {
                            true
                        } else if flip & 2 != 0 {
                            false
                        } else {
                            rotate_beauty_area_v3(pos(c[1]), pos(c[2]), pos(c[3]), pos(c[0]), false) > 0.0
                        }
                    }
                };
                let loops = if split_24 { vec![c[0], c[1], c[2], c[3]] } else { vec![c[1], c[2], c[3], c[0]] };
                (loops, vec![[0, 1, 2], [0, 2, 3]])
            } else {
                let loops: Vec<usize> = r.clone().collect();
                let m = crate::polyfill::axis_dominant_v3_to_m3_negate(self.face_normal_true(f));
                let proj: Vec<[f32; 2]> = loops.iter().map(|&c| crate::polyfill::mul_v2_m3v3(&m, pos(c))).collect();
                let mut tris = crate::polyfill::polyfill_calc(&proj, 1);
                if ngon == NgonMethod::Beauty {
                    polyfill_beautify(&proj, &mut tris);
                }
                (loops, tris)
            };
            let last = tris.len() - 1;
            for (i, t) in tris.iter().enumerate() {
                let lt = [loops[t[0] as usize], loops[t[1] as usize], loops[t[2] as usize]];
                let vt = [self.corner_verts[lt[0]], self.corner_verts[lt[1]], self.corner_verts[lt[2]]];
                // BM_edges_from_verts_ensure: (v2, v0), (v0, v1), (v1, v2).
                for k in 0..3 {
                    let (a, b) = (vt[(k + 2) % 3], vt[k]);
                    if edge_set.insert(ordered(a, b)) {
                        new_edges.push([a, b]);
                    }
                }
                if i == last {
                    face_corners.push(lt.to_vec());
                } else {
                    extra.push((lt.to_vec(), f));
                }
            }
        }
        if !changed {
            return;
        }
        let mut offs = vec![0u32];
        let mut cv = Vec::new();
        let mut csrc = Vec::new();
        let mut fsrc: Vec<usize> = (0..nf).collect();
        for cs in &face_corners {
            for &c in cs {
                cv.push(self.corner_verts[c]);
                csrc.push(c);
            }
            offs.push(cv.len() as u32);
        }
        for (cs, f) in &extra {
            for &c in cs {
                cv.push(self.corner_verts[c]);
                csrc.push(c);
            }
            offs.push(cv.len() as u32);
            fsrc.push(*f);
        }
        self.gather_corner_data(&csrc);
        self.gather_face_attrs(&fsrc);
        self.material_index = fsrc.iter().map(|&f| *self.material_index.get(f).unwrap_or(&0)).collect();
        self.sharp_face = fsrc.iter().map(|&f| *self.sharp_face.get(f).unwrap_or(&false)).collect();
        self.face_offsets = offs;
        self.corner_verts = cv;
        if !self.sharp_edge.is_empty() || self.has_sharp_edge() {
            self.sharp_edge.resize(ne_old, false);
            self.sharp_edge.extend(std::iter::repeat_n(false, new_edges.len()));
        }
        let esrc: Vec<Option<usize>> = (0..ne_old).map(Some).chain(std::iter::repeat_n(None, new_edges.len())).collect();
        self.gather_edge_attrs(&esrc);
        self.edges.extend(new_edges);
        self.recalc_corner_edges();
    }

    /// Vertex normals (Blender `normals_calc_verts`): for each face of the vertex (ascending face
    /// order), the cached face normal times `safe_acos_approx` of the corner angle; then
    /// `math::normalize`. A vertex with no face gets its normalized position.
    pub fn vertex_normals_true(&self) -> Vec<[f32; 3]> {
        let fnorm: Vec<[f32; 3]> = (0..self.faces_len()).map(|f| self.face_normal_true(f)).collect();
        self.vertex_normals_true_with(&fnorm)
    }

    fn vertex_normals_true_with(&self, fnorm: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let nv = self.positions.len();
        // vert_to_face_map: faces in ascending order; a face once for each corner of the vertex.
        let mut faces_of: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for f in 0..self.faces_len() {
            for &v in self.face_verts(f) {
                faces_of[v as usize].push(f as u32);
            }
        }
        let norm_div = |a: [f32; 3]| -> [f32; 3] {
            let d = dot3(a, a);
            if d > 1.0e-35 {
                let l = d.sqrt();
                [a[0] / l, a[1] / l, a[2] / l]
            } else {
                [0.0; 3]
            }
        };
        let mut out = vec![[0f32; 3]; nv];
        for v in 0..nv {
            if faces_of[v].is_empty() {
                out[v] = norm_div(self.positions[v]);
                continue;
            }
            let p = self.positions[v];
            let mut acc = [0f32; 3];
            for &f in &faces_of[v] {
                let vs = self.face_verts(f as usize);
                let n = vs.len();
                let k = vs.iter().position(|&x| x as usize == v).unwrap();
                let a = norm_div(sub3(self.positions[vs[(k + n - 1) % n] as usize], p));
                let b = norm_div(sub3(self.positions[vs[(k + 1) % n] as usize], p));
                let fac = safe_acos_approx(dot3(a, b));
                let fnv = fnorm[f as usize];
                acc = [acc[0] + fnv[0] * fac, acc[1] + fnv[1] * fac, acc[2] + fnv[2] * fac];
            }
            out[v] = norm_div(acc);
        }
        out
    }

    /// Corner normals: Blender `Mesh::corner_normals()` (`mesh_normals.cc`). The normal domain
    /// decides: custom normals or mixed sharp flags use the corner fans (`normals_calc_corners`),
    /// all faces sharp (or all edges sharp) use the face normals, no sharp flags use the vertex
    /// normals.
    pub fn corner_normals(&self) -> Vec<[f32; 3]> {
        let nf = self.faces_len();
        if nf == 0 {
            return vec![];
        }
        let fnorm: Vec<[f32; 3]> = (0..nf).map(|f| self.face_normal_true(f)).collect();
        match self.normals_domain() {
            NormalDomain::Point => {
                let vn = self.vertex_normals_true_with(&fnorm);
                self.corner_verts.iter().map(|&v| vn[v as usize]).collect()
            }
            NormalDomain::Face => {
                let mut out = vec![[0f32; 3]; self.corner_verts.len()];
                for f in 0..nf {
                    for c in self.face(f) {
                        out[c] = fnorm[f];
                    }
                }
                out
            }
            NormalDomain::Corner => self.normals_calc_corners(&fnorm, &self.sharp_edge, self.custom_normals.as_deref(), false).0,
        }
    }

    /// Blender `Mesh::normals_domain()`.
    pub fn normals_domain(&self) -> NormalDomain {
        if self.faces_len() == 0 {
            return NormalDomain::Point;
        }
        if self.custom_normals.is_some() {
            return NormalDomain::Corner;
        }
        let mix = |v: &[bool], n: usize| -> u8 {
            // 0 = none, 1 = all false, 2 = all true, 3 = mixed (array_utils::booleans_mix_calc)
            if n == 0 {
                return 0;
            }
            if v.is_empty() {
                return 1;
            }
            if v.iter().all(|&x| x) {
                2
            } else if v.iter().all(|&x| !x) {
                1
            } else {
                3
            }
        };
        let fm = mix(&self.sharp_face, self.faces_len());
        if fm == 2 {
            return NormalDomain::Face;
        }
        let em = mix(&self.sharp_edge, self.edges.len());
        if em == 2 {
            return NormalDomain::Face;
        }
        if em == 1 && fm == 1 {
            return NormalDomain::Point;
        }
        NormalDomain::Corner
    }

    /// Blender `Mesh::vert_normals()`: with custom normals, `mix_normals_corner_to_vert` of the
    /// corner normals; else the true vertex normals.
    pub fn vertex_normals_blender(&self) -> Vec<[f32; 3]> {
        if self.custom_normals.is_none() || self.faces_len() == 0 {
            return self.vertex_normals_true();
        }
        let cn = self.corner_normals();
        let nv = self.positions.len();
        let mut faces_of: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for f in 0..self.faces_len() {
            for &v in self.face_verts(f) {
                faces_of[v as usize].push(f as u32);
            }
        }
        let mut out = vec![[0f32; 3]; nv];
        for v in 0..nv {
            if faces_of[v].is_empty() {
                out[v] = math_normalize(self.positions[v]);
                continue;
            }
            let p = self.positions[v];
            let mut acc = [0f32; 3];
            for &f in &faces_of[v] {
                let r = self.face(f as usize);
                let c = r.clone().find(|&c| self.corner_verts[c] as usize == v).unwrap();
                let n = r.len();
                let k = c - r.start;
                let cp = r.start + (k + n - 1) % n;
                let cx = r.start + (k + 1) % n;
                let a = math_normalize(sub3(self.positions[self.corner_verts[cp] as usize], p));
                let b = math_normalize(sub3(self.positions[self.corner_verts[cx] as usize], p));
                let fac = safe_acos_approx(dot3(a, b));
                let x = cn[c];
                acc = [acc[0] + x[0] * fac, acc[1] + x[1] * fac, acc[2] + x[2] * fac];
            }
            out[v] = math_normalize(acc);
        }
        out
    }

    /// Blender `Mesh::face_normals()`: with custom normals, the normalized sum of the corner normals
    /// of each face (`mix_normals_corner_to_face`); else the true face normals.
    pub fn face_normals_blender(&self) -> Vec<[f32; 3]> {
        let nf = self.faces_len();
        if self.custom_normals.is_none() {
            return (0..nf).map(|f| self.face_normal_true(f)).collect();
        }
        let cn = self.corner_normals();
        (0..nf)
            .map(|f| {
                let mut s = [0f32; 3];
                for c in self.face(f) {
                    s = [s[0] + cn[c][0], s[1] + cn[c][1], s[2] + cn[c][2]];
                }
                math_normalize(s)
            })
            .collect()
    }

    /// Blender `bke::mesh::normals_calc_corners`. Returns the corner normals and, when
    /// `want_spaces`, the corner fan spaces.
    pub fn normals_calc_corners(&self, face_normals: &[[f32; 3]], sharp_edges: &[bool], custom: Option<&[[i16; 2]]>, want_spaces: bool) -> (Vec<[f32; 3]>, Option<FanSpaces>) {
        let nc = self.corner_verts.len();
        let mut out = vec![[0f32; 3]; nc];
        let mut spaces = FanSpaces { spaces: Vec::new(), corner_space: vec![-1; nc], corners_by_space: Vec::new() };
        if nc == 0 {
            return (out, if want_spaces { Some(spaces) } else { None });
        }
        let nv = self.positions.len();
        let nf = self.faces_len();
        // vert_to_face_map (ascending faces; a face once for each of its corners at the vertex).
        let mut vf_off = vec![0u32; nv + 1];
        for &v in &self.corner_verts {
            vf_off[v as usize + 1] += 1;
        }
        for i in 0..nv {
            vf_off[i + 1] += vf_off[i];
        }
        let mut fill = vf_off.clone();
        let mut vf = vec![0u32; nc];
        for f in 0..nf {
            for &v in self.face_verts(f) {
                vf[fill[v as usize] as usize] = f as u32;
                fill[v as usize] += 1;
            }
        }
        let sharp_faces = &self.sharp_face;
        let mut infos: Vec<CornerInfo> = Vec::new();
        let mut local_verts: Vec<u32> = Vec::new();
        let mut edge_infos: Vec<EdgeInfo> = Vec::new();
        let mut edge_dirs: Vec<[f32; 3]> = Vec::new();
        let mut visited: Vec<bool> = Vec::new();
        let mut fan: Vec<usize> = Vec::new();
        for v in 0..nv {
            let faces_v = &vf[vf_off[v] as usize..vf_off[v + 1] as usize];
            if faces_v.is_empty() {
                continue;
            }
            let vpos = self.positions[v];
            // collect_corner_info
            infos.clear();
            for &f in faces_v {
                let r = self.face(f as usize);
                let corner = r.clone().find(|&c| self.corner_verts[c] as usize == v).unwrap();
                let corner_prev = if corner == r.start { r.end - 1 } else { corner - 1 };
                let corner_next = if corner + 1 == r.end { r.start } else { corner + 1 };
                infos.push(CornerInfo {
                    face: f as usize,
                    corner,
                    corner_prev,
                    corner_next,
                    vert_prev: self.corner_verts[corner_prev],
                    vert_next: self.corner_verts[corner_next],
                    le_prev: 0,
                    le_next: 0,
                });
            }
            // calc_local_edge_indices
            local_verts.clear();
            for info in infos.iter_mut() {
                info.le_prev = index_of_or_add(&mut local_verts, info.vert_prev);
                info.le_next = index_of_or_add(&mut local_verts, info.vert_next);
            }
            // calc_connecting_edge_info
            edge_infos.clear();
            edge_infos.resize(local_verts.len(), EdgeInfo::Uninit);
            for lc in 0..infos.len() {
                let info = infos[lc];
                if !sharp_faces.is_empty() && sharp_faces[info.face] {
                    edge_infos[info.le_prev] = EdgeInfo::Sharp;
                    edge_infos[info.le_next] = EdgeInfo::Sharp;
                    continue;
                }
                self.add_corner_to_edge(sharp_edges, lc, info.corner, info.corner_prev, true, &mut edge_infos[info.le_prev]);
                self.add_corner_to_edge(sharp_edges, lc, info.corner, info.corner_next, false, &mut edge_infos[info.le_next]);
            }
            // calc_edge_directions
            edge_dirs.clear();
            for &ov in &local_verts {
                edge_dirs.push(math_normalize(sub3(self.positions[ov as usize], vpos)));
            }
            let mut visited_count = 0;
            visited.clear();
            visited.resize(infos.len(), false);
            let mut start = 0usize;
            loop {
                fan.clear();
                traverse_fan_local_corners(&infos, &edge_infos, start, &mut fan);
                let mut fan_normal = if fan.len() == 1 {
                    face_normals[infos[fan[0]].face]
                } else {
                    let mut acc = [0f32; 3];
                    for &lc in &fan {
                        let info = &infos[lc];
                        let factor = safe_acos_approx(dot3(edge_dirs[info.le_prev], edge_dirs[info.le_next]));
                        let fnv = face_normals[info.face];
                        acc = [acc[0] + fnv[0] * factor, acc[1] + fnv[1] * factor, acc[2] + fnv[2] * factor];
                    }
                    math_normalize(acc)
                };
                if custom.is_some() || want_spaces {
                    let le_first = infos[fan[0]].le_next;
                    let le_last = infos[*fan.last().unwrap()].le_prev;
                    let mut fan_edge_dirs: Vec<[f32; 3]> = Vec::new();
                    if fan.len() > 1 {
                        for &lc in &fan {
                            fan_edge_dirs.push(edge_dirs[infos[lc].le_next]);
                        }
                        if le_last != le_first {
                            fan_edge_dirs.push(edge_dirs[le_last]);
                        }
                    }
                    let space = corner_fan_space_define(fan_normal, edge_dirs[le_first], edge_dirs[le_last], &fan_edge_dirs);
                    if let Some(cd) = custom {
                        let mut sum = [0i32; 2];
                        for &lc in &fan {
                            let d = cd[infos[lc].corner];
                            sum[0] += d[0] as i32;
                            sum[1] += d[1] as i32;
                        }
                        let n = fan.len() as i32;
                        fan_normal = custom_data_to_normal(&space, [(sum[0] / n) as i16, (sum[1] / n) as i16]);
                    }
                    if want_spaces {
                        let si = spaces.spaces.len() as i32;
                        spaces.spaces.push(space);
                        let corners: Vec<u32> = fan.iter().map(|&lc| infos[lc].corner as u32).collect();
                        for &c in &corners {
                            spaces.corner_space[c as usize] = si;
                        }
                        spaces.corners_by_space.push(corners);
                    }
                }
                for &lc in &fan {
                    out[infos[lc].corner] = fan_normal;
                }
                visited_count += fan.len();
                if visited_count == infos.len() {
                    break;
                }
                for &lc in &fan {
                    visited[lc] = true;
                }
                while visited[start] {
                    start += 1;
                }
            }
        }
        (out, if want_spaces { Some(spaces) } else { None })
    }

    fn add_corner_to_edge(&self, sharp_edges: &[bool], local_corner: usize, corner: usize, other_corner: usize, toward: bool, info: &mut EdgeInfo) {
        match *info {
            EdgeInfo::Uninit => {
                if !sharp_edges.is_empty() {
                    let c = if toward { other_corner } else { corner };
                    if sharp_edges[self.corner_edges[c] as usize] {
                        *info = EdgeInfo::Sharp;
                        return;
                    }
                }
                *info = EdgeInfo::One { c1: local_corner, toward };
            }
            EdgeInfo::One { c1, toward: t } => {
                *info = if t == toward { EdgeInfo::Sharp } else { EdgeInfo::Two { c1, c2: local_corner } };
            }
            _ => *info = EdgeInfo::Sharp,
        }
    }

    /// Blender `mesh_normals_corner_custom_set` (`normals_split_custom_set` and
    /// `normals_split_custom_set_from_vertices`): store `normals` (one for each corner, or one for
    /// each vertex when `use_vertices`) as `custom_normal` data. Zero vectors take the default
    /// normal. Corner mode can add sharp edges so that the fans fit the given normals.
    pub fn set_custom_normals(&mut self, normals: &[[f32; 3]], use_vertices: bool) {
        if self.faces_len() == 0 {
            return;
        }
        // mesh_set_custom_normals*: normalize_vecs (math::normalize).
        self.normals_corner_custom_set(normals.iter().map(|&n| math_normalize(n)).collect(), use_vertices);
    }

    /// Blender `bke::mesh::normals_corner_custom_set` (and `..._from_verts` when `use_vertices`):
    /// the same as [`TopoMesh::set_custom_normals`], but without its normalize step (the data
    /// transfer post-process of `data_transfer.cc` calls it like this).
    pub fn normals_corner_custom_set(&mut self, mut custom: Vec<[f32; 3]>, use_vertices: bool) {
        let nc = self.corner_verts.len();
        if self.faces_len() == 0 {
            return;
        }
        let fnorm: Vec<[f32; 3]> = (0..self.faces_len()).map(|f| self.face_normal_true(f)).collect();
        let clnors_old: Vec<[i16; 2]> = self.custom_normals.clone().unwrap_or_else(|| vec![[0, 0]; nc]);
        if self.sharp_edge.len() != self.edges.len() {
            self.sharp_edge = vec![false; self.edges.len()];
        }
        // mesh_set_custom_normals: `lookup_or_add_for_write_span<bool>("sharp_edge")`.
        self.builtin_present.set(BuiltinLayers::SHARP_EDGE, true);
        let mut sharp_edges = self.sharp_edge.clone();
        let (corner_normals, sp) = self.normals_calc_corners(&fnorm, &sharp_edges, Some(&clnors_old), true);
        let mut sp = sp.unwrap();
        if use_vertices {
            let vn = self.vertex_normals_true_with(&fnorm);
            for (i, n) in custom.iter_mut().enumerate() {
                if *n == [0.0; 3] {
                    *n = vn[i];
                }
            }
        } else {
            for (i, n) in custom.iter_mut().enumerate() {
                if *n == [0.0; 3] {
                    *n = corner_normals[i];
                }
            }
        }
        let mut done = vec![use_vertices; nc];
        if !use_vertices {
            let corner_to_face: Vec<usize> = {
                let mut m = vec![0usize; nc];
                for f in 0..self.faces_len() {
                    for c in self.face(f) {
                        m[c] = f;
                    }
                }
                m
            };
            for i in 0..nc {
                if done[i] {
                    continue;
                }
                let si = sp.corner_space[i];
                let fan = &sp.corners_by_space[si as usize];
                if fan.is_empty() {
                    done[i] = true;
                    continue;
                }
                let mut prev_corner: usize = usize::MAX;
                let mut org: Option<[f32; 3]> = None;
                for k in (0..fan.len()).rev() {
                    let corner = fan[k] as usize;
                    let nor = custom[corner];
                    match org {
                        None => org = Some(nor),
                        Some(o) => {
                            if dot3(o, nor) < LNOR_SPACE_TRIGO_THRESHOLD {
                                let r = self.face(corner_to_face[corner]);
                                let cp = if corner == r.start { r.end - 1 } else { corner - 1 };
                                let e = self.corner_edges[corner];
                                let ep = self.corner_edges[cp];
                                let pe = self.corner_edges[prev_corner];
                                sharp_edges[if pe == ep { pe } else { e } as usize] = true;
                                org = Some(nor);
                            }
                        }
                    }
                    prev_corner = corner;
                    done[corner] = true;
                }
                if fan.len() > 1 {
                    if let Some(o) = org {
                        let corner = *fan.last().unwrap() as usize;
                        let nor = custom[corner];
                        if dot3(o, nor) < LNOR_SPACE_TRIGO_THRESHOLD {
                            let r = self.face(corner_to_face[corner]);
                            let cp = if corner == r.start { r.end - 1 } else { corner - 1 };
                            let e = self.corner_edges[corner];
                            let ep = self.corner_edges[cp];
                            let pe = self.corner_edges[prev_corner];
                            sharp_edges[if pe == ep { pe } else { e } as usize] = true;
                        }
                    }
                }
            }
            sp = self.normals_calc_corners(&fnorm, &sharp_edges, Some(&clnors_old), true).1.unwrap();
        }
        let mut clnors = clnors_old;
        for i in 0..nc {
            if sp.corner_space[i] == -1 {
                done[i] = false;
                continue;
            }
            if !done[i] {
                continue;
            }
            let si = sp.corner_space[i] as usize;
            let fan = &sp.corners_by_space[si];
            if fan.len() < 2 {
                let nidx = if use_vertices { self.corner_verts[i] as usize } else { i };
                clnors[i] = custom_normal_to_data(&sp.spaces[si], custom[nidx]);
                done[i] = false;
            } else {
                let mut avg = [0f32; 3];
                for &c in fan {
                    let nidx = if use_vertices { self.corner_verts[c as usize] as usize } else { c as usize };
                    let x = custom[nidx];
                    avg = [avg[0] + x[0], avg[1] + x[1], avg[2] + x[2]];
                    done[c as usize] = false;
                }
                let f = 1.0f32 / fan.len() as f32;
                avg = [avg[0] * f, avg[1] * f, avg[2] * f];
                let d = custom_normal_to_data(&sp.spaces[si], avg);
                for &c in fan {
                    clnors[c as usize] = d;
                }
            }
        }
        self.sharp_edge = sharp_edges;
        self.custom_normals = Some(clnors);
    }
}

/// Domain of the normals of a mesh (Blender `MeshNormalDomain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalDomain {
    Point,
    Face,
    Corner,
}

const LNOR_SPACE_TRIGO_THRESHOLD: f32 = 1.0 - 1e-4;

/// Blender `CornerNormalSpace`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CornerNormalSpace {
    pub vec_lnor: [f32; 3],
    pub vec_ref: [f32; 3],
    pub vec_ortho: [f32; 3],
    pub ref_alpha: f32,
    pub ref_beta: f32,
}

/// Blender `CornerNormalSpaceArray` (the part that the custom normal code uses).
#[derive(Clone, Debug, Default)]
pub struct FanSpaces {
    pub spaces: Vec<CornerNormalSpace>,
    /// Space of each corner (-1: none).
    pub corner_space: Vec<i32>,
    /// Corners of each space, in fan order.
    pub corners_by_space: Vec<Vec<u32>>,
}

#[derive(Clone, Copy, Debug)]
struct CornerInfo {
    face: usize,
    corner: usize,
    corner_prev: usize,
    corner_next: usize,
    vert_prev: u32,
    vert_next: u32,
    le_prev: usize,
    le_next: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum EdgeInfo {
    Uninit,
    One { c1: usize, toward: bool },
    Two { c1: usize, c2: usize },
    Sharp,
}

fn index_of_or_add(v: &mut Vec<u32>, x: u32) -> usize {
    match v.iter().position(|&y| y == x) {
        Some(i) => i,
        None => {
            v.push(x);
            v.len() - 1
        }
    }
}

/// Blender `traverse_fan_local_corners`.
fn traverse_fan_local_corners(infos: &[CornerInfo], edges: &[EdgeInfo], start: usize, fan: &mut Vec<usize>) {
    fan.push(start);
    let mut current = start;
    let mut le = infos[current].le_next;
    let mut cyclic = false;
    while let EdgeInfo::Two { c1, c2 } = edges[le] {
        current = if current == c1 { c2 } else { c1 };
        if current == start {
            cyclic = true;
            break;
        }
        fan.push(current);
        le = infos[current].le_next;
    }
    fan.reverse();
    if cyclic {
        let mut best = 0;
        for i in 1..fan.len() {
            if infos[fan[i]].corner < infos[fan[best]].corner {
                best = i;
            }
        }
        fan.rotate_left(best);
        return;
    }
    let mut current = start;
    let mut le = infos[current].le_prev;
    while let EdgeInfo::Two { c1, c2 } = edges[le] {
        current = if current == c1 { c2 } else { c1 };
        fan.push(current);
        le = infos[current].le_prev;
    }
}

/// Blender `math::normalize` (float3): divide by the length; zero when `length_squared <= 1e-35`.
pub fn math_normalize(v: [f32; 3]) -> [f32; 3] {
    let d = dot3(v, v);
    if d > 1.0e-35 {
        let l = d.sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0; 3]
    }
}

/// Blender `corner_fan_space_define`.
fn corner_fan_space_define(lnor: [f32; 3], vec_ref: [f32; 3], vec_other: [f32; 3], edge_vectors: &[[f32; 3]]) -> CornerNormalSpace {
    let mut sp = CornerNormalSpace::default();
    let pi2 = std::f32::consts::PI * 2.0;
    let dtp_ref = dot3(vec_ref, lnor);
    let dtp_other = dot3(vec_other, lnor);
    if dtp_ref.abs() >= LNOR_SPACE_TRIGO_THRESHOLD || dtp_other.abs() >= LNOR_SPACE_TRIGO_THRESHOLD {
        return sp;
    }
    sp.vec_lnor = lnor;
    if !edge_vectors.is_empty() {
        let mut alpha = 0f32;
        for v in edge_vectors {
            alpha += safe_acos_approx(dot3(*v, lnor));
        }
        sp.ref_alpha = alpha / edge_vectors.len() as f32;
    } else {
        sp.ref_alpha = (safe_acos_approx(dot3(vec_ref, lnor)) + safe_acos_approx(dot3(vec_other, lnor))) / 2.0;
    }
    let sc = |a: [f32; 3], f: f32| [a[0] * f, a[1] * f, a[2] * f];
    sp.vec_ref = math_normalize(sub3(vec_ref, sc(lnor, dtp_ref)));
    sp.vec_ortho = math_normalize(cross3(lnor, sp.vec_ref));
    let vec_other_proj = math_normalize(sub3(vec_other, sc(lnor, dtp_other)));
    let dtp = dot3(sp.vec_ref, vec_other_proj);
    if dtp < LNOR_SPACE_TRIGO_THRESHOLD {
        let beta = safe_acos_approx(dtp);
        sp.ref_beta = if dot3(sp.vec_ortho, vec_other_proj) < 0.0 { pi2 - beta } else { beta };
    } else {
        sp.ref_beta = pi2;
    }
    sp
}

#[inline]
fn unit_short_to_float(v: i16) -> f32 {
    v as f32 / 32767.0
}
#[inline]
fn unit_float_to_short(v: f32) -> i16 {
    (v * 32767.0 + 0.5).floor() as i16
}

/// Blender `corner_space_custom_data_to_normal`.
pub fn custom_data_to_normal(sp: &CornerNormalSpace, d: [i16; 2]) -> [f32; 3] {
    if d[0] == 0 || sp.ref_alpha == 0.0 || sp.ref_beta == 0.0 {
        return sp.vec_lnor;
    }
    let pi2 = (std::f64::consts::PI * 2.0) as f32;
    let alphafac = unit_short_to_float(d[0]);
    let alpha = (if alphafac > 0.0 { sp.ref_alpha } else { pi2 - sp.ref_alpha }) * alphafac;
    let betafac = unit_short_to_float(d[1]);
    let ca = alpha.cos();
    let mut r = [sp.vec_lnor[0] * ca, sp.vec_lnor[1] * ca, sp.vec_lnor[2] * ca];
    if betafac == 0.0 {
        let sa = alpha.sin();
        for i in 0..3 {
            r[i] += sp.vec_ref[i] * sa;
        }
    } else {
        let sinalpha = alpha.sin();
        let beta = (if betafac > 0.0 { sp.ref_beta } else { pi2 - sp.ref_beta }) * betafac;
        let f1 = sinalpha * beta.cos();
        for i in 0..3 {
            r[i] += sp.vec_ref[i] * f1;
        }
        let f2 = sinalpha * beta.sin();
        for i in 0..3 {
            r[i] += sp.vec_ortho[i] * f2;
        }
    }
    r
}

/// Blender `corner_space_custom_normal_to_data`.
pub fn custom_normal_to_data(sp: &CornerNormalSpace, n: [f32; 3]) -> [i16; 2] {
    let close = (0..3).all(|i| (sp.vec_lnor[i] - n[i]).abs() <= 1e-4);
    if n == [0.0; 3] || close {
        return [0, 0];
    }
    let pi2 = (std::f64::consts::PI * 2.0) as f32;
    let cos_alpha = dot3(sp.vec_lnor, n);
    let alpha = safe_acos_approx(cos_alpha);
    let d0 = if alpha > sp.ref_alpha {
        unit_float_to_short(-(pi2 - alpha) / (pi2 - sp.ref_alpha))
    } else {
        unit_float_to_short(alpha / sp.ref_alpha)
    };
    let m = [sp.vec_lnor[0] * -cos_alpha, sp.vec_lnor[1] * -cos_alpha, sp.vec_lnor[2] * -cos_alpha];
    let vec = math_normalize([m[0] + n[0], m[1] + n[1], m[2] + n[2]]);
    let cos_beta = dot3(sp.vec_ref, vec);
    let d1 = if cos_beta < LNOR_SPACE_TRIGO_THRESHOLD {
        let mut beta = safe_acos_approx(cos_beta);
        if dot3(sp.vec_ortho, vec) < 0.0 {
            beta = pi2 - beta;
        }
        if beta > sp.ref_beta {
            unit_float_to_short(-(pi2 - beta) / (pi2 - sp.ref_beta))
        } else {
            unit_float_to_short(beta / sp.ref_beta)
        }
    } else {
        0
    };
    [d0, d1]
}

fn prefix_or_zero(prefix: &[usize], mi: usize, keep: bool) -> usize {
    if keep { prefix[mi] } else { 0 }
}

fn inv_transpose3(a: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    // a is column-major: a[col][row]. Return inverse transpose (column-major).
    let m = |r: usize, c: usize| a[c][r] as f64;
    let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    if det.abs() < 1e-30 {
        return *a;
    }
    let inv = |r: usize, c: usize| -> f64 {
        // inverse(r,c) = cofactor(c,r)/det
        let (r1, r2) = match c {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let (c1, c2) = match r {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let minor = m(r1, c1) * m(r2, c2) - m(r1, c2) * m(r2, c1);
        let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
        sign * minor / det
    };
    // inverse transpose(r,c) = inverse(c,r); stored column-major out[col][row].
    let mut out = [[0f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = inv(c, r) as f32;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Skin bind pose (Blender glTF importer `vnode.py` and `mesh.py::skin_into_bind_pose`)
// ---------------------------------------------------------------------------------------------

/// A 4x4 matrix in the Blender layout `m[col][row]` (float32, like mathutils).
pub type M4 = [[f32; 4]; 4];

fn m4_ident() -> M4 {
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
}

/// mathutils `Matrix @ Matrix`: each float product goes into a double sum, then to float.
pub fn m4_mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            let mut dot = 0f64;
            for item in 0..4 {
                dot += (a[item][row] * b[col][item]) as f64;
            }
            r[col][row] = dot as f32;
        }
    }
    r
}

#[inline]
fn det_m2(a: f32, b: f32, c: f32, d: f32) -> f32 {
    a * d - b * c
}
#[allow(clippy::too_many_arguments)]
#[inline]
fn det_m3(a1: f32, a2: f32, a3: f32, b1: f32, b2: f32, b3: f32, c1: f32, c2: f32, c3: f32) -> f32 {
    a1 * det_m2(b2, b3, c2, c3) - b1 * det_m2(a2, a3, c2, c3) + c1 * det_m2(a2, a3, b2, b3)
}
/// Blender `determinant_m4`.
fn m4_det(m: &M4) -> f32 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    a1 * det_m3(b2, b3, b4, c2, c3, c4, d2, d3, d4) - b1 * det_m3(a2, a3, a4, c2, c3, c4, d2, d3, d4)
        + c1 * det_m3(a2, a3, a4, b2, b3, b4, d2, d3, d4)
        - d1 * det_m3(a2, a3, a4, b2, b3, b4, c2, c3, c4)
}
/// Blender `adjoint_m4_m4`.
fn m4_adjoint(m: &M4) -> M4 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    let mut r = [[0f32; 4]; 4];
    r[0][0] = det_m3(b2, b3, b4, c2, c3, c4, d2, d3, d4);
    r[1][0] = -det_m3(a2, a3, a4, c2, c3, c4, d2, d3, d4);
    r[2][0] = det_m3(a2, a3, a4, b2, b3, b4, d2, d3, d4);
    r[3][0] = -det_m3(a2, a3, a4, b2, b3, b4, c2, c3, c4);
    r[0][1] = -det_m3(b1, b3, b4, c1, c3, c4, d1, d3, d4);
    r[1][1] = det_m3(a1, a3, a4, c1, c3, c4, d1, d3, d4);
    r[2][1] = -det_m3(a1, a3, a4, b1, b3, b4, d1, d3, d4);
    r[3][1] = det_m3(a1, a3, a4, b1, b3, b4, c1, c3, c4);
    r[0][2] = det_m3(b1, b2, b4, c1, c2, c4, d1, d2, d4);
    r[1][2] = -det_m3(a1, a2, a4, c1, c2, c4, d1, d2, d4);
    r[2][2] = det_m3(a1, a2, a4, b1, b2, b4, d1, d2, d4);
    r[3][2] = -det_m3(a1, a2, a4, b1, b2, b4, c1, c2, c4);
    r[0][3] = -det_m3(b1, b2, b3, c1, c2, c3, d1, d2, d3);
    r[1][3] = det_m3(a1, a2, a3, c1, c2, c3, d1, d2, d3);
    r[2][3] = -det_m3(a1, a2, a3, b1, b2, b3, d1, d2, d3);
    r[3][3] = det_m3(a1, a2, a3, b1, b2, b3, c1, c2, c3);
    r
}
/// mathutils `Matrix.inverted_safe()` (4x4): adjoint / determinant; a singular matrix gets
/// `PSEUDOINVERSE_EPSILON` on the diagonal first, then identity if it stays singular.
pub fn m4_inverted_safe(m: &M4) -> M4 {
    let inv = |m: &M4, det: f32| -> M4 {
        let a = m4_adjoint(m);
        let mut r = [[0f32; 4]; 4];
        for c in 0..4 {
            for k in 0..4 {
                r[c][k] = a[c][k] / det;
            }
        }
        r
    };
    let det = m4_det(m);
    if det != 0.0 {
        return inv(m, det);
    }
    let mut t = *m;
    for i in 0..4 {
        t[i][i] += 1.0e-8;
    }
    let det = m4_det(&t);
    if det == 0.0 { m4_ident() } else { inv(&t, det) }
}

/// Blender `quat_to_mat3` (double math) as a 4x4 (`to_matrix().to_4x4()`).
pub fn quat_to_m4(q: [f32; 4]) -> M4 {
    let s2 = std::f64::consts::SQRT_2;
    let q0 = s2 * q[0] as f64;
    let q1 = s2 * q[1] as f64;
    let q2 = s2 * q[2] as f64;
    let q3 = s2 * q[3] as f64;
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    [
        [(1.0 - qbb - qcc) as f32, (qdc + qab) as f32, (-qdb + qac) as f32, 0.0],
        [(-qdc + qab) as f32, (1.0 - qaa - qcc) as f32, (qda + qbc) as f32, 0.0],
        [(qdb + qac) as f32, (-qda + qbc) as f32, (1.0 - qaa - qbb) as f32, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn m4_translation(t: [f32; 3]) -> M4 {
    let mut m = m4_ident();
    m[3][0] = t[0];
    m[3][1] = t[1];
    m[3][2] = t[2];
    m
}

/// Blender `mat3_normalized_to_quat_fast`.
fn mat3_normalized_to_quat_fast(mat: &[[f32; 3]; 3]) -> [f32; 4] {
    let mut q = [0f32; 4];
    if mat[2][2] < 0.0 {
        if mat[0][0] > mat[1][1] {
            let trace = 1.0 + mat[0][0] - mat[1][1] - mat[2][2];
            let mut s = 2.0 * trace.sqrt();
            if mat[1][2] < mat[2][1] {
                s = -s;
            }
            q[1] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (mat[1][2] - mat[2][1]) * s;
            q[2] = (mat[0][1] + mat[1][0]) * s;
            q[3] = (mat[2][0] + mat[0][2]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
                q[1] = 1.0;
            }
        } else {
            let trace = 1.0 - mat[0][0] + mat[1][1] - mat[2][2];
            let mut s = 2.0 * trace.sqrt();
            if mat[2][0] < mat[0][2] {
                s = -s;
            }
            q[2] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (mat[2][0] - mat[0][2]) * s;
            q[1] = (mat[0][1] + mat[1][0]) * s;
            q[3] = (mat[1][2] + mat[2][1]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[3] == 0.0 {
                q[2] = 1.0;
            }
        }
    } else if mat[0][0] < -mat[1][1] {
        let trace = 1.0 - mat[0][0] - mat[1][1] + mat[2][2];
        let mut s = 2.0 * trace.sqrt();
        if mat[0][1] < mat[1][0] {
            s = -s;
        }
        q[3] = 0.25 * s;
        s = 1.0 / s;
        q[0] = (mat[0][1] - mat[1][0]) * s;
        q[1] = (mat[2][0] + mat[0][2]) * s;
        q[2] = (mat[1][2] + mat[2][1]) * s;
        if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0 {
            q[3] = 1.0;
        }
    } else {
        let trace = 1.0 + mat[0][0] + mat[1][1] + mat[2][2];
        let mut s = 2.0 * trace.sqrt();
        q[0] = 0.25 * s;
        s = 1.0 / s;
        q[1] = (mat[1][2] - mat[2][1]) * s;
        q[2] = (mat[2][0] - mat[0][2]) * s;
        q[3] = (mat[0][1] - mat[1][0]) * s;
        if trace == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
            q[0] = 1.0;
        }
    }
    let l2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if ((l2 - 1.0) as f64).abs() >= (0.0002f32 * 3.0) as f64 {
        let len = l2.sqrt();
        if len != 0.0 {
            let f = 1.0 / len;
            q.iter_mut().for_each(|x| *x *= f);
        } else {
            q = [0.0, 1.0, 0.0, 0.0];
        }
    }
    q
}

/// mathutils `Matrix.decompose()` (location and rotation; `mat4_to_loc_rot_size`).
pub fn m4_decompose(m: &M4) -> ([f32; 3], [f32; 4]) {
    let n = |c: [f32; 4]| -> [f32; 3] { normalize3([c[0], c[1], c[2]]) };
    let mut rot = [n(m[0]), n(m[1]), n(m[2])];
    let det = rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1]) - rot[1][0] * (rot[0][1] * rot[2][2] - rot[0][2] * rot[2][1])
        + rot[2][0] * (rot[0][1] * rot[1][2] - rot[0][2] * rot[1][1]);
    if det < 0.0 {
        for c in rot.iter_mut() {
            for x in c.iter_mut() {
                *x = -*x;
            }
        }
    }
    ([m[3][0], m[3][1], m[3][2]], mat3_normalized_to_quat_fast(&rot))
}

/// A JSON number as Python sees it: (value, is an int). `-0` of an int is `+0`.
fn jnum(v: Option<&Value>) -> (f64, bool) {
    match v {
        Some(Value::Number(n)) => (n.as_f64().unwrap_or(0.0), n.is_i64() || n.is_u64()),
        _ => (0.0, true),
    }
}
fn jneg(x: (f64, bool)) -> f64 {
    if x.1 && x.0 == 0.0 { 0.0 } else { -x.0 }
}

/// `gltf.matrix_gltf_to_blender` (glTF column-major 16 values -> Blender Z-up matrix).
fn gltf_matrix_to_blender(m: &[f64]) -> M4 {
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

/// `get_node_trs` (Blender space): translation and rotation of a node (scale is not used for the
/// bind pose).
fn node_base_tr(node: &Value) -> ([f32; 3], [f32; 4]) {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_array()) {
        let mv: Vec<f64> = m.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        if mv.len() == 16 {
            return m4_decompose(&gltf_matrix_to_blender(&mv));
        }
    }
    let t = node.get("translation").and_then(|v| v.as_array());
    let r = node.get("rotation").and_then(|v| v.as_array());
    let ti = |i: usize| -> (f64, bool) { t.map(|a| jnum(a.get(i))).unwrap_or((0.0, true)) };
    let ri = |i: usize, d: f64| -> (f64, bool) { r.map(|a| jnum(a.get(i))).unwrap_or((d, true)) };
    // convert_loc: Vector([x0, -x2, x1]); convert_quat: Quaternion([q3, q0, -q2, q1])
    let loc = [ti(0).0 as f32, jneg(ti(2)) as f32, ti(1).0 as f32];
    let quat = [ri(3, 1.0).0 as f32, ri(0, 0.0).0 as f32, jneg(ri(2, 0.0)) as f32, ri(1, 0.0).0 as f32];
    (loc, quat)
}

/// The values of an attribute as the Blender importer decodes them: normalized integers are
/// divided in double precision (`array / 255.0`), then turned into float32.
fn blender_decode(a: &Attribute) -> Vec<f32> {
    if !a.normalized {
        return a.data.clone();
    }
    let (scale, signed) = match a.component_type {
        5120 => (127.0f64, true),
        5121 => (255.0, false),
        5122 => (32767.0, true),
        5123 => (65535.0, false),
        _ => return a.data.clone(),
    };
    a.data
        .iter()
        .map(|&v| {
            let x = (v as f64 * scale).round();
            let q = x / scale;
            (if signed { q.max(-1.0) } else { q }) as f32
        })
        .collect()
}

/// Joint matrices of a skin for the bind pose (`bind_arma_mat @ inverse_bind`, Blender space,
/// layout `m[col][row]`) and the bone (vertex group) names of the joints.
///
/// Port of `vnode.py`: `mark_bones_and_armas`, `pick_bind_pose` (with
/// `guess_original_bind_pose = True`) and `calc_bone_matrices`.
pub fn skin_joint_matrices(scene: &Scene, skin: usize) -> Result<(Vec<M4>, Vec<String>)> {
    let nodes = scene.nodes();
    let nn = nodes.len();
    let parent = scene.parents();
    let skins = scene.skins();
    let sj = skins.get(skin).ok_or_else(|| Error::msg(format!("skin {skin} does not exist")))?;
    let joints_of = |s: &Value| -> Vec<usize> {
        s.get("joints").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).filter(|&x| x < nn).collect()).unwrap_or_default()
    };
    let read_ibm = |s: &Value| -> Option<Vec<M4>> {
        let ai = s.get("inverseBindMatrices")?.as_u64()? as usize;
        let acc = scene.data.accessors.get(ai)?;
        let f = acc.to_f32();
        Some(f.chunks(16).filter(|c| c.len() == 16).map(|c| gltf_matrix_to_blender(&c.iter().map(|&x| x as f64).collect::<Vec<_>>())).collect())
    };
    // Path from the dummy root (None) to a node.
    let path = |n: usize| -> Vec<Option<usize>> {
        let mut p = vec![Some(n)];
        let mut c = parent[n];
        while let Some(x) = c {
            p.push(Some(x));
            c = parent[x];
        }
        p.push(None);
        p.reverse();
        p
    };
    // mark_bones_and_armas (all skins, in order).
    let mut is_bone = vec![false; nn];
    for s in skins {
        let js = joints_of(s);
        let mut desc = js.clone();
        if let Some(k) = s.get("skeleton").and_then(|v| v.as_u64()) {
            desc.push(k as usize);
        }
        if desc.is_empty() {
            continue;
        }
        let mut common: Vec<Option<usize>> = Vec::new();
        for &d in &desc {
            let p = path(d);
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
        let mut arma = *common.last().unwrap_or(&None);
        if let Some(a) = arma {
            if js.contains(&a) {
                arma = parent[a];
            }
        }
        for &j in &js {
            let mut c = Some(j);
            while c != arma {
                match c {
                    Some(x) => {
                        is_bone[x] = true;
                        c = parent[x];
                    }
                    None => break,
                }
            }
        }
    }
    // pick_bind_pose: inverse bind matrices of all skins ('root' = identity).
    let mut inv_binds: HashMap<Option<usize>, M4> = HashMap::new();
    inv_binds.insert(None, m4_ident());
    for s in skins {
        let Some(ibms) = read_ibm(s) else { continue };
        let js = joints_of(s);
        if let Some(k) = s.get("skeleton").and_then(|v| v.as_u64()) {
            let mut skel = Some(k as usize);
            if js.contains(&(k as usize)) {
                skel = parent[k as usize];
            }
            inv_binds.entry(skel).or_insert_with(m4_ident);
        }
        for (i, &j) in js.iter().enumerate() {
            if let Some(m) = ibms.get(i) {
                inv_binds.insert(Some(j), *m);
            }
        }
    }
    let mut bind_tr: Vec<([f32; 3], [f32; 4])> = vec![([0.0; 3], [1.0, 0.0, 0.0, 0.0]); nn];
    for b in 0..nn {
        if !is_bone[b] {
            continue;
        }
        let mut tr = node_base_tr(&nodes[b]);
        if let (Some(ib), Some(pb)) = (inv_binds.get(&Some(b)), inv_binds.get(&parent[b])) {
            let bind_local = m4_mul(pb, &m4_inverted_safe(ib));
            tr = m4_decompose(&bind_local);
        }
        bind_tr[b] = tr;
    }
    // calc_bone_matrices: depth first from the roots.
    let mut bind_arma: Vec<Option<M4>> = vec![None; nn];
    fn calc(b: usize, parent: &[Option<usize>], is_bone: &[bool], bind_tr: &[([f32; 3], [f32; 4])], out: &mut [Option<M4>]) -> M4 {
        if let Some(m) = out[b] {
            return m;
        }
        let pm = match parent[b] {
            Some(p) if is_bone[p] => calc(p, parent, is_bone, bind_tr, out),
            _ => m4_ident(),
        };
        let (t, r) = bind_tr[b];
        let local = m4_mul(&m4_translation(t), &quat_to_m4(r));
        let m = m4_mul(&pm, &local);
        out[b] = Some(m);
        m
    }
    let js = joints_of(sj);
    let ibms = read_ibm(sj);
    let mut mats = Vec::with_capacity(js.len());
    let mut names: Vec<String> = Vec::with_capacity(js.len());
    for (i, &j) in js.iter().enumerate() {
        let bm = calc(j, &parent, &is_bone, &bind_tr, &mut bind_arma);
        let ib = ibms.as_ref().and_then(|v| v.get(i).copied()).unwrap_or_else(m4_ident);
        mats.push(m4_mul(&bm, &ib));
        let base = nodes[j].get("name").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("Node_{j}"));
        names.push(unique_name(&names, &base));
    }
    Ok((mats, names))
}

/// Blender ID-like name: at most 63 bytes; a used name gets ".001", ".002", ...
fn unique_name(used: &[String], want: &str) -> String {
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

/// `skin_into_bind_pose` (numpy float32 arithmetic): each location set and the vertex normals go
/// to the bind pose. `weights[0]` changes for vertices with a zero weight sum (like Blender).
pub fn skin_into_bind_pose(joint_mats: &[M4], joints: &[Vec<[u32; 4]>], weights: &mut [Vec<[f32; 4]>], locs: &mut [&mut Vec<[f32; 3]>], normals: Option<&mut Vec<[f32; 3]>>) {
    let nv = locs.first().map(|l| l.len()).unwrap_or(0);
    // Skinning matrices: rows 0..3 of the 4x4 (row r, col c) as numpy sees them.
    let mut sm = vec![[[0f32; 4]; 3]; nv];
    let mut ws = vec![0f32; nv];
    let jm = |j: u32, r: usize, c: usize| -> f32 { joint_mats.get(j as usize).map(|m| m[c][r]).unwrap_or(f32::NAN) };
    let accumulate = |sm: &mut [[f32; 4]; 3], wsum: &mut f32, v: usize, joints: &[Vec<[u32; 4]>], weights: &[Vec<[f32; 4]>]| {
        for (js, wv) in joints.iter().zip(weights.iter()) {
            for i in 0..4 {
                let w = wv[v][i];
                let j = js[v][i];
                for r in 0..3 {
                    for c in 0..4 {
                        sm[r][c] += w * jm(j, r, c);
                    }
                }
                *wsum += w;
            }
        }
    };
    for v in 0..nv {
        accumulate(&mut sm[v], &mut ws[v], v, joints, weights);
    }
    let zeros: Vec<usize> = (0..nv).filter(|&v| ws[v] == 0.0).collect();
    if !zeros.is_empty() {
        if let Some(w0) = weights.first_mut() {
            for &v in &zeros {
                w0[v][0] = 1.0;
            }
        }
        for &v in &zeros {
            sm[v] = [[0.0; 4]; 3];
            accumulate(&mut sm[v], &mut ws[v], v, joints, weights);
        }
    }
    for v in 0..nv {
        for r in 0..3 {
            for c in 0..4 {
                sm[v][r][c] /= ws[v];
            }
        }
    }
    for l in locs.iter_mut() {
        for (v, p) in l.iter_mut().enumerate() {
            let m = &sm[v];
            let mut q = [0f32; 3];
            for r in 0..3 {
                q[r] = (m[r][0] * p[0] + m[r][1] * p[1]) + m[r][2] * p[2];
            }
            for r in 0..3 {
                q[r] += m[r][3];
            }
            *p = q;
        }
    }
    if let Some(ns) = normals {
        for (v, n) in ns.iter_mut().enumerate() {
            let m = &sm[v];
            let mut q = [0f32; 3];
            for r in 0..3 {
                q[r] = (m[r][0] * n[0] + m[r][1] * n[1]) + m[r][2] * n[2];
            }
            let norm = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]).sqrt();
            if norm != 0.0 {
                q = [q[0] / norm, q[1] / norm, q[2] / norm];
            }
            *n = q;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// glTF import (Blender importer rules)
// ---------------------------------------------------------------------------------------------

/// Options of the glTF import (the Blender importer options that change mesh data).
#[derive(Clone, Debug)]
pub struct ImportOptions {
    /// `skin_into_bind_pose` (Blender: always on): skinned vertices and normals go to the bind pose.
    pub skin_into_bind_pose: bool,
    /// `skinning` (Blender: always on): vertex groups from JOINTS_n / WEIGHTS_n.
    pub skinning: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        let off = std::env::var("HCSMITH_NO_BIND_POSE").map(|v| v == "1").unwrap_or(false);
        ImportOptions { skin_into_bind_pose: !off, skinning: true }
    }
}

/// The skin that the Blender importer uses for a mesh: the skin of the first node (node order)
/// that instances the mesh with a skin. Note: Blender makes one mesh for each (mesh, skin) pair;
/// hcsmith keeps one mesh for each glTF mesh.
pub fn mesh_skin(scene: &Scene, mesh: usize) -> Option<usize> {
    let ns = scene.skins().len();
    scene.nodes().iter().find_map(|n| {
        let m = n.get("mesh").and_then(|v| v.as_u64())? as usize;
        let s = n.get("skin").and_then(|v| v.as_u64())? as usize;
        (m == mesh && s < ns).then_some(s)
    })
}

/// Shape key names of a glTF mesh (`BlenderGlTF.pre_compute`: `mesh.shapekey_names`): one item for
/// each morph target of the first primitive that has targets; `None` for a target without
/// POSITION in all primitives.
pub fn shapekey_names(scene: &Scene, mesh: usize) -> Vec<Option<String>> {
    let Some(mj) = scene.meshes().get(mesh) else { return vec![] };
    let prims: Vec<Value> = mj.get("primitives").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out = Vec::new();
    let mut used: Vec<String> = vec!["Basis".to_string()];
    for p in &prims {
        let Some(targets) = p.get("targets").and_then(|v| v.as_array()) else { continue };
        if targets.is_empty() {
            continue;
        }
        for sk in 0..targets.len() {
            let morphs = prims.iter().any(|q| {
                q.get("targets").and_then(|v| v.as_array()).and_then(|t| t.get(sk)).map(|t| t.get("POSITION").is_some()).unwrap_or(false)
            });
            if !morphs {
                out.push(None);
                continue;
            }
            let mut name: Option<String> = mj
                .get("extras")
                .and_then(|e| e.get("targetNames"))
                .and_then(|t| t.get(sk))
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .filter(|s| !s.is_empty());
            if name.is_none() {
                name = prims
                    .first()
                    .and_then(|p0| p0.get("targets"))
                    .and_then(|t| t.get(sk))
                    .and_then(|t| t.get("POSITION"))
                    .and_then(|a| a.as_u64())
                    .and_then(|ai| scene.data.accessors.get(ai as usize))
                    .and_then(|acc| acc.other.get("name"))
                    .and_then(|n| n.as_str())
                    .map(|s| s.to_string());
            }
            let n = unique_name(&used, &name.unwrap_or_else(|| format!("target_{sk}")));
            used.push(n.clone());
            out.push(Some(n));
        }
        break;
    }
    out
}

/// Read a glTF mesh into a `TopoMesh` with the Blender importer rules. Positions and normals turn
/// from Y-up to Z-up: (x, y, z) -> (x, -z, y). UV v turns to 1 - v. A skinned mesh goes to the
/// bind pose (`skin_into_bind_pose`, see `ImportOptions`).
pub fn from_gltf(scene: &Scene, mesh: usize) -> Result<(TopoMesh, ImportReport)> {
    from_gltf_with(scene, mesh, mesh_skin(scene, mesh), &ImportOptions::default())
}

/// `from_gltf` with an explicit skin (`None`: no skin) and options.
pub fn from_gltf_with(scene: &Scene, mesh: usize, skin: Option<usize>, opt: &ImportOptions) -> Result<(TopoMesh, ImportReport)> {
    let mj = scene.meshes().get(mesh).ok_or_else(|| Error::msg(format!("mesh {mesh} does not exist")))?;
    let name = mj.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("Mesh_{mesh}"));
    let prims = scene.read_mesh(mesh)?;
    let pj: Vec<Value> = mj.get("primitives").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut m = TopoMesh::new(&name);
    m.extras = mj.get("extras").cloned();
    let mut report = ImportReport::default();
    // Scan.
    let has_normals = prims.iter().any(|p| p.attr("NORMAL").is_some());
    let mut num_uvs = 0;
    let mut num_cols = 0;
    for p in &prims {
        let mut i = 0;
        while i < 8 && p.attr(&format!("TEXCOORD_{i}")).is_some() {
            i += 1;
        }
        num_uvs = num_uvs.max(i);
        let mut i = 0;
        while i < 8 && p.attr(&format!("COLOR_{i}")).is_some() {
            i += 1;
        }
        num_cols = num_cols.max(i);
    }
    let mut num_joint_sets = 0;
    if skin.is_some() {
        for p in &prims {
            if p.attr("POSITION").is_none() {
                continue;
            }
            let mut i = 0;
            while p.attr(&format!("JOINTS_{i}")).is_some() && p.attr(&format!("WEIGHTS_{i}")).is_some() {
                i += 1;
            }
            num_joint_sets = num_joint_sets.max(i);
        }
    }
    let sk_names = shapekey_names(scene, mesh);
    let num_sk = sk_names.iter().filter(|n| n.is_some()).count();
    let mut custom: Vec<(String, usize)> = Vec::new();
    let mut custom_type: Vec<Option<AttrType>> = Vec::new();
    for p in &prims {
        for a in &p.attrs {
            if (a.semantic.starts_with('_') || a.semantic.starts_with("KHR_")) && !custom.iter().any(|(n, _)| n == &a.semantic) {
                custom.push((a.semantic.clone(), a.comps));
                custom_type.push(gltf_attribute_type(a.component_type, a.comps));
            }
        }
    }
    let mut vn: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<Vec<[f32; 2]>> = vec![Vec::new(); num_uvs];
    let mut cols: Vec<Vec<[f32; 4]>> = vec![Vec::new(); num_cols];
    let mut cattr: Vec<Vec<f32>> = vec![Vec::new(); custom.len()];
    let mut prim_faces: Vec<usize> = Vec::new();
    let mut loose_edges: Vec<u32> = Vec::new();
    let mut prim_has_normal: Vec<bool> = Vec::new();
    let mut vjoints: Vec<Vec<[u32; 4]>> = vec![Vec::new(); num_joint_sets];
    let mut vweights: Vec<Vec<[f32; 4]>> = vec![Vec::new(); num_joint_sets];
    let mut sk_locs: Vec<Vec<[f32; 3]>> = vec![Vec::new(); num_sk];
    let mut sk_rel: Vec<Vec<[f32; 3]>> = vec![Vec::new(); num_sk];
    let mut gltf_locs: Vec<[f32; 3]> = Vec::new();
    for (pi, p) in prims.iter().enumerate() {
        let mode = pj.get(pi).and_then(|x| x.get("mode")).and_then(|v| v.as_u64()).unwrap_or(4);
        // `read_prim` already turns strips and fans into lists and keeps other modes as is.
        let pos = match p.attr("POSITION") {
            Some(a) => a,
            None => {
                prim_faces.push(0);
                prim_has_normal.push(false);
                continue;
            }
        };
        let base = m.positions.len() as u32;
        let indices = &p.indices;
        let mut uniq: Vec<u32> = indices.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let mut inv = HashMap::with_capacity(uniq.len());
        for (k, &u) in uniq.iter().enumerate() {
            inv.insert(u, k as u32);
        }
        for &u in &uniq {
            let r = pos.row(u as usize);
            m.positions.push([r[0], -r[2], r[1]]);
            gltf_locs.push([r[0], r[1], r[2]]);
        }
        for si in 0..num_joint_sets {
            match (p.attr(&format!("JOINTS_{si}")), p.attr(&format!("WEIGHTS_{si}"))) {
                (Some(ja), Some(wa)) => {
                    let wd = blender_decode(wa);
                    for &u in &uniq {
                        let jr = ja.row(u as usize);
                        let k = u as usize * wa.comps;
                        vjoints[si].push([jr[0] as u32, jr[1] as u32, jr[2] as u32, jr[3] as u32]);
                        vweights[si].push([wd[k], wd[k + 1], wd[k + 2], wd[k + 3]]);
                    }
                }
                _ => {
                    vjoints[si].extend(std::iter::repeat_n([0u32; 4], uniq.len()));
                    vweights[si].extend(std::iter::repeat_n([0f32; 4], uniq.len()));
                }
            }
        }
        {
            let mut ski = 0;
            for (sk, name) in sk_names.iter().enumerate() {
                if name.is_none() {
                    continue;
                }
                let t = p.targets.get(sk).and_then(|t| t.iter().find(|a| a.semantic == "POSITION"));
                match t {
                    Some(a) => {
                        for &u in &uniq {
                            let r = a.row(u as usize);
                            sk_rel[ski].push([r[0], r[1], r[2]]);
                        }
                    }
                    None => sk_rel[ski].extend(std::iter::repeat_n([0f32; 3], uniq.len())),
                }
                ski += 1;
            }
        }
        if has_normals {
            match p.attr("NORMAL") {
                Some(n) => {
                    for &u in &uniq {
                        let r = n.row(u as usize);
                        vn.push([r[0], -r[2], r[1]]);
                    }
                }
                None => vn.extend(std::iter::repeat_n([0.0; 3], uniq.len())),
            }
        }
        for (ci, (cn, cc)) in custom.iter().enumerate() {
            match p.attr(cn) {
                Some(a) => {
                    for &u in &uniq {
                        cattr[ci].extend_from_slice(a.row(u as usize));
                    }
                }
                None => cattr[ci].extend(std::iter::repeat_n(0.0, uniq.len() * cc)),
            }
        }
        prim_has_normal.push(p.attr("NORMAL").is_some());
        match mode {
            4 | 5 | 6 => {
                let nf = indices.len() / 3;
                prim_faces.push(nf);
                for &i in indices.iter().take(nf * 3) {
                    m.corner_verts.push(base + inv[&i]);
                }
                for t in 0..nf {
                    let _ = t;
                    let next = m.corner_verts.len() as u32;
                    let _ = next;
                }
                for (ui, layer) in uvs.iter_mut().enumerate() {
                    match p.attr(&format!("TEXCOORD_{ui}")) {
                        Some(a) => {
                            for &i in indices.iter().take(nf * 3) {
                                let r = a.row(i as usize);
                                // uvs[:,1] *= -1; uvs[:,1] += 1 (float32)
                                layer.push([r[0], -r[1] + 1.0]);
                            }
                        }
                        None => layer.extend(std::iter::repeat_n([0.0, 1.0], nf * 3)),
                    }
                }
                for (ci, layer) in cols.iter_mut().enumerate() {
                    match p.attr(&format!("COLOR_{ci}")) {
                        Some(a) => {
                            for &i in indices.iter().take(nf * 3) {
                                let r = a.row(i as usize);
                                layer.push([r[0], r[1], r[2], if a.comps == 4 { r[3] } else { 1.0 }]);
                            }
                        }
                        None => layer.extend(std::iter::repeat_n([1.0; 4], nf * 3)),
                    }
                }
            }
            1..=3 => {
                prim_faces.push(0);
                let mut ev: Vec<u32> = Vec::new();
                match mode {
                    1 => ev = indices.clone(),
                    2 => {
                        for k in 0..indices.len() {
                            ev.push(indices[k]);
                            ev.push(indices[(k + 1) % indices.len()]);
                        }
                    }
                    _ => {
                        for k in 1..indices.len() {
                            ev.push(indices[k - 1]);
                            ev.push(indices[k]);
                        }
                    }
                }
                loose_edges.extend(ev.iter().map(|i| base + inv[i]));
            }
            _ => prim_faces.push(0),
        }
    }
    // Shape keys: relative -> absolute (glTF space, float32), then Z-up.
    for (k, rel) in sk_rel.iter().enumerate() {
        sk_locs[k] = rel.iter().zip(&gltf_locs).map(|(d, p)| {
            let a = [d[0] + p[0], d[1] + p[1], d[2] + p[2]];
            [a[0], -a[2], a[1]]
        }).collect();
    }
    // Skin into the bind pose (before the smooth test, like Blender).
    let mut skin_names: Vec<String> = Vec::new();
    if let (Some(sk), true) = (skin, num_joint_sets > 0) {
        let (mats, names) = skin_joint_matrices(scene, sk)?;
        skin_names = names;
        if opt.skin_into_bind_pose {
            let mut locs: Vec<&mut Vec<[f32; 3]>> = vec![&mut m.positions];
            for l in sk_locs.iter_mut() {
                locs.push(l);
            }
            let nref = if has_normals { Some(&mut vn) } else { None };
            skin_into_bind_pose(&mats, &vjoints, &mut vweights, &mut locs, nref);
        }
    }
    let nf: usize = prim_faces.iter().sum();
    for f in 0..nf {
        m.face_offsets.push(((f + 1) * 3) as u32);
    }
    m.edges = loose_edges.chunks(2).filter(|c| c.len() == 2).map(|c| [c[0], c[1]]).collect();
    // Material slots (import_merge_material_slots = True).
    let mut empty_slot: Option<usize> = None;
    let mut mat_idx = Vec::with_capacity(nf);
    for (pi, &pf) in prim_faces.iter().enumerate() {
        let mat = pj.get(pi).and_then(|x| x.get("material")).and_then(|v| v.as_u64()).map(|v| v as usize);
        let has_col = prims.get(pi).map(|p| p.attr("COLOR_0").is_some()).unwrap_or(false);
        let slot = match mat {
            Some(mi) => match m.materials.iter().position(|s| *s == Some(mi)) {
                Some(s) => s,
                None => {
                    m.materials.push(Some(mi));
                    m.materials.len() - 1
                }
            },
            None if has_col => {
                // A default material with vertex color: hcsmith keeps an empty slot.
                match empty_slot {
                    Some(s) => s,
                    None => {
                        m.materials.push(None);
                        empty_slot = Some(m.materials.len() - 1);
                        m.materials.len() - 1
                    }
                }
            }
            None => match empty_slot {
                Some(s) => s,
                None => {
                    m.materials.push(None);
                    empty_slot = Some(m.materials.len() - 1);
                    m.materials.len() - 1
                }
            },
        };
        mat_idx.extend(std::iter::repeat_n(slot as i32, pf));
    }
    let any_material = pj.iter().any(|p| p.get("material").is_some()) || prims.iter().any(|p| p.attr("COLOR_0").is_some());
    if !any_material {
        m.materials.clear();
        mat_idx = vec![0; nf];
    }
    m.material_index = mat_idx;
    // mesh.py writes `material_index` only when a primitive has a material (`has_materials`).
    m.builtin_present.set(BuiltinLayers::MATERIAL_INDEX, any_material);
    for (i, data) in uvs.into_iter().enumerate() {
        let name = if i == 0 { "UVMap".to_string() } else { format!("UVMap.{i:03}") };
        m.uv_layers.push(UvLayer { name, data });
    }
    for (i, data) in cols.into_iter().enumerate() {
        let name = if i == 0 { "Color".to_string() } else { format!("Color.{i:03}") };
        m.color_layers.push(ColorLayer { name, domain: Domain::Corner, data, byte: true });
    }
    // Custom attributes (mesh.py: `mesh.attributes.new(attr, get_attribute_type(...), 'POINT')`,
    // then foreach_set of the decoded accessor values). Types that Blender does not map are skipped.
    for (((n, _), data), t) in custom.into_iter().zip(cattr).zip(custom_type) {
        let Some(t) = t else { continue };
        let mut a = GenericAttr::new(&n, AttrDomain::Point, t, m.positions.len());
        let v: Vec<f64> = data.iter().map(|&x| x as f64).collect();
        if a.set_f64(&v).is_ok() {
            m.attrs.push(a);
        }
    }
    // Smooth / flat (import_shading = NORMALS).
    let nv = m.positions.len();
    let _ = nv;
    m.sharp_face = vec![true; nf];
    // mesh.py always writes `use_smooth` (the `sharp_face` layer).
    m.builtin_present.set(BuiltinLayers::SHARP_FACE, true);
    if has_normals {
        let mut f0 = 0;
        for (pi, &pf) in prim_faces.iter().enumerate() {
            if prim_has_normal.get(pi).copied().unwrap_or(false) {
                for f in f0..f0 + pf {
                    // `mesh.polygon_normals` = Mesh::face_normals_true (Newell).
                    let fnorm = m.face_normal_true(f);
                    let mut smooth = false;
                    for k in 0..3 {
                        let v = m.corner_verts[f * 3 + k] as usize;
                        // numpy `np.sum(a * b, axis=1)` in float32: (a0 + a1) + a2.
                        let d = dot3(vn[v], fnorm);
                        if d <= 0.9999999 {
                            smooth = true;
                        }
                    }
                    m.sharp_face[f] = !smooth;
                }
            }
            f0 += pf;
        }
        m.vertex_normals = Some(vn);
    }
    // Skin sets (raw) and vertex groups (`vgs[j].add((vi,), w, 'REPLACE')`, sets in order).
    let skinned = prims.iter().any(|p| p.attr("JOINTS_0").is_some() && p.attr("WEIGHTS_0").is_some());
    report.skinned = skinned;
    for (js, ws) in vjoints.iter().zip(&vweights) {
        m.skin.push(SkinSet { joints: js.clone(), weights: ws.clone() });
    }
    if num_joint_sets > 0 && opt.skinning && skin.is_some() {
        m.vertex_groups = skin_names.clone();
        let nv = m.positions.len();
        let mut dv: Vec<Vec<(u32, f32)>> = vec![Vec::new(); nv];
        for (js, ws) in vjoints.iter().zip(&vweights) {
            for vi in 0..nv {
                for i in 0..4 {
                    let w = ws[vi][i];
                    if w != 0.0 {
                        let g = js[vi][i];
                        if (g as usize) >= skin_names.len() {
                            continue;
                        }
                        match dv[vi].iter_mut().find(|x| x.0 == g) {
                            Some(x) => x.1 = w,
                            None => dv[vi].push((g, w)),
                        }
                    }
                }
            }
        }
        m.dverts = dv;
    }
    if num_sk > 0 {
        let mut i = 0;
        for name in sk_names.iter().flatten() {
            m.shape_keys.push(ShapeKey { name: name.clone(), co: std::mem::take(&mut sk_locs[i]) });
            i += 1;
        }
    }
    // Edges, then validate.
    m.calc_edges(true);
    let (rf, re) = m.validate();
    report.removed_faces = rf;
    report.removed_edges = re;
    // `mesh.normals_split_custom_set_from_vertices(vert_normals)`.
    if has_normals {
        if let Some(vn) = m.vertex_normals.clone() {
            m.set_custom_normals(&vn, true);
        }
    }
    Ok((m, report))
}

// ---------------------------------------------------------------------------------------------
// glTF export (Blender exporter rules)
// ---------------------------------------------------------------------------------------------

/// Options of `to_gltf`.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    pub normals: bool,
    pub texcoords: bool,
    /// COLOR_0 from the first colour layer.
    pub colors: bool,
    /// `export_morph`: shape keys as morph targets (`shapekeys::morph_export`).
    pub morph: bool,
    /// `export_morph_normal`: morph target normals (only with `normals`).
    pub morph_normal: bool,
    /// With `colors`: COLOR_1, COLOR_2, ... from the other colour layers too (the in-memory
    /// document of `hcsmith py`; `from_gltf` reads them back as Color.001, Color.002, ...).
    pub all_colors: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions { normals: true, texcoords: true, colors: false, morph: true, morph_normal: true, all_colors: false }
    }
}

/// Order of unique records: `fast_structured_np_unique` views the record as one uint (4 or 8 bytes)
/// or as a UCS4 string (a multiple of 4 bytes). All hcsmith records are 4-byte words.
fn record_cmp(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
    match a.len() {
        1 => a[0].cmp(&b[0]),
        2 => {
            let x = (a[1] as u64) << 32 | a[0] as u64;
            let y = (b[1] as u64) << 32 | b[0] as u64;
            x.cmp(&y)
        }
        _ => a.cmp(b),
    }
}

fn fbits(x: f32) -> u32 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

/// Build glTF primitives (Y-up) from the mesh, one for each used material slot, like the Blender
/// exporter. Returns (MeshData list in slot order, material index of each).
pub fn to_gltf(m: &TopoMesh, opt: &ExportOptions) -> Vec<MeshData> {
    to_gltf_src(m, opt).0
}

/// `to_gltf`, and for each primitive the mesh vertex of each exported vertex (lane M5-B2: the skin
/// attributes follow the vertex, like `__get_bone_data` of the exporter).
pub fn to_gltf_src(m: &TopoMesh, opt: &ExportOptions) -> (Vec<MeshData>, Vec<Vec<u32>>) {
    to_gltf_xf(m, opt, None)
}

/// The exporter transforms of a skinned mesh (`primitive_extract.py`, Blender space): `loc` =
/// the object world matrix (positions and shape key positions), `normal` = the normal matrix
/// (`armature_world.to_3x3() @ (armature_world^-1 @ object_world).to_3x3().inverted_safe().transposed()`).
#[derive(Clone, Copy, Debug)]
pub struct ExportXf {
    pub loc: [[f32; 4]; 4],
    pub normal: [[f32; 3]; 3],
}

/// `apply_mat_to_all`: float64 products of the float32 values, stored as float32.
fn xf_point(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|j| {
        let mut acc = 0f64;
        for k in 0..3 {
            acc += p[k] as f64 * m[k][j] as f64;
        }
        (acc + m[3][j] as f64) as f32
    })
}

fn xf_dir(m: &[[f32; 3]; 3], n: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|j| {
        let mut acc = 0f64;
        for k in 0..3 {
            acc += n[k] as f64 * m[k][j] as f64;
        }
        acc as f32
    })
}

/// `PrimitiveCreator.normalize_vecs` (float32: sqrt((x*x + y*y) + z*z), then a division).
fn unit_f32(r: [f32; 3]) -> [f32; 3] {
    let l = ((r[0] * r[0] + r[1] * r[1]) + r[2] * r[2]).sqrt();
    if l != 0.0 { [r[0] / l, r[1] / l, r[2] / l] } else { r }
}

/// Zero normals become the unit up vector (Z-up, before the Y-up swap).
fn zero_up(v: [f32; 3]) -> [f32; 3] {
    if v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0 { [v[0], v[1], 1.0] } else { v }
}

/// `to_gltf_src` with the exporter transforms of a skinned mesh (`xf`; None = no transform).
pub fn to_gltf_xf(m: &TopoMesh, opt: &ExportOptions, xf: Option<&ExportXf>) -> (Vec<MeshData>, Vec<Vec<u32>>) {
    let (tris, owner) = m.loop_triangles();
    // Shape keys (lane M5-A): with exported keys the exporter takes POSITION from the relative key of
    // the first exported key and, with morph normals, NORMAL from its corner normals.
    let morph = if opt.morph { crate::shapekeys::morph_export(m, opt.normals && opt.morph_normal) } else { None };
    let morph_base_normals = morph.as_ref().and_then(|e| e.base_normals.clone());
    let cn = if opt.normals && morph_base_normals.is_none() { Some(m.corner_normals()) } else { None };
    // Normals: np.round(n, 4) then normalize (float32).
    let cn: Option<Vec<[f32; 3]>> = morph_base_normals.or(cn.map(|v| {
        v.iter()
            .map(|n| {
                let r = [round4(n[0]), round4(n[1]), round4(n[2])];
                // np.linalg.norm(axis=1) on float32: sqrt((x*x + y*y) + z*z) in float32.
                let v = unit_f32(r);
                // With the skin transform, the zero rule comes after the transform.
                if xf.is_some() { v } else { zero_up(v) }
            })
            .collect()
    }));
    // Skin transform of the normals (`__get_normals`): the rounded and normalized base normals and
    // the rounded key normals (not normalized) get the normal matrix, then a normalization and the
    // zero rule; the morph deltas come after the transform. `morph_export` already normalizes the
    // normals of a skinned mesh again (identity matrices), so this path starts from the raw values.
    let (cn, xf_morph_normals): (Option<Vec<[f32; 3]>>, Option<Vec<Vec<[f32; 3]>>>) = match (cn, xf) {
        (Some(_), Some(x)) => {
            let morph_n = morph.as_ref().filter(|e| e.base_normals.is_some());
            let raw_base: Vec<[f32; 3]> = match morph_n {
                Some(e) => crate::shapekeys::key_corner_normals(m, &e.base),
                None => m.corner_normals(),
            };
            let t: Vec<[f32; 3]> = raw_base
                .iter()
                .map(|n| zero_up(unit_f32(xf_dir(&x.normal, unit_f32([round4(n[0]), round4(n[1]), round4(n[2])])))))
                .collect();
            let mn = morph_n.and_then(|_| crate::shapekeys::key_info(m)).map(|k| {
                crate::shapekeys::exported_blocks(&k)
                    .iter()
                    .map(|&i| {
                        crate::shapekeys::key_corner_normals(m, crate::shapekeys::block_co(m, i))
                            .iter()
                            .zip(&t)
                            .map(|(n, b)| {
                                let a = zero_up(unit_f32(xf_dir(&x.normal, [round4(n[0]), round4(n[1]), round4(n[2])])));
                                [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
                            })
                            .collect()
                    })
                    .collect()
            });
            (Some(t), mn)
        }
        (c, _) => (c, None),
    };
    let base: &[[f32; 3]] = morph.as_ref().filter(|e| !e.locs.is_empty()).map(|e| e.base.as_slice()).unwrap_or(&m.positions);
    let nk = morph.as_ref().map(|e| e.locs.len()).unwrap_or(0);
    let morph_normals: &[Vec<[f32; 3]>] = match &xf_morph_normals {
        Some(v) => v.as_slice(),
        None => morph.as_ref().map(|e| e.normals.as_slice()).unwrap_or(&[]),
    };
    // Skin transform of the positions and of the shape key positions (deltas again after it).
    let xf_base: Option<Vec<[f32; 3]>> = xf.map(|x| base.iter().map(|&p| xf_point(&x.loc, p)).collect());
    let xf_locs: Option<Vec<Vec<[f32; 3]>>> = match (xf, &xf_base, morph.as_ref()) {
        (Some(x), Some(b), Some(e)) => Some(e.locs.iter().map(|d| d.iter().zip(base).zip(b).map(|((d, p), q)| {
            let a = xf_point(&x.loc, [p[0] + d[0], p[1] + d[1], p[2] + d[2]]);
            [a[0] - q[0], a[1] - q[1], a[2] - q[2]]
        }).collect()).collect()),
        _ => None,
    };
    let base: &[[f32; 3]] = xf_base.as_deref().unwrap_or(base);
    let mut out = Vec::new();
    let mut srcs = Vec::new();
    let mut slots: Vec<i32> = owner.iter().map(|&f| *m.material_index.get(f as usize).unwrap_or(&0)).collect();
    if m.materials.is_empty() {
        slots.iter_mut().for_each(|s| *s = -1);
    }
    let ncol = match (opt.colors, opt.all_colors) {
        (false, _) => 0,
        (true, false) => m.color_layers.len().min(1),
        (true, true) => m.color_layers.len(),
    };
    let mut uniq_slots: Vec<i32> = slots.clone();
    uniq_slots.sort_unstable();
    uniq_slots.dedup();
    for slot in uniq_slots {
        let corners: Vec<u32> = tris.iter().zip(&slots).filter(|(_, s)| **s == slot).flat_map(|(t, _)| t.iter().copied()).collect();
        // Records: vertex_index, normal xyz, uv (u, v) per layer, color rgba per exported colour layer.
        let rec = |c: u32| -> Vec<u32> {
            let c = c as usize;
            let mut r = vec![m.corner_verts[c]];
            if let Some(n) = &cn {
                // glTF Y-up normal
                let v = n[c];
                r.extend([fbits(v[0]), fbits(v[2]), fbits(-v[1])]);
            }
            if opt.texcoords {
                for l in &m.uv_layers {
                    let uv = l.data[c];
                    r.extend([fbits(uv[0]), fbits(-uv[1] + 1.0)]);
                }
            }
            // MORPH_NORMAL_i fields (after the UV fields; the colour fields come last).
            for ns in morph_normals {
                let v = ns[c];
                r.extend([fbits(v[0]), fbits(v[2]), fbits(-v[1])]);
            }
            for l in &m.color_layers[..ncol] {
                let col = if l.domain == Domain::Corner { l.data[c] } else { l.data[m.corner_verts[c] as usize] };
                r.extend(col.iter().map(|&x| fbits(x)));
            }
            r
        };
        let recs: Vec<Vec<u32>> = corners.iter().map(|&c| rec(c)).collect();
        let mut order: Vec<usize> = (0..recs.len()).collect();
        order.sort_by(|&a, &b| record_cmp(&recs[a], &recs[b]));
        let mut uniq: Vec<usize> = Vec::new();
        let mut inv = vec![0u32; recs.len()];
        for &i in &order {
            if let Some(&last) = uniq.last() {
                if recs[last] == recs[i] {
                    inv[i] = (uniq.len() - 1) as u32;
                    continue;
                }
            }
            uniq.push(i);
            inv[i] = (uniq.len() - 1) as u32;
        }
        let mut pos = Vec::with_capacity(uniq.len() * 3);
        let mut nor = Vec::new();
        let mut uvd: Vec<Vec<f32>> = vec![Vec::new(); if opt.texcoords { m.uv_layers.len() } else { 0 }];
        let mut cold: Vec<Vec<f32>> = vec![Vec::new(); ncol];
        let mut tpos: Vec<Vec<f32>> = vec![Vec::with_capacity(uniq.len() * 3); nk];
        let mut tnor: Vec<Vec<f32>> = vec![Vec::with_capacity(uniq.len() * 3); morph_normals.len()];
        let mut src = Vec::with_capacity(uniq.len());
        for &u in &uniq {
            let c = corners[u] as usize;
            let vi = m.corner_verts[c] as usize;
            src.push(vi as u32);
            let p = base[vi];
            pos.extend([p[0], p[2], -p[1]]);
            let locs: &[Vec<[f32; 3]>] = match &xf_locs {
                Some(v) => v.as_slice(),
                None => morph.as_ref().map(|e| e.locs.as_slice()).unwrap_or(&[]),
            };
            for (t, e) in tpos.iter_mut().zip(locs) {
                let d = e[vi];
                t.extend([d[0], d[2], -d[1]]);
            }
            let r = &recs[u];
            let mut k = 1;
            if cn.is_some() {
                nor.extend([f32::from_bits(r[1]), f32::from_bits(r[2]), f32::from_bits(r[3])]);
                k = 4;
            }
            for l in uvd.iter_mut() {
                l.extend([f32::from_bits(r[k]), f32::from_bits(r[k + 1])]);
                k += 2;
            }
            for t in tnor.iter_mut() {
                t.extend([f32::from_bits(r[k]), f32::from_bits(r[k + 1]), f32::from_bits(r[k + 2])]);
                k += 3;
            }
            for l in cold.iter_mut() {
                l.extend((0..4).map(|j| f32::from_bits(r[k + j])));
                k += 4;
            }
        }
        let mut attrs = vec![Attribute::new("POSITION", 3, pos)];
        if cn.is_some() {
            attrs.push(Attribute::new("NORMAL", 3, nor));
        }
        for (i, l) in uvd.into_iter().enumerate() {
            attrs.push(Attribute::new(&format!("TEXCOORD_{i}"), 2, l));
        }
        for (i, l) in cold.into_iter().enumerate() {
            attrs.push(Attribute::new(&format!("COLOR_{i}"), 4, l));
        }
        let material = if slot >= 0 { m.materials.get(slot as usize).copied().flatten() } else { None };
        let targets: Vec<Vec<Attribute>> = tpos
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let mut t = vec![Attribute::new("POSITION", 3, p)];
                if let Some(n) = tnor.get_mut(i) {
                    t.push(Attribute::new("NORMAL", 3, std::mem::take(n)));
                }
                t
            })
            .collect();
        out.push(MeshData { attrs, targets, indices: inv, mode: 4, material });
        srcs.push(src);
    }
    (out, srcs)
}

// ------------------------------------------------------------------------------------------------
// bmesh.ops.triangulate (BM_face_triangulate, BLI_polyfill_beautify, BLI_heap)
// ------------------------------------------------------------------------------------------------

/// `quad_method` of `bmesh.ops.triangulate` (`MOD_TRIANGULATE_QUAD_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadMethod {
    Beauty,
    Fixed,
    Alternate,
    ShortEdge,
    LongEdge,
}

impl QuadMethod {
    pub fn from_name(s: &str) -> Option<QuadMethod> {
        Some(match s {
            "BEAUTY" => QuadMethod::Beauty,
            "FIXED" => QuadMethod::Fixed,
            "ALTERNATE" => QuadMethod::Alternate,
            "SHORT_EDGE" => QuadMethod::ShortEdge,
            "LONG_EDGE" => QuadMethod::LongEdge,
            _ => return None,
        })
    }
}

/// `ngon_method` of `bmesh.ops.triangulate` (`MOD_TRIANGULATE_NGON_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NgonMethod {
    Beauty,
    EarClip,
}

impl NgonMethod {
    pub fn from_name(s: &str) -> Option<NgonMethod> {
        Some(match s {
            "BEAUTY" => NgonMethod::Beauty,
            "EAR_CLIP" => NgonMethod::EarClip,
            _ => return None,
        })
    }
}

/// `is_quad_flip_v3` (math_geom.cc): bit 0 = concave on the 1-3 diagonal, bit 1 = on 2-4.
pub fn is_quad_flip_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], v4: [f32; 3]) -> i32 {
    let d12 = sub3(v1, v2);
    let d23 = sub3(v2, v3);
    let d34 = sub3(v3, v4);
    let d41 = sub3(v4, v1);
    let mut ret = 0;
    if dot3(cross3(d12, d23), cross3(d34, d41)) < 0.0 {
        ret |= 1;
    }
    if dot3(cross3(d23, d34), cross3(d41, d12)) < 0.0 {
        ret |= 2;
    }
    ret
}

/// `cross_tri_v3`.
fn cross_tri_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3]) -> [f32; 3] {
    let n1 = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
    let n2 = [v2[0] - v3[0], v2[1] - v3[1], v2[2] - v3[2]];
    [n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]]
}

/// `cross_tri_v2`.
#[inline]
fn cross_tri_v2(v1: [f32; 2], v2: [f32; 2], v3: [f32; 2]) -> f32 {
    (v1[0] - v2[0]) * (v2[1] - v3[1]) + (v1[1] - v2[1]) * (v3[0] - v2[0])
}

#[inline]
fn len_v2v2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let x = a[0] - b[0];
    let y = a[1] - b[1];
    (x * x + y * y).sqrt()
}

/// `signum_i_ex`.
fn signum_i_ex(a: f32, eps: f32) -> i32 {
    if a > eps {
        1
    } else if a < -eps {
        -1
    } else {
        0
    }
}

/// `normalize_v3` (multiply by the reciprocal; a short vector becomes zero). Returns the length.
fn normalize_v3_bl(n: &mut [f32; 3]) -> f32 {
    let d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if d > 1.0e-35 {
        let d = d.sqrt();
        let s = 1.0 / d;
        *n = [n[0] * s, n[1] * s, n[2] * s];
        d
    } else {
        *n = [0.0; 3];
        0.0
    }
}

/// `axis_dominant_v3_to_m3` (not negated), `m[col][row]`.
fn axis_dominant_v3_to_m3(normal: [f32; 3]) -> [[f32; 3]; 3] {
    let (r0, r1) = crate::polyfill::ortho_basis_v3v3_v3(normal);
    let r2 = normal;
    [[r0[0], r1[0], r2[0]], [r0[1], r1[1], r2[1]], [r0[2], r1[2], r2[2]]]
}

/// `BLI_polyfill_beautify_quad_rotate_calc_ex`: negative when the 1-3 diagonal is better than 2-4.
pub fn beautify_quad_rotate_calc(v1: [f32; 2], v2: [f32; 2], v3: [f32; 2], v4: [f32; 2], lock_degenerate: bool, r_area: Option<&mut f32>) -> f32 {
    let eps_zero_area = 1e-12f32;
    let a234 = cross_tri_v2(v2, v3, v4);
    let a241 = cross_tri_v2(v2, v4, v1);
    let a123 = cross_tri_v2(v1, v2, v3);
    let a134 = cross_tri_v2(v1, v3, v4);
    if let Some(r) = r_area {
        *r = (a234.abs() + a241.abs() + a123.abs() + a134.abs()) / 8.0;
    }
    if (a123 >= 0.0) != (a134 >= 0.0) {
        return f32::MAX;
    }
    if a123.abs() <= eps_zero_area || a134.abs() <= eps_zero_area {
        return f32::MAX;
    }
    if (a234 >= 0.0) != (a241 >= 0.0) {
        if lock_degenerate {
            return f32::MAX;
        }
        return -f32::MAX;
    }
    if a234.abs() <= eps_zero_area || a241.abs() <= eps_zero_area {
        return -f32::MAX;
    }
    let len_12 = len_v2v2(v1, v2);
    let len_23 = len_v2v2(v2, v3);
    let len_34 = len_v2v2(v3, v4);
    let len_41 = len_v2v2(v4, v1);
    let len_13 = len_v2v2(v1, v3);
    let len_24 = len_v2v2(v2, v4);
    let fac_24 = (a234.abs() / (len_23 + len_34 + len_24)) + (a241.abs() / (len_41 + len_12 + len_24));
    let fac_13 = (a123.abs() / (len_12 + len_23 + len_13)) + (a134.abs() / (len_34 + len_41 + len_13));
    fac_24 - fac_13
}

/// `BLI_polyfill_edge_calc_rotate_beauty__area` (and `BM_verts_calc_rotate_beauty` with flag 0,
/// method 0): project the quad on the plane of its two triangles, then the 2D rule.
pub fn rotate_beauty_area_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], v4: [f32; 3], lock_degenerate: bool) -> f32 {
    let eps = 1e-5f32;
    let na = cross_tri_v3(v2, v3, v4);
    let nb = cross_tri_v3(v2, v4, v1);
    let mut no = [na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]];
    let no_scale = normalize_v3_bl(&mut no);
    if no_scale == 0.0 {
        return f32::MAX;
    }
    let m = axis_dominant_v3_to_m3(no);
    let p = |v| crate::polyfill::mul_v2_m3v3(&m, v);
    let (a, b, c, d) = (p(v1), p(v2), p(v3), p(v4));
    if signum_i_ex(cross_tri_v2(b, c, d) / no_scale, eps) + signum_i_ex(cross_tri_v2(b, d, a) / no_scale, eps) == 0 {
        return f32::MAX;
    }
    beautify_quad_rotate_calc(a, b, c, d, lock_degenerate, None)
}

/// `BLI_heap` (binary min-heap; the node order on equal values follows the Blender code).
struct BHeap {
    tree: Vec<usize>,
    nodes: Vec<(f32, usize, usize)>, // value, index in tree, ptr
}

impl BHeap {
    fn new() -> BHeap {
        BHeap { tree: Vec::new(), nodes: Vec::new() }
    }
    fn less(&self, a: usize, b: usize) -> bool {
        self.nodes[self.tree[a]].0 < self.nodes[self.tree[b]].0
    }
    fn swap(&mut self, i: usize, j: usize) {
        let (pi, pj) = (self.tree[i], self.tree[j]);
        self.nodes[pi].1 = j;
        self.tree[j] = pi;
        self.nodes[pj].1 = i;
        self.tree[i] = pj;
    }
    fn down(&mut self, mut i: usize) {
        let size = self.tree.len();
        loop {
            let l = 2 * i + 1;
            let r = 2 * i + 2;
            let mut s = i;
            if l < size && self.less(l, s) {
                s = l;
            }
            if r < size && self.less(r, s) {
                s = r;
            }
            if s == i {
                break;
            }
            self.swap(i, s);
            i = s;
        }
    }
    fn up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) >> 1;
            if self.less(p, i) {
                break;
            }
            self.swap(p, i);
            i = p;
        }
    }
    fn insert(&mut self, value: f32, ptr: usize) -> usize {
        let id = self.nodes.len();
        let idx = self.tree.len();
        self.nodes.push((value, idx, ptr));
        self.tree.push(id);
        self.up(idx);
        id
    }
    fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }
    fn pop_min(&mut self) -> usize {
        let ptr = self.nodes[self.tree[0]].2;
        let last = self.tree.len() - 1;
        if last > 0 {
            self.swap(0, last);
            self.tree.pop();
            self.down(0);
        } else {
            self.tree.pop();
        }
        ptr
    }
    fn remove(&mut self, node: usize) {
        let mut i = self.nodes[node].1;
        while i > 0 {
            let p = (i - 1) >> 1;
            self.swap(p, i);
            i = p;
        }
        self.pop_min();
    }
    fn update_ptr(&mut self, node: usize, value: f32, ptr: usize) {
        self.nodes[node].2 = ptr;
        if value < self.nodes[node].0 {
            self.nodes[node].0 = value;
            self.up(self.nodes[node].1);
        } else if value > self.nodes[node].0 {
            self.nodes[node].0 = value;
            self.down(self.nodes[node].1);
        }
    }
}

#[derive(Clone, Copy)]
struct HalfEdge {
    v: u32,
    e_next: u32,
    e_radial: u32,
    base_index: u32,
}

fn polyedge_rotate_beauty_calc(coords: &[[f32; 2]], edges: &[HalfEdge], ea: usize, r_area: Option<&mut f32>) -> f32 {
    let e_a = edges[ea];
    let e_b = edges[e_a.e_radial as usize];
    let e_a_other = edges[edges[e_a.e_next as usize].e_next as usize];
    let e_b_other = edges[edges[e_b.e_next as usize].e_next as usize];
    let v1 = coords[e_a_other.v as usize];
    let v2 = coords[e_a.v as usize];
    let v3 = coords[e_b_other.v as usize];
    let v4 = coords[e_b.v as usize];
    beautify_quad_rotate_calc(v1, v2, v3, v4, false, r_area)
}

fn polyedge_beauty_cost_update_single(coords: &[[f32; 2]], edges: &[HalfEdge], e: usize, heap: &mut BHeap, table: &mut [Option<usize>]) {
    let i = edges[e].base_index as usize;
    let mut area = 0.0f32;
    let cost = polyedge_rotate_beauty_calc(coords, edges, e, Some(&mut area));
    if cost < -1e-6 * area.max(1.0) {
        match table[i] {
            None => table[i] = Some(heap.insert(cost, e)),
            Some(n) => heap.update_ptr(n, cost, e),
        }
    } else if let Some(n) = table[i].take() {
        heap.remove(n);
    }
}

fn polyedge_rotate(edges: &mut [HalfEdge], e: usize) {
    let i0 = e;
    let i1 = edges[i0].e_next as usize;
    let i2 = edges[i1].e_next as usize;
    let i3 = edges[i0].e_radial as usize;
    let i4 = edges[i3].e_next as usize;
    let i5 = edges[i4].e_next as usize;
    edges[i0].e_next = i2 as u32;
    edges[i1].e_next = i3 as u32;
    edges[i2].e_next = i4 as u32;
    edges[i3].e_next = i5 as u32;
    edges[i4].e_next = i0 as u32;
    edges[i5].e_next = i1 as u32;
    edges[i0].v = edges[i5].v;
    edges[i3].v = edges[i2].v;
}

/// `BLI_polyfill_beautify`: rotate the internal edges of a polyfill result to the "beauty" state.
pub fn polyfill_beautify(coords: &[[f32; 2]], tris: &mut [[u32; 3]]) {
    let n = coords.len() as u32;
    if n < 4 {
        return;
    }
    let coord_last = n - 1;
    let tris_len = (n - 2) as usize;
    let edges_len = tris_len - 1;
    let half_len = 3 * tris_len;
    let mut he = vec![HalfEdge { v: 0, e_next: 0, e_radial: u32::MAX, base_index: u32::MAX }; half_len];
    let mut order: Vec<([u32; 2], u32)> = Vec::with_capacity(2 * edges_len);
    for i in 0..tris_len {
        let mut j_prev = 2;
        for j_curr in 0..3 {
            let ep = i * 3 + j_prev;
            let ec = i * 3 + j_curr;
            he[ep] = HalfEdge { v: tris[i][j_prev], e_next: ec as u32, e_radial: u32::MAX, base_index: u32::MAX };
            let mut pair = [tris[i][j_prev], tris[i][j_curr]];
            if pair[0] > pair[1] {
                pair.swap(0, 1);
            }
            let boundary = pair[0] + 1 == pair[1] || (pair[0] == 0 && pair[1] == coord_last);
            if !boundary {
                order.push((pair, ep as u32));
            }
            j_prev = j_curr;
        }
    }
    order.sort_by(|a, b| a.0[0].cmp(&b.0[0]).then(a.0[1].cmp(&b.0[1])).then(a.1.cmp(&b.1)));
    let mut base = 0u32;
    let mut i = 0;
    while i + 1 < order.len() {
        let (a, b) = (order[i].1 as usize, order[i + 1].1 as usize);
        he[a].e_radial = b as u32;
        he[b].e_radial = a as u32;
        he[a].base_index = base;
        he[b].base_index = base;
        i += 2;
        base += 1;
    }
    let mut table: Vec<Option<usize>> = vec![None; order.len().max(edges_len)];
    let mut heap = BHeap::new();
    for i in 0..half_len {
        if (he[i].e_radial as usize) < i {
            let cost = polyedge_rotate_beauty_calc(coords, &he, i, None);
            table[he[i].base_index as usize] = if cost < 0.0 { Some(heap.insert(cost, i)) } else { None };
        }
    }
    while !heap.is_empty() {
        let e = heap.pop_min();
        table[he[e].base_index as usize] = None;
        polyedge_rotate(&mut he, e);
        // polyedge_beauty_cost_update
        let a0 = he[e].e_next as usize;
        let a1 = he[a0].e_next as usize;
        let r = he[e].e_radial as usize;
        let a2 = he[r].e_next as usize;
        let a3 = he[a2].e_next as usize;
        for x in [a0, a1, a2, a3] {
            if he[x].base_index != u32::MAX {
                polyedge_beauty_cost_update_single(coords, &he, x, &mut heap, &mut table);
            }
        }
    }
    let mut ti = 0;
    for i in 0..half_len {
        if he[i].v != u32::MAX {
            let mut e = i;
            let mut t = [0u32; 3];
            for k in 0..3 {
                t[k] = he[e].v;
                he[e].v = u32::MAX;
                e = he[e].e_next as usize;
            }
            tris[ti] = t;
            ti += 1;
        }
    }
}

/// `BM_face_exists` vertex test: `b` has the cycle of `a` in either direction.
fn same_cycle(a: &[u32], b: &[u32]) -> bool {
    let n = a.len();
    if n != b.len() || n == 0 {
        return false;
    }
    let Some(s) = b.iter().position(|&v| v == a[0]) else { return false };
    if n == 1 {
        return true;
    }
    if b[(s + 1) % n] == a[1] {
        (2..n).all(|i| b[(s + i) % n] == a[i])
    } else if b[(s + n - 1) % n] == a[1] {
        (2..n).all(|i| b[(s + n - i) % n] == a[i])
    } else {
        false
    }
}

/// `get_attribute_type` (io_scene_gltf2 blender/com/conversion.py): Blender type of a glTF
/// custom attribute from its component type and component count.
pub fn gltf_attribute_type(component_type: u32, comps: usize) -> Option<AttrType> {
    const FLOAT: u32 = 5126;
    const UBYTE: u32 = 5121;
    const USHORT: u32 = 5123;
    match (comps, component_type) {
        (1, FLOAT) => Some(AttrType::Float),
        (1, UBYTE) => Some(AttrType::Int),
        (2, FLOAT) => Some(AttrType::Float2),
        (3, FLOAT) => Some(AttrType::FloatVector),
        (4, FLOAT) => Some(AttrType::FloatColor),
        (4, USHORT) | (4, UBYTE) => Some(AttrType::ByteColor),
        (16, FLOAT) => Some(AttrType::Float4x4),
        _ => None,
    }
}

fn round4(x: f32) -> f32 {
    // numpy round half to even at 4 digits, computed in float32 like np.round on a float32 array:
    // y = rint(x * 10000) / 10000.
    let y = (x * 10000.0).round_ties_even();
    y / 10000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pydata_edges_blender_order() {
        // Two triangles sharing an edge. Faces < 1000: one set, insertion order:
        // face 0 corners: (2,0) (0,1) (1,2); face 1: (3,1)? see below.
        let m = TopoMesh::from_pydata("t", &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], &[], &[vec![0, 1, 2], vec![1, 3, 2]]).unwrap();
        assert_eq!(m.edges, vec![[0, 2], [0, 1], [1, 2], [1, 3], [2, 3]]);
        assert_eq!(m.corner_edges, vec![1, 2, 0, 3, 4, 2]);
    }

    #[test]
    fn weld_two_quads() {
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let mut m = TopoMesh::from_pydata("q", &v, &[], &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        assert_eq!(m.edges.len(), 8);
        let r = m.remove_doubles(1e-4);
        assert_eq!(r, 2);
        assert_eq!(m.positions.len(), 6);
        assert_eq!(m.edges.len(), 7);
        let c = m.edge_face_counts();
        assert_eq!(c.iter().filter(|&&x| x == 2).count(), 1);
    }

    #[test]
    fn generic_attr_values() {
        let mut a = GenericAttr::new("a", AttrDomain::Point, AttrType::Int, 3);
        a.set_f64(&[1.9, -2.7, 7.0]).unwrap();
        assert_eq!(a.get_f64(), vec![1.0, -2.0, 7.0]);
        let mut b = GenericAttr::new("b", AttrDomain::Face, AttrType::Bool, 2);
        b.set_f64(&[0.0, 3.0]).unwrap();
        assert_eq!(b.data, vec![0, 1]);
        let c = GenericAttr::new("c", AttrDomain::Corner, AttrType::Quaternion, 1);
        assert_eq!(c.get_f64(), vec![1.0, 0.0, 0.0, 0.0]);
        let mut d = GenericAttr::new("d", AttrDomain::Point, AttrType::ByteColor, 1);
        assert_eq!(d.data, vec![255; 4]);
        d.set_f64(&[0.0, 1.0, 2.0, 0.5]).unwrap();
        assert_eq!(d.data, vec![0, 255, 255, 128]);
        let mut e = GenericAttr::new("e", AttrDomain::Edge, AttrType::Float2, 3);
        e.set_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        e.gather_opt(&[Some(2), None, Some(0)]);
        assert_eq!(e.get_f64(), vec![5.0, 6.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn cycle_test_both_directions() {
        assert!(same_cycle(&[1, 2, 3, 4], &[3, 4, 1, 2]));
        assert!(same_cycle(&[1, 2, 3, 4], &[3, 2, 1, 4]));
        assert!(!same_cycle(&[1, 2, 3, 4], &[1, 3, 2, 4]));
    }

    #[test]
    fn triangulate_square_bmesh_order() {
        // Square: both diagonals give the same beauty, so the 2-4 split stays (split_24 false):
        // loops (1, 2, 3, 0); the last triangle (1, 3, 0) keeps face 0, (1, 2, 3) goes last.
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let mut m = TopoMesh::from_pydata("q", &v, &[], &[vec![0, 1, 2, 3]]).unwrap();
        let mut a = GenericAttr::new("fa", AttrDomain::Face, AttrType::Float, 1);
        a.set_f64(&[5.0]).unwrap();
        m.attrs.push(a);
        m.triangulate();
        assert_eq!(m.corner_verts, vec![1, 3, 0, 1, 2, 3]);
        assert_eq!(m.edges.len(), 5);
        assert_eq!(m.edges[4], [3, 1]);
        assert_eq!(m.attrs[0].get_f64(), vec![5.0, 5.0]);
    }

    #[test]
    fn weld_merges_sharp_flags() {
        // Two quads with a duplicated shared edge; only one copy is sharp: after the weld the
        // merged edge is not sharp (smooth flags OR).
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let mut m = TopoMesh::from_pydata("q", &v, &[], &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        m.sharp_edge = vec![false; m.edges.len()];
        let i = m.edges.iter().position(|e| (e[0] == 7 && e[1] == 4) || (e[0] == 4 && e[1] == 7)).unwrap();
        m.sharp_edge[i] = true;
        m.remove_doubles(1e-4);
        let j = m.edges.iter().position(|e| (e[0] == 1 && e[1] == 2) || (e[0] == 2 && e[1] == 1)).unwrap();
        assert!(!m.sharp_edge[j]);
    }

    #[test]
    fn flip_keeps_first_corner() {
        let mut m = TopoMesh::from_pydata("q", &[[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], &[], &[vec![0, 1, 2, 3]]).unwrap();
        m.flip_normals();
        assert_eq!(m.corner_verts, vec![0, 3, 2, 1]);
    }
}
