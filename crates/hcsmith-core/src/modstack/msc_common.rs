//! Lane MS-C helpers: BLI vector math in the Blender float order, the modifier arguments, and the
//! copy / mix of all element layers of a `TopoMesh` (Blender `CustomData_copy_data` and
//! `attribute_math::mix_groups`).

use crate::topomesh::{AttrDomain, AttrType, Domain, GenericAttr, TopoMesh};
use serde_json::Value;

// ------------------------------------------------------------------------------------------------
// Arguments
// ------------------------------------------------------------------------------------------------

pub fn f32_arg(a: &Value, k: &str, d: f32) -> f32 {
    a.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(d)
}
pub fn i32_arg(a: &Value, k: &str, d: i32) -> i32 {
    a.get(k).and_then(Value::as_i64).map(|x| x as i32).unwrap_or(d)
}
pub fn bool_arg(a: &Value, k: &str, d: bool) -> bool {
    a.get(k).and_then(Value::as_bool).unwrap_or(d)
}
pub fn str_arg<'a>(a: &'a Value, k: &str, d: &'a str) -> &'a str {
    a.get(k).and_then(Value::as_str).unwrap_or(d)
}

/// `BKE_id_defgroup_name_index(&mesh->id, name)`: -1 for an empty name or no such group.
pub fn defgroup_index(m: &TopoMesh, name: &str) -> i32 {
    if name.is_empty() {
        return -1;
    }
    m.vertex_groups.iter().position(|g| g == name).map(|i| i as i32).unwrap_or(-1)
}

/// The deform weights of one vertex: (group, weight).
pub type DVert = Vec<(u32, f32)>;

/// `MOD_get_vgroup(ob, mesh, name)`: the deform verts (None when the mesh has no `MDeformVert`
/// layer or the group does not exist) and the group index.
pub fn get_vgroup<'a>(m: &'a TopoMesh, name: &str) -> (Option<&'a [DVert]>, i32) {
    let i = defgroup_index(m, name);
    if i == -1 || m.dverts.len() != m.verts_len() || m.dverts.is_empty() {
        return (None, i);
    }
    (Some(&m.dverts), i)
}

/// `BKE_defvert_find_weight`.
pub fn defvert_find_weight(dv: &[(u32, f32)], index: i32) -> f32 {
    if index < 0 {
        return 0.0;
    }
    dv.iter().find(|w| w.0 == index as u32).map(|w| w.1).unwrap_or(0.0)
}

/// `BKE_defvert_find_index` is not null.
pub fn defvert_has_index(dv: &[(u32, f32)], index: i32) -> bool {
    index >= 0 && dv.iter().any(|w| w.0 == index as u32)
}

// ------------------------------------------------------------------------------------------------
// BLI math (float, left to right, no fused multiply-add)
// ------------------------------------------------------------------------------------------------

pub const SMALL_NUMBER: f32 = 1.0e-8;

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn mul3(a: [f32; 3], f: f32) -> [f32; 3] {
    [a[0] * f, a[1] * f, a[2] * f]
}
#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// `madd_v3_v3fl(r, a, f)`: `r + a * f`.
#[inline]
pub fn madd3(r: [f32; 3], a: [f32; 3], f: f32) -> [f32; 3] {
    [r[0] + a[0] * f, r[1] + a[1] * f, r[2] + a[2] * f]
}
#[inline]
pub fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}
#[inline]
pub fn len_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    len3(sub3(a, b))
}
/// `len_squared_v3v3`.
#[inline]
pub fn len_sq_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}
/// `is_zero_v3`.
#[inline]
pub fn is_zero3(a: [f32; 3]) -> bool {
    a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0
}

/// `normalize_v3` (BLI C API): multiply by `1 / length`; zero below `1e-35` squared length.
/// Returns the length (0 for a tiny vector).
pub fn normalize_v3(v: &mut [f32; 3]) -> f32 {
    let d = dot3(*v, *v);
    if d > 1.0e-35 {
        let d = d.sqrt();
        let f = 1.0 / d;
        *v = [v[0] * f, v[1] * f, v[2] * f];
        d
    } else {
        *v = [0.0; 3];
        0.0
    }
}
pub fn normalized_v3(mut v: [f32; 3]) -> [f32; 3] {
    normalize_v3(&mut v);
    v
}

fn safe_asinf(a: f32) -> f32 {
    if a <= -1.0 {
        -std::f32::consts::FRAC_PI_2
    } else if a >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        a.asin()
    }
}

/// `angle_normalized_v3v3`.
pub fn angle_normalized_v3v3(v1: [f32; 3], v2: [f32; 3]) -> f32 {
    if dot3(v1, v2) >= 0.0 {
        return 2.0 * safe_asinf(len_v3v3(v1, v2) / 2.0);
    }
    let v2n = [-v2[0], -v2[1], -v2[2]];
    std::f32::consts::PI - 2.0 * safe_asinf(len_v3v3(v1, v2n) / 2.0)
}
/// `angle_v3v3`.
pub fn angle_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    angle_normalized_v3v3(normalized_v3(a), normalized_v3(b))
}
/// `project_plane_normalized_v3_v3v3`.
pub fn project_plane_normalized(p: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let m = dot3(p, n);
    madd3(p, n, -m)
}
/// `angle_on_axis_v3v3v3_v3`: the angle at `v2` of the projections on the plane of `axis`.
pub fn angle_on_axis_v3v3v3_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], axis: [f32; 3]) -> f32 {
    let a = project_plane_normalized(sub3(v1, v2), axis);
    let b = project_plane_normalized(sub3(v3, v2), axis);
    angle_v3v3(a, b)
}
/// `angle_signed_on_axis_v3v3_v3`.
pub fn angle_signed_on_axis_v3v3_v3(v1: [f32; 3], v2: [f32; 3], axis: [f32; 3]) -> f32 {
    let v1p = project_plane_normalized(v1, axis);
    let v2p = project_plane_normalized(v2, axis);
    let mut angle = angle_v3v3(v1p, v2p);
    if dot3(cross3(v2p, v1p), axis) < 0.0 {
        angle = (std::f64::consts::PI * 2.0) as f32 - angle;
    }
    angle
}
/// `mid_v3_v3v3_angle_weighted`.
pub fn mid_v3_v3v3_angle_weighted(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    let mut r = add3(a, b);
    let l = normalize_v3(&mut r);
    let angle = ((std::f64::consts::FRAC_2_PI as f32) * 2.0) * (l / 2.0).acos();
    mul3(r, angle)
}
/// `shell_angle_to_dist`.
pub fn shell_angle_to_dist(angle: f32) -> f32 {
    if angle < SMALL_NUMBER {
        1.0
    } else {
        (1.0 / angle.cos()).abs()
    }
}
/// `shell_v3v3_normalized_to_dist`.
pub fn shell_v3v3_normalized_to_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let c = dot3(a, b).abs();
    if c < SMALL_NUMBER {
        1.0
    } else {
        1.0 / c
    }
}
/// `compare_ff(a, b, max_diff)`.
pub fn compare_ff(a: f32, b: f32, max_diff: f32) -> bool {
    (a - b).abs() <= max_diff
}

/// `bke::mesh::face_angles_calc` (also inlined in MOD_solidify_extrude).
pub fn face_angles_calc(pos: &[[f32; 3]], face_verts: &[u32]) -> Vec<f32> {
    let n = face_verts.len();
    let mut angles = vec![0f32; n];
    let p = |k: usize| pos[face_verts[k] as usize];
    let mut i_this = n - 1;
    let mut i_next = 0;
    let mut nor_prev = sub3(p(i_this - 1), p(i_this));
    normalize_v3(&mut nor_prev);
    while i_next < n {
        let mut nor_next = sub3(p(i_this), p(i_next));
        normalize_v3(&mut nor_next);
        angles[i_this] = angle_normalized_v3v3(nor_prev, nor_next);
        nor_prev = nor_next;
        i_this = i_next;
        i_next += 1;
    }
    angles
}

// ------------------------------------------------------------------------------------------------
// Element data: copy (CustomData_copy_data) and mix (attribute_math::mix_groups)
// ------------------------------------------------------------------------------------------------

fn take<T: Copy>(v: &[T], src: &[usize]) -> Vec<T> {
    src.iter().map(|&s| v[s]).collect()
}

/// A new mesh whose element `i` of each domain is a copy of source element `src[i]` with all its
/// layers (`None` edges get the default items). The topology arrays (`edges`, `corner_verts`, `corner_edges`) are copied from the
/// source items too; the caller changes them. `face_offsets` is not set.
pub fn gather_mesh(m: &TopoMesh, vsrc: &[usize], esrc: &[Option<usize>], fsrc: &[usize], csrc: &[usize]) -> TopoMesh {
    let nv = m.verts_len();
    let mut r = m.clone();
    // Points.
    r.positions = take(&m.positions, vsrc);
    if let Some(n) = &m.vertex_normals {
        r.vertex_normals = Some(take(n, vsrc));
    }
    for k in r.shape_keys.iter_mut() {
        k.co = take(&k.co, vsrc);
    }
    r.dverts = if m.dverts.len() == nv && nv > 0 { vsrc.iter().map(|&s| m.dverts[s].clone()).collect() } else { Vec::new() };
    for s in r.skin.iter_mut() {
        s.joints = take(&s.joints, vsrc);
        s.weights = take(&s.weights, vsrc);
    }
    // Edges.
    r.edges = esrc.iter().map(|s| s.map(|s| m.edges[s]).unwrap_or([0, 0])).collect();
    if m.has_sharp_edge() {
        r.sharp_edge = esrc.iter().map(|s| s.map(|s| m.sharp_edge[s]).unwrap_or(false)).collect();
    } else {
        r.sharp_edge = Vec::new();
    }
    // Faces.
    r.material_index = if m.has_material_index() { take(&m.material_index, fsrc) } else { Vec::new() };
    r.sharp_face = if m.has_sharp_face() { take(&m.sharp_face, fsrc) } else { Vec::new() };
    // Corners.
    r.corner_verts = take(&m.corner_verts, csrc);
    r.corner_edges = if m.corner_edges.len() == m.corner_verts.len() { take(&m.corner_edges, csrc) } else { vec![0; csrc.len()] };
    for l in r.uv_layers.iter_mut() {
        l.data = take(&l.data, csrc);
    }
    if let Some(cn) = &m.custom_normals {
        r.custom_normals = Some(take(cn, csrc));
    }
    for l in r.color_layers.iter_mut() {
        l.data = match l.domain {
            Domain::Point => take(&l.data, vsrc),
            Domain::Corner => take(&l.data, csrc),
        };
    }
    for a in r.attrs.iter_mut() {
        match a.domain {
            AttrDomain::Point => a.gather(vsrc),
            AttrDomain::Edge => a.gather_opt(esrc),
            AttrDomain::Face => a.gather(fsrc),
            AttrDomain::Corner => a.gather(csrc),
        }
    }
    r.face_offsets = vec![0];
    r
}

/// Make sure that the mesh has a `material_index` item for each face (Blender
/// `lookup_or_add_for_write_span<int>("material_index")`).
pub fn ensure_material_index(m: &mut TopoMesh) {
    let nf = m.faces_len();
    if m.material_index.len() != nf {
        m.material_index = vec![0; nf];
    }
    m.builtin_present.set(crate::topomesh::BuiltinLayers::MATERIAL_INDEX, true);
}

/// A generic float attribute of a domain (Blender `lookup_or_add_for_write_span<float>`): the
/// index in `m.attrs`.
pub fn ensure_float_attr(m: &mut TopoMesh, name: &str, domain: AttrDomain) -> usize {
    if let Some(i) = m.attrs.iter().position(|a| a.name == name && a.domain == domain && a.data_type == AttrType::Float) {
        return i;
    }
    let n = m.domain_len(domain);
    m.attrs.push(GenericAttr::new(name, domain, AttrType::Float, n));
    m.attrs.len() - 1
}
pub fn attr_f32(a: &GenericAttr, i: usize) -> f32 {
    f32::from_bits(a.data[i])
}
pub fn set_attr_f32(a: &mut GenericAttr, i: usize, v: f32) {
    a.data[i] = v.to_bits();
}

/// `attribute_math::mix_indices` for one generic attribute item (no weights).
fn mix_generic(a: &GenericAttr, idx: &[usize]) -> Vec<u32> {
    let c = a.comps();
    let row = |s: usize, k: usize| a.data[s * c + k];
    let w = 1.0f32 / idx.len() as f32;
    match a.data_type {
        AttrType::Bool => vec![idx.iter().any(|&s| row(s, 0) != 0) as u32],
        AttrType::Int | AttrType::Int2 => (0..c)
            .map(|k| {
                let mut acc = 0f64;
                for &s in idx {
                    acc += row(s, k) as i32 as f64 * w as f64;
                }
                acc.round() as i32 as u32
            })
            .collect(),
        AttrType::Int8 => {
            let mut acc = 0f32;
            for &s in idx {
                acc += row(s, 0) as i32 as f32 * w;
            }
            vec![acc.round() as i32 as u32]
        }
        AttrType::ByteColor => (0..4)
            .map(|k| {
                let mut acc = 0f32;
                for &s in idx {
                    acc += row(s, k) as f32 * w;
                }
                // ColorGeometry4b(float4): uint8_t conversion truncates.
                (acc as u8) as u32
            })
            .collect(),
        AttrType::Float4x4 | AttrType::Quaternion => a.data[idx[0] * c..idx[0] * c + c].to_vec(),
        _ => (0..c)
            .map(|k| {
                let mut acc = 0f32;
                for &s in idx {
                    acc += f32::from_bits(row(s, k)) * w;
                }
                acc.to_bits()
            })
            .collect(),
    }
}

fn mix_f<const N: usize>(v: &[[f32; N]], idx: &[usize]) -> [f32; N] {
    let w = 1.0f32 / idx.len() as f32;
    let mut acc = [0f32; N];
    for &s in idx {
        for k in 0..N {
            acc[k] += v[s][k] * w;
        }
    }
    acc
}

/// `mix_deform_verts` without weights.
fn mix_dvert(src: &[Vec<(u32, f32)>], idx: &[usize]) -> Vec<(u32, f32)> {
    if idx.len() == 1 {
        return src[idx[0]].clone();
    }
    let inv = 1.0f32 / idx.len() as f32;
    let mut buf: Vec<(u32, f32)> = Vec::new();
    for &s in idx {
        for &(g, w) in &src[s] {
            let i = match buf.iter().position(|x| x.0 == g) {
                Some(i) => i,
                None => {
                    buf.push((g, 0.0));
                    buf.len() - 1
                }
            };
            buf[i].1 += w * inv;
        }
    }
    buf.sort_by_key(|x| x.0);
    buf
}

/// Point layers of a merged mesh: `groups[i]` = the source vertices of new vertex `i` (mean of
/// float data, any of bool, rounded mean of int data, `mix_deform_verts`).
pub fn mix_points(m: &TopoMesh, r: &mut TopoMesh, groups: &[Vec<usize>]) {
    r.positions = groups.iter().map(|g| mix_f(&m.positions, g)).collect();
    if let Some(n) = &m.vertex_normals {
        r.vertex_normals = Some(groups.iter().map(|g| mix_f(n, g)).collect());
    }
    for (k, sk) in r.shape_keys.iter_mut().enumerate() {
        sk.co = groups.iter().map(|g| mix_f(&m.shape_keys[k].co, g)).collect();
    }
    r.dverts = if m.dverts.len() == m.verts_len() && !m.dverts.is_empty() { groups.iter().map(|g| mix_dvert(&m.dverts, g)).collect() } else { Vec::new() };
    for (k, s) in r.skin.iter_mut().enumerate() {
        s.joints = groups.iter().map(|g| m.skin[k].joints[g[0]]).collect();
        s.weights = groups.iter().map(|g| m.skin[k].weights[g[0]]).collect();
    }
    for (k, l) in r.color_layers.iter_mut().enumerate() {
        if l.domain == Domain::Point {
            l.data = groups.iter().map(|g| mix_f(&m.color_layers[k].data, g)).collect();
        }
    }
    for (k, a) in r.attrs.iter_mut().enumerate() {
        if a.domain == AttrDomain::Point {
            a.data = groups.iter().flat_map(|g| mix_generic(&m.attrs[k], g)).collect();
        }
    }
}

/// Edge layers of a merged mesh (see `mix_points`); `edges` is set by the caller.
pub fn mix_edges(m: &TopoMesh, r: &mut TopoMesh, groups: &[Vec<usize>]) {
    r.sharp_edge = if m.has_sharp_edge() { groups.iter().map(|g| g.iter().any(|&s| m.sharp_edge[s])).collect() } else { Vec::new() };
    for (k, a) in r.attrs.iter_mut().enumerate() {
        if a.domain == AttrDomain::Edge {
            a.data = groups.iter().flat_map(|g| mix_generic(&m.attrs[k], g)).collect();
        }
    }
}

/// Corner layers of a merged mesh (see `mix_points`); custom normals mix as float2 and round.
pub fn mix_corners(m: &TopoMesh, r: &mut TopoMesh, groups: &[Vec<usize>]) {
    for (k, l) in r.uv_layers.iter_mut().enumerate() {
        l.data = groups.iter().map(|g| mix_f(&m.uv_layers[k].data, g)).collect();
    }
    if let Some(cn) = &m.custom_normals {
        let f: Vec<[f32; 2]> = cn.iter().map(|c| [c[0] as f32, c[1] as f32]).collect();
        r.custom_normals = Some(
            groups
                .iter()
                .map(|g| {
                    let x = mix_f(&f, g);
                    [x[0].round() as i16, x[1].round() as i16]
                })
                .collect(),
        );
    }
    for (k, l) in r.color_layers.iter_mut().enumerate() {
        if l.domain == Domain::Corner {
            l.data = groups.iter().map(|g| mix_f(&m.color_layers[k].data, g)).collect();
        }
    }
    for (k, a) in r.attrs.iter_mut().enumerate() {
        if a.domain == AttrDomain::Corner {
            a.data = groups.iter().flat_map(|g| mix_generic(&m.attrs[k], g)).collect();
        }
    }
}

/// Face layers: copy from `src[i]`, or the default item for `None` (faces made by a split).
pub fn gather_faces_opt(m: &TopoMesh, r: &mut TopoMesh, src: &[Option<usize>]) {
    r.material_index = if m.has_material_index() { src.iter().map(|s| s.map(|s| m.material_index[s]).unwrap_or(0)).collect() } else { Vec::new() };
    r.sharp_face = if m.has_sharp_face() { src.iter().map(|s| s.map(|s| m.sharp_face[s]).unwrap_or(false)).collect() } else { Vec::new() };
    for (k, a) in r.attrs.iter_mut().enumerate() {
        if a.domain == AttrDomain::Face {
            a.data = m.attrs[k].data.clone();
            a.gather_opt(src);
        }
    }
}
