//! Blender corner normals after a glTF import (custom normals stored per corner fan).
//!
//! Port of `source/blender/blenkernel/intern/mesh_normals.cc` (Blender 5.2, GPL-2.0-or-later):
//! `corner_fan_space_define`, `corner_space_custom_normal_to_data`,
//! `corner_space_custom_data_to_normal`, the fan traversal of `normals_calc_corners` and
//! `mesh_normals_corner_custom_set` with `use_vertices = true`; plus the glTF importer steps
//! (`io_scene_gltf2/blender/imp/mesh.py`: `set_poly_smoothing`, `mesh.validate()`,
//! `normals_split_custom_set_from_vertices`).
//!
//! Blender does not keep the glTF normals. It stores each corner normal as two 16-bit factors in
//! the space of its smooth fan, and the fan normal and the factors come back with a change. On a
//! Tripo mesh this change is up to 90 degrees at some corners. MikkTSpace, the bake shading and the
//! projection tool all read the decoded normals, so hcsmith must decode the same values.

use glam::Vec3;

/// `LNOR_SPACE_TRIGO_THRESHOLD`.
const TRIGO: f32 = 1.0 - 1e-4;
/// `float(M_PI * 2.0)` (equal to `float(M_PI) * 2.0f`).
const PI2: f32 = std::f32::consts::PI * 2.0;

#[inline]
fn dot(a: Vec3, b: Vec3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

/// `math::normalize`: v / |v| when |v|^2 > 1e-35, else zero.
#[inline]
pub fn bl_normalize(v: Vec3) -> Vec3 {
    let l = dot(v, v);
    if l > 1.0e-35 {
        let l = l.sqrt();
        Vec3::new(v.x / l, v.y / l, v.z / l)
    } else {
        Vec3::ZERO
    }
}

/// Blender true face normal (`normals_calc_faces` = `normal_calc_ngon`, Newell's method, also for
/// triangles): f32 sums, then C `normalize_v3` (multiply by 1 / length); a zero normal becomes +Z.
pub fn face_normal(v1: Vec3, v2: Vec3, v3: Vec3) -> Vec3 {
    let vs = [v1, v2, v3];
    let mut n = Vec3::ZERO;
    let mut p = v3;
    for c in vs {
        n.x += (p.y - c.y) * (p.z + c.z);
        n.y += (p.z - c.z) * (p.x + c.x);
        n.z += (p.x - c.x) * (p.y + c.y);
        p = c;
    }
    let d = dot(n, n);
    if d > 1.0e-35 {
        let f = 1.0 / d.sqrt();
        Vec3::new(n.x * f, n.y * f, n.z * f)
    } else {
        Vec3::Z
    }
}

/// `math::safe_acos_approx` (max error 4.5e-5).
#[inline]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
pub fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    let a = (1.0 - m).sqrt() * (1.570_796_326_7_f32 + m * (-0.213_300_989_f32 + m * (0.077_980_478_f32 + m * -0.021_640_95_f32)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

/// `CornerNormalSpace`. All zero = invalid space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FanSpace {
    pub vec_lnor: Vec3,
    pub vec_ref: Vec3,
    pub vec_ortho: Vec3,
    pub ref_alpha: f32,
    pub ref_beta: f32,
}

/// `corner_fan_space_define`.
pub fn fan_space_define(lnor: Vec3, vec_ref: Vec3, vec_other: Vec3, edge_vectors: &[Vec3]) -> FanSpace {
    let mut s = FanSpace::default();
    let dtp_ref = dot(vec_ref, lnor);
    let dtp_other = dot(vec_other, lnor);
    if dtp_ref.abs() >= TRIGO || dtp_other.abs() >= TRIGO {
        return s;
    }
    s.vec_lnor = lnor;
    if !edge_vectors.is_empty() {
        let mut alpha = 0.0f32;
        for v in edge_vectors {
            alpha += safe_acos_approx(dot(*v, lnor));
        }
        s.ref_alpha = alpha / edge_vectors.len() as f32;
    } else {
        s.ref_alpha = (safe_acos_approx(dot(vec_ref, lnor)) + safe_acos_approx(dot(vec_other, lnor))) / 2.0;
    }
    s.vec_ref = bl_normalize(vec_ref - lnor * dtp_ref);
    s.vec_ortho = bl_normalize(cross(lnor, s.vec_ref));
    let other_proj = bl_normalize(vec_other - lnor * dtp_other);
    let dtp = dot(s.vec_ref, other_proj);
    if dtp < TRIGO {
        let beta = safe_acos_approx(dtp);
        s.ref_beta = if dot(s.vec_ortho, other_proj) < 0.0 { PI2 - beta } else { beta };
    } else {
        s.ref_beta = PI2;
    }
    s
}

#[inline]
fn unit_float_to_short(v: f32) -> i16 {
    (v * 32767.0 + 0.5).floor() as i16
}

#[inline]
fn unit_short_to_float(v: i16) -> f32 {
    v as f32 / 32767.0
}

/// `corner_space_custom_data_to_normal`. The result is not normalized (as in Blender).
pub fn decode(s: &FanSpace, d: [i16; 2]) -> Vec3 {
    if d[0] == 0 || s.ref_alpha == 0.0 || s.ref_beta == 0.0 {
        return s.vec_lnor;
    }
    let alphafac = unit_short_to_float(d[0]);
    let alpha = (if alphafac > 0.0 { s.ref_alpha } else { PI2 - s.ref_alpha }) * alphafac;
    let betafac = unit_short_to_float(d[1]);
    let mut n = s.vec_lnor * alpha.cos();
    if betafac == 0.0 {
        n += s.vec_ref * alpha.sin();
    } else {
        let sinalpha = alpha.sin();
        let beta = (if betafac > 0.0 { s.ref_beta } else { PI2 - s.ref_beta }) * betafac;
        n += s.vec_ref * (sinalpha * beta.cos());
        n += s.vec_ortho * (sinalpha * beta.sin());
    }
    n
}

/// `corner_space_custom_normal_to_data`.
pub fn encode(s: &FanSpace, custom: Vec3) -> [i16; 2] {
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-4;
    if custom == Vec3::ZERO || (close(s.vec_lnor.x, custom.x) && close(s.vec_lnor.y, custom.y) && close(s.vec_lnor.z, custom.z)) {
        return [0, 0];
    }
    let mut d = [0i16; 2];
    let cos_alpha = dot(s.vec_lnor, custom);
    let alpha = safe_acos_approx(cos_alpha);
    d[0] = if alpha > s.ref_alpha { unit_float_to_short(-(PI2 - alpha) / (PI2 - s.ref_alpha)) } else { unit_float_to_short(alpha / s.ref_alpha) };
    let vec = bl_normalize(s.vec_lnor * -cos_alpha + custom);
    let cos_beta = dot(s.vec_ref, vec);
    if cos_beta < TRIGO {
        let mut beta = safe_acos_approx(cos_beta);
        if dot(s.vec_ortho, vec) < 0.0 {
            beta = PI2 - beta;
        }
        d[1] = if beta > s.ref_beta { unit_float_to_short(-(PI2 - beta) / (PI2 - s.ref_beta)) } else { unit_float_to_short(beta / s.ref_beta) };
    }
    d
}

#[derive(Clone, Copy, Debug)]
struct CornerInfo {
    face: usize,
    corner: usize,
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

fn add_corner_to_edge(lc: usize, toward: bool, e: &mut EdgeInfo) {
    *e = match *e {
        EdgeInfo::Uninit => EdgeInfo::One { c1: lc, toward },
        EdgeInfo::One { c1, toward: t } => {
            if t == toward {
                EdgeInfo::Sharp
            } else {
                EdgeInfo::Two { c1, c2: lc }
            }
        }
        _ => EdgeInfo::Sharp,
    };
}

/// One smooth fan: its corners (traversal order) and its space.
#[derive(Clone, Debug)]
pub struct Fan {
    pub corners: Vec<usize>,
    pub space: FanSpace,
}

/// The fans of `normals_calc_corners` for a triangle mesh (no sharp edges).
/// `tris` must not have repeated vertices. Corner `c` = `face * 3 + k`.
pub fn corner_fans(pos: &[Vec3], tris: &[[u32; 3]], face_n: &[Vec3], sharp_face: &[bool]) -> Vec<Fan> {
    // vert_to_face_map: faces in ascending order per vertex.
    let nv = pos.len();
    let mut off = vec![0usize; nv + 1];
    for t in tris {
        for &v in t {
            off[v as usize + 1] += 1;
        }
    }
    for i in 0..nv {
        off[i + 1] += off[i];
    }
    let mut fill = off.clone();
    let mut vf = vec![0usize; off[nv]];
    for (f, t) in tris.iter().enumerate() {
        for &v in t {
            vf[fill[v as usize]] = f;
            fill[v as usize] += 1;
        }
    }
    let mut fans = vec![];
    let mut infos: Vec<CornerInfo> = vec![];
    let mut local_edges: Vec<u32> = vec![];
    let mut edge_infos: Vec<EdgeInfo> = vec![];
    let mut edge_dirs: Vec<Vec3> = vec![];
    let mut visited: Vec<bool> = vec![];
    let mut fan: Vec<usize> = vec![];
    let mut fan_dirs: Vec<Vec3> = vec![];
    for v in 0..nv {
        let faces = &vf[off[v]..off[v + 1]];
        if faces.is_empty() {
            continue;
        }
        let vp = pos[v];
        infos.clear();
        local_edges.clear();
        let index_of_or_add = |other: u32, le: &mut Vec<u32>| -> usize {
            match le.iter().position(|&o| o == other) {
                Some(i) => i,
                None => {
                    le.push(other);
                    le.len() - 1
                }
            }
        };
        for &f in faces {
            let t = tris[f];
            let k = (0..3).find(|&k| t[k] as usize == v).unwrap();
            let vprev = t[(k + 2) % 3];
            let vnext = t[(k + 1) % 3];
            let le_prev = index_of_or_add(vprev, &mut local_edges);
            let le_next = index_of_or_add(vnext, &mut local_edges);
            infos.push(CornerInfo { face: f, corner: f * 3 + k, le_prev, le_next });
        }
        edge_infos.clear();
        edge_infos.resize(local_edges.len(), EdgeInfo::Uninit);
        for (lc, info) in infos.iter().enumerate() {
            if sharp_face[info.face] {
                edge_infos[info.le_prev] = EdgeInfo::Sharp;
                edge_infos[info.le_next] = EdgeInfo::Sharp;
                continue;
            }
            add_corner_to_edge(lc, true, &mut edge_infos[info.le_prev]);
            add_corner_to_edge(lc, false, &mut edge_infos[info.le_next]);
        }
        edge_dirs.clear();
        for &o in &local_edges {
            edge_dirs.push(bl_normalize(pos[o as usize] - vp));
        }
        visited.clear();
        visited.resize(infos.len(), false);
        let mut visited_count = 0;
        let mut start = 0usize;
        loop {
            fan.clear();
            traverse(&infos, &edge_infos, start, &mut fan);
            // accumulate_fan_normal
            let fan_normal = if fan.len() == 1 {
                face_n[infos[fan[0]].face]
            } else {
                let mut s = Vec3::ZERO;
                for &lc in &fan {
                    let i = &infos[lc];
                    let factor = safe_acos_approx(dot(edge_dirs[i.le_prev], edge_dirs[i.le_next]));
                    s += face_n[i.face] * factor;
                }
                bl_normalize(s)
            };
            // handle_fan_result_and_custom_normals: the fan space.
            let le_first = infos[fan[0]].le_next;
            let le_last = infos[*fan.last().unwrap()].le_prev;
            fan_dirs.clear();
            if fan.len() > 1 {
                for &lc in &fan {
                    fan_dirs.push(edge_dirs[infos[lc].le_next]);
                }
                if le_last != le_first {
                    fan_dirs.push(edge_dirs[le_last]);
                }
            }
            let space = fan_space_define(fan_normal, edge_dirs[le_first], edge_dirs[le_last], &fan_dirs);
            fans.push(Fan { corners: fan.iter().map(|&lc| infos[lc].corner).collect(), space });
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
    fans
}

/// `traverse_fan_local_corners`.
fn traverse(infos: &[CornerInfo], edges: &[EdgeInfo], start: usize, out: &mut Vec<usize>) {
    out.push(start);
    let mut current = start;
    let mut le = infos[current].le_next;
    let mut cyclic = false;
    while let EdgeInfo::Two { c1, c2 } = edges[le] {
        // mesh::edge_other_vert
        current = if current == c1 { c2 } else { c1 };
        if current == start {
            cyclic = true;
            break;
        }
        out.push(current);
        le = infos[current].le_next;
    }
    out.reverse();
    if cyclic {
        // Rotate so that the smallest corner index comes first (first minimum).
        let mut best = 0;
        for i in 1..out.len() {
            if infos[out[i]].corner < infos[out[best]].corner {
                best = i;
            }
        }
        out.rotate_left(best);
        return;
    }
    let mut current = start;
    let mut le = infos[current].le_prev;
    while let EdgeInfo::Two { c1, c2 } = edges[le] {
        current = if current == c1 { c2 } else { c1 };
        out.push(current);
        le = infos[current].le_prev;
    }
}

/// `mix_normals_corner_to_vert`: Blender `Mesh::vert_normals()` when the mesh has custom normals.
/// Per vertex: sum of its corner normals weighted by the corner angle (`safe_acos_approx`), faces in
/// ascending order, then `math::normalize`. A vertex without faces gets its normalized position.
/// `tris`: the faces that Blender keeps; `corner_n`: corner normals of these faces (`face * 3 + k`).
pub fn mix_corner_to_vert(pos: &[Vec3], tris: &[[u32; 3]], corner_n: &[Vec3]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    let mut used = vec![false; pos.len()];
    // Faces in ascending order for each vertex = a plain loop over the faces.
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let v = t[k] as usize;
            // face_find_corner_from_vert: the first corner of the face with this vertex.
            if (0..k).any(|j| t[j] as usize == v) {
                continue;
            }
            let prev = pos[t[(k + 2) % 3] as usize];
            let next = pos[t[(k + 1) % 3] as usize];
            let dp = bl_normalize(prev - pos[v]);
            let dn = bl_normalize(next - pos[v]);
            let factor = safe_acos_approx(dot(dp, dn));
            acc[v] += corner_n[f * 3 + k] * factor;
            used[v] = true;
        }
    }
    acc.iter().zip(pos).zip(&used).map(|((a, p), &u)| if u { bl_normalize(*a) } else { bl_normalize(*p) }).collect()
}

/// Result of [`import_corner_normals`].
pub struct ImportNormals {
    /// Decoded corner normal per triangle corner (`tri * 3 + k`), object space, not normalized.
    pub corner_n: Vec<Vec3>,
    /// Blender `sharp_face` per triangle.
    pub sharp: Vec<bool>,
    /// false = Blender removes the triangle (repeated vertex or a later duplicate of a face).
    pub keep: Vec<bool>,
    /// Encoded custom normal per triangle corner (Blender `custom_normal`, INT16_2D).
    pub clnor: Vec<[i16; 2]>,
    /// Blender face normal per triangle.
    pub face_n: Vec<Vec3>,
    /// Blender vertex normals (`Mesh::vert_normals()` = mix of the corner normals).
    pub vert_n: Vec<Vec3>,
}

/// Faces that `mesh.validate()` keeps: no repeated vertex, and the first face of each vertex set.
pub fn validate_keep(tris: &[[u32; 3]]) -> Vec<bool> {
    let mut seen = std::collections::HashSet::new();
    tris.iter()
        .map(|t| {
            let mut k = *t;
            k.sort();
            k[0] != k[1] && k[1] != k[2] && seen.insert(k)
        })
        .collect()
}

/// The corner normals that Blender 5.2 has after a glTF import with the default settings
/// (shading "NORMALS", no vertex merge).
///
/// * `raw_vn`: glTF NORMAL per vertex in Z-up axes, as read (not normalized); zero when the
///   primitive has no NORMAL.
/// * `tri_has_normal`: false for triangles of a primitive without NORMAL (they become sharp).
/// * `true_vn`: Blender vertex normals from the faces, for vertices with a zero `raw_vn`.
pub fn import_corner_normals(pos: &[Vec3], tris: &[[u32; 3]], raw_vn: &[Vec3], tri_has_normal: &[bool], true_vn: &[Vec3]) -> ImportNormals {
    let face_n_all: Vec<Vec3> = tris.iter().map(|t| face_normal(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize])).collect();
    // set_poly_smoothing: a face is flat when all three vertex normals equal the face normal
    // (numpy float32: dot = (x + y) + z, then <= 0.9999999 means smooth).
    let sharp: Vec<bool> = tris
        .iter()
        .enumerate()
        .map(|(f, t)| {
            if !tri_has_normal[f] {
                return true;
            }
            let pn = face_n_all[f];
            let smooth = t.iter().any(|&v| {
                let n = raw_vn[v as usize];
                let d = (n.x * pn.x + n.y * pn.y) + n.z * pn.z;
                d <= 0.999_999_9_f32
            });
            !smooth
        })
        .collect();
    let keep = validate_keep(tris);
    let idx: Vec<usize> = (0..tris.len()).filter(|&t| keep[t]).collect();
    let vtris: Vec<[u32; 3]> = idx.iter().map(|&t| tris[t]).collect();
    let vface_n: Vec<Vec3> = idx.iter().map(|&t| face_n_all[t]).collect();
    let vsharp: Vec<bool> = idx.iter().map(|&t| sharp[t]).collect();
    // normals_split_custom_set_from_vertices: normalize; zero = the vertex normal.
    let custom: Vec<Vec3> = raw_vn
        .iter()
        .zip(true_vn)
        .map(|(n, t)| {
            let c = bl_normalize(*n);
            if c == Vec3::ZERO { *t } else { c }
        })
        .collect();
    let fans = corner_fans(pos, &vtris, &vface_n, &vsharp);
    let mut corner_n = vec![Vec3::ZERO; tris.len() * 3];
    let mut clnor = vec![[0i16; 2]; tris.len() * 3];
    for fan in &fans {
        let data = if fan.corners.len() < 2 {
            let c = fan.corners[0];
            encode(&fan.space, custom[vtris[c / 3][c % 3] as usize])
        } else {
            let mut avg = Vec3::ZERO;
            for &c in &fan.corners {
                avg += custom[vtris[c / 3][c % 3] as usize];
            }
            avg *= 1.0 / fan.corners.len() as f32;
            encode(&fan.space, avg)
        };
        // Mesh::corner_normals(): the second normals_calc_corners has the same fans and spaces;
        // all corners of a fan have the same data, so the int average is that data.
        let n = decode(&fan.space, data);
        for &c in &fan.corners {
            corner_n[idx[c / 3] * 3 + c % 3] = n;
            clnor[idx[c / 3] * 3 + c % 3] = data;
        }
    }
    // Removed triangles: keep the glTF normal (Blender has no such face).
    for (t, tri) in tris.iter().enumerate() {
        if !keep[t] {
            for k in 0..3 {
                corner_n[t * 3 + k] = custom[tri[k] as usize];
            }
        }
    }
    let kept_cn: Vec<Vec3> = idx.iter().flat_map(|&t| [corner_n[t * 3], corner_n[t * 3 + 1], corner_n[t * 3 + 2]]).collect();
    let vert_n = mix_corner_to_vert(pos, &vtris, &kept_cn);
    ImportNormals { corner_n, sharp, keep, clnor, face_n: face_n_all, vert_n }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encode_decode_round_trip() {
        let lnor = bl_normalize(Vec3::new(0.1, 0.2, 1.0));
        let s = fan_space_define(lnor, bl_normalize(Vec3::new(1.0, 0.0, -0.1)), bl_normalize(Vec3::new(-0.3, 1.0, 0.0)), &[]);
        assert!(s.ref_alpha > 0.0 && s.ref_beta > 0.0);
        let c = bl_normalize(Vec3::new(0.3, 0.1, 1.0));
        let d = encode(&s, c);
        let n = decode(&s, d);
        assert!(n.angle_between(c) < 1e-3, "{n} {c}");
        assert_eq!(encode(&s, lnor), [0, 0]);
    }
    #[test]
    fn flat_quad_fans() {
        // Two triangles sharing an edge, flat: one fan per vertex.
        let pos = vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let vn = vec![Vec3::Z; 4];
        let r = import_corner_normals(&pos, &tris, &vn, &[true, true], &vn);
        assert_eq!(r.sharp, vec![true, true]);
        for n in r.corner_n {
            assert_eq!(n, Vec3::Z);
        }
    }
}
