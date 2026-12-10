//! The EXACT solver path of Blender v5.2.0 `geometry/intern/mesh_boolean.cc`
//! (`mesh_boolean_mesh_arr`): `join_meshes_with_transforms`, `meshes_to_imesh`, the
//! `boolean_mesh` call, `imesh_to_mesh` with `fill_orig_loops` and
//! `interpolate_corner_attributes`.
//!
//! Blender behavior that the port keeps:
//!
//! - The IMesh vertices of mesh `mi` have `orig` = the vertex index inside mesh `mi` (not the
//!   joined index). Two input vertices with the same exact position are one IMesh vertex (the
//!   first one stays).
//! - `fill_orig_loops` compares that local `orig` with the joined corner vertices, so for an
//!   operand (mesh 1 and up) the corners are usually interpolated, not copied.
//! - The UV interpolation uses the joined mesh positions (raw transforms, not cleaned) and the
//!   output positions (from the cleaned transforms).
//!
//! Kept attributes: positions, faces, `material_index` (the remap rule of `set_material_from_map`),
//! `sharp_face`, `sharp_edge` (through `edge_orig`), the UV layers. Not kept: vertex groups, color
//! layers, custom normals, generic attributes (Blender gathers the point attributes with the local
//! `orig`; hcsmith drops them).

use super::exact::mpq_from_f64;
use super::mesh_boolean::{BoolOpType, boolean_mesh};
use super::mesh_intersect::{IMesh, IMeshArena, NO_INDEX};
use super::{
    BoolError, F4, Input, Operation, Params, clean_float3, clean_transform, is_identity,
    is_negative, joined_materials, joined_uv_names, transform_point,
};
use crate::polyfill::{mul_v2_m3v3, ortho_basis_v3v3_v3};
use crate::topomesh::{TopoMesh, UvLayer, normal_poly, normal_quad, normal_tri_math};

/// `MeshOffsets`: start of each mesh in the joined index space (`n + 1` items each).
pub(super) struct Offsets {
    pub(super) vert: Vec<usize>,
    pub(super) face: Vec<usize>,
    pub(super) edge: Vec<usize>,
    pub(super) corner: Vec<usize>,
}

impl Offsets {
    pub(super) fn new(meshes: &[&TopoMesh]) -> Offsets {
        let acc = |f: &dyn Fn(&TopoMesh) -> usize| {
            let mut v = vec![0usize];
            for m in meshes {
                v.push(v.last().unwrap() + f(m));
            }
            v
        };
        Offsets {
            vert: acc(&|m| m.positions.len()),
            face: acc(&|m| m.faces_len()),
            edge: acc(&|m| m.edges.len()),
            corner: acc(&|m| m.corner_verts.len()),
        }
    }

    /// `mesh_id_for_face`: the first mesh whose face range contains `f`, else -1.
    pub(super) fn mesh_id_for_face(&self, f: i32) -> i32 {
        for mi in 0..self.face.len() - 1 {
            if f >= 0 && (f as usize) >= self.face[mi] && (f as usize) < self.face[mi + 1] {
                return mi as i32;
            }
        }
        -1
    }

    /// `MeshesToIMeshInfo::input_mesh_for_imesh_vert`.
    fn input_mesh_for_imesh_vert(&self, v: i32) -> usize {
        let n = self.vert.len();
        for i in 0..n - 1 {
            if (v as i64) < self.vert[i + 1] as i64 {
                return i;
            }
        }
        n - 1
    }
}

/// The joined mesh of `join_meshes_with_transforms` (only the parts that the glue reads).
pub(super) struct Joined {
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) face_offsets: Vec<usize>,
    pub(super) corner_verts: Vec<usize>,
    /// The edges (joined vertex indices) and the corner edges (joined edge indices).
    pub(super) edges: Vec<[usize; 2]>,
    pub(super) corner_edges: Vec<usize>,
    pub(super) uv: Vec<Vec<[f32; 2]>>,
}

/// `skip_transform` of `realize_instances.cc`: `math::is_equal(transform, float4x4::identity(), 1e-6f)`.
/// The joined mesh keeps the positions of a mesh when each matrix value is within 1e-6 of identity.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn skip_transform(m: &F4) -> bool {
    // `!(a > b)` as in Blender: a NaN difference counts as equal.
    (0..4).all(|i| (0..4).all(|j| !((m[i][j] - if i == j { 1.0f32 } else { 0.0 }).abs() > 1e-6)))
}

pub(super) fn join(
    meshes: &[&TopoMesh],
    inputs: &[Input],
    off: &Offsets,
    uv_names: &[String],
) -> Joined {
    let mut j = Joined {
        positions: Vec::new(),
        face_offsets: vec![0],
        corner_verts: Vec::new(),
        edges: Vec::new(),
        corner_edges: Vec::new(),
        uv: vec![Vec::new(); uv_names.len()],
    };
    for (mi, m) in meshes.iter().enumerate() {
        let t = &inputs[mi].transform;
        let ident = skip_transform(t);
        j.positions.extend(
            m.positions
                .iter()
                .map(|&p| if ident { p } else { transform_point(t, p) }),
        );
        for f in 0..m.faces_len() {
            j.face_offsets.push(off.corner[mi] + m.face(f).end);
        }
        j.corner_verts
            .extend(m.corner_verts.iter().map(|&v| off.vert[mi] + v as usize));
        j.edges.extend(
            m.edges
                .iter()
                .map(|e| [off.vert[mi] + e[0] as usize, off.vert[mi] + e[1] as usize]),
        );
        j.corner_edges
            .extend(m.corner_edges.iter().map(|&e| off.edge[mi] + e as usize));
        for (li, name) in uv_names.iter().enumerate() {
            match m.uv_layers.iter().find(|l| &l.name == name) {
                Some(l) => j.uv[li].extend_from_slice(&l.data),
                None => j.uv[li].extend(std::iter::repeat_n([0.0f32, 0.0], m.corner_verts.len())),
            }
        }
    }
    j
}

/// `bke::mesh::face_normal_calc`.
fn face_normal_calc(positions: &[[f32; 3]], verts: &[usize]) -> [f32; 3] {
    let p = |k: usize| positions[verts[k]];
    let mut n = match verts.len() {
        4 => normal_quad(p(0), p(1), p(2), p(3)),
        3 => normal_tri_math(p(0), p(1), p(2)),
        _ => normal_poly(&verts.iter().map(|&v| positions[v]).collect::<Vec<_>>()),
    };
    if n == [0.0, 0.0, 0.0] {
        n[2] = 1.0;
    }
    n
}

/// `axis_dominant_v3_to_m3` (not negated), `m[col][row]`.
fn axis_dominant_v3_to_m3(normal: [f32; 3]) -> [[f32; 3]; 3] {
    let (r0, r1) = ortho_basis_v3v3_v3(normal);
    let r2 = normal;
    [
        [r0[0], r1[0], r2[0]],
        [r0[1], r1[1], r2[1]],
        [r0[2], r1[2], r2[2]],
    ]
}

/// `(float3x3 * float3).xy()`: the reference `result(0); result += b[c] * a[c]` for each column.
fn mat3_mul_xy(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 2] {
    let mut r = [0.0f32; 2];
    for c in 0..3 {
        for (i, ri) in r.iter_mut().enumerate() {
            *ri += m[c][i] * v[c];
        }
    }
    r
}

/// `fill_orig_loops`: output corners that have the same start and end vertex as a corner of the
/// input face get that joined corner, else -1.
fn fill_orig_loops(
    arena: &IMeshArena,
    f: usize,
    orig_face: std::ops::Range<usize>,
    orig_corner_verts: &[usize],
    orig_me_index: i32,
    off: &Offsets,
    r: &mut [i32],
) {
    r.fill(-1);
    let face = arena.face(f);
    let orig_mplen = orig_face.len();
    if face.vert.len() != orig_mplen {
        return;
    }
    let (rs, re) = if orig_me_index >= 0 {
        (
            off.vert[orig_me_index as usize] as i64,
            off.vert[orig_me_index as usize + 1] as i64,
        )
    } else {
        (0, 0)
    };
    let in_range = |v: i32| (v as i64) >= rs && (v as i64) < re;
    let first_orig_v = arena.vert(face.vert[0]).orig;
    if first_orig_v == NO_INDEX {
        return;
    }
    if orig_me_index != off.input_mesh_for_imesh_vert(first_orig_v) as i32 {
        return;
    }
    let mut offset = None;
    for i in 0..orig_mplen {
        if orig_corner_verts[orig_face.start + i] as i64 == first_orig_v as i64 {
            offset = Some(i);
            break;
        }
    }
    let Some(offset) = offset else { return };
    for k in 0..orig_mplen {
        let ok = (k + offset) % orig_mplen;
        let vert_i = orig_corner_verts[orig_face.start + ok] as i64;
        let mut fv_orig = arena.vert(face.vert[k]).orig;
        if fv_orig != NO_INDEX && !in_range(fv_orig) {
            fv_orig = NO_INDEX;
        }
        if vert_i == fv_orig as i64 {
            let vert_next = orig_corner_verts[orig_face.start + (ok + 1) % orig_mplen] as i64;
            let mut fvnext_orig = arena.vert(face.vert[(k + 1) % orig_mplen]).orig;
            if fvnext_orig != NO_INDEX && !in_range(fvnext_orig) {
                fvnext_orig = NO_INDEX;
            }
            if vert_next == fvnext_orig as i64 {
                r[k] = (orig_face.start + ok) as i32;
            }
        }
    }
}

/// `interpolate_corner_attributes` for the UV layers (`DefaultMixer<float2>`): `dst_to_src_face`
/// and `dst_to_src_corner` map the output faces and corners to the joined mesh (-1: no corner).
pub(super) fn interpolate_uv(
    joined: &Joined,
    out: &TopoMesh,
    dst_to_src_face: &[i32],
    dst_to_src_corner: &[i32],
    nlayers: usize,
) -> Vec<Vec<[f32; 2]>> {
    let total = out.corner_verts.len();
    let nf = out.faces_len();
    let mut uv: Vec<Vec<[f32; 2]>> = vec![vec![[0.0; 2]; total]; nlayers];
    if nlayers != 0 {
        let mut weights: Vec<f32>;
        let mut cos_2d: Vec<[f32; 2]> = Vec::new();
        for i in 0..nf {
            let in_f = dst_to_src_face[i] as usize;
            let in_face = joined.face_offsets[in_f]..joined.face_offsets[in_f + 1];
            let out_face = out.face_offsets[i] as usize..out.face_offsets[i + 1] as usize;
            if out_face.clone().all(|c| dst_to_src_corner[c] != -1) {
                for c in out_face {
                    let src = dst_to_src_corner[c] as usize;
                    for (li, l) in uv.iter_mut().enumerate() {
                        l[c] = joined.uv[li][src];
                    }
                }
                continue;
            }
            let in_verts = &joined.corner_verts[in_face.clone()];
            let axis = face_normal_calc(&joined.positions, in_verts);
            let mat = axis_dominant_v3_to_m3(axis);
            cos_2d.clear();
            cos_2d.extend(
                in_verts
                    .iter()
                    .map(|&v| mat3_mul_xy(&mat, joined.positions[v])),
            );
            for c in out_face {
                let in_c = dst_to_src_corner[c];
                if in_c != -1 {
                    for (li, l) in uv.iter_mut().enumerate() {
                        l[c] = joined.uv[li][in_c as usize];
                    }
                    continue;
                }
                let co = mul_v2_m3v3(&mat, out.positions[out.corner_verts[c] as usize]);
                weights = crate::bm::ops_b::ops_b_kernel::interp_weights_poly_v2(&cos_2d, co);
                for (li, l) in uv.iter_mut().enumerate() {
                    // SimpleMixer<float2>: buffer 0, `buf += v * w`, then `buf *= 1 / total`.
                    let mut buf = [0.0f32; 2];
                    let mut tw = 0.0f32;
                    for (k, jc) in in_face.clone().enumerate() {
                        let v = joined.uv[li][jc];
                        let w = weights[k];
                        buf = [buf[0] + v[0] * w, buf[1] + v[1] * w];
                        tw += w;
                    }
                    l[c] = if tw > 0.0 {
                        let inv = 1.0f32 / tw;
                        [buf[0] * inv, buf[1] * inv]
                    } else {
                        [0.0, 0.0]
                    };
                }
            }
        }
    }
    uv
}

/// `mesh_boolean_mesh_arr` for the modifier (transforms and material remaps are given).
pub fn mesh_boolean_mesh_arr(
    inputs: &[Input],
    params: &Params,
    materials_transfer: Option<Vec<Option<usize>>>,
) -> Result<TopoMesh, BoolError> {
    // Blender meshes always have edges; make them for a mesh without corner edges.
    let owned: Vec<Option<TopoMesh>> = inputs
        .iter()
        .map(|i| {
            if i.mesh.corner_edges.len() != i.mesh.corner_verts.len() {
                let mut m = i.mesh.clone();
                m.calc_edges(true);
                Some(m)
            } else {
                None
            }
        })
        .collect();
    let meshes: Vec<&TopoMesh> = inputs
        .iter()
        .zip(&owned)
        .map(|(i, o)| o.as_ref().unwrap_or(i.mesh))
        .collect();
    let off = Offsets::new(&meshes);
    let uv_names = joined_uv_names(&meshes);
    let joined = join(&meshes, inputs, &off, &uv_names);

    // meshes_to_imesh
    let mut arena = IMeshArena::new();
    let mut neg = Vec::with_capacity(meshes.len());
    let mut faces = Vec::with_capacity(off.face[meshes.len()]);
    let mut f = 0i32;
    for (mi, m) in meshes.iter().enumerate() {
        let t = clean_transform(&inputs[mi].transform);
        neg.push(is_negative(&t));
        let need_face_flip = neg[mi] != neg[0];
        let ident = is_identity(&t);
        let vids: Vec<usize> = m
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let c = clean_float3(p);
                let co = if ident { c } else { transform_point(&t, c) };
                let mco = [
                    mpq_from_f64(co[0] as f64),
                    mpq_from_f64(co[1] as f64),
                    mpq_from_f64(co[2] as f64),
                ];
                arena.add_or_find_vert_mpq(mco, i as i32)
            })
            .collect();
        let e = off.edge[mi] as i32;
        for fi in 0..m.faces_len() {
            let r = m.face(fi);
            let flen = r.len();
            let mut fv = vec![0usize; flen];
            let mut eo = vec![0i32; flen];
            for i in 0..flen {
                let c = r.start + i;
                let v = vids[m.corner_verts[c] as usize];
                if need_face_flip {
                    fv[flen - i - 1] = v;
                    let iedge = if i < flen - 1 { flen - i - 2 } else { flen - 1 };
                    eo[iedge] = e + m.corner_edges[c] as i32;
                } else {
                    fv[i] = v;
                    eo[i] = e + m.corner_edges[c] as i32;
                }
            }
            faces.push(arena.add_face_eo(fv, f, eo));
            f += 1;
        }
    }
    let m_in = IMesh::from_faces(faces);
    let op = match params.operation {
        Operation::Intersect => BoolOpType::Intersect,
        Operation::Union => BoolOpType::Union,
        Operation::Difference => BoolOpType::Difference,
    };
    let shape_fn = |fi: i32| off.mesh_id_for_face(fi);
    let mut m_out = boolean_mesh(
        &m_in,
        op,
        meshes.len(),
        &shape_fn,
        !params.no_self_intersections,
        !params.watertight,
        None,
        &mut arena,
    );

    // imesh_to_mesh
    m_out.populate_vert(&arena);
    let mut out = TopoMesh::new(&inputs[0].mesh.name);
    let mut vindex = vec![u32::MAX; arena.verts.len()];
    for (i, &v) in m_out.verts.iter().enumerate() {
        vindex[v] = i as u32;
        let co = arena.vert(v).co;
        out.positions
            .push([co[0] as f32, co[1] as f32, co[2] as f32]);
    }
    let nf = m_out.face_size();
    let mut dst_to_src_face = Vec::with_capacity(nf);
    for i in 0..nf {
        let fc = arena.face(m_out.face(i));
        out.corner_verts.extend(fc.vert.iter().map(|&v| vindex[v]));
        out.face_offsets.push(out.corner_verts.len() as u32);
        dst_to_src_face.push(fc.orig);
    }
    let mesh_of = |gf: usize| -> (usize, usize) {
        let mi = off.mesh_id_for_face(gf as i32).max(0) as usize;
        (mi, gf - off.face[mi])
    };
    // Face attributes: `sharp_face` (gather), `material_index` (set_material_from_map).
    out.sharp_face = dst_to_src_face
        .iter()
        .map(|&gf| {
            let (mi, fl) = mesh_of(gf as usize);
            *meshes[mi].sharp_face.get(fl).unwrap_or(&false)
        })
        .collect();
    let has_mat = meshes
        .iter()
        .any(|m| m.material_index.iter().any(|&x| x != 0))
        || joined_materials(&meshes).len() > 1;
    out.material_index = dst_to_src_face
        .iter()
        .map(|&gf| {
            if !has_mat {
                return 0;
            }
            let (mi, fl) = mesh_of(gf as usize);
            let orig = *meshes[mi].material_index.get(fl).unwrap_or(&0);
            let map = &inputs[mi].material_remap;
            if orig >= 0 && (orig as usize) < map.len() {
                map[orig as usize] as i32
            } else {
                orig
            }
        })
        .collect();

    // Corner attributes: copy_or_interp_loop_attributes.
    let total = out.corner_verts.len();
    let mut dst_to_src_corner = vec![-1i32; total];
    for i in 0..nf {
        let fi = m_out.face(i);
        let orig = arena.face(fi).orig;
        let me = off.mesh_id_for_face(orig);
        let s = out.face_offsets[i] as usize;
        let e = out.face_offsets[i + 1] as usize;
        let of = joined.face_offsets[orig as usize]..joined.face_offsets[orig as usize + 1];
        fill_orig_loops(
            &arena,
            fi,
            of,
            &joined.corner_verts,
            me,
            &off,
            &mut dst_to_src_corner[s..e],
        );
    }
    let uv = interpolate_uv(
        &joined,
        &out,
        &dst_to_src_face,
        &dst_to_src_corner,
        uv_names.len(),
    );
    out.uv_layers = uv_names
        .iter()
        .zip(uv)
        .map(|(n, data)| UvLayer {
            name: n.clone(),
            data,
        })
        .collect();

    // Edges, then the edge attribute `sharp_edge` through `edge_orig`.
    out.calc_edges(false);
    if meshes.iter().any(|m| !m.sharp_edge.is_empty()) {
        let mut joined_sharp = Vec::with_capacity(off.edge[meshes.len()]);
        for m in &meshes {
            if m.sharp_edge.is_empty() {
                joined_sharp.extend(std::iter::repeat_n(false, m.edges.len()));
            } else {
                joined_sharp.extend_from_slice(&m.sharp_edge);
            }
        }
        let mut dst_to_src_edge = vec![-1i32; out.edges.len()];
        for i in 0..nf {
            let fc = arena.face(m_out.face(i));
            let s = out.face_offsets[i] as usize;
            for (j, &eo) in fc.edge_orig.iter().enumerate() {
                if eo != NO_INDEX {
                    dst_to_src_edge[out.corner_edges[s + j] as usize] = eo;
                }
            }
        }
        out.sharp_edge = dst_to_src_edge
            .iter()
            .map(|&e| {
                if e >= 0 {
                    joined_sharp[e as usize]
                } else {
                    false
                }
            })
            .collect();
    }
    out.materials = materials_transfer.unwrap_or_else(|| joined_materials(&meshes));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{F4, Solver};
    use super::*;

    fn cube(c: [f32; 3], h: f32) -> TopoMesh {
        let mut v = Vec::new();
        for i in 0..8 {
            v.push([
                c[0] + if i & 1 == 0 { -h } else { h },
                c[1] + if i & 2 == 0 { -h } else { h },
                c[2] + if i & 4 == 0 { -h } else { h },
            ]);
        }
        let f = vec![
            vec![0, 2, 3, 1],
            vec![4, 5, 7, 6],
            vec![0, 1, 5, 4],
            vec![2, 6, 7, 3],
            vec![0, 4, 6, 2],
            vec![1, 3, 7, 5],
        ];
        let mut m = TopoMesh::from_pydata("cube", &v, &[], &f).unwrap();
        m.calc_edges(true);
        m
    }

    fn ident() -> F4 {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn volume(m: &TopoMesh) -> f64 {
        let (tris, _) = m.loop_triangles();
        tris.iter()
            .map(|t| {
                let p = |c: u32| m.positions[m.corner_verts[c as usize] as usize].map(|x| x as f64);
                let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    fn run(a: &TopoMesh, b: &TopoMesh, op: Operation, watertight: bool) -> TopoMesh {
        let ins = [
            Input {
                mesh: a,
                transform: ident(),
                material_remap: vec![],
            },
            Input {
                mesh: b,
                transform: ident(),
                material_remap: vec![0],
            },
        ];
        let p = Params {
            operation: op,
            solver: Solver::MeshArr,
            no_self_intersections: true,
            watertight,
        };
        super::super::mesh_boolean(&ins, &p, None).unwrap()
    }

    #[test]
    fn skip_transform_limit() {
        // `math::is_equal(m, identity, 1e-6f)`: each value within 1e-6; a NaN difference is equal.
        let mut m = ident();
        assert!(skip_transform(&m));
        m[3][0] = 9.0e-7;
        assert!(skip_transform(&m));
        m[3][0] = 2.0e-6;
        assert!(!skip_transform(&m));
        m[3][0] = f32::NAN;
        assert!(skip_transform(&m));
        m[3][0] = 0.0;
        m[1][1] = 1.0 + 1.0e-5;
        assert!(!skip_transform(&m));
    }

    #[test]
    fn exact_volumes_and_ngons() {
        let a = cube([0.0; 3], 1.0);
        let b = cube([1.0, 1.0, 1.0], 1.0);
        for (op, vol, nf) in [
            (Operation::Difference, 7.0, 9),
            (Operation::Union, 15.0, 12),
            (Operation::Intersect, 1.0, 6),
        ] {
            let r = run(&a, &b, op, true);
            assert!((volume(&r) - vol).abs() < 1e-6, "{op:?} {}", volume(&r));
            // The triangles of each input face merge back to n-gons.
            assert_eq!(r.faces_len(), nf, "{op:?}");
            assert_eq!(
                r.edges.len() + 2,
                r.positions.len() + r.faces_len(),
                "{op:?} Euler"
            );
        }
    }

    #[test]
    fn open_operand_and_uv_copy() {
        let mut a = cube([0.0; 3], 1.0);
        a.uv_layers = vec![UvLayer {
            name: "UVMap".into(),
            data: (0..a.corner_verts.len())
                .map(|c| [c as f32 * 0.125, 0.5])
                .collect(),
        }];
        let mut b = cube([1.0, 1.0, 1.0], 1.0);
        b.keep_faces(&[true, true, true, true, true, false]);
        b.calc_edges(true);
        // EXACT accepts an open operand (hole tolerant: ray cast path).
        let r = run(&a, &b, Operation::Difference, false);
        assert!(r.faces_len() > 0);
        // Faces that the operand does not touch keep their UVs (corner copy).
        let uv = &r.uv_layers[0].data;
        assert_eq!(uv.len(), r.corner_verts.len());
        let src: Vec<[f32; 2]> = a.uv_layers[0].data.clone();
        let mut copied = 0;
        for f in 0..r.faces_len() {
            for c in r.face(f) {
                if src.contains(&uv[c]) {
                    copied += 1;
                }
            }
        }
        assert!(copied >= 12, "{copied}");
    }
}
