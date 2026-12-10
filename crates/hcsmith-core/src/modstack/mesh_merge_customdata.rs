//! Port of Blender 5.2 `blenkernel/intern/mesh_merge_customdata.cc`
//! (`BKE_mesh_merge_customdata_for_apply_modifier`, GPL-2.0-or-later) with `compare_ff_relative` and
//! `ulp_diff_ff` of `blenlib/intern/math_base_inline.cc`.
//!
//! The "Merge UVs" option (`merge_customdata`, default on) of `bpy.ops.object.modifier_apply`: after a
//! Constructive or Nonconstructive modifier is applied, the corners of each vertex get the value of
//! an earlier corner of the same vertex when both values are within 12 ulp (or 1e-12). This is done for
//! each corner FLOAT2 attribute (the UV maps and generic corner FLOAT2 attributes).

use crate::topomesh::{AttrDomain, AttrType, TopoMesh};

const CMP_CLOSE: u8 = 0;
const CMP_EQUAL: u8 = 1;
const CMP_APART: u8 = 2;

/// `ulp_diff_ff`: the distance of two floats in ulp; a NaN gives the maximum.
fn ulp_diff_ff(a: f32, b: f32) -> u32 {
    const SIGN_BIT: u32 = 0x8000_0000;
    const INFINITY: u32 = 0x7f80_0000;
    let (ua, ub) = (a.to_bits(), b.to_bits());
    let (a_abs, b_abs) = (ua & !SIGN_BIT, ub & !SIGN_BIT);
    if a_abs > INFINITY || b_abs > INFINITY {
        return 0xffff_ffff;
    }
    if ua & SIGN_BIT == ub & SIGN_BIT {
        return a_abs.max(b_abs) - a_abs.min(b_abs);
    }
    // C `uint` addition (it wraps).
    a_abs.wrapping_add(b_abs)
}

/// `compare_ff_relative`.
fn compare_ff_relative(a: f32, b: f32, max_diff: f32, max_ulps: u32) -> bool {
    if (a - b).abs() <= max_diff {
        return true;
    }
    ulp_diff_ff(a, b) <= max_ulps
}

/// `compare_v2_classify`.
fn compare_v2_classify(a: [f32; 2], b: [f32; 2]) -> u8 {
    if a[0] == b[0] && a[1] == b[1] {
        return CMP_EQUAL;
    }
    const DIFF_ABS: f32 = 1e-12;
    const DIFF_ULP: u32 = 12;
    if compare_ff_relative(a[0], b[0], DIFF_ABS, DIFF_ULP)
        && compare_ff_relative(a[1], b[1], DIFF_ABS, DIFF_ULP)
    {
        return CMP_CLOSE;
    }
    CMP_APART
}

/// `merge_uvs_for_vertex` for one layer. `loops`: the corners of one vertex in ascending order.
fn merge_uvs_for_vertex(loops: &[usize], uv: &mut [[f32; 2]], merge: &mut Vec<usize>) {
    if loops.len() <= 1 {
        return;
    }
    merge.clear();
    merge.extend_from_slice(loops);
    while merge.len() > 1 {
        let mut i_last = merge.len() - 1;
        let src = uv[merge[0]];
        let mut i = 1;
        while i <= i_last {
            let dst = merge[i];
            match compare_v2_classify(src, uv[dst]) {
                CMP_CLOSE => {
                    uv[dst] = src;
                    merge[i] = merge[i_last];
                    i_last -= 1;
                }
                CMP_EQUAL => {
                    merge[i] = merge[i_last];
                    i_last -= 1;
                }
                _ => i += 1,
            }
        }
        // Finished with the first index: throw it away.
        merge[0] = merge[i_last];
        merge.truncate(i_last);
    }
    merge.clear();
}

/// `vert_to_corner_map`: the corners of each vertex, in ascending order (`reverse_indices_in_groups`
/// with `sort_groups`).
fn vert_to_corner(mesh: &TopoMesh) -> (Vec<usize>, Vec<usize>) {
    let nv = mesh.verts_len();
    let mut offsets = vec![0usize; nv + 1];
    for &v in &mesh.corner_verts {
        offsets[v as usize + 1] += 1;
    }
    for i in 0..nv {
        offsets[i + 1] += offsets[i];
    }
    let mut fill = offsets.clone();
    let mut corners = vec![0usize; mesh.corner_verts.len()];
    for (c, &v) in mesh.corner_verts.iter().enumerate() {
        corners[fill[v as usize]] = c;
        fill[v as usize] += 1;
    }
    (offsets, corners)
}

fn merge_layer(offsets: &[usize], corners: &[usize], uv: &mut [[f32; 2]]) {
    let mut merge = Vec::with_capacity(32);
    for v in 0..offsets.len() - 1 {
        merge_uvs_for_vertex(&corners[offsets[v]..offsets[v + 1]], uv, &mut merge);
    }
}

/// `BKE_mesh_merge_customdata_for_apply_modifier`. The vertices are independent, so the serial
/// order gives the same result as the Blender `parallel_for`.
pub fn mesh_merge_customdata_for_apply_modifier(mesh: &mut TopoMesh) {
    let nc = mesh.corner_verts.len();
    if nc == 0 {
        return;
    }
    let has_generic = mesh
        .attrs
        .iter()
        .any(|a| a.domain == AttrDomain::Corner && a.data_type == AttrType::Float2);
    if mesh.uv_layers.is_empty() && !has_generic {
        return;
    }
    let (offsets, corners) = vert_to_corner(mesh);
    for l in &mut mesh.uv_layers {
        if l.data.len() == nc {
            merge_layer(&offsets, &corners, &mut l.data);
        }
    }
    for a in &mut mesh.attrs {
        if a.domain != AttrDomain::Corner
            || a.data_type != AttrType::Float2
            || a.data.len() != 2 * nc
        {
            continue;
        }
        let mut uv: Vec<[f32; 2]> = a
            .data
            .chunks(2)
            .map(|c| [f32::from_bits(c[0]), f32::from_bits(c[1])])
            .collect();
        merge_layer(&offsets, &corners, &mut uv);
        for (d, u) in a.data.chunks_mut(2).zip(&uv) {
            d[0] = u[0].to_bits();
            d[1] = u[1].to_bits();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topomesh::UvLayer;

    fn next_ulp(x: f32, n: u32) -> f32 {
        f32::from_bits(x.to_bits() + n)
    }

    #[test]
    fn ulp_and_classify() {
        assert_eq!(ulp_diff_ff(1.0, next_ulp(1.0, 12)), 12);
        assert_eq!(ulp_diff_ff(-0.0, 0.0), 0);
        assert_eq!(ulp_diff_ff(f32::NAN, 1.0), 0xffff_ffff);
        assert_eq!(compare_v2_classify([0.5, 0.5], [0.5, 0.5]), CMP_EQUAL);
        assert_eq!(
            compare_v2_classify([0.5, 0.5], [next_ulp(0.5, 12), 0.5]),
            CMP_CLOSE
        );
        assert_eq!(
            compare_v2_classify([0.5, 0.5], [next_ulp(0.5, 13), 0.5]),
            CMP_APART
        );
        // The absolute rule: 1e-12 near zero (many ulp apart).
        assert_eq!(compare_v2_classify([0.0, 0.0], [1e-13, 0.0]), CMP_CLOSE);
        assert_eq!(compare_v2_classify([0.0, 0.0], [1e-11, 0.0]), CMP_APART);
    }

    #[test]
    fn merge_one_vertex() {
        // Two triangles share vertex 0 (corners 0, 3) and vertex 2 (corners 2, 4); one more face
        // (corner 6) at vertex 0 with a value APART.
        let mut m = TopoMesh::new("t");
        m.positions = vec![[0.0; 3]; 5];
        m.face_offsets = vec![0, 3, 6, 9];
        m.corner_verts = vec![0, 1, 2, 0, 2, 3, 0, 3, 4];
        let a = 0.25f32;
        let uv = vec![
            [a, a],
            [0.1, 0.1],
            [0.7, 0.7],
            [next_ulp(a, 5), a],
            [0.7, next_ulp(0.7, 30)],
            [0.3, 0.3],
            [0.9, 0.9],
            [0.3, 0.3],
            [0.4, 0.4],
        ];
        m.uv_layers = vec![UvLayer {
            name: "UVMap".into(),
            data: uv,
        }];
        mesh_merge_customdata_for_apply_modifier(&mut m);
        let d = &m.uv_layers[0].data;
        assert_eq!(d[3], [a, a]); // CLOSE: the value of corner 0
        assert_eq!(d[4], [0.7, next_ulp(0.7, 30)]); // APART: kept
        assert_eq!(d[6], [0.9, 0.9]); // APART: kept
    }
}
