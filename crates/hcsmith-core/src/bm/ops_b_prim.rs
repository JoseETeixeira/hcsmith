//! Primitive ops of lane M2-B (bmo_primitive.cc) and `poke` (bmo_poke.cc).

use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use super::{arg_faces, arg_mat4, mul_m4_v3};
use super::ops_b_kernel::*;
use crate::bm::{arg_bool, arg_f32, arg_str, out_elems};
use serde_json::{json, Value};

const VERT_MARK: u16 = 1;
const FACE_MARK: u16 = 1;
const ELE_NEW: u16 = 1;

/// The first UV layer (`CustomData_get_offset(&bm->ldata, CD_PROP_FLOAT2)`).
pub fn uv_layer(bm: &BMesh) -> Option<usize> {
    bm.ldata.layers.iter().position(|l| matches!(l.role, Role::Uv(_)))
}

/// `BM_mesh_calc_uvs_cube`.
fn calc_uvs_cube(bm: &mut BMesh, oflag: u16, layer: usize) {
    let width = 0.25f32;
    let mut x = 0.375f32;
    let mut y = 0.0f32;
    for f in bm.faces() {
        if !bm.fo_test(f, oflag) {
            continue;
        }
        for (i, l) in bm.face_loops(f).into_iter().enumerate() {
            bm.ldata.layers[layer].set(l, &[x.to_bits(), y.to_bits()]);
            match i {
                0 => x += width,
                1 => y += width,
                2 => x -= width,
                3 => y -= width,
                _ => {}
            }
        }
        if y >= 0.75 && x > 0.125 {
            x = 0.125;
            y = 0.5;
        } else if x <= 0.125 {
            x = 0.625;
            y = 0.5;
        } else {
            y += 0.25;
        }
    }
}

/// `bmesh.ops.create_cube(bm, size, matrix, calc_uvs)`: returns `verts.out`.
pub fn create_cube(bm: &mut BMesh, size: f32, mat: &[[f32; 4]; 4], calc_uvs: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        let mut off = size / 2.0;
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && calc_uvs;
        const FACES: [[usize; 4]; 6] = [[0, 1, 3, 2], [2, 3, 7, 6], [6, 7, 5, 4], [4, 5, 1, 0], [2, 6, 4, 0], [7, 3, 1, 5]];
        if off == 0.0 {
            off = 0.5;
        }
        let mut verts = [NIL; 8];
        let mut i = 0;
        for x in [-1i32, 1] {
            for y in [-1i32, 1] {
                for z in [-1i32, 1] {
                    let vec = mul_m4_v3(mat, [x as f32 * off, y as f32 * off, z as f32 * off]);
                    verts[i] = bm.vert_create(vec, None, false);
                    bm.vo_enable(verts[i], VERT_MARK);
                    i += 1;
                }
            }
        }
        for q in FACES {
            let quad = [verts[q[0]], verts[q[1]], verts[q[2]], verts[q[3]]];
            let f = bm.face_create_verts(&quad, None, false, true);
            if calc_uvs {
                bm.fo_enable(f, FACE_MARK);
            }
        }
        if calc_uvs {
            calc_uvs_cube(bm, FACE_MARK, uv.unwrap());
        }
        bm.verts().into_iter().filter(|&v| bm.vo_test(v, VERT_MARK)).collect()
    })
}

pub fn op_create_cube(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let size = arg_f32(args, "size", 0.0);
    let mat = arg_mat4(args, "matrix");
    let v = create_cube(bm, size, &mat, arg_bool(args, "calc_uvs", false));
    Ok(json!({ "verts": out_elems("v", &v) }))
}

// ---------------------------------------------------------------------- poke

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PokeCenter {
    MedianWeighted,
    Median,
    Bounds,
}

/// `bmesh.ops.poke(bm, faces, offset, center_mode, use_relative_offset)` (`bmo_poke_exec`):
/// returns (`verts.out`, `faces.out`).
pub fn poke(bm: &mut BMesh, faces: &[u32], offset: f32, center: PokeCenter, use_relative_offset: bool) -> (Vec<u32>, Vec<u32>) {
    exec(bm, NORMALS_CALC, |bm| {
        for &f in faces {
            if !bm.f.is_used(f) {
                continue;
            }
            let f_center = match center {
                PokeCenter::MedianWeighted => face_calc_center_median_weighted(bm, f),
                PokeCenter::Bounds => face_calc_center_bounds(bm, f),
                PokeCenter::Median => bm.face_calc_center_median(f),
            };
            let v_center = bm.vert_create(f_center, None, false);
            bm.vo_enable(v_center, ELE_NEW);
            let mut offset_fac = if use_relative_offset { 0.0f32 } else { 1.0 };
            let mut l_center_example = NIL;
            let loops = bm.face_loops(f);
            for (i, &l_iter) in loops.iter().enumerate() {
                let v_a = bm.l[l_iter].v;
                let v_b = bm.l[bm.l[l_iter].next].v;
                let f_new = bm.face_create_verts(&[v_a, v_b, v_center], Some(f), false, true);
                let l_new = bm.f[f_new].l_first;
                let l_new_prev = bm.l[l_new].prev;
                if i == 0 {
                    l_center_example = l_new_prev;
                    loop_interp_from_face(bm, l_center_example, f, true);
                } else {
                    bm.loop_attrs_copy(l_center_example, l_new_prev);
                }
                bm.loop_attrs_copy(l_iter, l_new);
                let l_iter_next = bm.l[l_iter].next;
                let l_new_next = bm.l[l_new].next;
                bm.loop_attrs_copy(l_iter_next, l_new_next);
                bm.fo_enable(f_new, ELE_NEW);
                if use_relative_offset {
                    offset_fac += len_v3v3(f_center, bm.v[v_a].co);
                }
            }
            if use_relative_offset {
                offset_fac /= bm.f[f].len as f32;
            }
            let no = bm.f[f].no;
            bm.v[v_center].no = no;
            bm.v[v_center].co = madd3(bm.v[v_center].co, no, offset * offset_fac);
            bm.face_kill(f);
        }
        let vo: Vec<u32> = bm.verts().into_iter().filter(|&v| bm.vo_test(v, ELE_NEW)).collect();
        let fo: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.fo_test(f, ELE_NEW)).collect();
        (vo, fo)
    })
}

pub fn op_poke(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    let c = match args.get("center_mode") {
        Some(Value::Number(n)) => match n.as_i64().unwrap_or(0) {
            0 => PokeCenter::MedianWeighted,
            1 => PokeCenter::Median,
            2 => PokeCenter::Bounds,
            x => return Err(format!("poke: center_mode {x} not in (0, 1, 2)")),
        },
        _ => match arg_str(args, "center_mode", "MEAN_WEIGHTED") {
            "MEAN_WEIGHTED" => PokeCenter::MedianWeighted,
            "MEAN" => PokeCenter::Median,
            "BOUNDS" => PokeCenter::Bounds,
            s => return Err(format!("poke: center_mode '{s}' not in ('MEAN_WEIGHTED', 'MEAN', 'BOUNDS')")),
        },
    };
    let (v, f) = poke(bm, &faces, arg_f32(args, "offset", 0.0), c, arg_bool(args, "use_relative_offset", false));
    Ok(json!({ "verts": out_elems("v", &v), "faces": out_elems("f", &f) }))
}
