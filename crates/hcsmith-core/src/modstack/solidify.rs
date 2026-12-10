//! SOLIDIFY modifier, mode EXTRUDE ("Simple"): port of Blender 5.2 `MOD_solidify_extrude.cc`
//! (`MOD_solidify_extrude_modifyMesh`, `mesh_calc_hq_normal`). The NON_MANIFOLD mode
//! (`MOD_solidify_nonmanifold.cc`) is in `solidify_nm.rs`.
//! GPL-2.0-or-later (Blender Foundation); see THIRD_PARTY.md.

use super::msc_common::*;
use crate::topomesh::{AttrDomain, TopoMesh};
use crate::{Error, Result};
use serde_json::Value;
use std::f64::consts::PI;

const INVALID_UNUSED: u32 = u32::MAX;
const INVALID_PAIR: u32 = u32::MAX - 1;

/// `mesh_calc_hq_normal` (with `USE_NONMANIFOLD_WORKAROUND`): the vertex normals and the tag of
/// the edges with 3 or more faces.
fn mesh_calc_hq_normal(m: &TopoMesh, face_normals: &[[f32; 3]], edge_tmp_tag: &mut [bool]) -> Vec<[f32; 3]> {
    let nv = m.verts_len();
    let ne = m.edges.len();
    let mut r = vec![[0f32; 3]; nv];
    // EdgeFaceRef {p1, p2}, zero = not set (`edgeref_is_init`).
    let mut er = vec![[0i32; 2]; ne];
    let init = |x: &[i32; 2]| !(x[0] == 0 && x[1] == 0);
    for i in 0..m.faces_len() {
        for c in m.face(i) {
            let edge_i = m.corner_edges[c] as usize;
            let e = &mut er[edge_i];
            if !init(e) {
                e[0] = i as i32;
                e[1] = -1;
            } else if e[0] != -1 && e[1] == -1 {
                e[1] = i as i32;
            } else {
                e[0] = -1;
                e[1] = -1;
                edge_tmp_tag[edge_i] = true;
            }
        }
    }
    for (i, edge) in m.edges.iter().enumerate() {
        let e = er[i];
        if init(&e) && e[0] != -1 {
            let edge_normal = if e[1] != -1 {
                mid_v3_v3v3_angle_weighted(face_normals[e[0] as usize], face_normals[e[1] as usize])
            } else {
                face_normals[e[0] as usize]
            };
            r[edge[0] as usize] = add3(r[edge[0] as usize], edge_normal);
            r[edge[1] as usize] = add3(r[edge[1] as usize], edge_normal);
        }
    }
    let vn = m.vertex_normals_true();
    for i in 0..nv {
        if normalize_v3(&mut r[i]) == 0.0 {
            r[i] = vn[i];
        }
    }
    r
}

/// `MOD_solidify_extrude_modifyMesh` on `m`. `args`: the RNA properties of SolidifyModifier and
/// `totcol` (the material slot count of the object).
pub fn eval(m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    match str_arg(args, "solidify_mode", "EXTRUDE") {
        "EXTRUDE" => {}
        "NON_MANIFOLD" => return super::solidify_nm::eval(m, args),
        o => return Err(Error::msg(format!("SOLIDIFY modifier: bad solidify_mode '{o}'"))),
    }
    let verts_num = m.verts_len() as u32;
    let edges_num = m.edges.len() as u32;
    let faces_num = m.faces_len() as u32;
    let loops_num = m.corners_len() as u32;
    let (mut new_loops, mut new_polys, mut new_edges, mut new_verts, mut rim_verts) = (0u32, 0u32, 0u32, 0u32, 0u32);

    // Material offsets only with 2 or more materials (`ob->totcol`).
    let totcol = i32_arg(args, "totcol", m.materials.len() as i32);
    let mat_nr_max: i32 = if totcol > 1 { totcol - 1 } else { 0 };
    let mat_ofs: i32 = if mat_nr_max != 0 { i32_arg(args, "material_offset", 0) as i16 as i32 } else { 0 };
    let mat_ofs_rim: i32 = if mat_nr_max != 0 { i32_arg(args, "material_offset_rim", 0) as i16 as i32 } else { 0 };

    // DNA fields (RNA name -> DNA name: thickness -> offset, offset -> offset_fac, ...).
    let s_offset = f32_arg(args, "thickness", 0.01);
    let s_offset_fac = f32_arg(args, "offset", -1.0);
    let s_offset_fac_vg = f32_arg(args, "thickness_vertex_group", 0.0);
    let s_offset_clamp = f32_arg(args, "thickness_clamp", 0.0);
    let flag_rim = bool_arg(args, "use_rim", true);
    let flag_even = bool_arg(args, "use_even_offset", false);
    let flag_normal_calc = bool_arg(args, "use_quality_normals", false);
    let flag_vgroup_inv = bool_arg(args, "invert_vertex_group", false);
    let flag_flip = bool_arg(args, "use_flip_normals", false);
    let flag_noshell = bool_arg(args, "use_rim_only", false);
    let flag_angle_clamp = bool_arg(args, "use_thickness_angle_clamp", false);
    let crease_inner = f32_arg(args, "edge_crease_inner", 0.0);
    let crease_outer = f32_arg(args, "edge_crease_outer", 0.0);
    let crease_rim = f32_arg(args, "edge_crease_rim", 0.0);
    let bevel_convex = f32_arg(args, "bevel_convex", 0.0);

    let need_face_normals = flag_normal_calc || flag_even || flag_angle_clamp || bevel_convex != 0.0;

    let ofs_orig = -(((-s_offset_fac + 1.0) * 0.5) * s_offset);
    let ofs_new = s_offset + ofs_orig;
    let offset_fac_vg = s_offset_fac_vg;
    let offset_fac_vg_inv = 1.0 - s_offset_fac_vg;
    let do_flip = flag_flip;
    let do_clamp = s_offset_clamp != 0.0;
    let do_angle_clamp = do_clamp && flag_angle_clamp;
    let do_bevel_convex = bevel_convex != 0.0;
    let do_rim = flag_rim;
    let do_shell = !(do_rim && flag_noshell);

    let defgrp_invert = flag_vgroup_inv;
    let shell_defgrp_index = defgroup_index(m, str_arg(args, "shell_vertex_group", ""));
    let rim_defgrp_index = defgroup_index(m, str_arg(args, "rim_vertex_group", ""));
    let stride: u32 = if do_shell { 2 } else { 1 };

    let vert_normals = m.vertex_normals_true();
    let (dvert, defgrp_index) = get_vgroup(m, str_arg(args, "vertex_group", ""));

    let orig_pos = &m.positions;
    let orig_edges = &m.edges;
    let ocv = &m.corner_verts;
    let oce = &m.corner_edges;
    let face_normals: Vec<[f32; 3]> = if need_face_normals { (0..faces_num as usize).map(|f| m.face_normal_true(f)).collect() } else { Vec::new() };

    let mut new_vert_arr: Vec<u32> = Vec::new();
    let mut new_edge_arr: Vec<u32> = Vec::new();
    let mut old_vert_arr = vec![0u32; verts_num as usize];
    let mut edge_users: Vec<u32> = Vec::new();
    let mut edge_order: Vec<i32> = Vec::new();

    if do_rim {
        let mut orig_mvert_tag = vec![false; verts_num as usize];
        edge_users = vec![INVALID_UNUSED; edges_num as usize];
        edge_order = vec![0; edges_num as usize];
        for i in 0..faces_num as usize {
            let face = m.face(i);
            let mut corner_i_prev = face.end - 1;
            for (j, corner_i) in face.clone().enumerate() {
                let vert_i = ocv[corner_i];
                let prev_vert_i = ocv[corner_i_prev];
                let eidx = oce[corner_i_prev] as usize;
                if edge_users[eidx] == INVALID_UNUSED {
                    let edge = orig_edges[eidx];
                    edge_users[eidx] = if (prev_vert_i > vert_i) == (edge[0] < edge[1]) { i as u32 } else { i as u32 + faces_num };
                    edge_order[eidx] = j as i32;
                } else {
                    edge_users[eidx] = INVALID_PAIR;
                }
                corner_i_prev = corner_i;
            }
        }
        for eidx in 0..edges_num as usize {
            if edge_users[eidx] != INVALID_UNUSED && edge_users[eidx] != INVALID_PAIR {
                orig_mvert_tag[orig_edges[eidx][0] as usize] = true;
                orig_mvert_tag[orig_edges[eidx][1] as usize] = true;
                new_edge_arr.push(eidx as u32);
                new_polys += 1;
                new_loops += 4;
            }
        }
        for i in 0..verts_num as usize {
            if orig_mvert_tag[i] {
                old_vert_arr[i] = new_vert_arr.len() as u32;
                new_vert_arr.push(i as u32);
                rim_verts += 1;
            } else {
                old_vert_arr[i] = INVALID_UNUSED;
            }
        }
    }

    if !do_shell {
        new_verts = rim_verts;
        new_edges = new_polys;
    }

    let mut edge_tmp_tag = vec![false; edges_num as usize];
    let mut vert_nors: Option<Vec<[f32; 3]>> = if flag_normal_calc { Some(mesh_calc_hq_normal(m, &face_normals, &mut edge_tmp_tag)) } else { None };

    let nv_out = (verts_num * stride + new_verts) as usize;
    let ne_out = (edges_num * stride + new_edges + rim_verts) as usize;
    let nf_out = (faces_num * stride + new_polys) as usize;
    let nl_out = (loops_num * stride + new_loops) as usize;

    // Source element of each new element (LegacyMeshInterpolator::copy), then the topology.
    let mut vsrc: Vec<usize> = (0..verts_num as usize).collect();
    let mut esrc: Vec<Option<usize>> = (0..edges_num as usize).map(Some).collect();
    let mut fsrc: Vec<usize> = (0..faces_num as usize).collect();
    let mut csrc: Vec<usize> = (0..loops_num as usize).collect();
    let mut face_offsets: Vec<u32> = m.face_offsets[..faces_num as usize].to_vec();
    if do_shell {
        vsrc.extend(0..verts_num as usize);
        esrc.extend((0..edges_num as usize).map(Some));
        fsrc.extend(0..faces_num as usize);
        // Shell corners: reversed, with the first corner kept (the copy below, `j_prev` order).
        csrc.resize(2 * loops_num as usize, 0);
        for i in 0..faces_num as usize {
            let face = m.face(i);
            let n = face.len();
            let loop_end = n - 1;
            let mut j_prev = loop_end;
            for j in 0..n {
                csrc[face.start + (loop_end - j_prev) + loops_num as usize] = face.start + j;
                j_prev = j;
            }
        }
        for i in 0..faces_num as usize {
            face_offsets.push(m.face_offsets[i] + loops_num);
        }
    } else {
        for i in 0..verts_num as usize {
            if old_vert_arr[i] != INVALID_UNUSED {
                vsrc.push(i);
            }
        }
        for i in 0..edges_num as usize {
            if edge_users[i] != INVALID_UNUSED && edge_users[i] != INVALID_PAIR {
                esrc.push(Some(i));
            }
        }
    }
    esrc.resize(ne_out, None);
    // Rim faces (copied from their face) and rim corners: added below, in the same order.
    let mut rim_flip: Vec<bool> = Vec::new();
    for i in 0..new_polys as usize {
        let eidx = new_edge_arr[i] as usize;
        let mut pidx = edge_users[eidx];
        let flip = if pidx >= faces_num {
            pidx -= faces_num;
            true
        } else {
            false
        };
        let p = pidx as usize;
        let old_face_size = m.face(p).len() as i32;
        let k1 = m.face_offsets[p] as usize + (((edge_order[eidx] - 1) + old_face_size) % old_face_size) as usize;
        let k2 = m.face_offsets[p] as usize + edge_order[eidx] as usize;
        fsrc.push(p);
        csrc.extend([k2, k1, k1, k2]);
        rim_flip.push(flip);
    }
    debug_assert_eq!(vsrc.len(), nv_out);
    debug_assert_eq!(fsrc.len(), nf_out);
    debug_assert_eq!(csrc.len(), nl_out);

    let mut r = gather_mesh(m, &vsrc, &esrc, &fsrc, &csrc);
    // Face offsets: the faces, the shell faces, then the rim quads (4 corners each).
    let lbase = (loops_num * stride) as usize;
    for i in 0..new_polys as usize {
        face_offsets.push((lbase + 4 * i) as u32);
    }
    face_offsets.push(nl_out as u32);
    r.face_offsets = face_offsets;
    if !do_shell {
        let mut j = edges_num as usize;
        for i in 0..edges_num as usize {
            if edge_users[i] != INVALID_UNUSED && edge_users[i] != INVALID_PAIR {
                let src = orig_edges[i];
                r.edges[j] = [old_vert_arr[src[0] as usize] + verts_num, old_vert_arr[src[1] as usize] + verts_num];
                j += 1;
            }
        }
    }

    // bevel_weight_vert / bevel_weight_edge.
    let orig_vert_bweight: Option<Vec<f32>> = m
        .attrs
        .iter()
        .find(|a| a.name == "bevel_weight_vert" && a.domain == AttrDomain::Point)
        .map(|a| a.get_f64().into_iter().map(|x| x as f32).collect());
    let has_edge_bweight = m.attrs.iter().any(|a| a.name == "bevel_weight_edge");
    let bw_attr: Option<usize> = if has_edge_bweight || do_bevel_convex || orig_vert_bweight.is_some() { Some(ensure_float_attr(&mut r, "bevel_weight_edge", AttrDomain::Edge)) } else { None };

    // INIT_VERT_ARRAY_OFFSETS(test): (i_end, do_shell_align, vert_index).
    let init_offsets = |test: bool| -> (u32, bool, u32) {
        if ((ofs_new >= ofs_orig) == do_flip) == test {
            (verts_num, true, 0)
        } else if do_shell {
            (verts_num, true, verts_num)
        } else {
            (new_verts, false, verts_num)
        }
    };

    // material_index (lookup_or_add_for_write_span).
    ensure_material_index(&mut r);

    // Flip normals of the shell.
    if do_shell {
        for i in 0..faces_num as usize {
            let face = m.face(i);
            let loop_end = face.len() - 1;
            let corner_2 = face.start + loops_num as usize;
            if mat_ofs != 0 {
                let x = &mut r.material_index[faces_num as usize + i];
                *x += mat_ofs;
                *x = (*x).clamp(0, mat_nr_max);
            }
            let e = r.corner_edges[corner_2];
            for j in 0..loop_end {
                r.corner_edges[corner_2 + j] = r.corner_edges[corner_2 + j + 1];
            }
            r.corner_edges[corner_2 + loop_end] = e;
            for j in 0..face.len() {
                r.corner_verts[corner_2 + j] += verts_num;
                r.corner_edges[corner_2 + j] += edges_num;
            }
        }
        for e in r.edges[edges_num as usize..2 * edges_num as usize].iter_mut() {
            e[0] += verts_num;
            e[1] += verts_num;
        }
    }

    let fac_vg = |i: usize| -> f32 {
        let dv = dvert.unwrap();
        let w = defvert_find_weight(&dv[i], defgrp_index);
        if defgrp_invert {
            1.0 - w
        } else {
            w
        }
    };
    // Bevel convex: `edge_users` of the edges with 2 face users (also without rim: a new array).
    let mut edge_angs: Vec<f32> = Vec::new();
    if do_bevel_convex && !do_rim {
        edge_users = vec![INVALID_UNUSED; edges_num as usize];
    }
    // `edge_user_pairs`: the 2 faces of each manifold edge (flip side 0 / 1).
    let edge_user_pairs = || -> Vec<[u32; 2]> {
        let mut eup = vec![[INVALID_UNUSED; 2]; edges_num as usize];
        for i in 0..faces_num as usize {
            let face = m.face(i);
            let mut prev_corner_i = face.end - 1;
            for corner_i in face {
                let vert_i = ocv[corner_i];
                let prev_vert_i = ocv[prev_corner_i];
                let eidx = oce[prev_corner_i] as usize;
                let ed = orig_edges[eidx];
                let flip = ((prev_vert_i > vert_i) == (ed[0] < ed[1])) as usize;
                if eup[eidx][flip] == INVALID_UNUSED {
                    eup[eidx][flip] = i as u32;
                } else {
                    eup[eidx] = [INVALID_PAIR; 2];
                }
                prev_corner_i = corner_i;
            }
        }
        eup
    };
    let valid = |x: u32| x != INVALID_UNUSED && x != INVALID_PAIR;
    let half_pi = (0.5 * PI) as f32;

    if !flag_even {
        // No even thickness.
        let mut vert_lens: Vec<f32> = Vec::new();
        let mut vert_angs: Vec<f32> = Vec::new();
        let offset = s_offset.abs() * s_offset_clamp;
        let offset_sq = offset * offset;
        if do_clamp {
            vert_lens = vec![f32::MAX; verts_num as usize];
            for i in 0..edges_num as usize {
                let e = r.edges[i];
                let l = len_sq_v3v3(r.positions[e[0] as usize], r.positions[e[1] as usize]);
                vert_lens[e[0] as usize] = vert_lens[e[0] as usize].min(l);
                vert_lens[e[1] as usize] = vert_lens[e[1] as usize].min(l);
            }
        }
        if do_angle_clamp || do_bevel_convex {
            if do_angle_clamp {
                vert_angs = vec![half_pi; verts_num as usize];
            }
            if do_bevel_convex {
                edge_angs = vec![0.0; edges_num as usize];
            }
            let eup = edge_user_pairs();
            for i in 0..edges_num as usize {
                let edge = orig_edges[i];
                if valid(eup[i][0]) && valid(eup[i][1]) {
                    let n0 = face_normals[eup[i][0] as usize];
                    let n1 = face_normals[eup[i][1] as usize];
                    let e = normalized_v3(sub3(orig_pos[edge[0] as usize], orig_pos[edge[1] as usize]));
                    let angle = angle_signed_on_axis_v3v3_v3(n0, n1, e);
                    if do_angle_clamp {
                        vert_angs[edge[0] as usize] = vert_angs[edge[0] as usize].max(angle);
                        vert_angs[edge[1] as usize] = vert_angs[edge[1] as usize].max(angle);
                    }
                    if do_bevel_convex {
                        edge_angs[i] = angle;
                        if !do_rim {
                            edge_users[i] = INVALID_PAIR;
                        }
                    }
                }
            }
        }
        let nor_of = |i: usize| -> [f32; 3] {
            match &vert_nors {
                Some(v) => v[i],
                None => vert_normals[i],
            }
        };
        for (test, ofs) in [(false, ofs_new), (true, ofs_orig)] {
            if ofs == 0.0 {
                continue;
            }
            let (i_end, align, mut vert_index) = init_offsets(test);
            let mut ofs_vg = ofs;
            for i_orig in 0..i_end as usize {
                let i = if align { i_orig } else { new_vert_arr[i_orig] as usize };
                if dvert.is_some() {
                    ofs_vg = (offset_fac_vg + (fac_vg(i) * offset_fac_vg_inv)) * ofs;
                }
                if do_clamp && offset > f32::EPSILON {
                    if dvert.is_none() {
                        ofs_vg = ofs;
                    }
                    if do_angle_clamp {
                        // ofs_new: cosf(((2 * M_PI) - vert_angs[i]) * 0.5f); ofs_orig: vert_angs[i_orig].
                        let a = if !test { (((2.0 * PI) - vert_angs[i] as f64) * 0.5) as f32 } else { vert_angs[i_orig] * 0.5 };
                        let cos_ang = a.cos();
                        if cos_ang > 0.0 {
                            let max_off = vert_lens[i].sqrt() * 0.5 / cos_ang;
                            if max_off < offset * 0.5 {
                                ofs_vg *= max_off / offset * 2.0;
                            }
                        }
                    } else if vert_lens[i] < offset_sq {
                        let scalar = vert_lens[i].sqrt() / offset;
                        ofs_vg *= scalar;
                    }
                }
                let p = &mut r.positions[vert_index as usize];
                *p = madd3(*p, nor_of(i), ofs_vg);
                vert_index += 1;
            }
        }
    } else {
        let check_non_manifold = flag_normal_calc;
        let mut vert_angles = vec![0f32; verts_num as usize];
        let mut vert_accum = vec![0f32; verts_num as usize];
        if vert_nors.is_none() {
            vert_nors = Some(vert_normals.clone());
        }
        let vn = vert_nors.as_ref().unwrap();
        for i in 0..faces_num as usize {
            let face = m.face(i);
            let fv = &r.corner_verts[face.clone()];
            let fe = &r.corner_edges[face.clone()];
            let n = face.len();
            let p = |k: usize| r.positions[fv[k] as usize];
            let mut i_curr = n - 1;
            let mut i_next = 0;
            let mut nor_prev = sub3(p(i_curr - 1), p(i_curr));
            normalize_v3(&mut nor_prev);
            while i_next < n {
                let mut nor_next = sub3(p(i_curr), p(i_next));
                normalize_v3(&mut nor_next);
                let mut angle = angle_normalized_v3v3(nor_prev, nor_next);
                angle = angle.max(f32::EPSILON);
                let vidx = fv[i_curr] as usize;
                vert_accum[vidx] += angle;
                if !check_non_manifold || (!edge_tmp_tag[fe[i_curr] as usize] && !edge_tmp_tag[fe[i_next] as usize]) {
                    vert_angles[vidx] += shell_v3v3_normalized_to_dist(vn[vidx], face_normals[i]) * angle;
                } else {
                    vert_angles[vidx] += angle;
                }
                nor_prev = nor_next;
                i_curr = i_next;
                i_next += 1;
            }
        }
        if dvert.is_some() {
            for i in 0..verts_num as usize {
                let scalar = offset_fac_vg + (fac_vg(i) * offset_fac_vg_inv);
                vert_angles[i] *= scalar;
            }
        }
        let mut vert_angs: Vec<f32> = Vec::new();
        if do_angle_clamp || do_bevel_convex {
            if do_angle_clamp {
                vert_angs = vec![half_pi; verts_num as usize];
            }
            if do_bevel_convex {
                edge_angs = vec![0.0; edges_num as usize];
            }
            let eup = edge_user_pairs();
            for i in 0..edges_num as usize {
                let edge = orig_edges[i];
                if valid(eup[i][0]) && valid(eup[i][1]) {
                    let n0 = face_normals[eup[i][0] as usize];
                    let n1 = face_normals[eup[i][1] as usize];
                    if do_angle_clamp {
                        let angle = (PI - angle_normalized_v3v3(n0, n1) as f64) as f32;
                        vert_angs[edge[0] as usize] = vert_angs[edge[0] as usize].max(angle);
                        vert_angs[edge[1] as usize] = vert_angs[edge[1] as usize].max(angle);
                    }
                    if do_bevel_convex {
                        let e = normalized_v3(sub3(orig_pos[edge[0] as usize], orig_pos[edge[1] as usize]));
                        edge_angs[i] = angle_signed_on_axis_v3v3_v3(n0, n1, e);
                        if !do_rim {
                            edge_users[i] = INVALID_PAIR;
                        }
                    }
                }
            }
        }
        if do_clamp {
            let clamp_fac = 1.0 + if do_angle_clamp { s_offset_fac.abs() } else { 0.0 };
            let offset = s_offset.abs() * s_offset_clamp * clamp_fac;
            if offset > f32::EPSILON {
                let mut vert_lens_sq = vec![f32::MAX; verts_num as usize];
                let offset_sq = offset * offset;
                for i in 0..edges_num as usize {
                    let e = r.edges[i];
                    let l = len_sq_v3v3(r.positions[e[0] as usize], r.positions[e[1] as usize]);
                    vert_lens_sq[e[0] as usize] = vert_lens_sq[e[0] as usize].min(l);
                    vert_lens_sq[e[1] as usize] = vert_lens_sq[e[1] as usize].min(l);
                }
                if do_angle_clamp {
                    for i in 0..verts_num as usize {
                        let cos_ang = (vert_angs[i] * 0.5).cos();
                        if cos_ang > 0.0 {
                            let max_off = vert_lens_sq[i].sqrt() * 0.5 / cos_ang;
                            if max_off < offset * 0.5 {
                                vert_angles[i] *= max_off / offset * 2.0;
                            }
                        }
                    }
                } else {
                    for i in 0..verts_num as usize {
                        if vert_lens_sq[i] < offset_sq {
                            let scalar = vert_lens_sq[i].sqrt() / offset;
                            vert_angles[i] *= scalar;
                        }
                    }
                }
            }
        }
        for (test, ofs) in [(false, ofs_new), (true, ofs_orig)] {
            if ofs == 0.0 {
                continue;
            }
            let (i_end, align, mut vert_index) = init_offsets(test);
            for i_orig in 0..i_end as usize {
                let i_other = if align { i_orig } else { new_vert_arr[i_orig] as usize };
                if vert_accum[i_other] != 0.0 {
                    let p = &mut r.positions[vert_index as usize];
                    *p = madd3(*p, vn[i_other], ofs * (vert_angles[i_other] / vert_accum[i_other]));
                }
                vert_index += 1;
            }
        }
    }

    // Bevel convex weights (both branches run it after the offsets).
    if do_bevel_convex {
        let bw = bw_attr.unwrap();
        let pos01 = bevel_convex.clamp(0.0, 1.0);
        let neg01 = bevel_convex.clamp(-1.0, 0.0);
        for i in 0..edges_num as usize {
            if edge_users[i] == INVALID_PAIR {
                let angle = edge_angs[i];
                let a = &mut r.attrs[bw];
                let v = attr_f32(a, i) + if (angle as f64) < PI { pos01 } else { neg01 };
                set_attr_f32(a, i, v.clamp(0.0, 1.0));
                if do_shell {
                    let k = i + edges_num as usize;
                    let v = attr_f32(a, k) + if (angle as f64) > PI { pos01 } else { neg01 };
                    set_attr_f32(a, k, v.clamp(0.0, 1.0));
                }
            }
        }
    }

    // Rim and shell vertex groups.
    if shell_defgrp_index != -1 || rim_defgrp_index != -1 {
        if r.dverts.len() != nv_out {
            r.dverts = vec![Vec::new(); nv_out];
        }
        let ensure = |dv: &mut Vec<(u32, f32)>, g: i32| {
            match dv.iter().position(|w| w.0 == g as u32) {
                Some(k) => dv[k].1 = 1.0,
                None => dv.push((g as u32, 1.0)),
            }
        };
        if rim_defgrp_index != -1 {
            for i in 0..rim_verts as usize {
                ensure(&mut r.dverts[new_vert_arr[i] as usize], rim_defgrp_index);
                let k = (if do_shell { new_vert_arr[i] as usize } else { i }) + verts_num as usize;
                ensure(&mut r.dverts[k], rim_defgrp_index);
            }
        }
        if shell_defgrp_index != -1 {
            for i in verts_num as usize..nv_out {
                ensure(&mut r.dverts[i], shell_defgrp_index);
            }
        }
    }

    // Rim edges and faces.
    if do_rim {
        let crease_attr = if crease_rim != 0.0 || crease_outer != 0.0 || crease_inner != 0.0 { Some(ensure_float_attr(&mut r, "crease_edge", AttrDomain::Edge)) } else { None };
        let mut new_edge_index = (edges_num * stride + new_edges) as usize;
        for i in 0..rim_verts as usize {
            r.edges[new_edge_index] = [new_vert_arr[i], (if do_shell { new_vert_arr[i] } else { i as u32 }) + verts_num];
            if let (Some(bw), Some(vbw)) = (bw_attr, &orig_vert_bweight) {
                set_attr_f32(&mut r.attrs[bw], new_edge_index, vbw[new_vert_arr[i] as usize]);
            }
            if let Some(ca) = crease_attr {
                if crease_rim != 0.0 {
                    set_attr_f32(&mut r.attrs[ca], new_edge_index, crease_rim);
                }
            }
            new_edge_index += 1;
        }
        let mut new_face_index = (faces_num * stride) as usize;
        let mut j = 0usize;
        for i in 0..new_polys as usize {
            let eidx = new_edge_arr[i];
            let flip = rim_flip[i];
            let edge = r.edges[eidx as usize];
            let rim_e = |v: u32| (edges_num * stride) + old_vert_arr[v as usize] + new_edges;
            let shell_v = |v: u32| (if do_shell { v } else { old_vert_arr[v as usize] }) + verts_num;
            let shell_e = (if do_shell { eidx } else { i as u32 }) + edges_num;
            let (a, b) = if !flip { (edge[0], edge[1]) } else { (edge[1], edge[0]) };
            let quad = [(a, eidx), (b, rim_e(b)), (shell_v(b), shell_e), (shell_v(a), rim_e(a))];
            for (v, e) in quad {
                r.corner_verts[lbase + j] = v;
                r.corner_edges[lbase + j] = e;
                j += 1;
            }
            if mat_ofs_rim != 0 {
                let x = &mut r.material_index[new_face_index];
                *x += mat_ofs_rim;
                *x = (*x).clamp(0, mat_nr_max);
            }
            if let Some(ca) = crease_attr {
                if crease_outer != 0.0 {
                    let a = &mut r.attrs[ca];
                    let tcr = attr_f32(a, eidx as usize) + crease_outer;
                    set_attr_f32(a, eidx as usize, if tcr > 1.0 { 1.0 } else { tcr });
                }
                if crease_inner != 0.0 {
                    let a = &mut r.attrs[ca];
                    let k = (edges_num + if do_shell { eidx } else { i as u32 }) as usize;
                    let tcr = attr_f32(a, k) + crease_inner;
                    set_attr_f32(a, k, if tcr > 1.0 { 1.0 } else { tcr });
                }
            }
            new_face_index += 1;
        }
    }
    debug_assert_eq!(r.edges.len(), ne_out);
    Ok(r)
}
