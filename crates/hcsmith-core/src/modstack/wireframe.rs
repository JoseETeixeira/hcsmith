//! WIREFRAME modifier: port of Blender 5.2 `MOD_wireframe.cc` (`WireframeModifier_do`),
//! `bmesh_wireframe.cc` (`BM_mesh_wireframe`, `use_tag = false`) and the `bmesh_query.cc`
//! helpers that it calls. GPL-2.0-or-later (Blender Foundation); see THIRD_PARTY.md.

use super::msc_common::*;
use crate::bm::mesh::{BMesh, CdLayer, Role, DIRTY_EDGE, DIRTY_FACE, DIRTY_LOOP, DIRTY_VERT, NIL, TAG};
use crate::topomesh::{AttrDomain, AttrType, TopoMesh};
use crate::Result;
use serde_json::Value;
use std::f32::consts::PI;

#[inline]
fn neg3(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}

/// `angle_v3v3v3`.
fn angle_v3v3v3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let mut v1 = sub3(b, a);
    let mut v2 = sub3(b, c);
    normalize_v3(&mut v1);
    normalize_v3(&mut v2);
    angle_normalized_v3v3(v1, v2)
}

/// `BM_loop_calc_face_angle`.
fn loop_calc_face_angle(bm: &BMesh, l: u32) -> f32 {
    let lp = &bm.l[l];
    angle_v3v3v3(bm.v[bm.l[lp.prev].v].co, bm.v[lp.v].co, bm.v[bm.l[lp.next].v].co)
}

/// `BM_loop_calc_face_tangent`.
fn loop_calc_face_tangent(bm: &BMesh, l: u32) -> [f32; 3] {
    let lp = &bm.l[l];
    let co = bm.v[lp.v].co;
    let mut v_prev = sub3(bm.v[bm.l[lp.prev].v].co, co);
    let mut v_next = sub3(co, bm.v[bm.l[lp.next].v].co);
    normalize_v3(&mut v_prev);
    normalize_v3(&mut v_next);
    let dir = add3(v_prev, v_next);
    let fno = bm.f[lp.f].no;
    let eps = f32::EPSILON * 10.0;
    let same = (0..3).all(|i| compare_ff(v_prev[i], v_next[i], eps));
    let mut t = if !same {
        let mut nor = cross3(v_prev, v_next);
        if dot3(nor, fno) < 0.0 {
            nor = neg3(nor);
        }
        cross3(dir, nor)
    } else {
        cross3(dir, fno)
    };
    normalize_v3(&mut t);
    t
}

/// `BM_edge_calc_face_tangent` (`e_loop` gives the vertex order).
fn edge_calc_face_tangent(bm: &BMesh, e_loop: u32) -> [f32; 3] {
    let lp = &bm.l[e_loop];
    let tvec = sub3(bm.v[lp.v].co, bm.v[bm.l[lp.next].v].co);
    let mut t = cross3(tvec, bm.f[lp.f].no);
    normalize_v3(&mut t);
    t
}

/// `BM_vert_calc_median_tagged_edge_length`.
fn vert_calc_median_tagged_edge_length(bm: &BMesh, v: u32) -> f32 {
    let mut length = 0.0f32;
    let mut tot = 0usize;
    for e in bm.vert_edges(v) {
        let v_other = bm.edge_other_vert(e, v);
        if bm.v[v_other].hflag & TAG != 0 {
            length += bm.edge_calc_length(e);
        }
        tot += 1;
    }
    if tot != 0 {
        length / tot as f32
    } else {
        0.0
    }
}

/// `bm_edge_tag_faceloop`.
fn edge_tag_faceloop(bm: &BMesh, e: u32) -> u32 {
    let l_first = bm.e[e].l;
    let mut l = l_first;
    loop {
        if bm.f[bm.l[l].f].hflag & TAG != 0 {
            return l;
        }
        l = bm.l[l].radial_next;
        if l == l_first {
            return NIL;
        }
    }
}

/// `bm_vert_boundary_tangent`: (r_no, r_no_face, va_other, vb_other).
fn vert_boundary_tangent(bm: &BMesh, v: u32) -> ([f32; 3], [f32; 3], u32, u32) {
    let mut e_a = NIL;
    let mut e_b = NIL;
    for e in bm.vert_edges(v) {
        if bm.e[e].hflag & TAG != 0 {
            if e_a == NIL {
                e_a = e;
            } else {
                e_b = e;
                break;
            }
        }
    }
    let co = bm.v[v].co;
    let no_face;
    let no_edge;
    let tvec_a;
    let (r_va, r_vb);
    if e_a != NIL && e_b != NIL {
        let l_a = edge_tag_faceloop(bm, e_a);
        let l_b = edge_tag_faceloop(bm, e_b);
        let mut nf = add3(bm.f[bm.l[l_a].f].no, bm.f[bm.l[l_b].f].no);
        normalize_v3(&mut nf);
        no_face = nf;
        let v_a = bm.edge_other_vert(e_a, v);
        let v_b = bm.edge_other_vert(e_b, v);
        let mut ta = sub3(co, bm.v[v_a].co);
        let mut tb = sub3(bm.v[v_b].co, co);
        normalize_v3(&mut ta);
        normalize_v3(&mut tb);
        no_edge = add3(ta, tb);
        let ta2 = edge_calc_face_tangent(bm, l_a);
        let tb2 = edge_calc_face_tangent(bm, l_b);
        tvec_a = add3(ta2, tb2);
        r_va = v_a;
        r_vb = v_b;
    } else {
        let l_a = edge_tag_faceloop(bm, e_a);
        no_face = bm.f[bm.l[l_a].f].no;
        let v_a = bm.edge_other_vert(e_a, v);
        no_edge = sub3(co, bm.v[v_a].co);
        tvec_a = edge_calc_face_tangent(bm, l_a);
        r_va = NIL;
        r_vb = NIL;
    }
    let mut r_no = cross3(no_edge, no_face);
    normalize_v3(&mut r_no);
    if dot3(r_no, tvec_a) > 0.0 {
        r_no = neg3(r_no);
    }
    (r_no, no_face, r_va, r_vb)
}

/// `bm_loop_is_radial_boundary`.
fn loop_is_radial_boundary(bm: &BMesh, l_first: u32) -> bool {
    let mut l = bm.l[l_first].radial_next;
    if l == l_first {
        return true;
    }
    loop {
        if bm.f[bm.l[l].f].hflag & TAG != 0 {
            return false;
        }
        l = bm.l[l].radial_next;
        if l == l_first {
            return true;
        }
    }
}

/// `WireframeModifier_do`. `args.totcol` is the number of material slots of the object.
pub fn eval(m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    let offset = f32_arg(args, "thickness", 0.02);
    let offset_fac = f32_arg(args, "offset", 0.0);
    let offset_fac_vg = f32_arg(args, "thickness_vertex_group", 0.0);
    let use_replace = bool_arg(args, "use_replace", true);
    let use_boundary = bool_arg(args, "use_boundary", false);
    let use_even_offset = bool_arg(args, "use_even_offset", true);
    let use_relative_offset = bool_arg(args, "use_relative_offset", false);
    let use_crease = bool_arg(args, "use_crease", false);
    let crease_weight = f32_arg(args, "crease_weight", 1.0);
    let defgrp_invert = bool_arg(args, "invert_vertex_group", false);
    let mat_offset = i32_arg(args, "material_offset", 0) as i16;
    let mat_max = (i32_arg(args, "totcol", m.materials.len() as i32) - 1).max(0);
    let defgrp_index = defgroup_index(m, str_arg(args, "vertex_group", ""));

    let mut bm = BMesh::new(false);
    bm.from_topo(m);

    let ofs_orig = -(((-offset_fac + 1.0) * 0.5) * offset);
    let ofs_new = offset + ofs_orig;
    let ofs_mid = (ofs_orig + ofs_new) / 2.0;
    let inset = offset / 2.0;

    let mut cd_crease: Option<usize> = None;
    if use_crease {
        let role = Role::Attr("crease_edge".to_string(), AttrType::Float);
        cd_crease = bm.edata.find(&role);
        if cd_crease.is_none() {
            // BM_data_layer_add_named: a new layer at the end, default 0 in each slot.
            let mut layer = CdLayer::new(role, vec![0]);
            layer.data = vec![0; bm.e.capacity()];
            bm.edata.layers.push(layer);
            cd_crease = Some(bm.edata.layers.len() - 1);
            if !bm.meta.attr_order.iter().any(|x| x.0 == "crease_edge") {
                bm.meta.attr_order.push(("crease_edge".to_string(), AttrDomain::Edge));
            }
        }
    }
    let use_dvert = defgrp_index != -1 && bm.vdata.dvert.is_some();
    let offset_fac_vg_inv = 1.0 - offset_fac_vg;

    let verts_src: Vec<u32> = bm.verts();
    let totvert_orig = verts_src.len();
    let mut verts_neg = vec![NIL; totvert_orig];
    let mut verts_pos = vec![NIL; totvert_orig];
    let mut verts_boundary = if use_boundary { vec![NIL; totvert_orig] } else { Vec::new() };
    let has_relfac = use_relative_offset || use_dvert;
    let mut verts_relfac = if has_relfac { vec![0f32; totvert_orig] } else { Vec::new() };

    for (i, &v) in verts_src.iter().enumerate() {
        bm.v[v].index = i as i32;
        bm.v[v].hflag &= !TAG;
    }

    // Tag all faces, their verts and the boundary edges.
    let faces_src: Vec<u32> = bm.faces();
    let mut verts_loop_tot = 0usize;
    for (i, &f) in faces_src.iter().enumerate() {
        bm.f[f].index = i as i32;
        bm.f[f].hflag |= TAG;
        verts_loop_tot += bm.f[f].len as usize;
        for l in bm.face_loops(f) {
            let v = bm.l[l].v;
            bm.v[v].hflag |= TAG;
            let is_b = loop_is_radial_boundary(&bm, l);
            let e = bm.l[l].e;
            if is_b {
                bm.e[e].hflag |= TAG;
            } else {
                bm.e[e].hflag &= !TAG;
            }
        }
    }

    // Duplicate the tagged verts.
    for i in 0..totvert_orig {
        let v_src = verts_src[i];
        if bm.v[v_src].hflag & TAG != 0 {
            let mut fac = 1.0f32;
            if has_relfac {
                verts_relfac[i] = if use_relative_offset { vert_calc_median_tagged_edge_length(&bm, v_src) } else { 1.0 };
                if use_dvert {
                    let dv = &bm.vdata.dvert.as_ref().unwrap()[v_src as usize];
                    let mut defgrp_fac = defvert_find_weight(dv, defgrp_index);
                    if defgrp_invert {
                        defgrp_fac = 1.0 - defgrp_fac;
                    }
                    if offset_fac_vg > 0.0 {
                        defgrp_fac = offset_fac_vg + (defgrp_fac * offset_fac_vg_inv);
                    }
                    verts_relfac[i] *= defgrp_fac;
                }
                fac *= verts_relfac[i];
            }
            let vn = bm.vert_create([0.0; 3], Some(v_src), false);
            let vp = bm.vert_create([0.0; 3], Some(v_src), false);
            verts_neg[i] = vn;
            verts_pos[i] = vp;
            let co = bm.v[v_src].co;
            let no = bm.v[v_src].no;
            if offset == 0.0 {
                bm.v[vn].co = madd3(co, no, ofs_orig * fac);
                bm.v[vp].co = madd3(co, no, ofs_new * fac);
            } else {
                let tvec = madd3(co, no, ofs_mid * fac);
                bm.v[vn].co = madd3(tvec, no, (ofs_orig - ofs_mid) * fac);
                bm.v[vp].co = madd3(tvec, no, (ofs_new - ofs_mid) * fac);
            }
        }
        if !use_relative_offset {
            bm.v[v_src].hflag &= !TAG;
        }
    }
    if use_relative_offset {
        for v in bm.verts() {
            bm.v[v].hflag &= !TAG;
        }
    }

    // One new vert for each face corner, and the boundary verts.
    let mut verts_loop = vec![NIL; verts_loop_tot];
    let mut k = 0usize;
    for &f in &faces_src {
        for l in bm.face_loops(f) {
            bm.l[l].index = k as i32;
            let mut tvec = loop_calc_face_tangent(&bm, l);
            let lv = bm.l[l].v;
            let mut fac = 1.0f32;
            if has_relfac {
                fac *= verts_relfac[bm.v[lv].index as usize];
            }
            let mut fac_shell = fac;
            if use_even_offset {
                fac_shell *= shell_angle_to_dist((PI - loop_calc_face_angle(&bm, l)) * 0.5);
            }
            tvec = madd3(bm.v[lv].co, tvec, inset * fac_shell);
            if offset != 0.0 {
                tvec = madd3(tvec, bm.v[lv].no, ofs_mid * fac);
            }
            verts_loop[k] = bm.vert_create(tvec, Some(lv), false);

            if use_boundary && bm.e[bm.l[l].e].hflag & TAG != 0 {
                let v_pair = [lv, bm.l[bm.l[l].next].v];
                for &v_boundary in &v_pair {
                    if bm.v[v_boundary].hflag & TAG == 0 {
                        let vbi = bm.v[v_boundary].index as usize;
                        bm.v[v_boundary].hflag |= TAG;
                        let (no, no_face, va_other, vb_other) = vert_boundary_tangent(&bm, v_boundary);
                        let mut fac = 1.0f32;
                        if has_relfac {
                            fac *= verts_relfac[vbi];
                        }
                        let mut fac_shell = fac;
                        if use_even_offset && va_other != NIL {
                            let a = angle_on_axis_v3v3v3_v3(bm.v[va_other].co, bm.v[v_boundary].co, bm.v[vb_other].co, no_face);
                            fac_shell *= shell_angle_to_dist((PI - a) * 0.5);
                        }
                        let mut t = madd3(bm.v[v_boundary].co, no, inset * fac_shell);
                        if offset != 0.0 {
                            t = madd3(t, bm.v[v_boundary].no, ofs_mid * fac);
                        }
                        verts_boundary[vbi] = bm.vert_create(t, Some(v_boundary), false);
                    }
                }
            }
            k += 1;
        }
    }
    bm.index_dirty |= DIRTY_LOOP;

    let set_crease = |bm: &mut BMesh, a: u32, b: u32| {
        if let Some(ci) = cd_crease {
            let e = bm.edge_exists(a, b);
            bm.edata.layers[ci].set(e, &[crease_weight.to_bits()]);
        }
    };
    let mat_fix = |bm: &mut BMesh, f: u32| {
        if mat_offset != 0 {
            bm.f[f].mat_nr = (bm.f[f].mat_nr as i32 + mat_offset as i32).clamp(0, mat_max) as i16;
        }
        bm.f[f].hflag |= TAG;
    };
    // Copy loop data in the order a, a (prev), b (next), b (next of next).
    let copy4 = |bm: &mut BMesh, f: u32, a: u32, b: u32| {
        let l_new = bm.f[f].l_first;
        let l_prev = bm.l[l_new].prev;
        let l_n1 = bm.l[l_new].next;
        let l_n2 = bm.l[l_n1].next;
        bm.loop_attrs_copy(a, l_new);
        bm.loop_attrs_copy(a, l_prev);
        bm.loop_attrs_copy(b, l_n1);
        bm.loop_attrs_copy(b, l_n2);
    };

    for &f_src in &faces_src {
        bm.f[f_src].hflag &= !TAG;
        for l in bm.face_loops(f_src) {
            let l_next = bm.l[l].next;
            let v_l1 = verts_loop[bm.l[l].index as usize];
            let v_l2 = verts_loop[bm.l[l_next].index as usize];
            let i_1 = bm.v[bm.l[l].v].index as usize;
            let i_2 = bm.v[bm.l[l_next].v].index as usize;
            let (v_neg1, v_neg2) = (verts_neg[i_1], verts_neg[i_2]);
            let (v_pos1, v_pos2) = (verts_pos[i_1], verts_pos[i_2]);

            let f_new = bm.face_create_verts(&[v_l1, v_l2, v_neg2, v_neg1], Some(f_src), false, true);
            mat_fix(&mut bm, f_new);
            copy4(&mut bm, f_new, l, l_next);

            let f_new = bm.face_create_verts(&[v_l2, v_l1, v_pos1, v_pos2], Some(f_src), false, true);
            mat_fix(&mut bm, f_new);
            copy4(&mut bm, f_new, l_next, l);

            if use_boundary && bm.e[bm.l[l].e].hflag & TAG != 0 {
                let v_b1 = verts_boundary[i_1];
                let v_b2 = verts_boundary[i_2];

                let f_new = bm.face_create_verts(&[v_b2, v_b1, v_neg1, v_neg2], Some(f_src), false, true);
                mat_fix(&mut bm, f_new);
                copy4(&mut bm, f_new, l_next, l);

                let f_new = bm.face_create_verts(&[v_b1, v_b2, v_pos2, v_pos1], Some(f_src), false, true);
                mat_fix(&mut bm, f_new);
                copy4(&mut bm, f_new, l, l_next);

                if use_crease {
                    set_crease(&mut bm, v_pos1, v_b1);
                    set_crease(&mut bm, v_pos2, v_b2);
                    set_crease(&mut bm, v_neg1, v_b1);
                    set_crease(&mut bm, v_neg2, v_b2);
                }
            }

            if use_crease {
                set_crease(&mut bm, v_pos1, v_l1);
                set_crease(&mut bm, v_pos2, v_l2);
                set_crease(&mut bm, v_neg1, v_l1);
                set_crease(&mut bm, v_neg2, v_l2);
            }
        }
    }

    if use_replace {
        for &v in &verts_src {
            bm.vert_kill(v);
        }
    }

    bm.index_dirty |= DIRTY_VERT | DIRTY_EDGE | DIRTY_LOOP | DIRTY_FACE;
    let mut r = bm.to_topo();
    r.name = m.name.clone();
    Ok(r)
}
