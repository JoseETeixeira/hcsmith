//! Extrude ops of lane M2-B (bmo_extrude.cc): extrude_edge_only, extrude_vert_indiv,
//! extrude_discrete_faces, extrude_face_region.
//!
//! Order rule: Blender walks `boundary_map.out` and `isovert_map.out` of `duplicate` in GHash
//! order. The GHash key is the element pointer, so that order changes with the heap addresses.
//! hcsmith walks the maps in their first insert order (the `duplicate` order).
//! `use_select_history` has no effect (hcsmith has no selection history). hcsmith has no skin
//! layer, so the skin root step has no effect.

use super::ops_b_dupe::{dedup_map, duplicate};
use super::{arg_edges, arg_faces, arg_verts, geom_slots};
use crate::bm::mesh::*;
use crate::bm::ops_a::{delete, exec, DEL_ONLYFACES, DEL_ONLYTAGGED, NORMALS_CALC};
use crate::bm::{arg_bool, out_elems};
use serde_json::{json, Value};

const EXT_INPUT: u16 = 1;
const EXT_KEEP: u16 = 2;
const EXT_DEL: u16 = 4;

fn first_loop(bm: &BMesh, f: u32) -> u32 {
    bm.f[f].l_first
}

/// `BM_edge_other_loop(e, l)`.
fn edge_other_loop(bm: &BMesh, e: u32, l: u32) -> u32 {
    let mut lo = if bm.l[l].e == e { l } else { bm.l[l].prev };
    lo = bm.l[lo].radial_next;
    if bm.l[lo].v == bm.l[l].v {
    } else if bm.l[bm.l[lo].next].v == bm.l[l].v {
        lo = bm.l[lo].next;
    }
    lo
}

/// `bm_extrude_copy_face_loop_attributes`.
fn copy_face_loop_attributes(bm: &mut BMesh, f: u32) {
    let l0 = first_loop(bm, f);
    let l1 = bm.l[l0].next;
    let l2 = bm.l[l1].next;
    let l3 = bm.l[l2].next;
    if l0 == bm.l[l0].radial_next {
        return;
    }
    let e = bm.l[l0].e;
    let o0 = edge_other_loop(bm, e, l0);
    let o1 = edge_other_loop(bm, e, l1);
    let fo = bm.l[o0].f;
    bm.face_attrs_copy(fo, f);
    bm.f[f].hflag &= !HIDDEN;
    bm.loop_attrs_copy(o0, l0);
    bm.loop_attrs_copy(o0, l3);
    bm.loop_attrs_copy(o1, l1);
    bm.loop_attrs_copy(o1, l2);
}

/// `BM_vert_is_wire_endpoint`.
fn vert_is_wire_endpoint(bm: &BMesh, v: u32) -> bool {
    let e = bm.v[v].e;
    e != NIL && bm.e[e].l == NIL && bm.disk_edge_next(e, v) == e
}

fn flagged_all(bm: &BMesh, fl: u16) -> Vec<(char, u32)> {
    let mut out: Vec<(char, u32)> = bm.verts().into_iter().filter(|&v| bm.vo_test(v, fl)).map(|v| ('v', v)).collect();
    out.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, fl)).map(|e| ('e', e)));
    out.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, fl)).map(|f| ('f', f)));
    out
}

fn out_geom(g: &[(char, u32)]) -> Value {
    Value::Array(g.iter().map(|&(k, s)| json!({ k.to_string(): s })).collect())
}

/// The 4 verts of a side face (`edge_normal_flip == use_normal_flip` keeps the edge direction).
fn side_verts(bm: &BMesh, e: u32, e_new: u32, keep: bool) -> [u32; 4] {
    if keep {
        [bm.e[e].v1, bm.e[e].v2, bm.e[e_new].v2, bm.e[e_new].v1]
    } else {
        [bm.e[e].v2, bm.e[e].v1, bm.e[e_new].v1, bm.e[e_new].v2]
    }
}

// ---------------------------------------------------------------------- extrude_edge_only

/// `bmo_extrude_edge_only_exec`: returns `geom.out`.
pub fn extrude_edge_only(bm: &mut BMesh, edges: &[u32], use_normal_flip: bool) -> Vec<(char, u32)> {
    exec(bm, NORMALS_CALC, |bm| {
        for &e in edges {
            bm.eo_enable(e, EXT_INPUT);
            let (a, b) = (bm.e[e].v1, bm.e[e].v2);
            bm.vo_enable(a, EXT_INPUT);
            bm.vo_enable(b, EXT_INPUT);
        }
        // "duplicate geom=%fve": the flagged verts, then the flagged edges (mesh order).
        let mut geom: Vec<(char, u32)> = bm.verts().into_iter().filter(|&v| bm.vo_test(v, EXT_INPUT)).map(|v| ('v', v)).collect();
        geom.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, EXT_INPUT)).map(|e| ('e', e)));
        let dupe = duplicate(bm, &geom, false);
        for (e, e_new) in dedup_map(&dupe.boundary_map) {
            let l = bm.e[e].l;
            let edge_normal_flip = !(l != NIL && bm.e[e].v1 != bm.l[l].v);
            let fv = side_verts(bm, e, e_new, edge_normal_flip == use_normal_flip);
            let f = bm.face_create_verts(&fv, None, false, true);
            copy_face_loop_attributes(bm, f);
            let ek = if bm.eo_test(e, EXT_INPUT) { e_new } else { e };
            bm.fo_enable(f, EXT_KEEP);
            bm.eo_enable(ek, EXT_KEEP);
            let (a, b) = (bm.e[ek].v1, bm.e[ek].v2);
            bm.vo_enable(a, EXT_KEEP);
            bm.vo_enable(b, EXT_KEEP);
        }
        flagged_all(bm, EXT_KEEP)
    })
}

pub fn op_extrude_edge_only(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    let g = extrude_edge_only(bm, &edges, arg_bool(args, "use_normal_flip", false));
    Ok(json!({ "geom": out_geom(&g) }))
}

// ---------------------------------------------------------------------- extrude_vert_indiv

/// `bmo_extrude_vert_indiv_exec`: returns (`verts.out`, `edges.out`).
pub fn extrude_vert_indiv(bm: &mut BMesh, verts: &[u32]) -> (Vec<u32>, Vec<u32>) {
    exec(bm, NORMALS_CALC, |bm| {
        for &v in verts {
            let co = bm.v[v].co;
            let dupev = bm.vert_create(co, Some(v), false);
            bm.vo_enable(dupev, EXT_KEEP);
            let (mut a, mut b) = (v, dupev);
            if vert_is_wire_endpoint(bm, v) && bm.e[bm.v[v].e].v1 == v {
                std::mem::swap(&mut a, &mut b);
            }
            let e = bm.edge_create(a, b, None, false);
            bm.eo_enable(e, EXT_KEEP);
        }
        let vo = bm.verts().into_iter().filter(|&v| bm.vo_test(v, EXT_KEEP)).collect();
        let eo = bm.edges().into_iter().filter(|&e| bm.eo_test(e, EXT_KEEP)).collect();
        (vo, eo)
    })
}

pub fn op_extrude_vert_indiv(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let (v, e) = extrude_vert_indiv(bm, &verts);
    Ok(json!({ "verts": out_elems("v", &v), "edges": out_elems("e", &e) }))
}

// ---------------------------------------------------------------------- extrude_discrete_faces

/// `BM_face_copy(bm, f, true, true)`.
fn face_copy_new(bm: &mut BMesh, f: u32) -> u32 {
    let loops = bm.face_loops(f);
    let n = loops.len();
    let mut verts = Vec::with_capacity(n);
    for &l in &loops {
        let v = bm.l[l].v;
        let co = bm.v[v].co;
        verts.push(bm.vert_create(co, Some(v), false));
    }
    let mut edges = Vec::with_capacity(n);
    for (i, &l) in loops.iter().enumerate() {
        let e = bm.l[l].e;
        // The C code compares the old edge vertex with the new vertex (always false here).
        let (v1, v2) = if bm.e[e].v1 == verts[i] { (verts[i], verts[(i + 1) % n]) } else { (verts[(i + 1) % n], verts[i]) };
        edges.push(bm.edge_create(v1, v2, Some(e), false));
    }
    let f_copy = bm.face_create_ex(&verts, &edges, None, false, true);
    bm.face_attrs_copy(f, f_copy);
    let lc = bm.face_loops(f_copy);
    for (i, &l) in loops.iter().enumerate() {
        bm.loop_attrs_copy(l, lc[i]);
    }
    f_copy
}

/// `bmo_extrude_discrete_faces_exec`: returns `faces.out`.
pub fn extrude_discrete_faces(bm: &mut BMesh, faces: &[u32]) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        for &f_org in faces {
            bm.fo_enable(f_org, EXT_DEL);
            let f_new = face_copy_new(bm, f_org);
            bm.fo_enable(f_new, EXT_KEEP);
            let l_first = first_loop(bm, f_org);
            let mut l_org = l_first;
            let mut l_new = first_loop(bm, f_new);
            loop {
                bm.loop_attrs_copy(l_org, l_new);
                let (on, nn) = (bm.l[l_org].next, bm.l[l_new].next);
                let fv = [bm.l[on].v, bm.l[nn].v, bm.l[l_new].v, bm.l[l_org].v];
                let f_side = bm.face_create_verts(&fv, Some(f_org), false, true);
                let mut ls = first_loop(bm, f_side);
                bm.loop_attrs_copy(on, ls);
                ls = bm.l[ls].next;
                bm.loop_attrs_copy(on, ls);
                ls = bm.l[ls].next;
                bm.loop_attrs_copy(l_org, ls);
                ls = bm.l[ls].next;
                bm.loop_attrs_copy(l_org, ls);
                l_new = bm.l[l_new].next;
                l_org = bm.l[l_org].next;
                if l_org == l_first {
                    break;
                }
            }
        }
        let del: Vec<(char, u32)> = bm.faces().into_iter().filter(|&f| bm.fo_test(f, EXT_DEL)).map(|f| ('f', f)).collect();
        delete(bm, &del, DEL_ONLYFACES);
        bm.faces().into_iter().filter(|&f| bm.fo_test(f, EXT_KEEP)).collect()
    })
}

pub fn op_extrude_discrete_faces(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    let f = extrude_discrete_faces(bm, &faces);
    Ok(json!({ "faces": out_elems("f", &f) }))
}

// ---------------------------------------------------------------------- extrude_face_region

/// `bm_extrude_region_edge_flag`: (ok, flags to enable, flags to disable).
fn region_edge_flag(bm: &BMesh, v: u32) -> (bool, u8, u8) {
    let mut r0: u8 = 0;
    let mut r1: u8 = 0xff;
    let mut ok = false;
    let first = bm.v[v].e;
    let mut e = first;
    loop {
        if bm.e[e].l != NIL && !bm.edge_is_boundary(e) {
            r0 |= bm.e[e].hflag;
            r1 &= bm.e[e].hflag;
            ok = true;
        }
        e = bm.disk_edge_next(e, v);
        if e == first {
            break;
        }
    }
    if ok {
        r0 &= SEAM;
        r1 = SMOOTH & !r1;
    }
    (ok, r0, r1)
}

pub struct RegionArgs {
    pub use_keep_orig: bool,
    pub use_normal_flip: bool,
    pub use_normal_from_adjacent: bool,
    pub skip_input_flip: bool,
}

/// `bmo_extrude_face_region_exec` (without `use_dissolve_ortho_edges`): returns `geom.out`.
pub fn extrude_face_region(bm: &mut BMesh, geom: &[(char, u32)], edges_exclude: &[u32], a: &RegionArgs) -> Vec<(char, u32)> {
    exec(bm, NORMALS_CALC, |bm| {
        for &(k, s) in geom {
            match k {
                'e' => bm.eo_enable(s, EXT_INPUT),
                'f' => bm.fo_enable(s, EXT_INPUT),
                _ => {}
            }
        }
        let mut delorig = false;
        if !a.use_keep_orig {
            for e in bm.edges() {
                if !bm.eo_test(e, EXT_INPUT) {
                    continue;
                }
                let mut found = false;
                let mut tot = 0;
                for f in bm.edge_faces(e) {
                    if !bm.fo_test(f, EXT_INPUT) {
                        found = true;
                        delorig = true;
                        break;
                    }
                    tot += 1;
                }
                if tot > 1 && !found {
                    bm.eo_enable(e, EXT_DEL);
                }
            }
        }
        for v in bm.verts() {
            if bm.v[v].e == NIL {
                continue;
            }
            let mut found = bm.vert_edges(v).into_iter().any(|e| !bm.eo_test(e, EXT_INPUT) || !bm.eo_test(e, EXT_DEL));
            if !found {
                found = bm.vert_faces(v).into_iter().any(|f| !bm.fo_test(f, EXT_INPUT));
            }
            if !found {
                bm.vo_enable(v, EXT_DEL);
            }
        }
        for f in bm.faces() {
            if bm.fo_test(f, EXT_INPUT) {
                bm.fo_enable(f, EXT_DEL);
            }
        }
        // "delete geom=%fvef": the buffer is made at init time, before the duplicate.
        let del_geom = if delorig { flagged_all(bm, EXT_DEL) } else { Vec::new() };
        let dupe = duplicate(bm, geom, false);
        if delorig {
            delete(bm, &del_geom, DEL_ONLYTAGGED);
        }
        if !delorig && !a.skip_input_flip {
            for f in bm.faces() {
                if bm.fo_test(f, EXT_INPUT) {
                    bm.face_normal_flip(f);
                }
            }
        }
        let exclude: std::collections::HashSet<u32> = edges_exclude.iter().copied().collect();
        for (e, e_new) in dedup_map(&dupe.boundary_map) {
            if bm.edge_is_wire(e) && exclude.contains(&e) {
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                bm.edge_kill(e);
                if bm.v[v1].e == NIL {
                    bm.vert_kill(v1);
                }
                if bm.v[v2].e == NIL {
                    bm.vert_kill(v2);
                }
                continue;
            }
            if exclude.contains(&e) {
                continue;
            }
            if e_new == NIL {
                continue;
            }
            let edge_normal_flip = if !a.use_normal_from_adjacent {
                let ln = bm.e[e_new].l;
                let le = bm.e[e].l;
                !(if ln != NIL { bm.l[ln].v == bm.e[e_new].v1 } else { le == NIL || bm.l[le].v != bm.e[e].v1 })
            } else {
                let le = bm.e[e].l;
                !(le != NIL && bm.e[e].v1 != bm.l[le].v)
            };
            let fv = side_verts(bm, e, e_new, edge_normal_flip == a.use_normal_flip);
            let mut fe = [e, NIL, e_new, NIL];
            fe[1] = bm.edge_exists(fv[1], fv[2]);
            if fe[1] == NIL {
                let (ok, en, dis) = region_edge_flag(bm, fv[2]);
                fe[1] = bm.edge_create(fv[1], fv[2], None, false);
                if ok {
                    bm.e[fe[1]].hflag |= en;
                    bm.e[fe[1]].hflag &= !dis;
                }
            }
            fe[3] = bm.edge_exists(fv[3], fv[0]);
            if fe[3] == NIL {
                let (ok, en, dis) = region_edge_flag(bm, fv[3]);
                fe[3] = bm.edge_create(fv[3], fv[0], None, false);
                if ok {
                    bm.e[fe[3]].hflag |= en;
                    bm.e[fe[3]].hflag &= !dis;
                }
            }
            let f = bm.face_create(&fv, &fe, None, false);
            copy_face_loop_attributes(bm, f);
        }
        for (v, v2) in dedup_map(&dupe.isovert_map) {
            let (mut a1, mut b1) = (v, v2);
            if vert_is_wire_endpoint(bm, v) && bm.e[bm.v[v].e].v1 == v {
                std::mem::swap(&mut a1, &mut b1);
            }
            bm.edge_create(a1, b1, None, true);
        }
        dupe.geom
    })
}

pub fn op_extrude_face_region(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    if arg_bool(args, "use_dissolve_ortho_edges", false) {
        return Err("extrude_face_region: use_dissolve_ortho_edges is not ported to hcsmith yet".into());
    }
    let geom = geom_slots(bm, args, "geom");
    // edges_exclude is a BMO map slot (a set of edges).
    let exclude: Vec<u32> = geom_slots(bm, args, "edges_exclude").into_iter().filter(|g| g.0 == 'e').map(|g| g.1).collect();
    let a = RegionArgs {
        use_keep_orig: arg_bool(args, "use_keep_orig", false),
        use_normal_flip: arg_bool(args, "use_normal_flip", false),
        use_normal_from_adjacent: arg_bool(args, "use_normal_from_adjacent", false),
        skip_input_flip: arg_bool(args, "skip_input_flip", false),
    };
    let g = extrude_face_region(bm, &geom, &exclude, &a);
    Ok(json!({ "geom": out_geom(&g) }))
}
