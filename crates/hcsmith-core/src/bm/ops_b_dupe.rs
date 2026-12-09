//! `duplicate` and `split` of lane M2-B: a port of `bmo_dupe.cc` (Blender 5.2), only for the same
//! BMesh (`dest` = None). `use_select_history` has no effect: hcsmith has no selection history.

use crate::bm::mesh::*;
use crate::bm::ops_a::{delete_oflag_context, exec, DEL_FACES, NORMALS_CALC};
use super::geom_slots;
use crate::bm::{arg_bool, out_map};
use serde_json::{json, Value};
use std::collections::HashMap;

const DUPE_INPUT: u16 = 1;
const DUPE_NEW: u16 = 2;
const DUPE_DONE: u16 = 4;

/// The output slots of `duplicate`. The maps are lists of (key, value) in insert order;
/// `BMO_slot_map_elem_insert` with a key that exists replaces the value.
#[derive(Default)]
pub struct DupeResult {
    pub geom_orig: Vec<(char, u32)>,
    pub geom: Vec<(char, u32)>,
    pub vert_map: Vec<(u32, u32)>,
    pub edge_map: Vec<(u32, u32)>,
    pub face_map: Vec<(u32, u32)>,
    pub boundary_map: Vec<(u32, u32)>,
    pub isovert_map: Vec<(u32, u32)>,
}

struct Ctx {
    vhash: HashMap<u32, u32>,
    ehash: HashMap<u32, u32>,
    use_edge_flip_from_face: bool,
}

/// `bmo_vert_copy`.
fn vert_copy(bm: &mut BMesh, r: &mut DupeResult, c: &mut Ctx, v_src: u32) -> u32 {
    let co = bm.v[v_src].co;
    let v_dst = bm.vert_create(co, None, true);
    r.vert_map.push((v_src, v_dst));
    r.vert_map.push((v_dst, v_src));
    c.vhash.insert(v_src, v_dst);
    bm.vert_attrs_copy(v_src, v_dst);
    bm.vo_enable(v_dst, DUPE_NEW);
    v_dst
}

/// `bmo_edge_copy`.
fn edge_copy(bm: &mut BMesh, r: &mut DupeResult, c: &mut Ctx, e_src: u32) -> u32 {
    let rlen = bm.edge_faces(e_src).into_iter().filter(|&f| bm.fo_test(f, DUPE_INPUT)).count();
    let v1 = c.vhash[&bm.e[e_src].v1];
    let v2 = c.vhash[&bm.e[e_src].v2];
    let e_dst = bm.edge_create_skip_cd(v1, v2);
    r.edge_map.push((e_src, e_dst));
    r.edge_map.push((e_dst, e_src));
    if rlen < 2 {
        r.boundary_map.push((e_src, e_dst));
    }
    c.ehash.insert(e_src, e_dst);
    bm.edge_attrs_copy(e_src, e_dst);
    bm.eo_enable(e_dst, DUPE_NEW);
    if c.use_edge_flip_from_face && bm.edge_is_boundary(e_src) && bm.l[bm.e[e_src].l].v == bm.e[e_src].v1 {
        // BM_edge_verts_swap
        let d = &mut bm.e[e_dst];
        std::mem::swap(&mut d.v1, &mut d.v2);
        std::mem::swap(&mut d.v1_disk, &mut d.v2_disk);
    }
    e_dst
}

/// `bmo_face_copy`.
fn face_copy(bm: &mut BMesh, r: &mut DupeResult, c: &mut Ctx, f_src: u32) -> u32 {
    let loops_src = bm.face_loops(f_src);
    let vtar: Vec<u32> = loops_src.iter().map(|&l| c.vhash[&bm.l[l].v]).collect();
    let edar: Vec<u32> = loops_src.iter().map(|&l| c.ehash[&bm.l[l].e]).collect();
    let f_dst = bm.face_create_ex(&vtar, &edar, None, false, true);
    r.face_map.push((f_src, f_dst));
    r.face_map.push((f_dst, f_src));
    bm.face_attrs_copy(f_src, f_dst);
    let loops_dst = bm.face_loops(f_dst);
    for (&ls, &ld) in loops_src.iter().zip(loops_dst.iter()) {
        bm.loop_attrs_copy(ls, ld);
    }
    bm.fo_enable(f_dst, DUPE_NEW);
    f_dst
}

/// `bmo_mesh_copy` (bm_src == bm_dst).
fn mesh_copy(bm: &mut BMesh, r: &mut DupeResult, use_edge_flip_from_face: bool) {
    let mut c = Ctx { vhash: HashMap::new(), ehash: HashMap::new(), use_edge_flip_from_face };
    // The loops visit the elements of the source mesh: new elements are also in the pools, but
    // they have no DUPE_INPUT flag. BM_ITER_MESH steps through the pool, so it also sees new slots
    // after the current one; they have no DUPE_INPUT flag, so the result is the same.
    for v in bm.verts() {
        if bm.vo_test(v, DUPE_INPUT) && !bm.vo_test(v, DUPE_DONE) {
            let v2 = vert_copy(bm, r, &mut c, v);
            let mut isolated = !bm.vert_faces(v).into_iter().any(|f| bm.fo_test(f, DUPE_INPUT));
            if isolated && bm.vert_edges(v).into_iter().any(|e| bm.eo_test(e, DUPE_INPUT)) {
                isolated = false;
            }
            if isolated {
                r.isovert_map.push((v, v2));
            }
            bm.vo_enable(v, DUPE_DONE);
        }
    }
    for e in bm.edges() {
        if bm.eo_test(e, DUPE_INPUT) && !bm.eo_test(e, DUPE_DONE) {
            let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
            if !bm.vo_test(v1, DUPE_DONE) {
                vert_copy(bm, r, &mut c, v1);
                bm.vo_enable(v1, DUPE_DONE);
            }
            if !bm.vo_test(v2, DUPE_DONE) {
                vert_copy(bm, r, &mut c, v2);
                bm.vo_enable(v2, DUPE_DONE);
            }
            edge_copy(bm, r, &mut c, e);
            bm.eo_enable(e, DUPE_DONE);
        }
    }
    for f in bm.faces() {
        if bm.fo_test(f, DUPE_INPUT) {
            for v in bm.face_verts(f) {
                if !bm.vo_test(v, DUPE_DONE) {
                    vert_copy(bm, r, &mut c, v);
                    bm.vo_enable(v, DUPE_DONE);
                }
            }
            for e in bm.face_edges(f) {
                if !bm.eo_test(e, DUPE_DONE) {
                    edge_copy(bm, r, &mut c, e);
                    bm.eo_enable(e, DUPE_DONE);
                }
            }
            face_copy(bm, r, &mut c, f);
            bm.fo_enable(f, DUPE_DONE);
        }
    }
}

fn flagged(bm: &BMesh, fl: u16) -> Vec<(char, u32)> {
    let mut out: Vec<(char, u32)> = bm.verts().into_iter().filter(|&v| bm.vo_test(v, fl)).map(|v| ('v', v)).collect();
    out.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, fl)).map(|e| ('e', e)));
    out.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, fl)).map(|f| ('f', f)));
    out
}

fn flag_enable(bm: &mut BMesh, geom: &[(char, u32)], fl: u16) {
    for &(k, s) in geom {
        match k {
            'v' => bm.vo_enable(s, fl),
            'e' => bm.eo_enable(s, fl),
            'f' => bm.fo_enable(s, fl),
            _ => {}
        }
    }
}

/// `bmesh.ops.duplicate(bm, geom, use_edge_flip_from_face)` (`bmo_duplicate_exec`).
pub fn duplicate(bm: &mut BMesh, geom: &[(char, u32)], use_edge_flip_from_face: bool) -> DupeResult {
    exec(bm, NORMALS_CALC, |bm| {
        let mut r = DupeResult::default();
        flag_enable(bm, geom, DUPE_INPUT);
        mesh_copy(bm, &mut r, use_edge_flip_from_face);
        r.geom_orig = geom.to_vec();
        r.geom = flagged(bm, DUPE_NEW);
        r
    })
}

/// `bmesh.ops.split(bm, geom, use_only_faces)` (`bmo_split_exec`): returns `geom.out`,
/// `boundary_map.out`, `isovert_map.out`.
pub fn split(bm: &mut BMesh, geom: &[(char, u32)], use_only_faces: bool) -> DupeResult {
    const SPLIT_INPUT: u16 = 1;
    exec(bm, NORMALS_CALC, |bm| {
        let dupe = duplicate(bm, geom, false);
        flag_enable(bm, geom, SPLIT_INPUT);
        if use_only_faces {
            for e in bm.edges() {
                if !bm.edge_faces(e).into_iter().any(|f| !bm.fo_test(f, SPLIT_INPUT)) {
                    bm.eo_enable(e, SPLIT_INPUT);
                }
            }
            for v in bm.verts() {
                if !bm.vert_edges(v).into_iter().any(|e| !bm.eo_test(e, SPLIT_INPUT)) {
                    bm.vo_enable(v, SPLIT_INPUT);
                }
            }
        }
        let mut r = DupeResult { geom: dupe.geom, isovert_map: dupe.isovert_map, ..Default::default() };
        // BMO_mesh_delete_oflag_context(DEL_FACES) marks first, then calls the prepare function
        // (the boundary map), then deletes. The marks are made here too; the second marking in
        // delete_oflag_context gives the same flags.
        mark_del_faces(bm, SPLIT_INPUT);
        for (k, v) in dupe.boundary_map {
            let key = if bm.eo_test(k, SPLIT_INPUT) { v } else { k };
            r.boundary_map.push((key, v));
        }
        delete_oflag_context(bm, SPLIT_INPUT, DEL_FACES);
        r
    })
}

/// The marking part of `BMO_mesh_delete_oflag_context(bm, oflag, DEL_FACES)`.
fn mark_del_faces(bm: &mut BMesh, fl: u16) {
    for f in bm.faces() {
        if bm.fo_test(f, fl) {
            for l in bm.face_loops(f) {
                let (v, e) = (bm.l[l].v, bm.l[l].e);
                bm.vo_enable(v, fl);
                bm.eo_enable(e, fl);
            }
        }
    }
    for f in bm.faces() {
        if !bm.fo_test(f, fl) {
            for l in bm.face_loops(f) {
                let (v, e) = (bm.l[l].v, bm.l[l].e);
                bm.vo_disable(v, fl);
                bm.eo_disable(e, fl);
            }
        }
    }
    for e in bm.edges() {
        if !bm.eo_test(e, fl) {
            let (a, b) = (bm.e[e].v1, bm.e[e].v2);
            bm.vo_disable(a, fl);
            bm.vo_disable(b, fl);
        }
    }
}

/// A map slot: a key that is inserted again replaces the value (GHash), in first insert order.
pub fn dedup_map(m: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut pos: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &(k, v) in m {
        match pos.get(&k) {
            Some(&i) => out[i].1 = v,
            None => {
                pos.insert(k, out.len());
                out.push((k, v));
            }
        }
    }
    out
}

fn out_geom(g: &[(char, u32)]) -> Value {
    Value::Array(g.iter().map(|&(k, s)| json!({ k.to_string(): s })).collect())
}

fn check_dest(args: &Value, op: &str) -> Result<(), String> {
    match args.get("dest") {
        None | Some(Value::Null) => Ok(()),
        Some(_) => Err(format!("{op}: 'dest' (an other BMesh) is not supported by hcsmith")),
    }
}

pub fn op_duplicate(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    check_dest(args, "duplicate")?;
    let geom = geom_slots(bm, args, "geom");
    let r = duplicate(bm, &geom, arg_bool(args, "use_edge_flip_from_face", false));
    Ok(json!({
        "geom_orig": out_geom(&r.geom_orig),
        "geom": out_geom(&r.geom),
        "vert_map": out_map("v", "v", &dedup_map(&r.vert_map)),
        "edge_map": out_map("e", "e", &dedup_map(&r.edge_map)),
        "face_map": out_map("f", "f", &dedup_map(&r.face_map)),
        "boundary_map": out_map("e", "e", &dedup_map(&r.boundary_map)),
        "isovert_map": out_map("v", "v", &dedup_map(&r.isovert_map)),
    }))
}

pub fn op_split(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    check_dest(args, "split")?;
    let geom = geom_slots(bm, args, "geom");
    let r = split(bm, &geom, arg_bool(args, "use_only_faces", false));
    Ok(json!({
        "geom": out_geom(&r.geom),
        "boundary_map": out_map("e", "e", &dedup_map(&r.boundary_map)),
        "isovert_map": out_map("v", "v", &dedup_map(&r.isovert_map)),
    }))
}
