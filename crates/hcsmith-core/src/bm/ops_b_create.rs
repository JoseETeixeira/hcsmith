//! contextual_create (bmo_create.cc), edgenet_prepare (bmo_edgenet.cc), edgeloop_fill
//! (bmo_fill_edgeloop.cc), and `BM_face_create_ngon_verts` / `BM_verts_sort_radial_plane`
//! (bmesh_construct.cc) with `BM_verts_calc_normal_from_cloud_ex` (bmesh_polygon.cc).

use super::ops_b_beautify::face_create_ngon_ex;
use super::ops_b_fill::edgenet_fill;
use super::ops_b_kernel::*;
use super::{arg_edges, geom_slots};
use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use crate::bm::{arg_bool, out_elems};
use serde_json::{json, Value};

// ---------------------------------------------------------------------- math

/// `normal_tri_v3`.
fn normal_tri_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3]) -> [f32; 3] {
    normalize_v3_len(cross3(sub3(v1, v2), sub3(v2, v3))).0
}

/// `normal_quad_v3`: (normal, length).
fn normal_quad_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], v4: [f32; 3]) -> ([f32; 3], f32) {
    let n1 = sub3(v1, v3);
    let n2 = sub3(v2, v4);
    normalize_v3_len(cross3(n1, n2))
}

/// `project_plane_normalized_v3_v3v3`.
fn project_plane_normalized(p: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let mul = dot3(p, n);
    madd3(p, n, -mul)
}

/// `angle_normalized_v3v3`.
fn angle_normalized_v3v3(v1: [f32; 3], v2: [f32; 3]) -> f32 {
    let safe_asinf = |x: f32| {
        if x <= -1.0 {
            -std::f32::consts::FRAC_PI_2
        } else if x >= 1.0 {
            std::f32::consts::FRAC_PI_2
        } else {
            x.asin()
        }
    };
    if dot3(v1, v2) >= 0.0 {
        return 2.0 * safe_asinf(len_v3v3(v1, v2) / 2.0);
    }
    let v2n = [-v2[0], -v2[1], -v2[2]];
    std::f32::consts::PI - 2.0 * safe_asinf(len_v3v3(v1, v2n) / 2.0)
}

/// `angle_signed_on_axis_v3v3_v3`.
fn angle_signed_on_axis_v3v3_v3(v1: [f32; 3], v2: [f32; 3], axis: [f32; 3]) -> f32 {
    let v1p = project_plane_normalized(v1, axis);
    let v2p = project_plane_normalized(v2, axis);
    // angle_v3v3: normalize both, then angle_normalized_v3v3.
    let mut angle = angle_normalized_v3v3(normalize_v3_len(v1p).0, normalize_v3_len(v2p).0);
    if dot3(cross3(v2p, v1p), axis) < 0.0 {
        angle = (std::f64::consts::PI * 2.0) as f32 - angle;
    }
    angle
}

/// `add_newell_cross_v3_v3v3`.
fn add_newell_cross(n: &mut [f32; 3], p: [f32; 3], c: [f32; 3]) {
    n[0] += (p[1] - c[1]) * (p[2] + c[2]);
    n[1] += (p[2] - c[2]) * (p[0] + c[0]);
    n[2] += (p[0] - c[0]) * (p[1] + c[1]);
}

fn len_squared(a: [f32; 3]) -> f32 {
    dot3(a, a)
}

/// `BM_verts_calc_normal_from_cloud_ex`: (normal, center, index_tangent). The C code compares
/// coordinate pointers; here the vertex slots are compared (the same thing).
fn verts_calc_normal_from_cloud(bm: &BMesh, varr: &[u32]) -> ([f32; 3], [f32; 3], usize) {
    let n = varr.len();
    let co = |i: usize| bm.v[varr[i]].co;
    let inv = 1.0f32 / n as f32;
    let mut center = [0f32; 3];
    for i in 0..n {
        center = madd3(center, co(i), inv);
    }
    let mut co_a_index = 0usize;
    let mut a: Option<usize> = None;
    {
        let mut dmax = -1.0f32;
        for i in 0..n {
            let d = len_squared(sub3(center, co(i)));
            if !(d <= dmax) {
                a = Some(i);
                co_a_index = i;
                dmax = d;
            }
        }
    }
    let a = a.unwrap();
    let va = varr[a];
    let dir_a = normalize_v3_len(sub3(co(a), center)).0;
    let mut b: Option<usize> = None;
    let mut dir_b = [0f32; 3];
    {
        let mut dmax = -1.0f32;
        for i in 0..n {
            if varr[i] == va {
                continue;
            }
            let t = project_plane_normalized(sub3(co(i), center), dir_a);
            let d = len_squared(t);
            if !(d <= dmax) {
                b = Some(i);
                dmax = d;
                dir_b = t;
            }
        }
    }
    let vb = b.map(|i| varr[i]).unwrap_or(NIL);
    let mut normal;
    if n <= 3 {
        normal = normal_tri_v3(center, co(a), co(b.unwrap()));
        return (normal, center, co_a_index);
    }
    dir_b = normalize_v3_len(dir_b).0;
    let mut a_opp: Option<usize> = None;
    let mut b_opp: Option<usize> = None;
    {
        let mut dot_a_min = f32::MAX;
        let mut dot_b_min = f32::MAX;
        for i in 0..n {
            let t = co(i);
            if varr[i] != va {
                let d = dot3(dir_a, t);
                if d < dot_a_min || a_opp.is_none() {
                    dot_a_min = d;
                    a_opp = Some(i);
                }
            }
            if varr[i] != vb {
                let d = dot3(dir_b, t);
                if d < dot_b_min || b_opp.is_none() {
                    dot_b_min = d;
                    b_opp = Some(i);
                }
            }
        }
    }
    let (nq, lq) = normal_quad_v3(co(a), co(b.unwrap()), co(a_opp.unwrap()), co(b_opp.unwrap()));
    normal = nq;
    if lq != 0.0 {
        let mut order: Vec<usize> = (0..n).collect();
        let angles: Vec<f32> = (0..n)
            .map(|i| {
                let ang = angle_signed_on_axis_v3v3_v3(dir_a, sub3(co(i), center), normal);
                if ang.is_finite() {
                    ang
                } else {
                    0.0
                }
            })
            .collect();
        std_sort(&mut order, &|x: &usize, y: &usize| angles[*x] > angles[*y]);
        let mut refine = [0f32; 3];
        let mut v_prev = co(order[n - 1]);
        for i in 0..n {
            let v_curr = co(order[i]);
            add_newell_cross(&mut refine, v_prev, v_curr);
            v_prev = v_curr;
        }
        let (rn, rl) = normalize_v3_len(refine);
        if rl != 0.0 {
            let mut dmax = -1.0f32;
            for i in 0..n {
                let t = project_plane_normalized(sub3(co(i), center), rn);
                let d = len_squared(t);
                if !(d <= dmax) {
                    co_a_index = i;
                    dmax = d;
                }
            }
            normal = rn;
        }
    }
    (normal, center, co_a_index)
}

/// `BM_verts_sort_radial_plane`.
pub fn verts_sort_radial_plane(bm: &BMesh, varr: &mut [u32]) {
    let (nor, cent, it) = verts_calc_normal_from_cloud(bm, varr);
    let far = bm.v[varr[it]].co;
    let mut vang: Vec<(f32, usize)> = (0..varr.len())
        .map(|i| (angle_signed_on_axis_v3v3_v3(sub3(far, cent), sub3(bm.v[varr[i]].co, cent), nor), i))
        .collect();
    std_sort(&mut vang, &|a: &(f32, usize), b: &(f32, usize)| a.0 < b.0);
    let map: Vec<u32> = varr.to_vec();
    for (i, &(_, k)) in vang.iter().enumerate() {
        varr[i] = map[k];
    }
}

// ---------------------------------------------------------------------- BM_face_create_ngon_verts

/// `BM_face_create_ngon_verts(bm, vert_arr, len, nullptr, create_flag, calc_winding, create_edges)`.
pub fn face_create_ngon_verts(bm: &mut BMesh, varr: &[u32], no_double: bool, calc_winding: bool, create_edges: bool) -> u32 {
    let len = varr.len();
    let mut edge_arr = Vec::with_capacity(len);
    let mut winding = [0u32; 2];
    let mut i_prev = len - 1;
    let v_winding = [varr[i_prev], varr[0]];
    for i in 0..len {
        let e = if create_edges {
            bm.edge_create(varr[i_prev], varr[i], None, true)
        } else {
            let e = bm.edge_exists(varr[i_prev], varr[i]);
            if e == NIL {
                return NIL;
            }
            e
        };
        edge_arr.push(e);
        if calc_winding {
            let l = bm.e[e].l;
            if l != NIL {
                // BM_edge_ordered_verts(e, &test_v2, &test_v1)
                let test_v2 = bm.l[l].v;
                winding[(varr[i_prev] == test_v2) as usize] += 1;
            }
        }
        i_prev = i;
    }
    if calc_winding {
        if winding[0] < winding[1] {
            winding = [1, 0];
        } else {
            winding = [0, 1];
        }
    } else {
        winding = [0, 1];
    }
    face_create_ngon_ex(bm, v_winding[winding[0] as usize], v_winding[winding[1] as usize], &edge_arr, None, no_double)
}

// ---------------------------------------------------------------------- edgenet_prepare

/// `bmo_edgenet_prepare_exec`: returns `edges.out` (the input edges and the new edges, mesh order).
pub fn edgenet_prepare(bm: &mut BMesh, edges: &[u32]) -> Vec<u32> {
    const EDGE_MARK: u16 = 1;
    const EDGE_VIS: u16 = 2;
    const ELE_NEW: u16 = 1;
    exec(bm, NORMALS_CALC, |bm| {
        for &e in edges {
            bm.eo_enable(e, EDGE_MARK);
        }
        let count_mark = |bm: &BMesh, v: u32| bm.vert_edges(v).into_iter().filter(|&e| bm.eo_test(e, EDGE_MARK)).count();
        for &e in edges {
            let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
            if count_mark(bm, v1) > 2 || count_mark(bm, v2) > 2 {
                return Vec::new();
            }
        }
        let edge_next = |bm: &BMesh, e: u32| -> u32 {
            for v in [bm.e[e].v1, bm.e[e].v2] {
                for e2 in bm.vert_edges(v) {
                    if bm.eo_test(e2, EDGE_MARK) && !bm.eo_test(e2, EDGE_VIS) && e2 != e {
                        return e2;
                    }
                }
            }
            NIL
        };
        let mut edges1: Vec<u32> = Vec::new();
        let mut edges2: Vec<u32> = Vec::new();
        let mut count = 0;
        loop {
            let mut start = NIL;
            for &e in edges {
                if !bm.eo_test(e, EDGE_VIS) && (count_mark(bm, bm.e[e].v1) == 1 || count_mark(bm, bm.e[e].v2) == 1) {
                    start = e;
                    break;
                }
            }
            if start == NIL {
                break;
            }
            let list = match count {
                0 => &mut edges1,
                1 => &mut edges2,
                _ => break,
            };
            let mut e = start;
            while e != NIL {
                bm.eo_enable(e, EDGE_VIS);
                list.push(e);
                e = edge_next(bm, e);
            }
            count += 1;
        }
        let share = |bm: &BMesh, a: u32, b: u32| {
            let (a1, a2) = (bm.e[a].v1, bm.e[a].v2);
            bm.vert_in_edge(b, a1) || bm.vert_in_edge(b, a2)
        };
        if edges1.len() > 2 && share(bm, edges1[0], *edges1.last().unwrap()) {
            if edges2.len() > 2 && share(bm, edges2[0], *edges2.last().unwrap()) {
                return Vec::new();
            }
            edges1 = std::mem::take(&mut edges2);
        }
        if edges2.len() > 2 && share(bm, edges2[0], *edges2.last().unwrap()) {
            edges2.clear();
        }
        let ends = |bm: &BMesh, l: &[u32]| -> (u32, u32) {
            if l.len() == 1 {
                return (bm.e[l[0]].v1, bm.e[l[0]].v2);
            }
            let first = if bm.vert_in_edge(l[1], bm.e[l[0]].v1) { bm.e[l[0]].v2 } else { bm.e[l[0]].v1 };
            let i = l.len() - 1;
            let last = if bm.vert_in_edge(l[i - 1], bm.e[l[i]].v1) { bm.e[l[i]].v2 } else { bm.e[l[i]].v1 };
            (first, last)
        };
        if !edges1.is_empty() && !edges2.is_empty() {
            let (v1, v2) = ends(bm, &edges1);
            let (mut v3, mut v4) = ends(bm, &edges2);
            let c = |v: u32| bm.v[v].co;
            let d1 = normal_tri_v3(c(v1), c(v2), c(v4));
            let d2 = normal_tri_v3(c(v1), c(v4), c(v3));
            let dot_24 = dot3(d1, d2);
            let d1 = normal_tri_v3(c(v1), c(v2), c(v3));
            let d2 = normal_tri_v3(c(v1), c(v3), c(v4));
            let dot_13 = dot3(d1, d2);
            if dot_24 < dot_13 {
                std::mem::swap(&mut v3, &mut v4);
            }
            let e = bm.edge_create(v1, v3, None, true);
            bm.eo_enable(e, ELE_NEW);
            let e = bm.edge_create(v2, v4, None, true);
            bm.eo_enable(e, ELE_NEW);
        } else if !edges1.is_empty() && edges1.len() > 1 {
            let (v1, v2) = ends(bm, &edges1);
            let e = bm.edge_create(v1, v2, None, true);
            bm.eo_enable(e, ELE_NEW);
        }
        bm.edges().into_iter().filter(|&e| bm.eo_test(e, ELE_NEW)).collect()
    })
}

pub fn op_edgenet_prepare(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    let out = edgenet_prepare(bm, &edges);
    Ok(json!({ "edges": out_elems("e", &out) }))
}

// ---------------------------------------------------------------------- edgeloop_fill

/// `bmo_edgeloop_fill_exec`: returns `faces.out`.
pub fn edgeloop_fill(bm: &mut BMesh, edges: &[u32], mat_nr: i32, use_smooth: bool) -> Vec<u32> {
    const VERT_USED: u16 = 1;
    const EDGE_MARK: u16 = 2;
    const ELE_OUT: u16 = 4;
    exec(bm, NORMALS_CALC, |bm| {
        let tote = edges.len();
        let totv = tote;
        let mut verts: Vec<u32> = Vec::with_capacity(totv);
        for &e in edges {
            bm.eo_enable(e, EDGE_MARK);
            for v in [bm.e[e].v1, bm.e[e].v2] {
                if !bm.vo_test(v, VERT_USED) {
                    if verts.len() == tote {
                        return Vec::new();
                    }
                    bm.vo_enable(v, VERT_USED);
                    verts.push(v);
                }
            }
        }
        if verts.len() != tote {
            return Vec::new();
        }
        for &v in &verts {
            if bm.vert_edges(v).into_iter().filter(|&e| bm.eo_test(e, EDGE_MARK)).count() != 2 {
                return Vec::new();
            }
        }
        let mut e_prev = NIL;
        let mut e_next = NIL;
        let mut totv_used = 0;
        while totv_used < totv {
            let mut v = NIL;
            for &vi in &verts {
                v = vi;
                if bm.vo_test(vi, VERT_USED) {
                    break;
                }
            }
            let mut f_verts: Vec<u32> = Vec::new();
            loop {
                for e in bm.vert_edges(v) {
                    if bm.eo_test(e, EDGE_MARK) && e != e_prev {
                        e_next = e;
                        break;
                    }
                }
                f_verts.push(v);
                bm.vo_disable(v, VERT_USED);
                totv_used += 1;
                v = bm.edge_other_vert(e_next, v);
                e_prev = e_next;
                if v == f_verts[0] {
                    break;
                }
            }
            if bm.face_exists(&f_verts) == NIL {
                let f = face_create_ngon_verts(bm, &f_verts, false, true, false);
                bm.fo_enable(f, ELE_OUT);
                bm.f[f].mat_nr = mat_nr as _;
                if use_smooth {
                    bm.f[f].hflag |= SMOOTH;
                }
            }
        }
        bm.faces().into_iter().filter(|&f| bm.fo_test(f, ELE_OUT)).collect()
    })
}

fn arg_mat_nr(args: &Value) -> i32 {
    args.get("mat_nr").and_then(Value::as_i64).unwrap_or(0) as i32
}

pub fn op_edgeloop_fill(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    let f = edgeloop_fill(bm, &edges, arg_mat_nr(args), arg_bool(args, "use_smooth", false));
    Ok(json!({ "faces": out_elems("f", &f) }))
}

// ---------------------------------------------------------------------- contextual_create

/// `bmo_contextual_create_exec`: (`faces.out`, `edges.out`).
///
/// A `geom` with faces needs `dissolve_faces` (lane M2-A) in the op table; without it the op
/// gives an error before any change.
pub fn contextual_create(bm: &mut BMesh, geom: &[(char, u32)], mat_nr: i32, use_smooth: bool) -> Result<(Vec<u32>, Vec<u32>), String> {
    const ELE_NEW: u16 = 1;
    const ELE_OUT: u16 = 2;
    if geom.iter().any(|&(k, _)| k == 'f') && !has_op("dissolve_faces") {
        return Err("contextual_create: faces in geom need dissolve_faces, which this hcsmith build does not have".into());
    }
    Ok(exec(bm, NORMALS_CALC, |bm| {
        let (mut totv, mut tote, mut totf) = (0usize, 0usize, 0usize);
        for &(k, s) in geom {
            match k {
                'v' => {
                    bm.vo_enable(s, ELE_NEW);
                    totv += 1;
                }
                'e' => {
                    bm.eo_enable(s, ELE_NEW);
                    tote += 1;
                }
                _ => {
                    bm.fo_enable(s, ELE_NEW);
                    totf += 1;
                }
            }
        }
        let geom_verts: Vec<u32> = geom.iter().filter(|g| g.0 == 'v').map(|g| g.1).collect();
        if totv == 2 && tote == 0 && totf == 0 {
            let e = bm.edge_create(geom_verts[0], geom_verts[1], None, true);
            bm.eo_enable(e, ELE_OUT);
            let eo: Vec<u32> = bm.edges().into_iter().filter(|&e| bm.eo_test(e, ELE_OUT)).collect();
            return (Vec::new(), eo);
        }
        if totf == 0 && totv >= 4 && totv == tote + 2 {
            let (mut v_free, mut v_a, mut v_b) = (NIL, NIL, NIL);
            let mut ok = true;
            for &v in &geom_verts {
                let n = bm.vert_edges(v).into_iter().filter(|&e| bm.eo_test(e, ELE_NEW)).count();
                match n {
                    0 => {
                        if v_free == NIL {
                            v_free = v;
                        } else {
                            ok = false;
                        }
                    }
                    1 => {
                        if v_a == NIL {
                            v_a = v;
                        } else if v_b == NIL {
                            v_b = v;
                        } else {
                            ok = false;
                        }
                    }
                    2 => {}
                    _ => ok = false,
                }
                if !ok {
                    break;
                }
            }
            if ok && v_free != NIL && v_a != NIL && v_b != NIL {
                let e = bm.edge_create(v_free, v_a, None, true);
                bm.eo_enable(e, ELE_NEW);
                let e = bm.edge_create(v_free, v_b, None, true);
                bm.eo_enable(e, ELE_NEW);
                tote += 2;
            }
        }
        let flagged_edges = |bm: &BMesh| -> Vec<u32> { bm.edges().into_iter().filter(|&e| bm.eo_test(e, ELE_NEW)).collect() };
        if tote != 0 {
            let input = flagged_edges(bm);
            let out = edgenet_prepare(bm, &input);
            for e in out {
                bm.eo_enable(e, ELE_NEW);
            }
            let input = flagged_edges(bm);
            let faces = edgenet_fill(bm, &input, mat_nr, use_smooth);
            if !faces.is_empty() {
                return (faces, Vec::new());
            }
        }
        if totf != 0 {
            let faces: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.fo_test(f, ELE_NEW)).collect();
            let region = call_dissolve_faces(bm, &faces);
            if !region.is_empty() {
                return (region, Vec::new());
            }
        }
        if tote > 2 {
            let input = flagged_edges(bm);
            let faces = edgeloop_fill(bm, &input, mat_nr, use_smooth);
            if !faces.is_empty() {
                return (faces, Vec::new());
            }
        }
        if totv > 2 {
            let mut varr = geom_verts.clone();
            verts_sort_radial_plane(bm, &mut varr);
            let f = face_create_ngon_verts(bm, &varr, true, true, true);
            if f != NIL {
                bm.fo_enable(f, ELE_OUT);
                bm.f[f].mat_nr = mat_nr as _;
                if use_smooth {
                    bm.f[f].hflag |= SMOOTH;
                }
                face_copy_shared(bm, f, &|_, _| true);
                let fo: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.fo_test(f, ELE_OUT)).collect();
                return (fo, Vec::new());
            }
        }
        (Vec::new(), Vec::new())
    }))
}

pub fn op_contextual_create(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let geom = geom_slots(bm, args, "geom");
    let (f, e) = contextual_create(bm, &geom, arg_mat_nr(args), arg_bool(args, "use_smooth", false))?;
    Ok(json!({ "faces": out_elems("f", &f), "edges": out_elems("e", &e) }))
}
