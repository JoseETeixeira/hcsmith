//! More primitive ops of lane M2-B (bmo_primitive.cc): create_grid, create_uvsphere,
//! create_icosphere, create_monkey, create_circle, create_cone.
//!
//! create_circle and create_cone with `cap_ends` and not `cap_tris` call `dissolve_faces` (lane
//! M2-A) through the op table; without it they give an error before any change. Not ported (an
//! error before any change): `BM_edge_collapse` (create_cone with a zero radius).
//! create_icosphere with `subdivisions` > 1 uses subdivide_edges with `use_sphere`.

use super::ops_b_extrude::extrude_edge_only;
use super::ops_b_prim::uv_layer;
use super::ops_b_subd::{subdivide_edges, Corner, Smooth};
use super::ops_b_prim_tables::*;
use super::ops_b_xform::{invert_m4, rotate, unit_m4, M4};
use super::{arg_mat4, mul_m4_v3, mul_mat3_m4_v3};
use super::ops_b_kernel::*;
use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, remove_doubles, NORMALS_CALC};
use crate::bm::{arg_bool, arg_f32, out_elems};
use serde_json::{json, Value};

const VERT_MARK: u16 = 1;
const EDGE_ORIG: u16 = 1;
const EDGE_MARK: u16 = 2;
const FACE_MARK: u16 = 1;
const FACE_NEW: u16 = 2;

fn set_uv(bm: &mut BMesh, layer: usize, l: u32, uv: [f32; 2]) {
    bm.ldata.layers[layer].set(l, &[uv[0].to_bits(), uv[1].to_bits()]);
}

fn get_uv(bm: &BMesh, layer: usize, l: u32) -> [f32; 2] {
    let d = bm.ldata.layers[layer].get(l);
    [f32::from_bits(d[0]), f32::from_bits(d[1])]
}

fn marked_verts(bm: &BMesh) -> Vec<u32> {
    bm.verts().into_iter().filter(|&v| bm.vo_test(v, VERT_MARK)).collect()
}

fn arg_int(args: &Value, key: &str) -> i32 {
    args.get(key).and_then(Value::as_i64).unwrap_or(0) as i32
}

/// `sin_cos_from_fraction(numerator, denominator)`: (sin, cos).
pub fn sin_cos_from_fraction(numerator: i32, denominator: i32) -> (f32, f32) {
    let mut numerator = numerator * 8;
    let octant = numerator / denominator;
    let denominator = denominator * 8;
    let mut cos_sign = 1.0f32;
    let mut swap = false;
    match octant {
        0 => {}
        1 | 2 => {
            numerator = (denominator / 4) - numerator;
            swap = true;
        }
        3 | 4 => {
            numerator = (denominator / 2) - numerator;
            cos_sign = -1.0;
        }
        5 | 6 => {
            numerator -= denominator * 3 / 4;
            swap = true;
            cos_sign = -1.0;
        }
        _ => numerator -= denominator,
    }
    let angle = (2.0 * std::f64::consts::PI) as f32 * (numerator as f32 / denominator as f32);
    // With the swap, r_sin and r_cos change places: the sin goes to *r_cos.
    let s = angle.sin();
    let c = angle.cos() * cos_sign;
    if swap {
        (c, s)
    } else {
        (s, c)
    }
}

/// `axis_angle_to_mat3` for a unit axis.
fn axis_angle_to_mat3(axis: [f32; 3], angle: f32) -> [[f32; 3]; 3] {
    let (n, l) = normalize_v3_len(axis);
    if l == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (s, c) = (angle.sin(), angle.cos());
    let ico = 1.0 - c;
    let nsi = [n[0] * s, n[1] * s, n[2] * s];
    let n00 = (n[0] * n[0]) * ico;
    let n01 = (n[0] * n[1]) * ico;
    let n11 = (n[1] * n[1]) * ico;
    let n02 = (n[0] * n[2]) * ico;
    let n12 = (n[1] * n[2]) * ico;
    let n22 = (n[2] * n[2]) * ico;
    [[n00 + c, n01 + nsi[2], n02 - nsi[1]], [n01 - nsi[2], n11 + c, n12 + nsi[0]], [n02 + nsi[1], n12 - nsi[0], n22 + c]]
}

/// `copy_m4_m3` into a unit matrix.
fn m4_from_m3(m: &[[f32; 3]; 3]) -> M4 {
    let mut r = unit_m4();
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = m[i][j];
        }
    }
    r
}

/// `mul_v3_m3v3`.
fn mul_m3_v3(m: &[[f32; 3]; 3], a: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * a[0] + m[1][0] * a[1] + m[2][0] * a[2],
        m[0][1] * a[0] + m[1][1] * a[1] + m[2][1] * a[2],
        m[0][2] * a[0] + m[1][2] * a[1] + m[2][2] * a[2],
    ]
}

/// `BMO_op_callf(bm, op->flag, "dissolve_faces faces=%ff", FACE_NEW)` (no call when no face has
/// the flag: the op does nothing with an empty buffer).
fn dissolve_new(bm: &mut BMesh) {
    let faces: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.fo_test(f, FACE_NEW)).collect();
    if !faces.is_empty() {
        call_dissolve_faces(bm, &faces);
    }
}

fn apply_mat_marked(bm: &mut BMesh, mat: &M4) {
    for v in bm.verts() {
        if bm.vo_test(v, VERT_MARK) {
            bm.v[v].co = mul_m4_v3(mat, bm.v[v].co);
        }
    }
}

// ---------------------------------------------------------------------- grid

/// `BM_mesh_calc_uvs_grid`.
fn calc_uvs_grid(bm: &mut BMesh, xs: u32, ys: u32, oflag: u16, layer: usize) {
    let dx = 1.0f32 / xs as f32;
    let dy = 1.0f32 / ys as f32;
    let mut face_index = 0u32;
    for f in bm.faces() {
        if !bm.fo_test(f, oflag) {
            continue;
        }
        let ix = face_index % xs;
        let iy = face_index / xs;
        for (i, l) in bm.face_loops(f).into_iter().enumerate() {
            let uv = match i {
                0 => [ix as f32 * dx, iy as f32 * dy],
                1 => [(ix + 1) as f32 * dx, iy as f32 * dy],
                2 => [(ix + 1) as f32 * dx, (iy + 1) as f32 * dy],
                3 => [ix as f32 * dx, (iy + 1) as f32 * dy],
                _ => continue,
            };
            set_uv(bm, layer, l, uv);
        }
        face_index += 1;
    }
}

/// `bmo_create_grid_exec`: returns `verts.out` (the creation order).
pub fn create_grid(bm: &mut BMesh, x_segments: i32, y_segments: i32, size: f32, mat: &M4, calc_uvs: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        let xtot = x_segments.max(1) as u32;
        let ytot = y_segments.max(1) as u32;
        let xinv2 = 2.0f32 / xtot as f32;
        let yinv2 = 2.0f32 / ytot as f32;
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && calc_uvs;
        let mut varr = Vec::with_capacity(((xtot + 1) * (ytot + 1)) as usize);
        for y in 0..=ytot {
            let vy = ((y as f32 * yinv2) - 1.0) * size;
            for x in 0..=xtot {
                let vx = ((x as f32 * xinv2) - 1.0) * size;
                let v = bm.vert_create(mul_m4_v3(mat, [vx, vy, 0.0]), None, false);
                bm.vo_enable(v, VERT_MARK);
                varr.push(v);
            }
        }
        let xy = |x: u32, y: u32| varr[(x + y * (xtot + 1)) as usize];
        for y in 1..=ytot {
            for x in 1..=xtot {
                let q = [xy(x - 1, y - 1), xy(x, y - 1), xy(x, y), xy(x - 1, y)];
                let f = bm.face_create_verts(&q, None, false, true);
                if calc_uvs {
                    bm.fo_enable(f, FACE_MARK);
                }
            }
        }
        if calc_uvs {
            calc_uvs_grid(bm, xtot, ytot, FACE_MARK, uv.unwrap());
        }
        varr
    })
}

pub fn op_create_grid(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let v = create_grid(bm, arg_int(args, "x_segments"), arg_int(args, "y_segments"), arg_f32(args, "size", 0.0), &arg_mat4(args, "matrix"), arg_bool(args, "calc_uvs", false));
    Ok(json!({ "verts": out_elems("v", &v) }))
}

// ---------------------------------------------------------------------- uvsphere

fn safe_acosf(x: f32) -> f32 {
    if x <= -1.0 {
        std::f32::consts::PI
    } else if x >= 1.0 {
        0.0
    } else {
        x.acos()
    }
}

/// `bm_mesh_calc_uvs_sphere_face`.
fn calc_uvs_sphere_face(bm: &mut BMesh, f: u32, layer: usize) {
    let loops = bm.face_loops(f);
    let n = loops.len();
    let (mut avgx, mut avgy) = (0.0f32, 0.0f32);
    for &l in &loops {
        if n == 3 {
            let co = bm.v[bm.l[l].v].co;
            avgx += co[0];
            avgy += co[1];
        }
    }
    avgx /= 3.0;
    avgy /= 3.0;
    let pi = std::f32::consts::PI;
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(n);
    for &l in &loops {
        let co = bm.v[bm.l[l].v].co;
        let (x, y, z) = (co[0], co[1], co[2]);
        let len = len3(co);
        let mut theta = if n == 3 && x.abs() < 0.0001 && y.abs() < 0.0001 { avgy.atan2(avgx) } else { y.atan2(x) };
        if (theta - pi).abs() < 0.0001 {
            theta = -pi;
        }
        let phi = safe_acosf(z / len);
        uvs.push([0.5 + theta / (pi * 2.0), 1.0 - phi / pi]);
    }
    let mut imax = 0;
    for i in 1..n {
        if uvs[i][0] > uvs[imax][0] {
            imax = i;
        }
    }
    for i in 0..n {
        if i != imax {
            let dx = uvs[imax][0] - uvs[i][0];
            if dx > 0.5 {
                uvs[i][0] += 1.0;
            }
        }
    }
    for (i, &l) in loops.iter().enumerate() {
        set_uv(bm, layer, l, uvs[i]);
    }
}

/// `BM_mesh_calc_uvs_sphere`.
fn calc_uvs_sphere(bm: &mut BMesh, oflag: u16, layer: usize) {
    for f in bm.faces() {
        if bm.fo_test(f, oflag) {
            calc_uvs_sphere_face(bm, f, layer);
        }
    }
    let mut minx = 1.0f32;
    for f in bm.faces() {
        if bm.fo_test(f, oflag) {
            for l in bm.face_loops(f) {
                minx = minx.min(get_uv(bm, layer, l)[0]);
            }
        }
    }
    for f in bm.faces() {
        if bm.fo_test(f, oflag) {
            for l in bm.face_loops(f) {
                let mut uv = get_uv(bm, layer, l);
                uv[0] -= minx;
                set_uv(bm, layer, l, uv);
            }
        }
    }
}

/// `bmo_create_uvsphere_exec`: returns `verts.out`.
pub fn create_uvsphere(bm: &mut BMesh, u_segments: i32, v_segments: i32, radius: f32, mat: &M4, calc_uvs: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        let seg = u_segments.max(1);
        let tot = v_segments.max(1);
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && calc_uvs;
        let phid = std::f32::consts::PI / tot as f32;
        let mut vec = [0f32; 3];
        let mut prev = NIL;
        for a in 0..=tot {
            let (s, c) = sin_cos_from_fraction(a, 2 * tot);
            vec = [0.0, radius * s, radius * c];
            let eve = bm.vert_create(vec, None, false);
            bm.vo_enable(eve, VERT_MARK);
            if a != 0 {
                let e = bm.edge_create(prev, eve, None, false);
                bm.eo_enable(e, EDGE_ORIG);
            }
            prev = eve;
        }
        let cmat = axis_angle_to_mat3([0.0, 0.0, 1.0], (-(std::f64::consts::PI * 2.0) / seg as f64) as f32);
        let cmat4 = m4_from_m3(&cmat);
        let space = unit_m4();
        let mut prev_out: Vec<(char, u32)> = Vec::new();
        for a in 0..seg {
            let edges: Vec<u32> = if a != 0 {
                prev_out.iter().filter(|g| g.0 == 'e').map(|g| g.1).collect()
            } else {
                bm.edges().into_iter().filter(|&e| bm.eo_test(e, EDGE_ORIG)).collect()
            };
            let out = extrude_edge_only(bm, &edges, false);
            let verts: Vec<u32> = out.iter().filter(|g| g.0 == 'v').map(|g| g.1).collect();
            for &v in &verts {
                bm.vo_enable(v, VERT_MARK);
            }
            rotate(bm, &verts, vec, &cmat4, &space, false);
            prev_out = out;
        }
        {
            let len = 2.0 * radius * (phid / 2.0).sin();
            let v1 = [radius * phid.sin(), 0.0, radius * phid.cos()];
            let v2 = mul_m3_v3(&cmat, v1);
            let len2 = len_v3v3(v1, v2);
            let verts = marked_verts(bm);
            remove_doubles(bm, &verts, len.min(len2) / 3.0, false);
        }
        if calc_uvs {
            for f in bm.faces() {
                if bm.face_loops(f).into_iter().all(|l| bm.vo_test(bm.l[l].v, VERT_MARK)) {
                    bm.fo_enable(f, FACE_MARK);
                }
            }
            calc_uvs_sphere(bm, FACE_MARK, uv.unwrap());
        }
        apply_mat_marked(bm, mat);
        marked_verts(bm)
    })
}

pub fn op_create_uvsphere(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let v = create_uvsphere(bm, arg_int(args, "u_segments"), arg_int(args, "v_segments"), arg_f32(args, "radius", 0.0), &arg_mat4(args, "matrix"), arg_bool(args, "calc_uvs", false));
    Ok(json!({ "verts": out_elems("v", &v) }))
}

// ---------------------------------------------------------------------- icosphere

/// `bmo_create_icosphere_exec`: returns `verts.out`.
pub fn create_icosphere(bm: &mut BMesh, subdivisions: i32, radius: f32, mat: &M4, calc_uvs: bool) -> Result<Vec<u32>, String> {
    if subdivisions > 31 {
        // Blender computes `1 << (subdivisions - 1)` in an int: above 31 the result is undefined.
        return Err("create_icosphere: subdivisions > 31 is not supported".into());
    }
    Ok(exec(bm, NORMALS_CALC, |bm| {
        let rad_div = radius / 200.0;
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && calc_uvs;
        let mut eva = [NIL; 12];
        for a in 0..12 {
            let c = ICOVERT[a];
            eva[a] = bm.vert_create([rad_div * c[0], rad_div * c[1], rad_div * c[2]], None, false);
            bm.vo_enable(eva[a], VERT_MARK);
        }
        let mut uvi = 0;
        for a in 0..20 {
            let t = ICOFACE[a];
            let f = bm.face_create_verts(&[eva[t[0]], eva[t[1]], eva[t[2]]], None, false, true);
            for l in bm.face_loops(f) {
                let e = bm.l[l].e;
                bm.eo_enable(e, EDGE_MARK);
            }
            if calc_uvs {
                for l in bm.face_loops(f) {
                    set_uv(bm, uv.unwrap(), l, ICOUVS[uvi]);
                    uvi += 1;
                }
            }
        }
        if subdivisions > 1 {
            let edges: Vec<u32> = bm.edges().into_iter().filter(|&e| bm.eo_test(e, EDGE_MARK)).collect();
            let sm = Smooth { smooth: radius, smooth_falloff: 0, use_smooth_even: false, use_sphere: true };
            let cuts = ((1i64 << (subdivisions - 1)) - 1) as usize;
            let r = subdivide_edges(bm, &edges, cuts, Corner::StraightCut, false, true, false, Default::default(), sm);
            for &(k, s) in &r.geom {
                match k {
                    'v' => bm.vo_enable(s, VERT_MARK),
                    'e' => bm.eo_enable(s, EDGE_MARK),
                    _ => {}
                }
            }
        }
        apply_mat_marked(bm, mat);
        marked_verts(bm)
    }))
}

pub fn op_create_icosphere(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let v = create_icosphere(bm, arg_int(args, "subdivisions"), arg_f32(args, "radius", 0.0), &arg_mat4(args, "matrix"), arg_bool(args, "calc_uvs", false))?;
    Ok(json!({ "verts": out_elems("v", &v) }))
}

// ---------------------------------------------------------------------- monkey

/// `bmo_create_monkey_exec`: returns `verts.out`.
pub fn create_monkey(bm: &mut BMesh, mat: &M4, calc_uvs: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        const NV: usize = 271;
        const NF: usize = 250;
        const O: i32 = 4;
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && calc_uvs;
        let mut tv = vec![NIL; NV * 2];
        for i in 0..NV {
            let m = MONKEYV[i];
            let mut v = [((m[0] as i32 + 127) as f64 / 128.0) as f32, (m[2] as f64 / -128.0) as f32, (m[1] as f64 / 128.0) as f32];
            tv[i] = bm.vert_create(v, None, false);
            bm.vo_enable(tv[i], VERT_MARK);
            v[0] = -v[0];
            if v[0].abs() < 0.001 {
                tv[NV + i] = tv[i];
            } else {
                let eve = bm.vert_create(v, None, false);
                bm.v[eve].co = mul_m4_v3(mat, bm.v[eve].co);
                tv[NV + i] = eve;
            }
            bm.vo_enable(tv[NV + i], VERT_MARK);
            bm.v[tv[i]].co = mul_m4_v3(mat, bm.v[tv[i]].co);
        }
        let mut uvi = 0;
        for i in 0..NF {
            let f4 = MONKEYF[i];
            let idx = |k: usize| (f4[k] as i32 + i as i32 - O) as usize;
            let quad = f4[3] != f4[2];
            let mut va = vec![tv[idx(0)], tv[idx(1)], tv[idx(2)]];
            if quad {
                va.push(tv[idx(3)]);
            }
            let fa = bm.face_create_verts(&va, None, false, true);
            let mut vb = vec![tv[NV + idx(2)], tv[NV + idx(1)], tv[NV + idx(0)]];
            if quad {
                vb.push(tv[NV + idx(3)]);
            }
            let fb = bm.face_create_verts(&vb, None, false, true);
            if calc_uvs {
                for f in [fa, fb] {
                    for l in bm.face_loops(f) {
                        set_uv(bm, uv.unwrap(), l, [MONKEYUVS[uvi * 2], MONKEYUVS[uvi * 2 + 1]]);
                        uvi += 1;
                    }
                }
            }
        }
        marked_verts(bm)
    })
}

pub fn op_create_monkey(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let v = create_monkey(bm, &arg_mat4(args, "matrix"), arg_bool(args, "calc_uvs", false));
    Ok(json!({ "verts": out_elems("v", &v) }))
}

// ---------------------------------------------------------------------- circle

/// `BM_mesh_calc_uvs_circle`.
fn calc_uvs_circle(bm: &mut BMesh, mat: &M4, radius: f32, oflag: u16, layer: usize) {
    let uv_scale = 0.5f32 / radius;
    let uv_center = 0.5f32;
    let inv = invert_m4(mat);
    for f in bm.faces() {
        if !bm.fo_test(f, oflag) {
            continue;
        }
        for l in bm.face_loops(f) {
            let c = mul_m4_v3(&inv, bm.v[bm.l[l].v].co);
            set_uv(bm, layer, l, [uv_center + uv_scale * c[0], uv_center + uv_scale * c[1]]);
        }
    }
}

/// `bmo_create_circle_exec`: returns `verts.out`.
pub fn create_circle(bm: &mut BMesh, segs: i32, radius: f32, cap_ends: bool, cap_tris: bool, mat: &M4, calc_uvs: bool) -> Result<Vec<u32>, String> {
    if segs != 0 && cap_ends && !cap_tris && !has_op("dissolve_faces") {
        return Err("create_circle: cap_ends without cap_tris needs dissolve_faces, which this hcsmith build does not have".into());
    }
    Ok(exec(bm, NORMALS_CALC, |bm| {
        if segs == 0 {
            return Vec::new();
        }
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && calc_uvs;
        let mut cent1 = NIL;
        if cap_ends {
            cent1 = bm.vert_create(mul_m4_v3(mat, [0.0; 3]), None, false);
            bm.vo_enable(cent1, VERT_MARK);
        }
        let (mut lastv1, mut firstv1, mut v1) = (NIL, NIL, NIL);
        let mut a = 0;
        while a < segs {
            let (s, c) = sin_cos_from_fraction(a, segs);
            let vec = mul_m4_v3(mat, [s * -radius, c * radius, 0.0]);
            v1 = bm.vert_create(vec, None, false);
            bm.vo_enable(v1, VERT_MARK);
            if lastv1 != NIL {
                bm.edge_create(v1, lastv1, None, false);
            }
            if a != 0 && cap_ends {
                let f = bm.face_create_verts(&[cent1, lastv1, v1], None, false, true);
                bm.fo_enable(f, FACE_NEW);
            }
            if firstv1 == NIL {
                firstv1 = v1;
            }
            lastv1 = v1;
            a += 1;
        }
        if a == 0 {
            // A negative segment count: the C code returns before it fills verts.out.
            return Vec::new();
        }
        bm.edge_create(firstv1, lastv1, None, false);
        if cap_ends {
            let f = bm.face_create_verts(&[cent1, v1, firstv1], None, false, true);
            bm.fo_enable(f, FACE_NEW);
            if calc_uvs {
                calc_uvs_circle(bm, mat, radius, FACE_NEW, uv.unwrap());
            }
        }
        if !cap_tris {
            dissolve_new(bm);
        }
        marked_verts(bm)
    }))
}

pub fn op_create_circle(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let v = create_circle(
        bm,
        arg_int(args, "segments"),
        arg_f32(args, "radius", 0.0),
        arg_bool(args, "cap_ends", false),
        arg_bool(args, "cap_tris", false),
        &arg_mat4(args, "matrix"),
        arg_bool(args, "calc_uvs", false),
    )?;
    Ok(json!({ "verts": out_elems("v", &v) }))
}

// ---------------------------------------------------------------------- cone

/// `BM_mesh_calc_uvs_cone`.
#[allow(clippy::too_many_arguments)]
fn calc_uvs_cone(bm: &mut BMesh, mat: &M4, radius_top: f32, radius_bottom: f32, segments: i32, cap_ends: bool, oflag: u16, layer: usize) {
    let uv_width = 1.0f32 / segments as f32;
    let uv_height = if cap_ends { 0.5f32 } else { 1.0 };
    let uv_center_y = if cap_ends { 0.25f32 } else { 0.5 };
    let uv_center_x_top = if cap_ends { 0.25f32 } else { 0.5 };
    let uv_center_x_bottom = if cap_ends { 0.75f32 } else { 0.5 };
    let uv_radius = if cap_ends { 0.24f32 } else { 0.5 };
    let uv_scale_top = if radius_top != 0.0 {
        uv_radius / radius_top
    } else if radius_bottom != 0.0 {
        uv_radius / radius_bottom
    } else {
        uv_radius
    };
    let uv_scale_bottom = if radius_bottom != 0.0 { uv_radius / radius_bottom } else { uv_scale_top };
    let local_up = normalize_v3_len(mul_mat3_m4_v3(mat, [0.0, 0.0, 1.0])).0;
    let inv = invert_m4(mat);
    let mut x = 1.0f32;
    let mut y = 1.0f32 - uv_height;
    for f in bm.faces() {
        if !bm.fo_test(f, oflag) {
            continue;
        }
        let loops = bm.face_loops(f);
        if loops.len() == 4 && radius_top != 0.0 && radius_bottom != 0.0 {
            for (i, &l) in loops.iter().enumerate() {
                match i {
                    1 => y += uv_height,
                    2 => x -= uv_width,
                    3 => y -= uv_height,
                    _ => {}
                }
                set_uv(bm, layer, l, [x, y]);
            }
        } else {
            bm.face_normal_update(f);
            let no = bm.f[f].no;
            for &l in &loops {
                let c = mul_m4_v3(&inv, bm.v[bm.l[l].v].co);
                let uvv = if dot3(no, local_up) > 0.0 {
                    [uv_center_x_top + c[0] * uv_scale_top, uv_center_y + c[1] * uv_scale_top]
                } else {
                    [uv_center_x_bottom + c[0] * uv_scale_bottom, uv_center_y + c[1] * uv_scale_bottom]
                };
                set_uv(bm, layer, l, uvv);
            }
        }
    }
}

pub struct ConeArgs {
    pub segments: i32,
    pub radius1: f32,
    pub radius2: f32,
    pub depth: f32,
    pub cap_ends: bool,
    pub cap_tris: bool,
    pub calc_uvs: bool,
}

/// `bmo_create_cone_exec`: returns `verts.out`.
pub fn create_cone(bm: &mut BMesh, a: &ConeArgs, mat: &M4) -> Result<Vec<u32>, String> {
    let segs = a.segments;
    if segs != 0 && a.cap_ends && !a.cap_tris && !has_op("dissolve_faces") {
        return Err("create_cone: cap_ends without cap_tris needs dissolve_faces, which this hcsmith build does not have".into());
    }
    if segs < 0 {
        return Err("create_cone: segments must not be negative".into());
    }
    if segs != 0 && (a.radius1 == 0.0 || a.radius2 == 0.0) {
        return Err("create_cone: a zero radius needs BM_edge_collapse, which hcsmith does not have yet".into());
    }
    Ok(exec(bm, NORMALS_CALC, |bm| {
        if segs == 0 {
            return Vec::new();
        }
        let depth_half = 0.5 * a.depth;
        let uv = uv_layer(bm);
        let calc_uvs = uv.is_some() && a.calc_uvs;
        let (mut cent1, mut cent2) = (NIL, NIL);
        if a.cap_ends {
            cent1 = bm.vert_create(mul_m4_v3(mat, [0.0, 0.0, -depth_half]), None, false);
            cent2 = bm.vert_create(mul_m4_v3(mat, [0.0, 0.0, depth_half]), None, false);
            bm.vo_enable(cent1, VERT_MARK);
            bm.vo_enable(cent2, VERT_MARK);
        }
        let (mut lastv1, mut lastv2, mut firstv1, mut firstv2, mut v1, mut v2) = (NIL, NIL, NIL, NIL, NIL, NIL);
        let mark = |bm: &mut BMesh, f: u32, new: bool| {
            if calc_uvs {
                bm.fo_enable(f, FACE_MARK);
            }
            if new {
                bm.fo_enable(f, FACE_NEW);
            }
        };
        for i in 0..segs {
            let (s, c) = sin_cos_from_fraction(i, segs);
            v1 = bm.vert_create(mul_m4_v3(mat, [a.radius1 * s, a.radius1 * c, -depth_half]), None, false);
            v2 = bm.vert_create(mul_m4_v3(mat, [a.radius2 * s, a.radius2 * c, depth_half]), None, false);
            bm.vo_enable(v1, VERT_MARK);
            bm.vo_enable(v2, VERT_MARK);
            if i != 0 {
                if a.cap_ends {
                    let f = bm.face_create_verts(&[cent1, lastv1, v1], None, false, true);
                    mark(bm, f, true);
                    let f = bm.face_create_verts(&[cent2, v2, lastv2], None, false, true);
                    mark(bm, f, true);
                }
                let f = bm.face_create_verts(&[lastv1, lastv2, v2, v1], None, false, true);
                mark(bm, f, false);
            } else {
                firstv1 = v1;
                firstv2 = v2;
            }
            lastv1 = v1;
            lastv2 = v2;
        }
        if a.cap_ends {
            let f = bm.face_create_verts(&[cent1, v1, firstv1], None, false, true);
            mark(bm, f, true);
            let f = bm.face_create_verts(&[cent2, firstv2, v2], None, false, true);
            mark(bm, f, true);
        }
        let f = bm.face_create_verts(&[v1, v2, firstv2, firstv1], None, false, true);
        mark(bm, f, false);
        if calc_uvs {
            calc_uvs_cone(bm, mat, a.radius2, a.radius1, segs, a.cap_ends, FACE_MARK, uv.unwrap());
        }
        if !a.cap_tris {
            dissolve_new(bm);
        }
        marked_verts(bm)
    }))
}

pub fn op_create_cone(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let a = ConeArgs {
        segments: arg_int(args, "segments"),
        radius1: arg_f32(args, "radius1", 0.0),
        radius2: arg_f32(args, "radius2", 0.0),
        depth: arg_f32(args, "depth", 0.0),
        cap_ends: arg_bool(args, "cap_ends", false),
        cap_tris: arg_bool(args, "cap_tris", false),
        calc_uvs: arg_bool(args, "calc_uvs", false),
    };
    let v = create_cone(bm, &a, &arg_mat4(args, "matrix"))?;
    Ok(json!({ "verts": out_elems("v", &v) }))
}
