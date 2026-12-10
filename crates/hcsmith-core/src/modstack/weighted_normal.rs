//! WEIGHTED_NORMAL modifier: port of Blender 5.2 `MOD_weighted_normal.cc` (`modify_mesh`,
//! `wn_face_area`, `wn_corner_angle`, `wn_face_with_angle`, `apply_weights_vertex_normal`,
//! `aggregate_item_normal`) and of `mesh_normals_corner_custom_set` (`mesh_normals.cc`).
//! GPL-2.0-or-later (Blender Foundation); see THIRD_PARTY.md.
//!
//! `qsort` of glibc 2.37+ is a stable merge sort for these arrays, so a stable sort gives the
//! same order of equal values.

use super::msc_common::*;
use crate::topomesh::{custom_normal_to_data, AttrDomain, AttrType, TopoMesh};
use crate::Result;
use serde_json::Value;

const CLNORS_VALID_VEC_LEN: f32 = 1e-6;
const NUM_CACHED_INVERSE_POWERS_OF_WEIGHT: usize = 128;
const FACE_STRENGTH_WEAK: i32 = -16;
const FACEWEIGHT_LAYER: &str = "__mod_weightednormals_faceweight";
const LNOR_SPACE_TRIGO_THRESHOLD: f32 = 1.0 - 1e-4;

#[derive(Clone, Copy)]
struct Item {
    normal: [f32; 3],
    loops_num: i32,
    curr_val: f32,
    curr_strength: i32,
}

struct Wn<'a> {
    face_normals: &'a [[f32; 3]],
    face_strength: Option<Vec<i32>>,
    dvert: Option<&'a [Vec<(u32, f32)>]>,
    defgrp_index: i32,
    use_invert_vgroup: bool,
    weight: f32,
    thresh: f32,
    cache: [f32; NUM_CACHED_INVERSE_POWERS_OF_WEIGHT],
}

impl Wn<'_> {
    /// `check_item_face_strength`.
    fn check_strength(&self, item: &mut Item, face: usize) -> bool {
        let s = self.face_strength.as_ref().unwrap()[face];
        if s > item.curr_strength {
            item.curr_strength = s;
            item.curr_val = 0.0;
            item.loops_num = 0;
            item.normal = [0.0; 3];
        }
        s == item.curr_strength
    }

    /// `aggregate_item_normal`.
    fn aggregate(&mut self, item: &mut Item, mv_index: usize, face: usize, curr_val: f32, use_face_influence: bool) {
        if let Some(dv) = self.dvert {
            let in_group = defvert_has_index(&dv[mv_index], self.defgrp_index);
            if (in_group && self.use_invert_vgroup) || (!in_group && !self.use_invert_vgroup) {
                return;
            }
        }
        if use_face_influence && !self.check_strength(item, face) {
            return;
        }
        if item.curr_val == 0.0 {
            item.curr_val = curr_val;
        }
        if !compare_ff(item.curr_val, curr_val, self.thresh) {
            item.loops_num += 1;
            item.curr_val = curr_val;
        }
        let n = item.loops_num;
        let inv = if (n as usize) < NUM_CACHED_INVERSE_POWERS_OF_WEIGHT {
            if self.cache[n as usize] == 0.0 {
                self.cache[n as usize] = 1.0 / self.weight.powf(n as f32);
            }
            self.cache[n as usize]
        } else {
            1.0 / self.weight.powf(n as f32)
        };
        item.normal = madd3(item.normal, self.face_normals[face], curr_val * inv);
    }
}

/// `mesh_normals_corner_custom_set`: `normals` (one for each corner, or for each vertex when
/// `use_vertices`) must be unit or zero vectors; zero gives the default normal. Writes
/// `m.sharp_edge` (corner mode can add sharp edges) and `m.custom_normals`.
pub fn normals_corner_custom_set(m: &mut TopoMesh, face_normals: &[[f32; 3]], vert_normals: &[[f32; 3]], normals: &mut [[f32; 3]], use_vertices: bool) {
    let nc = m.corner_verts.len();
    let clnors_old: Vec<[i16; 2]> = m.custom_normals.clone().unwrap_or_else(|| vec![[0, 0]; nc]);
    if m.sharp_edge.len() != m.edges.len() {
        m.sharp_edge = vec![false; m.edges.len()];
    }
    m.builtin_present.set(crate::topomesh::BuiltinLayers::SHARP_EDGE, true);
    let mut sharp_edges = m.sharp_edge.clone();
    let (corner_normals, sp) = m.normals_calc_corners(face_normals, &sharp_edges, Some(&clnors_old), true);
    let mut sp = sp.unwrap();
    if use_vertices {
        for i in 0..m.positions.len() {
            if is_zero3(normals[i]) {
                normals[i] = vert_normals[i];
            }
        }
    } else {
        for i in 0..nc {
            if is_zero3(normals[i]) {
                normals[i] = corner_normals[i];
            }
        }
    }
    let mut done = vec![use_vertices; nc];
    if !use_vertices {
        let mut corner_to_face = vec![0usize; nc];
        for f in 0..m.faces_len() {
            for c in m.face(f) {
                corner_to_face[c] = f;
            }
        }
        let tag = |m: &TopoMesh, sharp: &mut [bool], corner: usize, prev_corner: usize| {
            let r = m.face(corner_to_face[corner]);
            let cp = if corner == r.start { r.end - 1 } else { corner - 1 };
            let e = m.corner_edges[corner];
            let ep = m.corner_edges[cp];
            let pe = m.corner_edges[prev_corner];
            sharp[if pe == ep { pe } else { e } as usize] = true;
        };
        for i in 0..nc {
            if done[i] {
                continue;
            }
            let fan = sp.corners_by_space[sp.corner_space[i] as usize].clone();
            if fan.is_empty() {
                done[i] = true;
                continue;
            }
            let mut prev_corner = usize::MAX;
            let mut org: Option<[f32; 3]> = None;
            for k in (0..fan.len()).rev() {
                let corner = fan[k] as usize;
                let nor = normals[corner];
                match org {
                    None => org = Some(nor),
                    Some(o) => {
                        if dot3(o, nor) < LNOR_SPACE_TRIGO_THRESHOLD {
                            tag(m, &mut sharp_edges, corner, prev_corner);
                            org = Some(nor);
                        }
                    }
                }
                prev_corner = corner;
                done[corner] = true;
            }
            if fan.len() > 1 {
                if let Some(o) = org {
                    let corner = *fan.last().unwrap() as usize;
                    if dot3(o, normals[corner]) < LNOR_SPACE_TRIGO_THRESHOLD {
                        tag(m, &mut sharp_edges, corner, prev_corner);
                    }
                }
            }
        }
        sp = m.normals_calc_corners(face_normals, &sharp_edges, Some(&clnors_old), true).1.unwrap();
    }
    let mut clnors = clnors_old;
    for i in 0..nc {
        if sp.corner_space[i] == -1 {
            done[i] = false;
            continue;
        }
        if !done[i] {
            continue;
        }
        let si = sp.corner_space[i] as usize;
        let fan = &sp.corners_by_space[si];
        if fan.len() < 2 {
            let nidx = if use_vertices { m.corner_verts[i] as usize } else { i };
            clnors[i] = custom_normal_to_data(&sp.spaces[si], normals[nidx]);
            done[i] = false;
        } else {
            let mut avg = [0f32; 3];
            for &c in fan {
                let nidx = if use_vertices { m.corner_verts[c as usize] as usize } else { c as usize };
                avg = add3(avg, normals[nidx]);
                done[c as usize] = false;
            }
            avg = mul3(avg, 1.0 / fan.len() as f32);
            let d = custom_normal_to_data(&sp.spaces[si], avg);
            for &c in fan {
                clnors[c as usize] = d;
            }
        }
    }
    m.sharp_edge = sharp_edges;
    m.custom_normals = Some(clnors);
}

/// `modify_mesh` of the WeightedNormal modifier.
pub fn eval(m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    let mut r = m.clone();
    let nv = m.verts_len();
    let nf = m.faces_len();
    let nc = m.corners_len();
    let w = i32_arg(args, "weight", 50);
    let mut weight = w as f32 / 50.0;
    if w == 100 {
        weight = i16::MAX as f32;
    } else if w == 1 {
        weight = 1.0 / i16::MAX as f32;
    } else if (weight - 1.0) * 25.0 > 1.0 {
        weight = (weight - 1.0) * 25.0;
    }
    let (dvert, defgrp_index) = get_vgroup(m, str_arg(args, "vertex_group", ""));
    // lookup_or_add_for_write_span: sharp_edge (edge) and custom_normal (corner).
    if r.sharp_edge.len() != r.edges.len() {
        r.sharp_edge = vec![false; r.edges.len()];
    }
    r.builtin_present.set(crate::topomesh::BuiltinLayers::SHARP_EDGE, true);
    if r.custom_normals.is_none() {
        r.custom_normals = Some(vec![[0, 0]; nc]);
    }
    if nf == 0 {
        return Ok(r);
    }
    let vert_normals = r.vertex_normals_blender();
    let face_normals: Vec<[f32; 3]> = (0..nf).map(|f| m.face_normal_true(f)).collect();
    let face_strength: Option<Vec<i32>> = m
        .attrs
        .iter()
        .find(|a| a.name == FACEWEIGHT_LAYER && a.domain == AttrDomain::Face && a.data_type == AttrType::Int)
        .map(|a| a.data.iter().map(|&x| x as i32).collect());
    let keep_sharp = bool_arg(args, "keep_sharp", false);
    let use_face_influence = bool_arg(args, "use_face_influence", false) && face_strength.is_some();
    let has_vgroup = dvert.is_some();
    let mut wn = Wn {
        face_normals: &face_normals,
        face_strength,
        dvert,
        defgrp_index,
        use_invert_vgroup: bool_arg(args, "invert_vertex_group", false),
        weight,
        thresh: f32_arg(args, "thresh", 0.01),
        cache: [0.0; NUM_CACHED_INVERSE_POWERS_OF_WEIGHT],
    };

    // Mode values and the stable sort in decreasing order (modepair_cmp_by_val_inverse).
    let mode = str_arg(args, "mode", "FACE_AREA");
    let mut pairs: Vec<(f32, usize)> = Vec::new();
    match mode {
        "FACE_AREA" => {
            for f in 0..nf {
                pairs.push((m.face_area(f), f));
            }
        }
        "CORNER_ANGLE" | "FACE_AREA_WITH_ANGLE" => {
            for f in 0..nf {
                let face = m.face(f);
                let area = if mode == "FACE_AREA_WITH_ANGLE" { m.face_area(f) } else { 1.0 };
                let angles = face_angles_calc(&m.positions, &m.corner_verts[face.clone()]);
                for (k, c) in face.enumerate() {
                    let a = std::f32::consts::PI - angles[k];
                    pairs.push((if mode == "FACE_AREA_WITH_ANGLE" { a * area } else { a }, c));
                }
            }
        }
        _ => return Err(crate::Error::msg(format!("WEIGHTED_NORMAL modifier: mode '{mode}' not in ('FACE_AREA', 'CORNER_ANGLE', 'FACE_AREA_WITH_ANGLE')"))),
    }
    pairs.sort_by(|a, b| if a.0 < b.0 { std::cmp::Ordering::Greater } else if a.0 > b.0 { std::cmp::Ordering::Less } else { std::cmp::Ordering::Equal });

    // apply_weights_vertex_normal.
    let start = Item { normal: [0.0; 3], loops_num: 0, curr_val: 0.0, curr_strength: FACE_STRENGTH_WEAK };
    let sharp_edges = r.sharp_edge.clone();
    let clnors = r.custom_normals.clone().unwrap();
    let (mut corner_normals, spaces, n_spaces) = if keep_sharp {
        let (n, s) = r.normals_calc_corners(&face_normals, &sharp_edges, Some(&clnors), true);
        let s = s.unwrap();
        let k = s.spaces.len();
        (n, Some(s.corner_space), k)
    } else {
        (Vec::new(), None, nv)
    };
    let mut items = vec![start; n_spaces];
    let mut corner_to_face = vec![0usize; nc];
    for f in 0..nf {
        for c in m.face(f) {
            corner_to_face[c] = f;
        }
    }
    let item_index = |corner: usize| -> usize {
        match &spaces {
            Some(cs) => cs[corner] as usize,
            None => m.corner_verts[corner] as usize,
        }
    };
    if mode == "FACE_AREA" {
        for &(val, f) in &pairs {
            for c in m.face(f) {
                let mv = m.corner_verts[c] as usize;
                let k = item_index(c);
                let mut it = items[k];
                wn.aggregate(&mut it, mv, f, val, use_face_influence);
                items[k] = it;
            }
        }
    } else {
        for &(val, c) in &pairs {
            let f = corner_to_face[c];
            let mv = m.corner_verts[c] as usize;
            let k = item_index(c);
            let mut it = items[k];
            wn.aggregate(&mut it, mv, f, val, use_face_influence);
            items[k] = it;
        }
    }
    for it in items.iter_mut() {
        if normalize_v3(&mut it.normal) < CLNORS_VALID_VEC_LEN {
            it.normal = [0.0; 3];
        }
    }
    if keep_sharp {
        for c in 0..nc {
            let n = items[item_index(c)].normal;
            if !is_zero3(n) {
                corner_normals[c] = n;
            }
        }
        normals_corner_custom_set(&mut r, &face_normals, &vert_normals, &mut corner_normals, false);
    } else if !has_vgroup {
        let mut vn = vec![[0f32; 3]; nv];
        for c in 0..nc {
            let mv = m.corner_verts[c] as usize;
            vn[mv] = items[mv].normal;
        }
        normals_corner_custom_set(&mut r, &face_normals, &vert_normals, &mut vn, true);
    } else {
        let (mut cn, _) = r.normals_calc_corners(&face_normals, &sharp_edges, Some(&clnors), false);
        for c in 0..nc {
            let n = items[m.corner_verts[c] as usize].normal;
            if !is_zero3(n) {
                cn[c] = n;
            }
        }
        normals_corner_custom_set(&mut r, &face_normals, &vert_normals, &mut cn, false);
    }
    Ok(r)
}
