//! Reduce with meshoptimizer (vendored 1.3), with the rules of
//! `game-project tools/meshopt_glb.py`: lossless exact-duplicate merge, NORMAL and TEXCOORD_0 (weight
//! 1) and COLOR_0 (weight 0.5) in the error metric, 8 progressive sparse passes (step 0.5), error
//! cap 1 % of the asset extent, simplifyWithUpdate for static meshes and index-only cuts for skinned
//! or morph meshes, then vertex cache, overdraw (1.05) and vertex fetch optimisation.

use crate::mesh::MeshData;
use crate::{Error, Result};
use meshopt::ffi;
use serde_json::{Value, json};
use std::collections::HashMap;

pub const LOCK_BORDER: u32 = 1 << 0;
pub const SPARSE: u32 = 1 << 1;
pub const ERROR_ABSOLUTE: u32 = 1 << 2;
pub const DEFAULT_ERROR_CAP: f64 = 0.01;

#[derive(Clone, Debug)]
pub struct ReduceOptions {
    /// Triangle budget for the whole selection. None = use `ratio`.
    pub target_tris: Option<usize>,
    pub ratio: Option<f64>,
    /// Error cap as a fraction of the asset extent (meshopt scale). None = no cap.
    pub error: Option<f64>,
    pub lock_border: bool,
    /// Allow skinned / morph primitives (index-only cut). Otherwise they are skipped.
    pub allow_skinned: bool,
    /// Re-solve kept vertex positions and attributes (static meshes only).
    pub update: bool,
    pub passes: usize,
    pub weight_normal: f32,
    pub weight_uv: f32,
    pub weight_color: f32,
}

impl Default for ReduceOptions {
    fn default() -> Self {
        ReduceOptions {
            target_tris: None,
            ratio: Some(0.5),
            error: Some(DEFAULT_ERROR_CAP),
            lock_border: false,
            allow_skinned: false,
            update: true,
            passes: 8,
            weight_normal: 1.0,
            weight_uv: 1.0,
            weight_color: 0.5,
        }
    }
}

/// Merge bit-identical vertices (all attributes and morph deltas). Lossless.
pub fn merge_exact(md: &mut MeshData) -> usize {
    let n = md.vertex_count();
    let mut map: HashMap<Vec<u32>, u32> = HashMap::with_capacity(n);
    let mut old_to_new = vec![0u32; n];
    for (i, slot) in old_to_new.iter_mut().enumerate() {
        let mut key = Vec::new();
        for a in &md.attrs {
            key.extend(a.row(i).iter().map(|x| x.to_bits()));
        }
        for t in &md.targets {
            for a in t {
                key.extend(a.row(i).iter().map(|x| x.to_bits()));
            }
        }
        let l = map.len() as u32;
        *slot = *map.entry(key).or_insert(l);
    }
    let count = map.len();
    if count < n {
        md.apply_remap(&old_to_new, count);
    }
    n - count
}

fn simplify_scale(pos: &[f32]) -> f32 {
    unsafe { ffi::meshopt_simplifyScale(pos.as_ptr(), pos.len() / 3, 12) }
}

struct Prep {
    pos: Vec<f32>,
    attrs: Vec<f32>,
    weights: Vec<f32>,
    layout: Vec<(String, usize, usize)>,
    stride: usize,
    rigged: bool,
}

fn prepare(md: &MeshData, o: &ReduceOptions) -> Prep {
    let nv = md.vertex_count();
    let pos = md.attr("POSITION").unwrap().data.clone();
    let mut cols: Vec<(String, usize, Vec<f32>, f32)> = Vec::new();
    if o.weight_normal > 0.0 {
        if let Some(a) = md.attr("NORMAL") {
            let mut d = Vec::with_capacity(nv * 3);
            for i in 0..nv {
                let r = a.row(i);
                let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                let s = if l > 1e-12 { 1.0 / l } else { 1.0 };
                d.extend_from_slice(&[r[0] * s, r[1] * s, r[2] * s]);
            }
            cols.push(("NORMAL".into(), 3, d, o.weight_normal));
        }
    }
    if o.weight_uv > 0.0 {
        if let Some(a) = md.attr("TEXCOORD_0") {
            cols.push(("TEXCOORD_0".into(), 2, a.data.clone(), o.weight_uv));
        }
    }
    if o.weight_color > 0.0 {
        if let Some(a) = md.attr("COLOR_0") {
            cols.push(("COLOR_0".into(), a.comps, a.data.clone(), o.weight_color));
        }
    }
    let stride: usize = cols.iter().map(|c| c.1).sum();
    let mut attrs = vec![0.0f32; nv * stride];
    let mut weights = Vec::new();
    let mut layout = Vec::new();
    let mut off = 0;
    for (name, c, d, w) in &cols {
        for i in 0..nv {
            attrs[i * stride + off..i * stride + off + c].copy_from_slice(&d[i * c..(i + 1) * c]);
        }
        weights.extend(std::iter::repeat_n(*w, *c));
        layout.push((name.clone(), off, *c));
        off += c;
    }
    Prep { pos, attrs, weights, layout, stride, rigged: md.is_skinned() || !md.targets.is_empty() }
}

/// Progressive simplification. Returns (indices, absolute error, updated pos/attrs if update).
fn simplify_passes(
    md_indices: &[u32],
    p: &mut Prep,
    target_tris: usize,
    abs_err_cap: f64,
    options: u32,
    update: bool,
    passes: usize,
) -> (Vec<u32>, f64) {
    let mut indices = md_indices.to_vec();
    let target_ic = target_tris * 3;
    if target_ic >= indices.len() {
        return (indices, 0.0);
    }
    let nv = p.pos.len() / 3;
    let mut total = 0.0f64;
    let max_passes = passes.max(1);
    let mut direct = max_passes == 1;
    let rounds = if max_passes > 1 { max_passes + 1 } else { 1 };
    for k in 0..rounds {
        let remaining = if abs_err_cap.is_finite() { abs_err_cap - total } else { f64::INFINITY };
        if remaining <= 0.0 {
            break;
        }
        let limit = remaining.min(1e30) as f32;
        let mut opts = options | ERROR_ABSOLUTE;
        let mut pass_target = target_ic;
        if max_passes > 1 {
            opts |= SPARSE;
            if !direct && k < max_passes - 1 {
                pass_target = target_ic.max((indices.len() / 2 / 3) * 3);
            }
        }
        let mut err = 0.0f32;
        let before = indices.len();
        let (attr_ptr, wptr) = if p.stride == 0 { (std::ptr::null_mut(), std::ptr::null()) } else { (p.attrs.as_mut_ptr(), p.weights.as_ptr()) };
        let n = if update {
            let mut idx = indices.clone();
            let n = unsafe {
                ffi::meshopt_simplifyWithUpdate(
                    idx.as_mut_ptr(),
                    idx.len(),
                    p.pos.as_mut_ptr(),
                    nv,
                    12,
                    attr_ptr,
                    p.stride * 4,
                    wptr,
                    p.stride,
                    std::ptr::null(),
                    pass_target,
                    limit,
                    opts,
                    &mut err,
                )
            };
            idx.truncate(n);
            if n < indices.len() {
                indices = idx;
                total += err as f64;
            }
            n
        } else {
            let mut out = vec![0u32; indices.len()];
            let n = unsafe {
                ffi::meshopt_simplifyWithAttributes(
                    out.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    p.pos.as_ptr(),
                    nv,
                    12,
                    attr_ptr as *const f32,
                    p.stride * 4,
                    wptr,
                    p.stride,
                    std::ptr::null(),
                    pass_target,
                    limit,
                    opts,
                    &mut err,
                )
            };
            out.truncate(n);
            if n < indices.len() {
                indices = out;
                total += err as f64;
            }
            n
        };
        let _ = n;
        let progressed = indices.len() < before;
        if indices.len() <= target_ic {
            break;
        }
        if !progressed {
            if pass_target == target_ic {
                break; // floor or error cap reached
            }
            direct = true; // a partial step stalled: aim at the target next
        }
    }
    (indices, total)
}

/// Finalize: write updated values back (update mode), optimize vertex cache, overdraw, fetch.
fn finalize(md: &mut MeshData, indices: Vec<u32>, p: &Prep, update: bool, orig_attrs: &[f32]) -> Value {
    let nv = md.vertex_count();
    let mut restored_rows = 0;
    let mut restored_normals = 0;
    if update {
        if let Some(a) = md.attr_mut("POSITION") {
            if a.component_type == crate::gltf::FLOAT {
                a.data = p.pos.clone();
            }
        }
        if p.stride > 0 {
            let s = p.stride;
            let mut attrs = p.attrs.clone();
            for i in 0..nv {
                let row = &attrs[i * s..(i + 1) * s];
                let src = &orig_attrs[i * s..(i + 1) * s];
                if row.iter().all(|&x| x == 0.0) && src.iter().any(|&x| x != 0.0) {
                    attrs[i * s..(i + 1) * s].copy_from_slice(src);
                    restored_rows += 1;
                }
            }
            for (name, off, c) in &p.layout {
                let Some(a) = md.attr_mut(name) else { continue };
                if a.component_type != crate::gltf::FLOAT {
                    continue;
                }
                for i in 0..nv {
                    let mut v: Vec<f32> = attrs[i * s + off..i * s + off + c].to_vec();
                    if name == "NORMAL" {
                        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                        if !(l >= 0.5) {
                            v.copy_from_slice(&orig_attrs[i * s + off..i * s + off + c]);
                            restored_normals += 1;
                        } else {
                            v.iter_mut().for_each(|x| *x /= l);
                        }
                    }
                    a.row_mut(i)[..*c].copy_from_slice(&v);
                }
            }
            // Keep TANGENT orthogonal to the solved NORMAL.
            if let (Some(n), true) = (md.attr("NORMAL").cloned(), md.has("TANGENT")) {
                let t = md.attr_mut("TANGENT").unwrap();
                if t.component_type == crate::gltf::FLOAT {
                    for i in 0..nv {
                        let nn = n.vec3(i);
                        let r = t.row_mut(i);
                        let tv = glam::Vec3::new(r[0], r[1], r[2]);
                        let o = tv - nn * nn.dot(tv);
                        if o.length() > 1e-8 {
                            let o = o.normalize();
                            r[0] = o.x;
                            r[1] = o.y;
                            r[2] = o.z;
                        }
                    }
                }
            }
        }
    }
    let mut idx = indices;
    if !idx.is_empty() {
        let mut out = vec![0u32; idx.len()];
        unsafe { ffi::meshopt_optimizeVertexCache(out.as_mut_ptr(), idx.as_ptr(), idx.len(), nv) };
        idx = out;
        let pos = md.attr("POSITION").unwrap().data.clone();
        let mut out = vec![0u32; idx.len()];
        unsafe { ffi::meshopt_optimizeOverdraw(out.as_mut_ptr(), idx.as_ptr(), idx.len(), pos.as_ptr(), nv, 12, 1.05) };
        idx = out;
        let mut remap = vec![0u32; nv];
        let unique = unsafe { ffi::meshopt_optimizeVertexFetchRemap(remap.as_mut_ptr(), idx.as_ptr(), idx.len(), nv) };
        md.indices = idx;
        md.apply_remap(&remap, unique);
    } else {
        md.indices.clear();
        md.compact();
    }
    json!({"restored_zeroed_rows": restored_rows, "restored_weak_normals": restored_normals})
}

/// One reduce job over several primitives with a shared budget (split by triangle share; a
/// primitive that stops above its share keeps it and the rest is re-split, 6 rounds at most).
/// `prims` are edited in place. Returns a report.
pub fn reduce_prims(prims: &mut [&mut MeshData], o: &ReduceOptions) -> Result<Value> {
    let mut sel: Vec<usize> = Vec::new();
    let mut skipped = Vec::new();
    for (i, p) in prims.iter().enumerate() {
        if p.mode != 4 {
            skipped.push(json!({"index": i, "reason": format!("mode {} is not triangles", p.mode)}));
        } else if (p.is_skinned() || !p.targets.is_empty()) && !o.allow_skinned {
            skipped.push(json!({"index": i, "reason": "skinned or morph primitive (set allow_skinned=true for an index-only cut)"}));
        } else if p.attr("POSITION").map(|a| a.component_type != crate::gltf::FLOAT).unwrap_or(true) {
            skipped.push(json!({"index": i, "reason": "POSITION is not float"}));
        } else {
            sel.push(i);
        }
    }
    let src_tris: Vec<usize> = sel.iter().map(|&i| prims[i].tri_count()).collect();
    let total_src: usize = src_tris.iter().sum();
    let total_target = match (o.target_tris, o.ratio) {
        (Some(t), _) => t,
        (None, Some(r)) => {
            if !(0.0..=1.0).contains(&r) {
                return Err(Error::msg(format!("ratio must be in 0..1, got {r}")));
            }
            (total_src as f64 * r).round() as usize
        }
        (None, None) => 0,
    };
    let mut merged = 0;
    let mut preps = Vec::new();
    for &i in &sel {
        merged += merge_exact(prims[i]);
        let pr = prepare(prims[i], o);
        preps.push(pr);
    }
    let asset_scale = preps.iter().map(|p| simplify_scale(&p.pos) as f64).fold(0.0, f64::max);
    let abs_cap = match o.error {
        Some(e) => e * asset_scale,
        None => f64::INFINITY,
    };
    let mut opts = 0;
    if o.lock_border {
        opts |= LOCK_BORDER;
    }
    // Share split.
    let mut targets: Vec<usize> = src_tris
        .iter()
        .map(|&t| if total_src == 0 { 0 } else { ((t as f64) * total_target as f64 / total_src as f64).round() as usize })
        .collect();
    let mut fixed: HashMap<usize, usize> = HashMap::new();
    let mut results: Vec<Option<(Vec<u32>, f64, Prep)>> = (0..sel.len()).map(|_| None).collect();
    let orig: Vec<Vec<f32>> = preps.iter().map(|p| p.attrs.clone()).collect();
    for _round in 0..6 {
        for (k, &i) in sel.iter().enumerate() {
            if fixed.contains_key(&k) {
                continue;
            }
            let mut p = Prep { pos: preps[k].pos.clone(), attrs: preps[k].attrs.clone(), weights: preps[k].weights.clone(), layout: preps[k].layout.clone(), stride: preps[k].stride, rigged: preps[k].rigged };
            let upd = o.update && !p.rigged;
            let (idx, err) = simplify_passes(&prims[i].indices, &mut p, targets[k], abs_cap, opts, upd, o.passes);
            results[k] = Some((idx, err, p));
        }
        if sel.len() <= 1 {
            break;
        }
        let achieved: Vec<usize> = results.iter().map(|r| r.as_ref().unwrap().0.len() / 3).collect();
        let over: Vec<usize> = (0..sel.len()).filter(|k| !fixed.contains_key(k) && achieved[*k] as f64 > targets[*k] as f64 * 1.01 + 2.0).collect();
        if over.is_empty() {
            break;
        }
        for k in over {
            fixed.insert(k, achieved[k]);
        }
        let free: Vec<usize> = (0..sel.len()).filter(|k| !fixed.contains_key(k)).collect();
        let remaining = total_target as i64 - fixed.values().sum::<usize>() as i64;
        if free.is_empty() || remaining <= 0 {
            break;
        }
        let free_src: usize = free.iter().map(|&k| src_tris[k]).sum();
        for &k in &free {
            targets[k] = ((src_tris[k] as f64) * remaining as f64 / free_src.max(1) as f64).round() as usize;
        }
    }
    let mut per = Vec::new();
    let mut total_out = 0;
    let mut max_err: f64 = 0.0;
    for (k, &i) in sel.iter().enumerate() {
        let (idx, err, p) = results[k].take().unwrap();
        let upd = o.update && !p.rigged;
        let before = src_tris[k];
        let fin = finalize(prims[i], idx, &p, upd, &orig[k]);
        total_out += prims[i].tri_count();
        max_err = max_err.max(err);
        per.push(json!({"index": i, "tris_before": before, "tris_after": prims[i].tri_count(), "target": targets[k],
                        "abs_error_m": err, "mode": if upd {"update"} else {"index-only"}, "finalize": fin}));
    }
    let note = if total_out as f64 > total_target as f64 * 1.01 + 2.0 {
        Some(format!(
            "budget not met: {total_out} tris > target {total_target}. The error cap ({}) or the topology floor stopped the cut. Raise `error` only after a render check.",
            o.error.map(|e| e.to_string()).unwrap_or("none".into())
        ))
    } else {
        None
    };
    Ok(json!({
        "tris_before": total_src, "tris_after": total_out, "target_tris": total_target,
        "error_cap_rel": o.error, "error_cap_abs_m": if abs_cap.is_finite() { json!(abs_cap) } else { Value::Null },
        "max_abs_error_m": max_err, "merged_exact_duplicates": merged,
        "primitives": per, "skipped": skipped, "note": note,
    }))
}
