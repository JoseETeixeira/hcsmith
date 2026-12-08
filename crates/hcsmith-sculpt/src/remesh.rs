//! Voxel remesh without OpenVDB: a port of `BKE_mesh_remesh_voxel` (blenkernel/intern/mesh_remesh_voxel.cc:246)
//! with the OpenVDB 13 code that it calls, on a dense grid (sample i at i x voxel_size, as
//! `createLinearTransform(voxel_size)`).
//! 1. `meshToLevelSet(xform, points, tris, half width 1.0)` = tools/MeshToVolume.h `meshToVolume`:
//!    - VoxelizePolygons: per triangle a 26-neighbour flood from floor(a); squared distance (voxel units) and
//!      closest triangle (tie: lower index); the flood continues through samples with d2 <= 0.75.
//!    - traceExteriorBoundaries: exterior = 6-connected flood from outside through samples with d2 > 0.75.
//!    - ComputeIntersectingVoxelSign: a sample with d2 <= 0.75 is exterior if an exterior 26-neighbour n
//!      sees it on its own side: (n - cp_n) . (v - cp_n) > 0.
//!    - ValidateIntersectingVoxels, RemoveSelfIntersectingSurface, signedFloodFillWithValues (+-1 voxel),
//!      Renormalize (offset -0.8 voxel, one Godunov eikonal step, min, offset back), band trimming.
//! 2. `volumeToMesh(grid, iso, adaptivity 0)`: one vertex per surface patch of a cell (marching-cubes edge
//!    groups), at the mean of the edge crossings; one quad per crossing edge, split into two triangles along
//!    the shorter diagonal.
//! Blender parity (sculpt/parity/remesh/*.json): uvsphere64 and Tripo raw at 0.05 m and 0.02 m.
//! Attributes: COLOR_0 and the sculpt mask go to the new vertices from the closest old surface point
//! (as `mesh_remesh_reproject_attributes`). UVs and skins are not kept (Blender also drops UVs).

use crate::mesh::{MASK_ATTR, calc_vert_normals};
use glam::{DVec3, Vec3};
use hcsmith_core::bvh::{Bvh, closest_point_triangle};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, opt, req};
use hcsmith_core::scene::axes;
use hcsmith_core::{Attribute, Error, MeshData, Result};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

const BAND: f64 = 3.0;
/// Dense grid limit: about 40 bytes per sample in the sign steps, so 16 M samples = about 640 MB.
pub const MAX_SAMPLES: usize = 16_000_000;

pub struct RemeshOut {
    pub pos: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
    pub quads: usize,
    pub grid: [usize; 3],
}

/// Remesh a triangle soup (welded or not) at `vs` (same units as the positions).
pub fn voxel_remesh(pos: &[DVec3], tris: &[[u32; 3]], vs: f64, iso: f64) -> Result<RemeshOut> {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for t in tris {
        for &v in t {
            lo = lo.min(pos[v as usize]);
            hi = hi.max(pos[v as usize]);
        }
    }
    if !lo.is_finite() {
        return Err(Error::msg("voxel_remesh: the object has no triangles"));
    }
    let pad = BAND + 2.0 + (iso.abs() / vs).ceil();
    let i0 = [(lo.x / vs).floor() as i64 - pad as i64, (lo.y / vs).floor() as i64 - pad as i64, (lo.z / vs).floor() as i64 - pad as i64];
    let i1 = [(hi.x / vs).ceil() as i64 + pad as i64, (hi.y / vs).ceil() as i64 + pad as i64, (hi.z / vs).ceil() as i64 + pad as i64];
    let n = [(i1[0] - i0[0] + 1) as usize, (i1[1] - i0[1] + 1) as usize, (i1[2] - i0[2] + 1) as usize];
    let total = n[0] * n[1] * n[2];
    if total > MAX_SAMPLES {
        let size = hi - lo;
        let min_vs = (size.x * size.y * size.z / MAX_SAMPLES as f64).cbrt() * 1.1;
        return Err(Error::msg(format!(
            "voxel_remesh: voxel_size_m is too small for this object ({} x {} x {} samples, limit {MAX_SAMPLES}). Use voxel_size_m >= {:.4} (object size {:.3} x {:.3} x {:.3} m)",
            n[0], n[1], n[2], min_vs, size.x, size.y, size.z
        )));
    }
    let idx = |x: usize, y: usize, z: usize| (z * n[1] + y) * n[0] + x;
    let pt = |x: usize, y: usize, z: usize| DVec3::new((i0[0] + x as i64) as f64 * vs, (i0[1] + y as i64) as f64 * vs, (i0[2] + z as i64) as f64 * vs);

    // 1. voxelize like OpenVDB VoxelizePolygons: per triangle, a 26-neighbour flood from floor(a) in index space;
    // every visited sample gets the squared distance (voxel units) to this triangle if smaller (tie: lower
    // triangle index); the flood continues only through samples that the triangle intersects (d2 <= 0.75).
    let mut d2 = vec![f32::INFINITY; total];
    let mut near_tri = vec![u32::MAX; total];
    let mut stamp = vec![u32::MAX; total];
    let mut stack: Vec<usize> = Vec::new();
    for (ti, t) in tris.iter().enumerate() {
        let (a, b, c) = (pos[t[0] as usize] / vs, pos[t[1] as usize] / vs, pos[t[2] as usize] / vs);
        let fa = a.floor();
        let (sx, sy, sz) = ((fa.x as i64 - i0[0]) as usize, (fa.y as i64 - i0[1]) as usize, (fa.z as i64 - i0[2]) as usize);
        let visit = |k: usize, x: usize, y: usize, z: usize, d2: &mut [f32], near_tri: &mut [u32]| -> bool {
            let p = DVec3::new((i0[0] + x as i64) as f64, (i0[1] + y as i64) as f64, (i0[2] + z as i64) as f64);
            let (q, _) = closest_point_triangle(p, a, c, b);
            let dd = (p - q).length_squared() as f32;
            if dd < d2[k] {
                d2[k] = dd;
                near_tri[k] = ti as u32;
            } else if dd == d2[k] {
                near_tri[k] = near_tri[k].min(ti as u32);
            }
            dd <= 0.75
        };
        let k0 = idx(sx, sy, sz);
        visit(k0, sx, sy, sz, &mut d2, &mut near_tri);
        stamp[k0] = ti as u32;
        stack.clear();
        stack.push(k0);
        while let Some(k) = stack.pop() {
            let (z, y, x) = (k / (n[0] * n[1]), (k / n[0]) % n[1], k % n[0]);
            for o in 0..27usize {
                if o == 13 {
                    continue;
                }
                let (xa, yb, zc) = ((x + o % 3).wrapping_sub(1), (y + (o / 3) % 3).wrapping_sub(1), (z + o / 9).wrapping_sub(1));
                if xa >= n[0] || yb >= n[1] || zc >= n[2] {
                    continue;
                }
                let j = idx(xa, yb, zc);
                if stamp[j] != ti as u32 {
                    stamp[j] = ti as u32;
                    if visit(j, xa, yb, zc, &mut d2, &mut near_tri) {
                        stack.push(j);
                    }
                }
            }
        }
    }
    drop(stamp);
    // samples that a triangle touched (OpenVDB active voxels); all later per-sample work is on this band
    let band: Vec<u32> = (0..total as u32).filter(|&k| d2[k as usize].is_finite()).collect();
    // 2a. flood fill from the border through samples farther than one voxel from the surface
    let mut outside = vec![false; total];
    let mut stack: Vec<u32> = Vec::new();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let k = idx(x, y, z);
                if (x == 0 || y == 0 || z == 0 || x == n[0] - 1 || y == n[1] - 1 || z == n[2] - 1) && d2[k] > 0.75 && !outside[k] {
                    outside[k] = true;
                    stack.push(k as u32);
                }
            }
        }
    }
    let (sx, sy) = (1usize, n[0]);
    let sz = n[0] * n[1];
    while let Some(k) = stack.pop() {
        let k = k as usize;
        let (z, y, x) = (k / sz, (k / sy) % n[1], k % n[0]);
        let mut push = |j: usize| {
            if !outside[j] && d2[j] > 0.75 {
                outside[j] = true;
                stack.push(j as u32);
            }
        };
        if x > 0 { push(k - sx); }
        if x + 1 < n[0] { push(k + sx); }
        if y > 0 { push(k - sy); }
        if y + 1 < n[1] { push(k + sy); }
        if z > 0 { push(k - sz); }
        if z + 1 < n[2] { push(k + sz); }
    }
    // 2b. OpenVDB ComputeIntersectingVoxelSign: an intersecting sample v becomes exterior if one of its 26
    // neighbours n is exterior (flood) and v is on the same side as n, seen from the closest point of n:
    // (n - cp_n) . (v - cp_n) > 0. One pass, no chains. Thin parts (< 1 voxel) stay as about 1 voxel.
    let tri_bvh = Bvh::new(tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect());
    let mut cp_cache: HashMap<usize, DVec3> = HashMap::new();
    let mut out_near = vec![false; total];
    for &k in &band {
        let k = k as usize;
        if outside[k] || d2[k] > 0.75 {
            continue;
        }
        let (z, y, x) = (k / (n[0] * n[1]), (k / n[0]) % n[1], k % n[0]);
        let p = pt(x, y, z);
        'nb: for o in 0..27usize {
            let (dx, dy, dz) = (o % 3, (o / 3) % 3, o / 9);
            if o == 13 {
                continue;
            }
            let (a, b, c) = ((x + dx).wrapping_sub(1), (y + dy).wrapping_sub(1), (z + dz).wrapping_sub(1));
            if a >= n[0] || b >= n[1] || c >= n[2] {
                continue;
            }
            let j = idx(a, b, c);
            if !outside[j] {
                continue;
            }
            let pj = pt(a, b, c);
            let cp = *cp_cache.entry(j).or_insert_with(|| {
                if near_tri[j] != u32::MAX {
                    let t = tris[near_tri[j] as usize];
                    closest_point_triangle(pj, pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]).0
                } else {
                    tri_bvh.closest(pj, f64::INFINITY).map(|h| h.point).unwrap_or(pj)
                }
            });
            if (pj - cp).normalize_or_zero().dot((p - cp).normalize_or_zero()) > 0.0 {
                out_near[k] = true;
                break 'nb;
            }
        }
    }
    // 3. OpenVDB meshToVolume post steps (Blender: half width 1 voxel, renormalization on, band trimming on).
    let ext: Vec<bool> = (0..total).map(|k| outside[k] || out_near[k]).collect();
    drop(out_near);
    let nb26 = |k: usize, f: &mut dyn FnMut(usize) -> bool| -> bool {
        let (z, y, x) = (k / (n[0] * n[1]), (k / n[0]) % n[1], k % n[0]);
        for o in 0..27usize {
            if o == 13 {
                continue;
            }
            let (a, b, c) = ((x + o % 3).wrapping_sub(1), (y + (o / 3) % 3).wrapping_sub(1), (z + o / 9).wrapping_sub(1));
            if a < n[0] && b < n[1] && c < n[2] && f(idx(a, b, c)) {
                return true;
            }
        }
        false
    };
    let mut d2v = d2.clone();
    // 3a. ValidateIntersectingVoxels: interior intersecting sample with no exterior 26-neighbour -> d2 = 0.75 + 1e-7
    for &k in &band {
        let k = k as usize;
        if !ext[k] && d2[k] <= 0.75 && !nb26(k, &mut |j| ext[j]) {
            d2v[k] = 0.75 + 1e-7;
        }
    }
    // 3b. RemoveSelfIntersectingSurface: interior sample with d2 > 0.75 and no 26-neighbour whose value is <= 0.75
    // (exterior, or interior intersecting) becomes inactive.
    let mut active: Vec<bool> = d2v.iter().map(|v| v.is_finite()).collect();
    for &k in &band {
        let k = k as usize;
        if active[k] && !ext[k] && d2v[k] > 0.75 && !nb26(k, &mut |j| d2v[j].is_finite() && (ext[j] || d2v[j] <= 0.75)) {
            active[k] = false;
        }
    }
    // 3c. values in world units; inactive samples get +- half width (signedFloodFillWithValues)
    let hw = vs as f32;
    let mut phi: Vec<f32> = (0..total)
        .map(|k| {
            if active[k] {
                let a = ((d2v[k] as f64).sqrt() * vs) as f32;
                if ext[k] { a } else { -a }
            } else if ext[k] {
                hw
            } else {
                -hw
            }
        })
        .collect();
    // 3d. Renormalize: offset -0.8 voxel, one Godunov eikonal step, min with the old value, offset back.
    let off = (0.8 * vs) as f32;
    for &k in &band {
        if active[k as usize] {
            phi[k as usize] -= off;
        }
    }
    let at = |phi: &[f32], x: i64, y: i64, z: i64| -> f32 {
        if x < 0 || y < 0 || z < 0 || x >= n[0] as i64 || y >= n[1] as i64 || z >= n[2] as i64 {
            hw
        } else {
            phi[idx(x as usize, y as usize, z as usize)]
        }
    };
    let dx = vs as f32;
    let mut renorm = vec![f32::NAN; band.len()];
    for (bi, &k) in band.iter().enumerate() {
        let k = k as usize;
        if !active[k] {
            continue;
        }
        let (z, y, x) = ((k / (n[0] * n[1])) as i64, ((k / n[0]) % n[1]) as i64, (k % n[0]) as i64);
        let p0 = phi[k];
        let up = [at(&phi, x + 1, y, z) - p0, at(&phi, x, y + 1, z) - p0, at(&phi, x, y, z + 1) - p0];
        let down = [p0 - at(&phi, x - 1, y, z), p0 - at(&phi, x, y - 1, z), p0 - at(&phi, x, y, z - 1)];
        let mut g2 = 0f32;
        for i in 0..3 {
            g2 += if p0 > 0.0 {
                down[i].max(0.0).powi(2).max(up[i].min(0.0).powi(2))
            } else {
                down[i].min(0.0).powi(2).max(up[i].max(0.0).powi(2))
            };
        }
        let diff = g2.sqrt() / dx - 1.0;
        let sgn = p0 / (p0 * p0 + g2).sqrt();
        renorm[bi] = p0 - dx * sgn * diff;
    }
    for (bi, &k) in band.iter().enumerate() {
        let k = k as usize;
        if active[k] {
            let v = if renorm[bi].is_nan() { phi[k] } else { phi[k].min(renorm[bi]) };
            phi[k] = v + (off - 1e-7);
        }
    }
    drop(renorm);
    // 3e. trim to the half width
    for &k in &band {
        let v = &mut phi[k as usize];
        if *v < 0.0 && *v <= -hw {
            *v = -hw;
        } else if *v >= 0.0 && *v >= hw {
            *v = hw;
        }
    }
    let mut sd = phi;
    if iso != 0.0 {
        for v in sd.iter_mut() {
            *v -= iso as f32;
        }
    }
    // candidate cells: a crossing edge has at least one touched end (two untouched 6-neighbours always get the
    // same flood sign), so only the 8 cells around each band sample can hold the surface
    let mut cand_mark = vec![false; total];
    let mut cells: Vec<u32> = Vec::with_capacity(band.len() * 2);
    for &k in &band {
        let k = k as usize;
        let (z, y, x) = (k / (n[0] * n[1]), (k / n[0]) % n[1], k % n[0]);
        for o in 0..8usize {
            let (cx, cy, cz) = ((x + 1 - (o & 1)).wrapping_sub(1), (y + 1 - ((o >> 1) & 1)).wrapping_sub(1), (z + 1 - (o >> 2)).wrapping_sub(1));
            if cx + 1 < n[0] && cy + 1 < n[1] && cz + 1 < n[2] {
                let c = idx(cx, cy, cz);
                if !cand_mark[c] {
                    cand_mark[c] = true;
                    cells.push(c as u32);
                }
            }
        }
    }
    drop(cand_mark);
    cells.sort_unstable();
    drop(near_tri);
    // 3. surface nets with marching-cubes edge groups: one vertex per surface patch in a cell
    let cell_idx = |x: usize, y: usize, z: usize| (z * (n[1] - 1) + y) * (n[0] - 1) + x;
    let table = edge_group_table();
    let config = |x: usize, y: usize, z: usize| -> usize {
        let mut c = 0;
        for k in 0..8 {
            if sd[idx(x + CORNERS[k][0], y + CORNERS[k][1], z + CORNERS[k][2])] < 0.0 {
                c |= 1 << k;
            }
        }
        c
    };
    let mut cell_base: HashMap<usize, u32> = HashMap::new();
    let mut out_pos: Vec<DVec3> = Vec::new();
    for &c in &cells {
        let c = c as usize;
        let (z, y, x) = (c / (n[0] * n[1]), (c / n[0]) % n[1], c % n[0]);
        {
            {
                let cfg = config(x, y, z);
                if cfg == 0 || cfg == 255 {
                    continue;
                }
                let (groups, count) = table[cfg];
                let mut sum = [DVec3::ZERO; 4];
                let mut cnt = [0u32; 4];
                for (e, ed) in EDGES.iter().enumerate() {
                    let g = groups[e];
                    if g == u8::MAX {
                        continue;
                    }
                    let (c0, c1) = (CORNERS[ed[0]], CORNERS[ed[1]]);
                    let a = sd[idx(x + c0[0], y + c0[1], z + c0[2])];
                    let b = sd[idx(x + c1[0], y + c1[1], z + c1[2])];
                    let t = (a / (a - b)) as f64;
                    let pa = pt(x + c0[0], y + c0[1], z + c0[2]);
                    let pb = pt(x + c1[0], y + c1[1], z + c1[2]);
                    sum[g as usize] += pa + (pb - pa) * t;
                    cnt[g as usize] += 1;
                }
                cell_base.insert(cell_idx(x, y, z), out_pos.len() as u32);
                for g in 0..count as usize {
                    out_pos.push(sum[g] / cnt[g] as f64);
                }
            }
        }
    }
    // local edge index for (corner, axis)
    let mut edge_of = [[u8::MAX; 3]; 8];
    for (e, ed) in EDGES.iter().enumerate() {
        let d = ed[1] - ed[0];
        let ax = if d == 1 { 0 } else if d == 2 { 1 } else { 2 };
        edge_of[ed[0]][ax] = e as u8;
    }
    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut quads = 0;
    for &c in &cells {
        let c = c as usize;
        let (z, y, x) = (c / (n[0] * n[1]), (c / n[0]) % n[1], c % n[0]);
        if x == 0 || y == 0 || z == 0 {
            continue;
        }
        {
            {
                let s0 = sd[idx(x, y, z)];
                for ax in 0..3 {
                    let (x1, y1, z1) = match ax {
                        0 => (x + 1, y, z),
                        1 => (x, y + 1, z),
                        _ => (x, y, z + 1),
                    };
                    if x1 >= n[0] || y1 >= n[1] || z1 >= n[2] {
                        continue;
                    }
                    let s1 = sd[idx(x1, y1, z1)];
                    if (s0 < 0.0) == (s1 < 0.0) {
                        continue;
                    }
                    let cells: [(usize, usize, usize); 4] = match ax {
                        0 => [(x, y - 1, z - 1), (x, y, z - 1), (x, y, z), (x, y - 1, z)],
                        1 => [(x - 1, y, z - 1), (x - 1, y, z), (x, y, z), (x, y, z - 1)],
                        _ => [(x - 1, y - 1, z), (x, y - 1, z), (x, y, z), (x - 1, y, z)],
                    };
                    let mut q = [0u32; 4];
                    let mut ok = true;
                    for (i, &(a, b, c)) in cells.iter().enumerate() {
                        let Some(&base) = cell_base.get(&cell_idx(a, b, c)) else {
                            ok = false;
                            break;
                        };
                        let corner = (x - a) + 2 * (y - b) + 4 * (z - c);
                        let e = edge_of[corner][ax];
                        let g = table[config(a, b, c)].0[e as usize];
                        q[i] = base + g as u32;
                    }
                    if !ok {
                        continue;
                    }
                    if s0 >= 0.0 {
                        q.reverse();
                    }
                    let d02 = (out_pos[q[0] as usize] - out_pos[q[2] as usize]).length_squared();
                    let d13 = (out_pos[q[1] as usize] - out_pos[q[3] as usize]).length_squared();
                    if d02 <= d13 {
                        out_tris.push([q[0], q[1], q[2]]);
                        out_tris.push([q[0], q[2], q[3]]);
                    } else {
                        out_tris.push([q[0], q[1], q[3]]);
                        out_tris.push([q[1], q[2], q[3]]);
                    }
                    quads += 1;
                }
            }
        }
    }
    Ok(RemeshOut { pos: out_pos, tris: out_tris, quads, grid: n })
}

const CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
const EDGES: [[usize; 2]; 12] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

/// For each inside-corner bit set: the surface patch (group) of each crossing edge (u8::MAX = no crossing)
/// and the patch count. Inside corners connect along cube edges; outside corners connect along cube edges
/// and face diagonals (6/18 connectivity, the usual marching-cubes face rule). One patch = one pair
/// (inside component, outside component). Both cells at a face use the same rule, so the patches agree.
fn edge_group_table() -> Vec<([u8; 12], u8)> {
    fn find(p: &mut [usize; 8], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut out = Vec::with_capacity(256);
    for cfg in 0..256usize {
        let inside = |c: usize| cfg >> c & 1 == 1;
        let mut p: [usize; 8] = std::array::from_fn(|i| i);
        for a in 0..8 {
            for b in a + 1..8 {
                let d = (0..3).filter(|&k| CORNERS[a][k] != CORNERS[b][k]).count();
                let join = inside(a) == inside(b) && (d == 1 || (d == 2 && !inside(a)));
                if join {
                    let (ra, rb) = (find(&mut p, a), find(&mut p, b));
                    p[ra] = rb;
                }
            }
        }
        let mut keys: Vec<(usize, usize)> = Vec::new();
        let mut g = [u8::MAX; 12];
        for (e, ed) in EDGES.iter().enumerate() {
            if inside(ed[0]) == inside(ed[1]) {
                continue;
            }
            let (i, o) = if inside(ed[0]) { (ed[0], ed[1]) } else { (ed[1], ed[0]) };
            let key = (find(&mut p, i), find(&mut p, o));
            let id = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                keys.push(key);
                keys.len() - 1
            });
            g[e] = id as u8;
        }
        out.push((g, keys.len() as u8));
    }
    out
}

fn voxel_remesh_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t0 = Instant::now();
    let name = a.str("object");
    let nodes = ctx.scene.select_objects(&name)?;
    if nodes.len() != 1 {
        return Err(Error::msg(format!("voxel_remesh: give one object. '{name}' selects {}. Objects: {}", nodes.len(), ctx.scene.object_names().join(", "))));
    }
    let node = nodes[0];
    let vs_m = a.num("voxel_size_m");
    if vs_m <= 0.0 {
        return Err(Error::msg("voxel_remesh: voxel_size_m must be > 0 (edge length of one voxel in metres)"));
    }
    let mesh = ctx.scene.node_mesh(node).ok_or_else(|| Error::msg("voxel_remesh: object has no mesh"))?;
    let prims = ctx.scene.read_mesh(mesh)?;
    if prims.iter().any(|p| p.is_skinned()) {
        return Err(Error::msg("voxel_remesh: the object is skinned. Remesh drops skin weights: remesh a copy without the skin, then transfer weights with the weight transfer op"));
    }
    // all triangle primitives, local Z-up, exact weld
    let mut all = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut masks: Vec<f32> = Vec::new();
    let has_color = prims.iter().any(|p| p.has("COLOR_0"));
    let has_mask = prims.iter().any(|p| p.has(MASK_ATTR));
    let mut soup_tris = Vec::new();
    for md in &prims {
        if md.mode != 4 {
            continue;
        }
        let base = all.len() as u32;
        for i in 0..md.vertex_count() {
            let p = md.pos(i);
            all.push(axes::gltf_to_zup(DVec3::new(p.x as f64, p.y as f64, p.z as f64)));
            let c = md.attr("COLOR_0").map(|c| {
                let r = c.row(i);
                [r[0], r[1], r[2], if r.len() > 3 { r[3] } else { 1.0 }]
            });
            colors.push(c.unwrap_or([1.0; 4]));
            masks.push(md.attr(MASK_ATTR).map(|m| m.row(i)[0]).unwrap_or(0.0));
        }
        for t in 0..md.tri_count() {
            let [x, y, z] = md.tri(t);
            soup_tris.push([base + x as u32, base + y as u32, base + z as u32]);
        }
    }
    let (map, count) = crate::mesh::weld_local(&all, &(hcsmith_core::builtin::local_to_zup(&ctx.scene, node) * hcsmith_core::scene::axes::zup_to_gltf_matrix()));
    let mut wpos = vec![DVec3::ZERO; count];
    for (i, &c) in map.iter().enumerate() {
        wpos[c as usize] = all[i];
    }
    let wtris: Vec<[u32; 3]> = soup_tris
        .iter()
        .map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]])
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .collect();
    let to_world = hcsmith_core::builtin::local_to_zup(&ctx.scene, node) * axes::zup_to_gltf_matrix();
    let s = crate::stroke::uniform_scale(&to_world);
    let vs = vs_m / s;
    let iso = a.num("isovalue_m") / s;
    let tris_in = wtris.len();
    let r = voxel_remesh(&wpos, &wtris, vs, iso)?;
    if r.tris.is_empty() {
        return Err(Error::msg("voxel_remesh: no surface came out. The voxel size is probably larger than the object; use a smaller voxel_size_m"));
    }
    // attributes by closest point on the old surface
    let mut md = MeshData::from_positions(
        &r.pos.iter().map(|p| {
            let g = axes::zup_to_gltf(*p);
            Vec3::new(g.x as f32, g.y as f32, g.z as f32)
        }).collect::<Vec<_>>(),
        r.tris.iter().flat_map(|t| t.iter().copied()).collect(),
    );
    let (vf_off, vf) = {
        let mut cnt = vec![0u32; r.pos.len() + 1];
        for t in &r.tris {
            for &v in t {
                cnt[v as usize + 1] += 1;
            }
        }
        for i in 0..r.pos.len() {
            cnt[i + 1] += cnt[i];
        }
        let mut fill = cnt.clone();
        let mut vf = vec![0u32; *cnt.last().unwrap() as usize];
        for (f, t) in r.tris.iter().enumerate() {
            for &v in t {
                vf[fill[v as usize] as usize] = f as u32;
                fill[v as usize] += 1;
            }
        }
        (cnt, vf)
    };
    let nrm = calc_vert_normals(&r.pos, &r.tris, &vf_off, &vf);
    md.set_attr(Attribute::new("NORMAL", 3, nrm.iter().flat_map(|n| {
        let g = axes::zup_to_gltf(*n);
        [g.x as f32, g.y as f32, g.z as f32]
    }).collect()));
    if has_color || has_mask {
        let bvh = Bvh::new(soup_tris.iter().map(|t| [all[t[0] as usize], all[t[1] as usize], all[t[2] as usize]]).collect());
        let mut cd = Vec::new();
        let mut mk = Vec::new();
        for p in &r.pos {
            let h = bvh.closest(*p, f64::INFINITY).unwrap();
            let t = soup_tris[h.tri];
            let b = h.bary;
            let mut c = [0f32; 4];
            for k in 0..4 {
                c[k] = (colors[t[0] as usize][k] as f64 * b[0] + colors[t[1] as usize][k] as f64 * b[1] + colors[t[2] as usize][k] as f64 * b[2]) as f32;
            }
            cd.extend_from_slice(&c);
            mk.push((masks[t[0] as usize] as f64 * b[0] + masks[t[1] as usize] as f64 * b[1] + masks[t[2] as usize] as f64 * b[2]) as f32);
        }
        if has_color {
            md.set_attr(Attribute::new("COLOR_0", 4, cd));
        }
        if has_mask {
            md.set_attr(Attribute::new(MASK_ATTR, 1, mk));
        }
    }
    md.material = prims.iter().find(|p| p.mode == 4).and_then(|p| p.material);
    let had_uv = prims.iter().any(|p| p.has("TEXCOORD_0"));
    let m = ctx.scene.make_mesh_unique(node)?;
    ctx.scene.write_mesh(m, &[md])?;
    if had_uv {
        ctx.warn("voxel_remesh: the new mesh has no UV map (as in Blender). Unwrap again or bake the old textures onto it.".to_string());
    }
    let wp: Vec<DVec3> = r.pos.iter().map(|p| to_world.transform_point3(*p)).collect();
    let st = quick_stats(&wp, &r.tris);
    Ok(json!({
        "voxel_size_m": vs_m,
        "grid": r.grid,
        "tris_before": tris_in,
        "verts_after": r.pos.len(),
        "quads_after": r.quads,
        "tris_after": r.tris.len(),
        "watertight": st.0,
        "shells": st.1,
        "volume_m3": st.2,
        "ms": t0.elapsed().as_millis() as u64,
    }))
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "voxel_remesh",
        group: "sculpt",
        doc: "Rebuild the object as one closed, even quad-dominant surface (triangulated quads) from a voxel grid, like Blender \
Voxel Remesh (adaptivity 0). voxel_size_m is the edge length of one voxel in metres: new edges are about this long. \
Holes smaller than about 2 voxels close. The UV map and skin weights go away (as in Blender); vertex colours and the sculpt mask \
come from the closest old surface point. Samples are limited to 16 million (the error names the smallest valid voxel size).",
        params: vec![
            req("object", PType::Str, "one object name"),
            req("voxel_size_m", PType::Num, "voxel edge length in metres (Blender Voxel Size)"),
            opt("isovalue_m", PType::Num, json!(0.0), "surface offset in metres: > 0 makes the result larger, < 0 smaller"),
        ],
        run: Arc::new(voxel_remesh_op),
    });
}

/// Cheap stats of the remesh output (the vertices are unique): watertight (each edge used once in each
/// direction), shell count (union-find over triangles) and signed volume.
fn quick_stats(pos: &[DVec3], tris: &[[u32; 3]]) -> (bool, usize, f64) {
    let mut e: Vec<(u32, u32)> = Vec::with_capacity(tris.len() * 3);
    let mut vol = 0.0;
    for t in tris {
        for k in 0..3 {
            e.push((t[k], t[(k + 1) % 3]));
        }
        vol += pos[t[0] as usize].dot(pos[t[1] as usize].cross(pos[t[2] as usize])) / 6.0;
    }
    e.sort_unstable();
    let dup = e.windows(2).any(|w| w[0] == w[1]);
    let paired = e.iter().all(|&(a, b)| e.binary_search(&(b, a)).is_ok());
    let mut parent: Vec<u32> = (0..pos.len() as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    for t in tris {
        let a = find(&mut parent, t[0]);
        for &v in &t[1..] {
            let b = find(&mut parent, v);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut used = vec![false; pos.len()];
    for t in tris {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let shells = (0..pos.len() as u32).filter(|&v| used[v as usize] && find(&mut parent, v) == v).count();
    (!dup && paired, shells, vol)
}
