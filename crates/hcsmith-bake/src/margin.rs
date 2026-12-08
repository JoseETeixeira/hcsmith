//! Bake margin (texel bleed outside the UV islands): `extend` and `adjacent_faces` (below).
//!
//! `extend`: port of `IMB_filter_extend` (Blender `source/blender/imbuf/intern/filter.cc`, commit fbe6228,
//! GPL-2.0-or-later): `margin_px` passes; each pass fills the unassigned texels that touch an assigned
//! texel (4-neighbourhood) with the weighted mean of the assigned 3x3 neighbours (weights 1 corner,
//! 2 edge). For byte images each written value is rounded to an integer, as Blender does.

/// Mask values (Blender FILTER_MASK_*): 0 = empty, 1 = used, 2 = margin.
pub const MASK_NULL: u8 = 0;
pub const MASK_USED: u8 = 1;
pub const MASK_MARGIN: u8 = 2;

/// `buf`: RGBA per texel. `byte`: values are 0..255 integers (round on write). Returns texels filled.
///
/// Same result as the Blender full-image passes, but each pass visits only the frontier (unassigned
/// texels with an assigned 4-neighbour); every pass reads the state of the previous pass.
pub fn extend(buf: &mut [[f32; 4]], mask: &mut [u8], w: usize, h: usize, margin_px: usize, byte: bool) -> usize {
    const WEIGHT: [f32; 9] = [1.0, 2.0, 1.0, 2.0, 0.0, 2.0, 1.0, 2.0, 1.0];
    let (wi, hi) = (w as i64, h as i64);
    let mut queued = vec![false; w * h];
    let mut cand: Vec<usize> = vec![];
    let push_neighbours = |i: usize, mask: &[u8], queued: &mut [bool], out: &mut Vec<usize>| {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let (xx, yy) = (x + dx, y + dy);
            if xx < 0 || yy < 0 || xx >= wi || yy >= hi {
                continue;
            }
            let j = yy as usize * w + xx as usize;
            if mask[j] == MASK_NULL && !queued[j] {
                queued[j] = true;
                out.push(j);
            }
        }
    };
    if margin_px == 0 {
        return 0;
    }
    for i in 0..w * h {
        if mask[i] != MASK_NULL {
            push_neighbours(i, mask, &mut queued, &mut cand);
        }
    }
    // Blender scans rows from the bottom; the order does not change the result (reads use the old state).
    cand.sort_unstable();
    let mut filled = 0;
    for _ in 0..margin_px {
        if cand.is_empty() {
            break;
        }
        let mut writes: Vec<(usize, [f32; 4])> = Vec::with_capacity(cand.len());
        for &i in &cand {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let mut acc = [0f32; 4];
            let mut wsum = 0f32;
            let mut k = 0;
            // Blender loop: i over x offset, j over y offset.
            for di in -1..=1i64 {
                for dj in -1..=1i64 {
                    if di != 0 || dj != 0 {
                        let (xx, yy) = (x + di, y + dj);
                        if xx >= 0 && yy >= 0 && xx < wi && yy < hi {
                            let j = yy as usize * w + xx as usize;
                            if mask[j] != MASK_NULL {
                                wsum += WEIGHT[k];
                                for c in 0..4 {
                                    acc[c] += WEIGHT[k] * buf[j][c];
                                }
                            }
                        }
                    }
                    k += 1;
                }
            }
            if wsum != 0.0 {
                let mut v = [0f32; 4];
                for c in 0..4 {
                    let x = acc[c] / wsum;
                    v[c] = if byte { if x > 255.0 { 255.0 } else if x < 0.0 { 0.0 } else { x.round() } } else { x };
                }
                writes.push((i, v));
            }
        }
        for &i in &cand {
            queued[i] = false;
        }
        for &(i, v) in &writes {
            buf[i] = v;
            mask[i] = MASK_MARGIN;
        }
        filled += writes.len();
        let mut next = vec![];
        for &(i, _) in &writes {
            push_neighbours(i, mask, &mut queued, &mut next);
        }
        next.sort_unstable();
        cand = next;
    }
    filled
}

// ---------------------------------------------------------------------------------------------
// Margin type "adjacent faces".
//
// Port of `render::texturemargin::generate_margin` and `TextureMarginMap` (Blender
// `source/blender/render/intern/texture_margin.cc`, v5.2.0 commit fbe6228, GPL-2.0-or-later), with
// `interpolate_bilinear_border_byte` (SSE4 path) and `interpolate_bilinear_border_fl` (SSE2 path) of
// `source/blender/blenlib/intern/math_interp.cc` and `BLI_math_interp.hh`. The Dijkstra queue uses
// the libstdc++ `std::push_heap` / `std::pop_heap` steps, because Blender uses the start vector as
// a heap without `make_heap`, and the processing order decides ties.

const DIRECTIONS: [[i32; 2]; 8] = [[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]];
const DISTANCES: [u32; 8] = [2, 3, 2, 3, 2, 3, 2, 3];
const UNSET: u32 = 0xFFFF_FFFF;

#[inline]
fn pack_dijkstra(dist: u32, dir: u32) -> u32 {
    0x8000_0000u32.wrapping_add(dist << 4).wrapping_add(dir)
}
#[inline]
fn dijkstra_dist(dp: u32) -> u32 {
    (dp ^ 0x8000_0000) >> 4
}
#[inline]
fn is_dijkstra(dp: u32) -> bool {
    dp & 0x8000_0000 != 0
}

#[derive(Clone, Copy)]
struct Active {
    distance: i32,
    x: i32,
    y: i32,
}

/// comp(a, b) = a.distance > b.distance (min-heap on the distance).
#[inline]
fn comp(a: &Active, b: &Active) -> bool {
    a.distance > b.distance
}

/// libstdc++ `std::__push_heap`.
fn push_heap_at(v: &mut [Active], mut hole: usize, top: usize, value: Active) {
    let mut parent = hole.wrapping_sub(1) / 2;
    while hole > top && comp(&v[parent], &value) {
        v[hole] = v[parent];
        hole = parent;
        parent = hole.wrapping_sub(1) / 2;
    }
    v[hole] = value;
}

/// libstdc++ `std::push_heap(first, last, comp)`.
fn push_heap(v: &mut [Active]) {
    let n = v.len();
    if n > 1 {
        let value = v[n - 1];
        push_heap_at(v, n - 1, 0, value);
    }
}

/// libstdc++ `std::__adjust_heap`.
fn adjust_heap(v: &mut [Active], mut hole: usize, len: usize, value: Active) {
    let top = hole;
    let mut second = hole;
    while len >= 1 && second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if comp(&v[second], &v[second - 1]) {
            second -= 1;
        }
        v[hole] = v[second];
        hole = second;
    }
    if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[hole] = v[second - 1];
        hole = second - 1;
    }
    push_heap_at(v, hole, top, value);
}

/// libstdc++ `std::pop_heap(first, last, comp)`: the front goes to the back.
fn pop_heap(v: &mut [Active]) {
    let n = v.len();
    if n > 1 {
        let last = n - 1;
        let value = v[last];
        v[last] = v[0];
        adjust_heap(&mut v[..last], 0, last, value);
    }
}

struct MarginMap<'a> {
    w: i32,
    h: i32,
    px: Vec<u32>,
    /// Corner index pairs over the same mesh edge (-1 = none).
    adj: Vec<i32>,
    uv: &'a [[f32; 2]],
}

impl MarginMap<'_> {
    #[inline]
    fn get(&self, x: i32, y: i32) -> u32 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return UNSET;
        }
        self.px[(y * self.w + x) as usize]
    }
    #[inline]
    fn set(&mut self, x: i32, y: i32, v: u32) {
        self.px[(y * self.w + x) as usize] = v;
    }

    fn uv_to_xy(&self, c: usize) -> [f32; 2] {
        let uv = self.uv[c];
        [uv[0] * self.w as f32 - (0.5f32 + 0.001f32), uv[1] * self.h as f32 - (0.5f32 + 0.001f32)]
    }

    fn grow_dijkstra(&mut self, margin: i32) {
        let mut active: Vec<Active> = vec![];
        for y in 0..self.h {
            for x in 0..self.w {
                if self.get(x, y) == UNSET {
                    for i in 0..8 {
                        let xx = x - DIRECTIONS[i][0];
                        let yy = y - DIRECTIONS[i][1];
                        // Blender compares yy with the width (kept).
                        if xx >= 0 && xx < self.w && yy >= 0 && yy < self.w && !is_dijkstra(self.get(xx, yy)) {
                            self.set(x, y, pack_dijkstra(DISTANCES[i], i as u32));
                            active.push(Active { distance: DISTANCES[i] as i32, x, y });
                            break;
                        }
                    }
                }
            }
        }
        while !active.is_empty() {
            pop_heap(&mut active);
            let p = active.pop().unwrap();
            let dist = p.distance;
            if dist < 2 * (margin + 1) {
                for i in 0..8 {
                    let x = p.x + DIRECTIONS[i][0];
                    let y = p.y + DIRECTIONS[i][1];
                    if x >= 0 && x < self.w && y >= 0 && y < self.h {
                        let dp = self.get(x, y);
                        let nd = (dist as u32).wrapping_add(DISTANCES[i]);
                        if is_dijkstra(dp) && dijkstra_dist(dp) > nd {
                            self.set(x, y, pack_dijkstra(nd, i as u32));
                            active.push(Active { distance: nd as i32, x, y });
                            push_heap(&mut active);
                        }
                    }
                }
            }
        }
    }

    /// `lookup_pixel`: (dest x, dest y, other face, distance to the edge).
    fn lookup_pixel(&self, x: f32, y: f32, src: usize) -> Option<(f32, f32, usize, f32)> {
        let point = [x, y];
        let mut found_edge: i64 = -1;
        let mut found_dist: f32 = -1.0;
        let mut found_t: f32 = 0.0;
        let start = src * 3;
        for i in 0..3 {
            let l1 = start + i;
            let l2 = if i == 2 { start } else { l1 + 1 };
            let e1 = self.uv_to_xy(l1);
            let e2 = self.uv_to_xy(l2);
            let ab = [e2[0] - e1[0], e2[1] - e1[1]];
            let ap = [point[0] - e1[0], point[1] - e1[1]];
            let dotv = ab[0] * ap[0] + ab[1] * ap[1];
            let ablensq = ab[0] * ab[0] + ab[1] * ab[1];
            let t = dotv / ablensq;
            if (0.0..=1.0).contains(&t) {
                let rp = [e1[0] + t * ab[0], e1[1] + t * ab[1]];
                let rv = [rp[0] - point[0], rp[1] - point[1]];
                let len = (rv[0] * rv[0] + rv[1] * rv[1]).sqrt();
                let cross = ab[0] * rv[1] - ab[1] * rv[0];
                if cross > 0.0 && (found_dist < 0.0 || len < found_dist) {
                    found_dist = len;
                    found_t = t;
                    found_edge = l1 as i64;
                }
            }
        }
        if found_edge < 0 {
            return None;
        }
        let other = self.adj[found_edge as usize];
        if other < 0 {
            return None;
        }
        let other = other as usize;
        let dst = other / 3;
        let other2 = if other % 3 == 2 { dst * 3 } else { other + 1 };
        let p1 = self.uv_to_xy(other);
        let p2 = self.uv_to_xy(other2);
        let oab = [p1[0] - p2[0], p1[1] - p2[1]];
        let orp = [p2[0] + found_t * oab[0], p2[1] + found_t * oab[1]];
        let perp = [oab[1], -oab[0]];
        let plen = (perp[0] * perp[0] + perp[1] * perp[1]).sqrt();
        let f = found_dist / plen;
        Some((orp[0] + f * perp[0], orp[1] + f * perp[1], dst, found_dist))
    }

    /// `lookup_pixel_polygon_neighborhood`: (dest x, dest y, other face).
    fn lookup_neighborhood(&self, x: f32, y: f32, start: usize) -> Option<(f32, f32, usize)> {
        if let Some((dx, dy, o, _)) = self.lookup_pixel(x, y, start) {
            return Some((dx, dy, o));
        }
        let mut best: Option<(f32, f32, usize)> = None;
        let mut mindist = -1.0f32;
        for i in 0..3 {
            let ol = self.adj[start * 3 + i];
            if ol < 0 {
                continue;
            }
            let face = ol as usize / 3;
            if let Some((dx, dy, fp, d)) = self.lookup_pixel(x, y, face) {
                if mindist < 0.0 || d < mindist {
                    mindist = d;
                    best = Some((dx, dy, fp));
                }
            }
        }
        best
    }
}

/// `interpolate_bilinear_border_byte` (SSE4 path): samples outside the image are black (alpha 0).
fn bilinear_border_byte(buf: &[[f32; 4]], w: i32, h: i32, u: f32, v: f32) -> [f32; 4] {
    let (uf, vf) = (u.floor(), v.floor());
    let (x1, y1) = (uf as i32, vf as i32);
    let pts = [(x1, y1), (x1, y1 + 1), (x1 + 1, y1), (x1 + 1, y1 + 1)];
    let s = pts.map(|(x, y)| if x < 0 || x > w - 1 || y < 0 || y > h - 1 { [0f32; 4] } else { buf[(y * w + x) as usize] });
    let (a, b) = (u - uf, v - vf);
    let (ma, mb) = (1.0 - a, 1.0 - b);
    let f = [ma * mb, ma * b, a * mb, a * b];
    let mut out = [0f32; 4];
    for c in 0..4 {
        let r13 = f[0] * s[0][c] + f[2] * s[2][c];
        let r24 = f[1] * s[1][c] + f[3] * s[3][c];
        let t = ((r13 + r24) + 0.5).trunc();
        out[c] = t.clamp(0.0, 255.0);
    }
    out
}

/// `interpolate_bilinear_border_fl` (4 channels, SSE2 path).
fn bilinear_border_fl(buf: &[[f32; 4]], w: i32, h: i32, u: f32, v: f32) -> [f32; 4] {
    let wrap = |c: f32, size: i32| -> i32 { if c >= 0.0 && c < size as f32 { c as i32 } else { -1 } };
    let (x1, x2, y1, y2) = (wrap(u, w), wrap(u + 1.0, w), wrap(v, h), wrap(v + 1.0, h));
    let get = |x: i32, y: i32| if x < 0 || y < 0 { [0f32; 4] } else { buf[(y * w + x) as usize] };
    let (r1, r2, r3, r4) = (get(x1, y1), get(x1, y2), get(x2, y1), get(x2, y2));
    let a = u - u.floor();
    let b = v - v.floor();
    let a_b = a * b;
    let ma_b = (1.0 - a) * b;
    let a_mb = a * (1.0 - b);
    let ma_mb = (1.0 - a) * (1.0 - b);
    let mut out = [0f32; 4];
    for c in 0..4 {
        out[c] = (ma_mb * r1[c] + a_mb * r3[c]) + (ma_b * r2[c] + a_b * r4[c]);
    }
    out
}

/// Margin "adjacent faces" (Blender `RE_generate_texturemargin_adjacentfaces`).
///
/// * `buf`, `mask`: Blender row order; `mask` 1 = baked texel. On return the mask is 1 for baked
///   texels and [`MASK_MARGIN`] for texels that the margin wrote.
/// * `prim`: triangle per texel from the bake raster (the last triangle wins, as in the margin map).
/// * `tris`: vertex indices per triangle (mesh edges = shared vertex pairs); `uv`: Blender UV per
///   corner (`tri * 3 + k`).
///
/// Returns the count of texels that the margin wrote.
#[allow(clippy::too_many_arguments)]
pub fn adjacent_faces(buf: &mut [[f32; 4]], mask: &mut [u8], prim: &[i32], w: usize, h: usize, margin_px: usize, byte: bool, tris: &[[u32; 3]], uv: &[[f32; 2]]) -> usize {
    if margin_px == 0 {
        return 0;
    }
    let orig: Vec<u8> = mask.to_vec();
    // build_tables: corners over the same edge (first corner <-> latest corner).
    let mut adj = vec![-1i32; tris.len() * 3];
    let mut first: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::with_capacity(tris.len() * 2);
    for (t, tri) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            let c = t * 3 + k;
            match first.get(&key) {
                None => {
                    first.insert(key, c);
                }
                Some(&f) => {
                    adj[c] = f as i32;
                    adj[f] = c as i32;
                }
            }
        }
    }
    let mut map = MarginMap { w: w as i32, h: h as i32, px: vec![UNSET; w * h], adj, uv };
    for i in 0..w * h {
        if mask[i] != 0 && prim[i] >= 0 {
            map.px[i] = prim[i] as u32;
        }
    }
    // Extend by 2 pixels on a copy of the mask (helps the bilinear lookups at the face borders).
    let mut tmp = mask.to_vec();
    extend(buf, &mut tmp, w, h, 2, byte);
    map.grow_dijkstra(margin_px as i32);
    // lookup_pixels (in place, row by row: later lookups can read texels written before).
    let mut lookup_mask = vec![0u8; w * h];
    let mut written = vec![false; w * h];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let idx = (y as usize) * w + x as usize;
            let dp = map.px[idx];
            if is_dijkstra(dp) && dp != UNSET {
                let mut dist = dijkstra_dist(dp) as i64;
                let mut dir = (dp & 0xF) as usize;
                let (mut xx, mut yy) = (x, y);
                while dist > 0 {
                    xx -= DIRECTIONS[dir][0];
                    yy -= DIRECTIONS[dir][1];
                    let dp2 = map.get(xx, yy);
                    dist -= DISTANCES[dir] as i64;
                    dir = (dp2 & 0xF) as usize;
                }
                let face = map.get(xx, yy) as usize;
                if let Some((mut dx, mut dy, mut other)) = map.lookup_neighborhood(x as f32, y as f32, face) {
                    let mut found = false;
                    for _ in 0..3 {
                        let nx = dx.round() as i32;
                        let ny = dy.round() as i32;
                        if other as u32 == map.get(nx, ny) {
                            found = true;
                            break;
                        }
                        match map.lookup_pixel(nx as f32, ny as f32, other) {
                            Some((a, b, o, _)) => {
                                dx = a;
                                dy = b;
                                other = o;
                            }
                            None => {
                                found = false;
                                break;
                            }
                        }
                    }
                    if found {
                        buf[idx] = if byte { bilinear_border_byte(buf, w as i32, h as i32, dx, dy) } else { bilinear_border_fl(buf, w as i32, h as i32, dx, dy) };
                        lookup_mask[idx] = 1;
                        written[idx] = true;
                    }
                }
            } else {
                lookup_mask[idx] = 1;
            }
        }
    }
    // Extend fills the corners and the texels that the lookup missed.
    let before: Vec<bool> = lookup_mask.iter().map(|&m| m != 0).collect();
    extend(buf, &mut lookup_mask, w, h, margin_px, byte);
    let mut n = 0;
    for i in 0..w * h {
        let filled = written[i] || (!before[i] && lookup_mask[i] != 0);
        mask[i] = if orig[i] != 0 { orig[i] } else if filled { MASK_MARGIN } else { MASK_NULL };
        n += (orig[i] == 0 && filled) as usize;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The heap steps give a valid min-heap order when the start vector is a heap.
    #[test]
    fn heap_pops_in_order() {
        let mut v: Vec<Active> = vec![];
        let mut s = 7u32;
        for i in 0..200 {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            v.push(Active { distance: ((s >> 16) % 50) as i32, x: i, y: 0 });
            push_heap(&mut v);
        }
        let mut last = -1;
        while !v.is_empty() {
            pop_heap(&mut v);
            let p = v.pop().unwrap();
            assert!(p.distance >= last);
            last = p.distance;
        }
    }

    /// Two triangles of one quad in the middle of the image: the margin fills a ring around it.
    #[test]
    fn adjacent_faces_fills_ring() {
        let (w, h) = (16usize, 16usize);
        let uvq = [[0.25f32, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
        let tris = vec![[0u32, 1, 2], [0, 2, 3]];
        let uv: Vec<[f32; 2]> = tris.iter().flat_map(|t| t.iter().map(|&v| uvq[v as usize])).collect();
        let mut prim = vec![-1i32; w * h];
        let mut mask = vec![0u8; w * h];
        let mut buf = vec![[0f32; 4]; w * h];
        for y in 4..12 {
            for x in 4..12 {
                let i = y * w + x;
                prim[i] = if x >= y { 0 } else { 1 };
                mask[i] = 1;
                buf[i] = [(x * 10) as f32, (y * 10) as f32, 100.0, 255.0];
            }
        }
        let n = adjacent_faces(&mut buf, &mut mask, &prim, w, h, 2, true, &tris, &uv);
        assert!(n > 0);
        assert_eq!(mask[3 * w + 3], MASK_MARGIN);
        assert_eq!(mask[0], MASK_NULL);
    }
}
