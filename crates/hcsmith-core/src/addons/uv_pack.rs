//! `uv_pack` op (UVgami port): pack UV islands.
//! Lane M4b-B owns this file. Add ops with `reg.add(...)` in `register`.
//!
//! The UVgami "Pack" button (uvgami/src/pack.py) does, for each object:
//! 1. find stacks (islands with the same UVs, `similar.find_stacks`) and leave the copies out,
//! 2. `bpy.ops.uv.average_islands_scale()` (when "Average Islands Scale" is on, the default),
//! 3. `bpy.ops.uv.pack_islands(margin=0.001, rotate_method="AXIS_ALIGNED")`,
//! 4. move each copy onto its packed island again.
//!
//! Steps 2 and 3 are ports of Blender 5.2: `uv_parametrizer_average` (geometry/intern/
//! uv_parametrizer.cc), `bm_mesh_calc_uv_islands` + `BM_mesh_calc_face_groups` (editors/uvedit/
//! uvedit_islands.cc, bmesh/intern/bmesh_query.cc), `uvedit_pack_islands_multi` (editors/uvedit/
//! uvedit_unwrap_ops.cc) and `pack_islands` (geometry/intern/uv_pack.cc, in `uv_pack/engine.rs`).
//!
//! UVs are in the Blender convention inside this file (v up): glTF `v` is `1 - v`.

pub mod boxpack;
pub mod engine;
pub mod hull;

use crate::mesh::MeshData;
use crate::ops::{Args, Ctx, OpSpec, PType, Registry, choice, opt};
use crate::{Error, Result};
use engine::{F2, MarginMethod, PackIsland, Params, RotationMethod, ShapeMethod, mul_v2_m2_add_v2v2};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

/// Options of one pack run (the `uv_pack` op parameters).
#[derive(Clone, Debug)]
pub struct PackOptions {
    /// UV attribute (glTF semantic), for example TEXCOORD_0.
    pub uv: String,
    pub margin: f32,
    pub margin_method: MarginMethod,
    pub rotate: bool,
    pub rotate_method: RotationMethod,
    pub shape_method: ShapeMethod,
    pub scale: bool,
    pub merge_overlap: bool,
    /// `uv.average_islands_scale` before the pack (UVgami "Average Islands Scale").
    pub average_scale: bool,
    /// UVgami stacks: islands with the same UVs stay on top of each other.
    pub keep_stacks: bool,
    /// Run `uv.pack_islands` (false: only the average step, like `uv.average_islands_scale`).
    pub pack: bool,
}

impl PackOptions {
    /// The UVgami Pack defaults (props.margin 0.001, fix_scale on, AXIS_ALIGNED, and the
    /// `uv.pack_islands` defaults for the other options).
    pub fn uvgami() -> PackOptions {
        PackOptions {
            uv: "TEXCOORD_0".into(),
            margin: 0.001,
            margin_method: MarginMethod::Scaled,
            rotate: true,
            rotate_method: RotationMethod::AxisAligned,
            shape_method: ShapeMethod::Concave,
            scale: true,
            merge_overlap: false,
            average_scale: true,
            keep_stacks: true,
            pack: true,
        }
    }

    fn params(&self) -> Params {
        Params {
            rotate_method: if self.rotate { self.rotate_method } else { RotationMethod::None },
            scale_to_fit: self.scale,
            merge_overlap: self.merge_overlap,
            margin: self.margin,
            margin_method: self.margin_method,
            shape_method: self.shape_method,
            ..Params::default()
        }
    }
}

/// The faces (triangles) of one object, over all its primitives, in Blender face order (the glTF
/// importer adds the primitives in order).
struct Faces {
    /// Global vertex id of each corner (primitive base + vertex index).
    vert: Vec<u32>,
    /// UV of each corner (Blender convention).
    uv: Vec<F2>,
    /// Position of each corner (local space, Blender axes: glTF (x, y, z) -> (x, -z, y), as the
    /// Blender glTF import makes them; the float sums depend on the axis order).
    co: Vec<[f32; 3]>,
}

impl Faces {
    fn len(&self) -> usize {
        self.vert.len() / 3
    }
}

fn read_faces(prims: &[&mut MeshData], uv: &str) -> Result<Faces> {
    let mut f = Faces { vert: Vec::new(), uv: Vec::new(), co: Vec::new() };
    let mut base = 0u32;
    for md in prims {
        let a = md.attr(uv).ok_or_else(|| Error::msg(format!("op 'uv_pack': a primitive has no {uv}; make UVs first (uv_unwrap)")))?;
        for &i in &md.indices {
            let r = a.row(i as usize);
            f.vert.push(base + i);
            f.uv.push([r[0], 1.0 - r[1]]);
            let p = md.pos(i as usize);
            f.co.push([p.x, -p.z, p.y]);
        }
        base += md.vertex_count() as u32;
    }
    Ok(f)
}

/// Write the corner UVs back. Blender keeps a UV for each face corner; a glTF vertex has one UV. When
/// the corners of one vertex get different UVs (a vertex that touches two islands at one point, or a
/// stacked copy), the vertex is split: the first UV keeps the vertex, each other UV gets a copy.
fn write_faces(prims: &mut [&mut MeshData], uv: &str, f: &Faces) {
    let mut base = 0u32;
    let mut k = 0usize;
    for md in prims.iter_mut() {
        let n = md.vertex_count();
        if md.attr(uv).is_none() {
            base += n as u32;
            continue;
        }
        let mut first: Vec<Option<F2>> = vec![None; n];
        let mut copies: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut new_to_old: Vec<u32> = (0..n as u32).collect();
        let mut new_uv: Vec<F2> = vec![[0.0, 0.0]; n];
        let mut idx = md.indices.clone();
        for slot in idx.iter_mut() {
            let i = *slot as usize;
            debug_assert_eq!(f.vert[k], base + i as u32);
            let u = f.uv[k];
            k += 1;
            match first[i] {
                None => {
                    first[i] = Some(u);
                    new_uv[i] = u;
                }
                Some(v) if v[0].to_bits() == u[0].to_bits() && v[1].to_bits() == u[1].to_bits() => {}
                Some(_) => {
                    let key = (i as u32, u[0].to_bits(), u[1].to_bits());
                    let j = *copies.entry(key).or_insert_with(|| {
                        new_to_old.push(i as u32);
                        new_uv.push(u);
                        (new_to_old.len() - 1) as u32
                    });
                    *slot = j;
                }
            }
        }
        if new_to_old.len() > n {
            let (attrs, targets) = md.gather_vertices(&new_to_old);
            md.attrs = attrs;
            md.targets = targets;
            md.indices = idx;
        }
        if let Some(a) = md.attr_mut(uv) {
            for (i, u) in new_uv.iter().enumerate() {
                if i < n && first[i].is_none() {
                    continue;
                }
                let r = a.row_mut(i);
                r[0] = u[0];
                r[1] = 1.0 - u[1];
            }
        }
        base += n as u32;
    }
}

/// Edges: key (min vertex, max vertex) -> faces in creation order.
fn edge_faces(f: &Faces, face_ok: impl Fn(usize) -> bool) -> HashMap<(u32, u32), Vec<u32>> {
    let mut m: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for fi in 0..f.len() {
        if !face_ok(fi) {
            continue;
        }
        for c in 0..3 {
            let (a, b) = (f.vert[fi * 3 + c], f.vert[fi * 3 + (c + 1) % 3]);
            m.entry((a.min(b), a.max(b))).or_default().push(fi as u32);
        }
    }
    m
}

/// `BM_loop_uv_share_edge_check` for face `fa` corner `ca` (edge ca -> ca+1) and the same edge in
/// face `fb`.
fn uv_share_edge(f: &Faces, fa: usize, ca: usize, fb: usize) -> bool {
    let va = f.vert[fa * 3 + ca];
    let va_next = f.vert[fa * 3 + (ca + 1) % 3];
    let a_curr = f.uv[fa * 3 + ca];
    let a_next = f.uv[fa * 3 + (ca + 1) % 3];
    // The loop of fb on the same edge: the corner whose vertex is one end and next is the other.
    for cb in 0..3 {
        let v = f.vert[fb * 3 + cb];
        let vn = f.vert[fb * 3 + (cb + 1) % 3];
        if (v == va && vn == va_next) || (v == va_next && vn == va) {
            let (mut b_curr, mut b_next) = (f.uv[fb * 3 + cb], f.uv[fb * 3 + (cb + 1) % 3]);
            if v != va {
                std::mem::swap(&mut b_curr, &mut b_next);
            }
            return a_curr == b_curr && a_next == b_next;
        }
    }
    false
}

/// `bm_mesh_calc_uv_islands` (with `BM_mesh_calc_face_groups`, step over edges): islands of the
/// selected faces, each a list of faces in Blender's order.
fn calc_uv_islands(f: &Faces, selected: &[bool]) -> Vec<Vec<usize>> {
    let edges = edge_faces(f, |_| true);
    let nf = f.len();
    let mut tag: Vec<bool> = selected.iter().map(|&s| !s).collect();
    let mut groups = Vec::new();
    let mut next = 0usize;
    loop {
        while next < nf && tag[next] {
            next += 1;
        }
        if next >= nf {
            break;
        }
        tag[next] = true;
        let mut stack = vec![next];
        let mut group = Vec::new();
        while let Some(fc) = stack.pop() {
            group.push(fc);
            for c in 0..3 {
                let (a, b) = (f.vert[fc * 3 + c], f.vert[fc * 3 + (c + 1) % 3]);
                let owners = &edges[&(a.min(b), a.max(b))];
                if owners.len() < 2 {
                    continue;
                }
                // Radial cycle: the faces of the edge in creation order, from the one after fc.
                let start = owners.iter().position(|&o| o as usize == fc).unwrap_or(0);
                for k in 1..owners.len() {
                    let other = owners[(start + k) % owners.len()] as usize;
                    if other == fc {
                        continue;
                    }
                    if uv_share_edge(f, fc, c, other) && !tag[other] {
                        tag[other] = true;
                        stack.push(other);
                    }
                }
            }
        }
        groups.push(group);
    }
    groups
}

/// `area_tri_v3` (cross_tri_v3 of v1-v2, v2-v3).
fn area_tri_v3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let n1 = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let n2 = [b[0] - c[0], b[1] - c[1], b[2] - c[2]];
    let n = [n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]];
    (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() * 0.5
}

fn uv_area_signed(a: F2, b: F2, c: F2) -> f32 {
    0.5 * (((b[0] - a[0]) * (c[1] - a[1])) - ((c[0] - a[0]) * (b[1] - a[1])))
}

/// `PHashSizes` of uv_parametrizer.cc.
const PHASH_SIZES: [usize; 21] = [1, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031, 2053, 4099, 8209, 16411, 32771, 65537, 131101, 262147, 524309, 1048583];

/// The list order of a Blender `PHash` (`phash_new(list, 1)` + `phash_insert` for each key in order):
/// a new bucket puts its key at the list head, a used bucket puts it after the bucket's first key,
/// and at `size > 3 * cursize` the hash grows and inserts the list again in list order.
fn phash_list(keys: &[usize], key_limit: usize) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let mut next = vec![NONE; key_limit];
    let mut head = NONE;
    let mut cid = 0usize;
    let mut cursize = PHASH_SIZES[0];
    let mut buckets: Vec<usize> = vec![NONE; cursize];
    let mut size = 0usize;
    let mut pending: Vec<usize> = keys.iter().rev().copied().collect();
    while let Some(k) = pending.pop() {
        let h = k % cursize;
        if buckets[h] == NONE {
            buckets[h] = k;
            next[k] = head;
            head = k;
        } else {
            next[k] = next[buckets[h]];
            next[buckets[h]] = k;
        }
        size += 1;
        if size > cursize * 3 {
            // Rehash: insert the current list again, in list order, before the keys that wait.
            let mut cur = Vec::with_capacity(size);
            let mut x = head;
            while x != NONE {
                cur.push(x);
                x = next[x];
            }
            cid += 1;
            cursize = PHASH_SIZES.get(cid).copied().unwrap_or(cursize * 2 + 1);
            buckets = vec![NONE; cursize];
            size = 0;
            head = NONE;
            pending.extend(cur.into_iter().rev());
        }
    }
    let mut out = Vec::with_capacity(keys.len());
    let mut x = head;
    while x != NONE {
        out.push(x);
        x = next[x];
    }
    out
}

/// The charts of a Blender `ParamHandle` (`construct_param_handle_multi` with `topology_from_uvs`, then
/// `uv_parametrizer_construct_end`), as far as `uv_parametrizer_average` needs them.
struct ParamCharts {
    /// Faces of each chart, in the chart list order.
    charts: Vec<Vec<usize>>,
    /// Edge `3 * face + k`: the corner (index into `Faces`) of its vertex.
    vert: Vec<usize>,
    /// The next edge of the face.
    next: Vec<usize>,
    /// Number of edges in the vertex fan (`PVert`) of each edge.
    fan: Vec<u32>,
}

/// Port of `p_face_exists` + `p_face_add_construct` (into a `PHash`), `p_connect_pairs` (with
/// `p_edge_has_pair`, `p_edge_implicit_seam`, `p_face_flip`) and the fans of `p_split_vert`.
fn param_charts(f: &Faces, faces: &[usize]) -> ParamCharts {
    let nf = f.len();
    let key = |c: usize| f.vert[c];
    let mut vert: Vec<usize> = (0..nf * 3).collect();
    let mut next: Vec<usize> = (0..nf * 3).map(|e| e - e % 3 + (e % 3 + 1) % 3).collect();
    // p_face_exists: a triangle with the same vertices as an added one is not added.
    let mut seen = std::collections::HashSet::new();
    let mut keys = Vec::new();
    let mut sorted: Vec<usize> = faces.to_vec();
    sorted.sort_unstable();
    for &fi in &sorted {
        let mut k = [key(fi * 3), key(fi * 3 + 1), key(fi * 3 + 2)];
        k.sort_unstable();
        if seen.insert(k) {
            keys.push(fi);
        }
    }
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for &fi in &keys {
        for k in 0..3 {
            let (a, b) = (key(fi * 3 + k), key(fi * 3 + (k + 1) % 3));
            edges.entry((a.min(b), a.max(b))).or_default().push(fi * 3 + k);
        }
    }
    let list = phash_list(&keys, nf);
    let mut pair: Vec<Option<usize>> = vec![None; nf * 3];
    let mut connected = vec![false; nf];
    let mut chart_of = vec![usize::MAX; nf];
    let mut ncharts = 0usize;
    let implicit_seam = |vert: &Vec<usize>, next: &Vec<usize>, e: usize, ep: usize| -> bool {
        let (uv1, uv2) = (f.uv[vert[e]], f.uv[vert[next[e]]]);
        let (uvp1, uvp2) = if key(vert[e]) == key(vert[ep]) { (f.uv[vert[ep]], f.uv[vert[next[ep]]]) } else { (f.uv[vert[next[ep]]], f.uv[vert[ep]]) };
        let lim = 0.00001f32;
        (uv1[0] - uvp1[0]).abs() > lim || (uv1[1] - uvp1[1]).abs() > lim || (uv2[0] - uvp2[0]).abs() > lim || (uv2[1] - uvp2[1]).abs() > lim
    };
    for &first in &list {
        if connected[first] {
            continue;
        }
        let mut stack = vec![first * 3];
        while let Some(e) = stack.pop() {
            let e1 = next[e];
            let e2 = next[e1];
            let fc = e / 3;
            connected[fc] = true;
            chart_of[fc] = ncharts;
            for x in [e, e1, e2] {
                if pair[x].is_some() {
                    continue;
                }
                // p_edge_has_pair
                let (k1, k2) = (key(vert[x]), key(vert[next[x]]));
                let mut r: Option<usize> = None;
                let mut ok = true;
                for &pe in &edges[&(k1.min(k2), k1.max(k2))] {
                    if pe == x {
                        continue;
                    }
                    if r.is_some() || implicit_seam(&vert, &next, x, pe) {
                        ok = false;
                        break;
                    }
                    r = Some(pe);
                }
                let Some(pe) = r.filter(|_| ok) else { continue };
                if key(vert[x]) == key(vert[pe]) {
                    if pair[next[pe]].is_some() || pair[next[next[pe]]].is_some() {
                        continue;
                    }
                    // p_face_flip(pe's face)
                    let g1 = (pe / 3) * 3;
                    let g2 = next[g1];
                    let g3 = next[g2];
                    let (v1, v2, v3) = (vert[g1], vert[g2], vert[g3]);
                    vert[g1] = v2;
                    next[g1] = g3;
                    vert[g2] = v3;
                    next[g2] = g1;
                    vert[g3] = v1;
                    next[g3] = g2;
                }
                pair[x] = Some(pe);
                pair[pe] = Some(x);
                if !connected[pe / 3] {
                    stack.push(pe);
                }
            }
        }
        ncharts += 1;
    }
    let mut charts: Vec<Vec<usize>> = vec![Vec::new(); ncharts];
    for &fi in list.iter().rev() {
        charts[chart_of[fi]].push(fi);
    }
    // Fans: the wheel of an edge goes to `e->next->next->pair`.
    let mut parent: Vec<usize> = (0..nf * 3).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for &fi in &keys {
        for k in 0..3 {
            let e = fi * 3 + k;
            if let Some(w) = pair[next[next[e]]] {
                let (a, b) = (find(&mut parent, e), find(&mut parent, w));
                if a != b {
                    parent[b] = a;
                }
            }
        }
    }
    let mut count: HashMap<usize, u32> = HashMap::new();
    for &fi in &keys {
        for k in 0..3 {
            *count.entry(find(&mut parent, fi * 3 + k)).or_default() += 1;
        }
    }
    let mut fan = vec![0u32; nf * 3];
    for &fi in &keys {
        for k in 0..3 {
            fan[fi * 3 + k] = count[&find(&mut parent, fi * 3 + k)];
        }
    }
    ParamCharts { charts, vert, next, fan }
}

/// `uv_parametrizer_average(handle, ignore_pinned=false, scale_uv=false, shear=false)` on the
/// `ParamHandle` charts (`param_charts`), with the steps that change the float results:
/// - `p_vert_load_pin_select_uvs`: the UV of a chart vertex is the f32 sum of the UVs of its fan
///   edges divided by their count (this can change the last bit), and `p_flush_uvs` writes it back;
/// - the sums follow the chart order and the face order of each chart, and the corner order of
///   flipped faces.
/// Faces that are not in a chart (duplicate triangles) keep their UVs.
fn average_islands_scale(f: &mut Faces, islands: &[Vec<usize>]) {
    if islands.is_empty() {
        return;
    }
    let faces: Vec<usize> = islands.iter().flatten().copied().collect();
    let pc = param_charts(f, &faces);
    // Loaded UV of each edge.
    let mut uv: HashMap<usize, F2> = HashMap::new();
    for ch in &pc.charts {
        for &fi in ch {
            for k in 0..3 {
                let e = fi * 3 + k;
                let u = f.uv[pc.vert[e]];
                let n = pc.fan[e];
                let mut s = [0.0f32, 0.0f32];
                for _ in 0..n {
                    s = [s[0] + u[0], s[1] + u[1]];
                }
                uv.insert(e, [s[0] / n as f32, s[1] / n as f32]);
            }
        }
    }
    let tri = |fi: usize| {
        let e1 = fi * 3;
        let e2 = pc.next[e1];
        [e1, e2, pc.next[e2]]
    };
    let bbox_of = |uv: &HashMap<usize, F2>, ch: &[usize]| {
        let mut mn = [f32::MAX, f32::MAX];
        let mut mx = [-f32::MAX, -f32::MAX];
        for &fi in ch {
            for k in 0..3 {
                let u = uv[&(fi * 3 + k)];
                mn = [mn[0].min(u[0]), mn[1].min(u[1])];
                mx = [mx[0].max(u[0]), mx[1].max(u[1])];
            }
        }
        (mn, mx)
    };
    let nch = pc.charts.len();
    let mut origin = vec![[0.0f32; 2]; nch];
    let mut area3 = vec![0.0f32; nch];
    let mut area_uv = vec![0.0f32; nch];
    let (mut tot3, mut tot_uv) = (0.0f32, 0.0f32);
    for (ci, ch) in pc.charts.iter().enumerate() {
        let (mn, mx) = bbox_of(&uv, ch);
        origin[ci] = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5];
        for &fi in ch {
            let [a, b, c] = tri(fi);
            area3[ci] += area_tri_v3(f.co[pc.vert[a]], f.co[pc.vert[b]], f.co[pc.vert[c]]);
            area_uv[ci] += uv_area_signed(uv[&a], uv[&b], uv[&c]).abs();
        }
        tot3 += area3[ci];
        tot_uv += area_uv[ci];
    }
    if tot3 != 0.0 && tot_uv != 0.0 {
        let tot_fac = tot3 / tot_uv;
        for (ci, ch) in pc.charts.iter().enumerate() {
            if area3[ci] != 0.0 && area_uv[ci] != 0.0 {
                let fac = area3[ci] / area_uv[ci];
                let s = (fac / tot_fac).sqrt();
                if s != 1.0 {
                    for &fi in ch {
                        for k in 0..3 {
                            let u = uv.get_mut(&(fi * 3 + k)).unwrap();
                            *u = [u[0] * s, u[1] * s];
                        }
                    }
                }
                let (mn, mx) = bbox_of(&uv, ch);
                let mid = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5];
                let t = [origin[ci][0] - mid[0], origin[ci][1] - mid[1]];
                for &fi in ch {
                    for k in 0..3 {
                        let u = uv.get_mut(&(fi * 3 + k)).unwrap();
                        *u = [u[0] + t[0], u[1] + t[1]];
                    }
                }
            }
        }
    }
    // p_flush_uvs (blend 0): every edge writes its vertex UV to its corner.
    for (e, u) in uv {
        f.uv[pc.vert[e]] = u;
    }
}

/// A UVgami stack (`pack.Stack`).
struct Stack {
    /// Exact kept UV (bits) -> (face, corner), first occurrence.
    kept_loops: HashMap<(u32, u32), (usize, usize)>,
    anchor_loop: (usize, usize),
    reference_loop: (usize, usize),
    anchor: (f64, f64),
    reference: (f64, f64),
    duplicate_faces: Vec<usize>,
}

/// Python `round(x, 9)` for a float.
fn round9(x: f32) -> u64 {
    let s = format!("{:.9}", x as f64);
    let v: f64 = s.parse().unwrap_or(x as f64);
    // -0.0 and 0.0 compare equal in Python tuples.
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// `island_stacks`: union-find islands over manifold edges (`islands_from_uvs`), then
/// `find_stacks` (same sorted UVs rounded to 9 decimals).
fn island_stacks(f: &Faces) -> Vec<Stack> {
    let nf = f.len();
    let edges = edge_faces(f, |_| true);
    let mut parent: Vec<usize> = (0..nf).collect();
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    // Edge order does not change the groups; the face lists below are in face order.
    for (_, owners) in edges.iter() {
        if owners.len() != 2 {
            continue;
        }
        let (fa, fb) = (owners[0] as usize, owners[1] as usize);
        // A torn edge (different UVs on the two sides) does not join.
        let ca = (0..3).find(|&c| {
            let (a, b) = (f.vert[fa * 3 + c], f.vert[fa * 3 + (c + 1) % 3]);
            edges.get(&(a.min(b), a.max(b))).is_some_and(|o| o.contains(&(fb as u32)))
        });
        let Some(ca) = ca else { continue };
        if !uv_share_edge(f, fa, ca, fb) {
            continue;
        }
        let (a, b) = (root(&mut parent, fa), root(&mut parent, fb));
        if a != b {
            parent[a] = b;
        }
    }
    let mut members: Vec<Vec<usize>> = Vec::new();
    let mut slot: HashMap<usize, usize> = HashMap::new();
    for fi in 0..nf {
        let r = root(&mut parent, fi);
        let s = *slot.entry(r).or_insert_with(|| {
            members.push(Vec::new());
            members.len() - 1
        });
        members[s].push(fi);
    }
    let mut by_key: Vec<(Vec<(u64, u64)>, Vec<usize>)> = Vec::new();
    let mut key_slot: HashMap<Vec<(u64, u64)>, usize> = HashMap::new();
    for (gi, g) in members.iter().enumerate() {
        let mut key: Vec<(u64, u64)> = g.iter().flat_map(|&fi| (0..3).map(move |c| fi * 3 + c)).map(|k| (round9(f.uv[k][0]), round9(f.uv[k][1]))).collect();
        key.sort_unstable();
        if let Some(&s) = key_slot.get(&key) {
            by_key[s].1.push(gi);
        } else {
            key_slot.insert(key.clone(), by_key.len());
            by_key.push((key, vec![gi]));
        }
    }
    let mut stacks = Vec::new();
    for (_, gs) in by_key {
        if gs.len() < 2 {
            continue;
        }
        let kept = &members[gs[0]];
        let c = |fi: usize, ci: usize| (f.uv[fi * 3 + ci][0] as f64, f.uv[fi * 3 + ci][1] as f64);
        let anchor_loop = (kept[0], 0);
        let anchor = c(kept[0], 0);
        let mut reference_loop = (kept[0], 0);
        let mut best = -1.0f64;
        for &fi in kept {
            for ci in 0..3 {
                let p = c(fi, ci);
                let d = ((p.0 - anchor.0).powi(2) + (p.1 - anchor.1).powi(2)).sqrt();
                if d > best {
                    best = d;
                    reference_loop = (fi, ci);
                }
            }
        }
        let reference = c(reference_loop.0, reference_loop.1);
        if reference == anchor {
            continue;
        }
        let mut kept_loops = HashMap::new();
        for &fi in kept {
            for ci in 0..3 {
                let u = f.uv[fi * 3 + ci];
                kept_loops.entry((u[0].to_bits(), u[1].to_bits())).or_insert((fi, ci));
            }
        }
        let duplicate_faces = gs[1..].iter().flat_map(|&g| members[g].iter().copied()).collect();
        stacks.push(Stack { kept_loops, anchor_loop, reference_loop, anchor, reference, duplicate_faces });
    }
    stacks
}

/// `_move_duplicates_onto_kept_island` (complex arithmetic in double, as Python).
fn move_duplicates(f: &mut Faces, stacks: &[Stack]) {
    for st in stacks {
        let uv = |f: &Faces, l: (usize, usize)| (f.uv[l.0 * 3 + l.1][0] as f64, f.uv[l.0 * 3 + l.1][1] as f64);
        let new_anchor = uv(f, st.anchor_loop);
        let r = uv(f, st.reference_loop);
        let num = (r.0 - new_anchor.0, r.1 - new_anchor.1);
        let den = (st.reference.0 - st.anchor.0, st.reference.1 - st.anchor.1);
        let ratio = cdiv(num, den);
        let exact: HashMap<(u32, u32), F2> = st.kept_loops.iter().map(|(k, &(fi, ci))| (*k, f.uv[fi * 3 + ci])).collect();
        for &fi in &st.duplicate_faces {
            for ci in 0..3 {
                let old = f.uv[fi * 3 + ci];
                let snapped = match exact.get(&(old[0].to_bits(), old[1].to_bits())) {
                    Some(s) => *s,
                    None => {
                        let d = (old[0] as f64 - st.anchor.0, old[1] as f64 - st.anchor.1);
                        let m = cmul(ratio, d);
                        [(new_anchor.0 + m.0) as f32, (new_anchor.1 + m.1) as f32]
                    }
                };
                f.uv[fi * 3 + ci] = snapped;
            }
        }
    }
}

fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// Python complex division (Smith's method, as CPython `_Py_c_quot`).
fn cdiv(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (abs_br, abs_bi) = (b.0.abs(), b.1.abs());
    if abs_br >= abs_bi {
        if abs_br == 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let ratio = b.1 / b.0;
        let denom = b.0 + b.1 * ratio;
        ((a.0 + a.1 * ratio) / denom, (a.1 - a.0 * ratio) / denom)
    } else {
        let ratio = b.0 / b.1;
        let denom = b.0 * ratio + b.1;
        ((a.0 * ratio + a.1) / denom, (a.1 * ratio - a.0) / denom)
    }
}

/// `uvedit_pack_islands_multi` for the selected faces (no pins, UDIM base offset 0).
fn pack_faces(f: &mut Faces, islands: &[Vec<usize>], o: &PackOptions) -> f32 {
    let params = o.params();
    let mut pack: Vec<PackIsland> = islands
        .iter()
        .enumerate()
        .map(|(i, faces)| {
            let mut p = PackIsland::new();
            p.caller_index = i as i32;
            for &fi in faces {
                p.add_polygon(&[f.uv[fi * 3], f.uv[fi * 3 + 1], f.uv[fi * 3 + 2]]);
            }
            p
        })
        .collect();
    let scale = engine::pack_islands(&mut pack, &params);
    for p in &pack {
        let island = &islands[p.caller_index as usize];
        let s = if p.can_scale(&params) { scale } else { 1.0 };
        let m = p.build_transformation(s, p.angle as f64);
        let (inv, _) = engine::invert_m2_m2(&m);
        let base = engine::mul_m2_v2(&inv, params.udim_base_offset);
        let pre = [base[0] + p.pre_translate[0], base[1] + p.pre_translate[1]];
        for &fi in island {
            for c in 0..3 {
                f.uv[fi * 3 + c] = mul_v2_m2_add_v2v2(&m, f.uv[fi * 3 + c], pre);
            }
        }
    }
    scale
}

/// Pack the UV islands of these primitives together (one object, or all objects with
/// `combine`). Returns stats.
pub fn pack_prims(prims: &mut [&mut MeshData], o: &PackOptions) -> Result<Value> {
    let mut f = read_faces(prims, &o.uv)?;
    let nf = f.len();
    if nf == 0 {
        return Ok(json!({"islands": 0}));
    }
    let stacks = if o.keep_stacks { island_stacks(&f) } else { Vec::new() };
    let mut selected = vec![true; nf];
    for s in &stacks {
        for &fi in &s.duplicate_faces {
            selected[fi] = false;
        }
    }
    let mut islands = calc_uv_islands(&f, &selected);
    if o.average_scale {
        average_islands_scale(&mut f, &islands);
        // `uv.pack_islands` is a second operator: it finds the islands again on the averaged UVs (a
        // ParamHandle chart can be smaller than an island, and then shared edges get two UVs).
        islands = calc_uv_islands(&f, &selected);
    }
    let scale = if o.pack { pack_faces(&mut f, &islands, o) } else { 1.0 };
    move_duplicates(&mut f, &stacks);
    write_faces(prims, &o.uv, &f);
    let stats = layout_stats(&f, &selected);
    Ok(json!({"islands": islands.len(), "stacked_copies": stacks.iter().map(|s| s.duplicate_faces.len()).sum::<usize>(), "scale": scale, "uv_area": stats.0, "bounds": stats.1}))
}

/// Sum of |UV area| of the packed faces, and the UV bounds.
fn layout_stats(f: &Faces, selected: &[bool]) -> (f64, [f32; 4]) {
    let mut area = 0.0f64;
    let mut mn = [f32::MAX, f32::MAX];
    let mut mx = [-f32::MAX, -f32::MAX];
    for fi in 0..f.len() {
        if !selected[fi] {
            continue;
        }
        area += uv_area_signed(f.uv[fi * 3], f.uv[fi * 3 + 1], f.uv[fi * 3 + 2]).abs() as f64;
        for c in 0..3 {
            let u = f.uv[fi * 3 + c];
            mn = [mn[0].min(u[0]), mn[1].min(u[1])];
            mx = [mx[0].max(u[0]), mx[1].max(u[1])];
        }
    }
    (area, [mn[0], mn[1], mx[0], mx[1]])
}

fn rotation_method(s: &str) -> RotationMethod {
    match s {
        "ANY" => RotationMethod::Any,
        "CARDINAL" => RotationMethod::Cardinal,
        "AXIS_ALIGNED_X" => RotationMethod::AxisAlignedX,
        "AXIS_ALIGNED_Y" => RotationMethod::AxisAlignedY,
        _ => RotationMethod::AxisAligned,
    }
}

/// Pack options from the `uv_pack` op arguments.
pub fn options_from_args(a: &Args) -> Result<PackOptions> {
    let mut o = PackOptions::uvgami();
    let rm = a.str("rotate_method");
    o.rotate = rm != "NONE";
    o.rotate_method = rotation_method(&rm);
    o.shape_method = match a.str("shape_method").as_str() {
        "AABB" => ShapeMethod::Aabb,
        "CONVEX" => ShapeMethod::Convex,
        _ => ShapeMethod::Concave,
    };
    o.average_scale = a.bool("average_scale");
    o.keep_stacks = a.bool("keep_stacks");
    if let Some(px) = a.opt_num("margin_px") {
        let size = a.num("size_px");
        if size <= 0.0 || px < 0.0 {
            return Err(Error::msg("op 'uv_pack': margin_px must be >= 0 and size_px > 0"));
        }
        o.margin_method = MarginMethod::Fraction;
        o.margin = (px / size) as f32;
    } else {
        o.margin = a.num("margin") as f32;
        o.margin_method = MarginMethod::Scaled;
    }
    if !(0.0..=1.0).contains(&o.margin) {
        return Err(Error::msg(format!("op 'uv_pack': margin must be in 0..1 (got {})", o.margin)));
    }
    Ok(o)
}

/// Pack the objects of `nodes`: one pack for each object, or one for all with `combine`.
pub fn pack_nodes(ctx: &mut Ctx, nodes: &[usize], o: &PackOptions, combine: bool) -> Result<Value> {
    let groups: Vec<Vec<usize>> = if combine { vec![nodes.to_vec()] } else { nodes.iter().map(|&n| vec![n]).collect() };
    let mut out = Vec::new();
    for g in groups {
        let mut meshes = Vec::new();
        for &n in &g {
            if ctx.scene.node_mesh(n).is_none() {
                continue;
            }
            let m = ctx.scene.make_mesh_unique(n)?;
            if !meshes.iter().any(|(mm, _): &(usize, Vec<MeshData>)| *mm == m) {
                meshes.push((m, ctx.scene.read_mesh(m)?));
            }
        }
        let mut refs: Vec<&mut MeshData> = meshes.iter_mut().flat_map(|(_, p)| p.iter_mut().filter(|md| md.mode == 4)).collect();
        let r = pack_prims(&mut refs, o)?;
        drop(refs);
        for (m, prims) in &meshes {
            ctx.scene.write_mesh(*m, prims)?;
        }
        let names: Vec<String> = g.iter().map(|&n| ctx.scene.node_name(n)).collect();
        out.push(json!({"objects": names, "result": r}));
    }
    Ok(json!(out))
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "uv_pack",
        group: "model",
        doc: "UVgami Pack: average island scale + Blender pack_islands.",
        params: vec![
            opt("objects", PType::StrList, json!("*"), "objects"),
            opt("margin", PType::Num, json!(0.001), "gap (SCALED)"),
            opt("margin_px", PType::Num, Value::Null, "gap in px"),
            opt("size_px", PType::Num, json!(1024.0), "texture px"),
            choice("rotate_method", Some("AXIS_ALIGNED"), &["NONE", "AXIS_ALIGNED", "CARDINAL", "ANY"], "rotation"),
            choice("shape_method", Some("CONCAVE"), &["CONCAVE", "CONVEX", "AABB"], "shape"),
            opt("average_scale", PType::Bool, json!(true), "first"),
            opt("keep_stacks", PType::Bool, json!(true), "copies stay stacked"),
            opt("combine", PType::Bool, json!(false), "one layout"),
        ],
        run: Arc::new(|ctx, a| {
            let nodes = crate::builtin::sel(ctx, a, "objects")?;
            let o = options_from_args(a)?;
            pack_nodes(ctx, &nodes, &o, a.bool("combine"))
        }),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    /// A strip of separate quads with UVs in a row (each quad is an island).
    fn quads(n: usize) -> MeshData {
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        let mut uv = Vec::new();
        for k in 0..n {
            let s = 1.0 + (k % 3) as f32 * 0.5;
            let x = k as f32 * 4.0;
            let b = pos.len() as u32;
            pos.extend([Vec3::new(x, 0.0, 0.0), Vec3::new(x + s, 0.0, 0.0), Vec3::new(x + s, s, 0.0), Vec3::new(x, s, 0.0)]);
            uv.extend([x, 0.0, x + s, 0.0, x + s, s, x, s]);
            idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let mut md = MeshData::from_positions(&pos, idx);
        md.set_attr(crate::mesh::Attribute::new("TEXCOORD_0", 2, uv));
        md
    }

/// Two triangles that share only one vertex are two islands. After the pack the shared vertex has
    /// two UVs, so `uv_pack` splits it, and the triangles keep their own UVs (no stretched triangle).
    #[test]
    fn vertex_on_two_islands_is_split() {
        let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(2.0, 1.0, 0.0), Vec3::new(2.0, 2.0, 0.0)];
        let mut md = MeshData::from_positions(&pos, vec![0, 1, 2, 2, 3, 4]);
        md.set_attr(crate::mesh::Attribute::new("TEXCOORD_0", 2, vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0]));
        pack_prims(&mut [&mut md], &PackOptions::uvgami()).unwrap();
        assert_eq!(md.vertex_count(), 6);
        let uv = md.attr("TEXCOORD_0").unwrap();
        for t in md.indices.chunks_exact(3) {
            let p = |i: u32| [uv.data[2 * i as usize], uv.data[2 * i as usize + 1]];
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            let area = ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * 0.5;
            assert!(area > 0.05 && area < 0.5, "area {area}");
            for v in [a, b, c] {
                assert!((0.0..=1.0).contains(&v[0]) && (0.0..=1.0).contains(&v[1]));
            }
        }
        let p = md.pos(md.indices[2] as usize);
        let q = md.pos(md.indices[3] as usize);
        assert_eq!(p, q);
        assert_ne!(md.indices[2], md.indices[3]);
    }

        /// The `PHash` list order (the Python model of `phash_insert` gives the same order as Blender on
    /// the gate meshes: the average step is then bit-equal).
    #[test]
    fn phash_list_order() {
        let all: Vec<usize> = (0..20).collect();
        assert_eq!(phash_list(&all, 20), vec![6, 17, 12, 1, 7, 18, 9, 3, 14, 13, 2, 8, 19, 0, 11, 10, 15, 4, 5, 16]);
        assert_eq!(phash_list(&[0, 2, 3, 5, 7, 8, 9, 12, 13, 17], 18), vec![9, 5, 0, 13, 3, 8, 7, 12, 2, 17]);
    }

    #[test]
    fn packs_islands_without_overlap() {
        let mut md = quads(12);
        let r = pack_prims(&mut [&mut md], &PackOptions::uvgami()).unwrap();
        assert_eq!(r["islands"], 12);
        let uv = md.attr("TEXCOORD_0").unwrap();
        for i in 0..md.vertex_count() {
            let p = uv.row(i);
            assert!(p[0] >= -1e-5 && p[0] <= 1.0 + 1e-5 && p[1] >= -1e-5 && p[1] <= 1.0 + 1e-5, "{p:?}");
        }
        // Boxes of the islands do not overlap.
        let boxes: Vec<[f32; 4]> = (0..12)
            .map(|k| {
                let rows: Vec<&[f32]> = (0..4).map(|j| uv.row(k * 4 + j)).collect();
                let xs = rows.iter().map(|r| r[0]);
                let ys = rows.iter().map(|r| r[1]);
                [xs.clone().fold(f32::MAX, f32::min), ys.clone().fold(f32::MAX, f32::min), xs.fold(f32::MIN, f32::max), ys.fold(f32::MIN, f32::max)]
            })
            .collect();
        for i in 0..12 {
            for j in 0..i {
                let (a, b) = (boxes[i], boxes[j]);
                let sep = a[2] <= b[0] + 1e-6 || b[2] <= a[0] + 1e-6 || a[3] <= b[1] + 1e-6 || b[3] <= a[1] + 1e-6;
                assert!(sep, "{i} {j} {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn stacked_copy_follows_its_island() {
        let mut md = quads(3);
        // Island 2 gets the UVs of island 0: a stack.
        let uv = md.attr_mut("TEXCOORD_0").unwrap();
        for j in 0..4 {
            let r = uv.row(j).to_vec();
            uv.row_mut(8 + j).copy_from_slice(&r);
        }
        let r = pack_prims(&mut [&mut md], &PackOptions::uvgami()).unwrap();
        assert_eq!(r["islands"], 2);
        let uv = md.attr("TEXCOORD_0").unwrap();
        for j in 0..4 {
            assert_eq!(uv.row(j), uv.row(8 + j));
        }
    }
}
