//! SUBSURF modifier (lane MS-D): a port of Blender 5.2 `MOD_subsurf.cc` with `subdiv_mesh.cc`,
//! `subdiv_foreach.cc` (the element order of the result), `subdiv_converter_mesh.cc` (the OpenSubdiv
//! topology, UV islands from `BKE_mesh_uv_vert_map_create`), and the OpenSubdiv 3.7 Catmark rules
//! (`sdc/catmarkScheme.h`, `far/topologyRefinerFactory.cpp`, `vtr/fvarLevel.cpp`).
//!
//! Blender evaluates each result vertex on the OpenSubdiv patches at a ptex coordinate. Each result vertex
//! is a vertex of the uniform refinement at `levels`:
//! - `use_limit_surface = False`: the refined position (uniform refinement, linear patches).
//! - `use_limit_surface = True` (adaptive refinement to `quality`, Gregory end caps): the patch corner value,
//!   which is the limit position of the refined vertex (Catmark limit masks). This is exact when
//!   `levels <= quality`; with `levels > quality` the points inside the Gregory patches of extraordinary
//!   vertices are approximations in Blender (gap, see the lane MS-D gate).
//! - UV maps: face-varying values with the same rules. All 6 `uv_smooth` modes are ported (OpenSubdiv
//!   `FVarLinearInterpolation`, `vtr/fvarLevel.cpp` value tags, `vtr/fvarRefinement.cpp`, and the
//!   sibling order of `completeTopologyFromFaceValues`, see `split_osd_siblings`).
//!
//! The math is in f64. Blender (OpenSubdiv CPU evaluator) uses f32 stencils and patch sums, so the results
//! differ by a few f32 ulps.
// The loops keep the index form of the C and C++ code that they port (easier to compare).
#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop, clippy::too_many_arguments, clippy::excessive_precision)]

use crate::topomesh::{AttrDomain, ColorLayer, Domain, GenericAttr, TopoMesh, UvLayer};
use std::collections::HashMap;

/// Blender `STD_UV_CONNECT_LIMIT`.
const UV_CONNECT_LIMIT: f32 = 0.0001;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// The mesh resolution level (`levels`, or `render_levels` for the render mode). 0 = no change.
    pub levels: u32,
    /// `subdivision_type = SIMPLE`.
    pub simple: bool,
    /// `use_limit_surface`.
    pub limit: bool,
    /// `quality`: the adaptive refinement level of the limit patches (`use_limit_surface` only).
    pub quality: u32,
    /// `boundary_smooth = PRESERVE_CORNERS` (OpenSubdiv VTX_BOUNDARY_EDGE_AND_CORNER).
    pub keep_corners: bool,
    /// `uv_smooth` (OpenSubdiv FVarLinearInterpolation).
    pub uv_mode: FvarMode,
}

/// Blender `uv_smooth` and the OpenSubdiv `Sdc::Options::FVarLinearInterpolation` it gives
/// (`BKE_subdiv_fvar_interpolation_from_uv_smooth`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FvarMode {
    /// SMOOTH_ALL: FVAR_LINEAR_NONE.
    None,
    /// PRESERVE_CORNERS: FVAR_LINEAR_CORNERS_ONLY.
    CornersOnly,
    /// PRESERVE_CORNERS_AND_JUNCTIONS: FVAR_LINEAR_CORNERS_PLUS1.
    CornersPlus1,
    /// PRESERVE_CORNERS_JUNCTIONS_AND_CONCAVE: FVAR_LINEAR_CORNERS_PLUS2.
    CornersPlus2,
    /// PRESERVE_BOUNDARIES: FVAR_LINEAR_BOUNDARIES.
    #[default]
    Boundaries,
    /// NONE: FVAR_LINEAR_ALL.
    All,
}

impl FvarMode {
    /// `FVarLevel::hasSmoothBoundaries`: the values on a split edge are creases.
    fn smooth_boundaries(self) -> bool {
        !matches!(self, FvarMode::Boundaries | FvarMode::All)
    }
}

// ------------------------------------------------------------------------------------------------
// OpenSubdiv refinement (uniform), with ptex coordinates on each face corner
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rule {
    Smooth,
    Crease(u32, u32),
    Corner,
}

/// Face-varying channel of one level: a value id for each face corner.
#[derive(Clone, Default)]
struct Fvar {
    cv: Vec<u32>,
    val: Vec<[f64; 2]>,
    /// Per value: the OpenSubdiv value tag (match, sharp corner or smooth boundary).
    tag: Vec<VTag>,
}

/// `FVarLevel::ValueTag` reduced to the rule of the value (no semi-sharp creases are ported).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum VTag {
    /// The value topology matches the vertex topology: the vertex rule.
    #[default]
    Match,
    /// Mismatched, infinitely sharp: the value does not move.
    Corner,
    /// Mismatched smooth boundary: the crease rule with the two end values of the value span.
    Crease,
}

/// One refinement level.
#[derive(Clone, Default)]
struct Lvl {
    pos: Vec<[f64; 3]>,
    fo: Vec<u32>,
    fv: Vec<u32>,
    /// ptex face of each face and the ptex grid coordinates of each face corner.
    fp: Vec<u32>,
    fxy: Vec<[u32; 2]>,
    /// Vertex sharpness is infinite (OpenSubdiv `_infSharp`): loose edge ends, sharpened corners,
    /// non-manifold vertices. Children keep it.
    inf_v: Vec<bool>,
    /// Non-manifold vertex (OpenSubdiv `_nonManifold`; children keep it).
    nonman_v: Vec<bool>,
    uv: Vec<Fvar>,
}

/// Topology of one level: edges in first use order, adjacency in CSR form.
struct Topo {
    edges: Vec<[u32; 2]>,
    /// Edge of each face corner (from corner k to corner k+1).
    ce: Vec<u32>,
    /// Face of each corner.
    cf: Vec<u32>,
    e_off: Vec<u32>,
    e_c: Vec<u32>,
    ve_off: Vec<u32>,
    ve: Vec<u32>,
    vc_off: Vec<u32>,
    vc: Vec<u32>,
}

fn csr(n: usize, items: impl Iterator<Item = (u32, u32)> + Clone) -> (Vec<u32>, Vec<u32>) {
    let mut off = vec![0u32; n + 1];
    for (k, _) in items.clone() {
        off[k as usize + 1] += 1;
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut fill = off.clone();
    let mut out = vec![0u32; off[n] as usize];
    for (k, v) in items {
        out[fill[k as usize] as usize] = v;
        fill[k as usize] += 1;
    }
    (off, out)
}

impl Lvl {
    fn nv(&self) -> usize {
        self.pos.len()
    }
    fn nf(&self) -> usize {
        self.fo.len() - 1
    }
    fn next(&self, c: usize) -> usize {
        let f = self.cf_of(c);
        if c + 1 == self.fo[f + 1] as usize { self.fo[f] as usize } else { c + 1 }
    }
    fn cf_of(&self, c: usize) -> usize {
        self.fo.partition_point(|&o| o as usize <= c) - 1
    }

    fn topo(&self) -> Topo {
        let nc = self.fv.len();
        let mut cf = vec![0u32; nc];
        for f in 0..self.nf() {
            for c in self.fo[f]..self.fo[f + 1] {
                cf[c as usize] = f as u32;
            }
        }
        let mut map: HashMap<(u32, u32), u32> = HashMap::with_capacity(nc);
        let mut edges: Vec<[u32; 2]> = Vec::new();
        let mut ce = vec![0u32; nc];
        for f in 0..self.nf() {
            let (a, b) = (self.fo[f] as usize, self.fo[f + 1] as usize);
            for c in a..b {
                let n = if c + 1 == b { a } else { c + 1 };
                let (v0, v1) = (self.fv[c], self.fv[n]);
                let key = (v0.min(v1), v0.max(v1));
                let id = *map.entry(key).or_insert_with(|| {
                    edges.push([v0, v1]);
                    (edges.len() - 1) as u32
                });
                ce[c] = id;
            }
        }
        let (e_off, e_c) = csr(edges.len(), (0..nc as u32).map(|c| (ce[c as usize], c)));
        let (ve_off, ve) = csr(self.nv(), edges.iter().enumerate().flat_map(|(e, v)| [(v[0], e as u32), (v[1], e as u32)]));
        let (vc_off, vc) = csr(self.nv(), (0..nc as u32).map(|c| (self.fv[c as usize], c)));
        Topo { edges, ce, cf, e_off, e_c, ve_off, ve, vc_off, vc }
    }
}

impl Topo {
    fn edge_corners(&self, e: usize) -> &[u32] {
        &self.e_c[self.e_off[e] as usize..self.e_off[e + 1] as usize]
    }
    fn v_edges(&self, v: usize) -> &[u32] {
        &self.ve[self.ve_off[v] as usize..self.ve_off[v + 1] as usize]
    }
    fn v_corners(&self, v: usize) -> &[u32] {
        &self.vc[self.vc_off[v] as usize..self.vc_off[v + 1] as usize]
    }
    fn other(&self, e: u32, v: u32) -> u32 {
        let ed = self.edges[e as usize];
        if ed[0] == v { ed[1] } else { ed[0] }
    }
}

/// OpenSubdiv Vtr: an edge is non-manifold if it does not have 1 or 2 faces, if both faces use it in the
/// same direction, or if it is degenerate.
fn nonmanifold_edges(l: &Lvl, t: &Topo) -> Vec<bool> {
    (0..t.edges.len())
        .map(|e| {
            let cs = t.edge_corners(e);
            if t.edges[e][0] == t.edges[e][1] || cs.len() > 2 {
                return true;
            }
            if cs.len() == 2 {
                let d = |c: u32| l.fv[c as usize] == t.edges[e][0];
                return d(cs[0]) == d(cs[1]);
            }
            false
        })
        .collect()
}

/// OpenSubdiv `Level::testVertexNonManifoldCrease` (the port of the sculpt crate subdiv.rs).
fn test_nonmanifold_crease(v: u32, l: &Lvl, t: &Topo, nonman_e: &[bool]) -> bool {
    let mut nm = [u32::MAX; 2];
    for &e in t.v_edges(v as usize) {
        if nonman_e[e as usize] {
            if nm[1] != u32::MAX {
                return false;
            }
            nm[(nm[0] != u32::MAX) as usize] = e;
        } else if t.edge_corners(e as usize).len() != 2 {
            return false;
        }
    }
    if nm[1] == u32::MAX || t.edge_corners(nm[0] as usize).len() != t.edge_corners(nm[1] as usize).len() {
        return false;
    }
    let n_faces = t.v_corners(v as usize).len();
    let mut traversed = 0usize;
    for i in 0..2 {
        let (e_start, e_end) = (nm[i], nm[1 - i]);
        for &c_start in t.edge_corners(e_start as usize) {
            if l.fv[c_start as usize] != v {
                continue;
            }
            let (mut e_next, mut c_next) = (e_start, c_start as usize);
            while e_next != e_end {
                if e_next != e_start {
                    let pair = t.edge_corners(e_next as usize);
                    let other = if t.cf[pair[0] as usize] == t.cf[c_next] { pair[1] } else { pair[0] };
                    c_next = other as usize;
                }
                traversed += 1;
                // the corner of this face whose edge is e_next, then the edge before it
                let f = t.cf[c_next] as usize;
                let (a, b) = (l.fo[f] as usize, l.fo[f + 1] as usize);
                let i_next = (a..b).find(|&c| t.ce[c] == e_next).unwrap_or(a);
                let ip = if i_next > a { i_next - 1 } else { b - 1 };
                e_next = t.ce[ip];
                c_next = ip;
                if e_next == e_start {
                    return false;
                }
            }
        }
    }
    traversed == n_faces
}

/// Non-manifold vertices of the base level (OpenSubdiv `orientIncidentComponents` fails): a non-manifold
/// edge, or the faces do not make one fan through manifold edges.
fn nonmanifold_verts(l: &Lvl, t: &Topo, nonman_e: &[bool]) -> Vec<bool> {
    (0..l.nv())
        .map(|v| {
            if t.v_edges(v).iter().any(|&e| nonman_e[e as usize]) {
                return true;
            }
            let cs = t.v_corners(v);
            if cs.len() <= 1 {
                return false;
            }
            let faces: Vec<u32> = cs.iter().map(|&c| t.cf[c as usize]).collect();
            let mut sorted = faces.clone();
            sorted.sort_unstable();
            if sorted.windows(2).any(|w| w[0] == w[1]) {
                return true; // the face uses the vertex two times
            }
            let mut comp: Vec<usize> = (0..faces.len()).collect();
            fn root(c: &mut [usize], mut i: usize) -> usize {
                while c[i] != i {
                    i = c[i];
                }
                i
            }
            for &e in t.v_edges(v) {
                let ec = t.edge_corners(e as usize);
                if ec.len() == 2 {
                    let fa = t.cf[ec[0] as usize];
                    let fb = t.cf[ec[1] as usize];
                    let a = faces.iter().position(|&f| f == fa).unwrap();
                    let b = faces.iter().position(|&f| f == fb).unwrap();
                    let (ra, rb) = (root(&mut comp, a), root(&mut comp, b));
                    comp[ra] = rb;
                }
            }
            (0..faces.len()).filter(|&i| root(&mut comp, i) == i).count() > 1
        })
        .collect()
}

/// The vertex rule (`Crease::DetermineVertexVertexRule` with infinite sharpness only).
fn vertex_rules(l: &Lvl, t: &Topo, inf_e: &[bool]) -> Vec<Rule> {
    (0..l.nv())
        .map(|v| {
            if l.inf_v[v] {
                return Rule::Corner;
            }
            let sharp: Vec<u32> = t.v_edges(v).iter().copied().filter(|&e| inf_e[e as usize]).collect();
            match sharp.len() {
                0 | 1 => Rule::Smooth,
                2 => Rule::Crease(t.other(sharp[0], v as u32), t.other(sharp[1], v as u32)),
                _ => Rule::Corner,
            }
        })
        .collect()
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn add2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}
fn scale2(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

/// Per edge with two or more faces: the faces have other values at one end (`FVarLevel::ETag::_mismatch`).
fn fvar_discts(l: &Lvl, t: &Topo, fv: &Fvar) -> Vec<bool> {
    let ne = t.edges.len();
    let mut discts = vec![false; ne];
    for (e, d) in discts.iter_mut().enumerate() {
        let cs = t.edge_corners(e);
        if cs.len() < 2 {
            continue;
        }
        // value of each end vertex in each face
        let ends = |c: u32| -> (u32, u32) {
            let c = c as usize;
            let n = l.next(c);
            if l.fv[c] == t.edges[e][0] { (fv.cv[c], fv.cv[n]) } else { (fv.cv[n], fv.cv[c]) }
        };
        let first = ends(cs[0]);
        *d = cs[1..].iter().any(|&c| ends(c) != first);
    }
    discts
}

fn prev_corner(l: &Lvl, c: usize) -> usize {
    let f = l.cf_of(c);
    if c == l.fo[f] as usize { l.fo[f + 1] as usize - 1 } else { c - 1 }
}

/// The value of vertex `v` in the face of corner `c` of edge `e` (`c` is a corner of the face that holds `e`).
fn value_at(l: &Lvl, fv: &Fvar, c: usize, v: u32) -> u32 {
    if l.fv[c] == v { fv.cv[c] } else { fv.cv[l.next(c)] }
}

/// The span of value `x` around vertex `v` (`FVarLevel::gatherValueSpans`, manifold cases): the face count,
/// the discontinuous edges in the span (plus disjoint parts) and the inf-sharp edges in the span.
fn value_span(l: &Lvl, t: &Topo, fv: &Fvar, discts: &[bool], inf_e: &[bool], v: usize, x: u32) -> (usize, usize, usize) {
    let cs: Vec<u32> = t.v_corners(v).iter().copied().filter(|&c| fv.cv[c as usize] == x).collect();
    let size = cs.len();
    let mut parent: Vec<usize> = (0..size).collect();
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut i = i;
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let face_of = |c: u32| l.cf_of(c as usize);
    let (mut dc, mut ic) = (0usize, 0usize);
    for &e in t.v_edges(v) {
        let ec = t.edge_corners(e as usize);
        if ec.len() != 2 {
            continue;
        }
        if value_at(l, fv, ec[0] as usize, v as u32) != x || value_at(l, fv, ec[1] as usize, v as u32) != x {
            continue;
        }
        // an edge inside the span: join the two faces
        let (fa, fb) = (face_of(ec[0]), face_of(ec[1]));
        let ia = cs.iter().position(|&c| face_of(c) == fa);
        let ib = cs.iter().position(|&c| face_of(c) == fb);
        if let (Some(ia), Some(ib)) = (ia, ib) {
            let (ra, rb) = (find(&mut parent, ia), find(&mut parent, ib));
            parent[ra] = rb;
        }
        if discts[e as usize] {
            dc += 1;
        } else if inf_e[e as usize] {
            ic += 1;
        }
    }
    let parts = (0..size).filter(|&i| find(&mut parent, i) == i).count();
    (size, dc + parts.saturating_sub(1), ic)
}

/// The corners of vertex `v` in the order of `Level::orderVertexFacesAndEdges`. An interior vertex starts
/// at its first face (the lowest face index), a boundary vertex at the face whose edge from `v` is a
/// boundary edge. The walk goes to the face across the edge that comes into `v`. A vertex that the walk
/// cannot order (non-manifold) keeps the face order, as in OpenSubdiv.
fn osd_vertex_corners(l: &Lvl, t: &Topo, v: usize) -> Vec<u32> {
    let cs = t.v_corners(v);
    let unordered = cs.to_vec();
    if l.nonman_v[v] || cs.is_empty() {
        return unordered;
    }
    let boundary_start = cs.iter().copied().find(|&c| t.edge_corners(t.ce[c as usize] as usize).len() == 1);
    let is_boundary = t.v_edges(v).iter().any(|&e| t.edge_corners(e as usize).len() == 1);
    let start = match (is_boundary, boundary_start) {
        (false, _) => cs[0],
        (true, Some(c)) => c,
        (true, None) => return unordered,
    };
    let mut out = vec![start];
    let mut c = start as usize;
    while out.len() < cs.len() {
        let p = prev_corner(l, c);
        let ec = t.edge_corners(t.ce[p] as usize);
        if ec.len() != 2 {
            return unordered;
        }
        let d = if ec[0] as usize == p { ec[1] } else { ec[0] };
        if l.fv[d as usize] as usize != v || out.contains(&d) {
            return unordered;
        }
        out.push(d);
        c = d as usize;
    }
    out
}

/// `FVarLevel::completeTopologyFromFaceValues` gives each vertex its "siblings" (the values around the
/// vertex) in the order of the vertex faces. When it has 2 unique values, it compares a new value only
/// with the first unique value. Thus the order A B A B gives 3 siblings: A, B and a second B. OpenSubdiv
/// keeps the second B as a separate value with its own span. This function gives the corners of each
/// such repeated sibling a new value id with the same coordinates.
fn split_osd_siblings(l: &Lvl, t: &Topo, fv: &mut Fvar) {
    for v in 0..l.nv() {
        let cs = osd_vertex_corners(l, t, v);
        if cs.len() < 4 {
            continue;
        }
        let vals: Vec<u32> = cs.iter().map(|&c| fv.cv[c as usize]).collect();
        let mut uniq: Vec<u32> = vec![vals[0]];
        let mut sib: Vec<usize> = vec![0; vals.len()];
        for i in 1..vals.len() {
            if vals[i] == vals[i - 1] {
                sib[i] = sib[i - 1];
                continue;
            }
            sib[i] = uniq.len();
            if uniq.len() == 1 || (uniq.len() == 2 && uniq[0] != vals[i]) {
                uniq.push(vals[i]);
            } else if let Some(k) = uniq.iter().position(|&u| u == vals[i]) {
                sib[i] = k;
            } else {
                uniq.push(vals[i]);
            }
        }
        for k in 1..uniq.len() {
            if !uniq[..k].contains(&uniq[k]) {
                continue;
            }
            let id = fv.val.len() as u32;
            fv.val.push(fv.val[uniq[k] as usize]);
            for (i, &c) in cs.iter().enumerate() {
                if sib[i] == k {
                    fv.cv[c as usize] = id;
                }
            }
        }
    }
}

/// The value tags of the base level (`FVarLevel::completeTopologyFromFaceValues`, without semi-sharp
/// creases). A value belongs to one vertex.
fn fvar_tags0(l: &Lvl, t: &Topo, fv: &Fvar, inf_e: &[bool], s: &Settings) -> Vec<VTag> {
    let mode = s.uv_mode;
    if mode == FvarMode::All {
        return vec![VTag::Corner; fv.val.len()];
    }
    let discts = fvar_discts(l, t, fv);
    let linear_boundaries = mode == FvarMode::Boundaries;
    let dependent = matches!(mode, FvarMode::CornersPlus1 | FvarMode::CornersPlus2);
    let fvar_corners_sharp = mode != FvarMode::None;
    let make_smooth_corners_sharp = !s.keep_corners && fvar_corners_sharp;
    let both_if_one_corner = mode == FvarMode::CornersPlus2;
    let sharpen_darts = both_if_one_corner || linear_boundaries;
    let nv = l.nv();
    let is_boundary = |v: usize| t.v_edges(v).iter().any(|&e| t.edge_corners(e as usize).len() < 2);
    let mut mismatch = vec![false; nv];
    for (e, &d) in discts.iter().enumerate() {
        if d {
            mismatch[t.edges[e][0] as usize] = true;
            mismatch[t.edges[e][1] as usize] = true;
        }
    }
    for (v, mm) in mismatch.iter_mut().enumerate() {
        let cs = t.v_corners(v);
        if cs.is_empty() {
            continue;
        }
        if is_boundary(v) && !*mm && (linear_boundaries || (cs.len() == 1 && make_smooth_corners_sharp)) {
            *mm = true;
        }
        if l.nonman_v[v] && !*mm {
            let x = fv.cv[cs[0] as usize];
            *mm = cs.iter().any(|&c| fv.cv[c as usize] != x);
        }
    }
    let mut tag = vec![VTag::Match; fv.val.len()];
    for v in 0..nv {
        if !mismatch[v] {
            continue;
        }
        let cs = t.v_corners(v);
        let mut vals: Vec<u32> = Vec::new();
        for &c in cs {
            let x = fv.cv[c as usize];
            if !vals.contains(&x) {
                vals.push(x);
            }
        }
        let boundary = is_boundary(v);
        let spans: Vec<(usize, usize, usize)> = if l.nonman_v[v] {
            vals.iter().map(|_| (0, 1, 0)).collect()
        } else if vals.len() == 1 && !boundary {
            // an interior dart: disjoint with more than one discontinuous edge
            let m = t.v_edges(v).iter().filter(|&&e| discts[e as usize]).count();
            let ic = t.v_edges(v).iter().filter(|&&e| !discts[e as usize] && inf_e[e as usize]).count();
            vec![(cs.len(), usize::from(m > 1), ic)]
        } else {
            vals.iter().map(|&x| value_span(l, t, fv, &discts, inf_e, v, x)).collect()
        };
        let mut all_sharp = linear_boundaries
            || l.inf_v[v]
            || l.nonman_v[v]
            || (dependent && vals.len() > 2)
            || (sharpen_darts && vals.len() == 1 && !boundary);
        if !all_sharp && dependent && vals.len() == 2 {
            all_sharp = spans[0].2 > 0 || spans[1].2 > 0 || spans[0].1 > 0 || spans[1].1 > 0;
            if both_if_one_corner {
                all_sharp |= spans[0].0 == 1 || spans[1].0 == 1;
            }
        }
        for (i, &x) in vals.iter().enumerate() {
            let (size, dc, ic) = spans[i];
            tag[x as usize] = if dc > 0 || all_sharp || ic > 0 || (size == 1 && fvar_corners_sharp) {
                VTag::Corner
            } else {
                VTag::Crease
            };
        }
    }
    tag
}

/// The two end values of the smooth boundary through value `x` of vertex `v`
/// (`FVarLevel::getVertexCreaseEndValues`): the other ends of the span boundary edges. A boundary edge
/// of the span has one face of the span, or it is discontinuous (a dart).
fn crease_ends(l: &Lvl, t: &Topo, fv: &Fvar, discts: &[bool], v: usize, x: u32) -> Option<(u32, u32)> {
    let mut occ: Vec<(u32, u32)> = Vec::new(); // (edge, other end value)
    for &c in t.v_corners(v) {
        let c = c as usize;
        if fv.cv[c] != x {
            continue;
        }
        let p = prev_corner(l, c);
        occ.push((t.ce[c], fv.cv[l.next(c)]));
        occ.push((t.ce[p], fv.cv[p]));
    }
    let ends: Vec<u32> = occ
        .iter()
        .filter(|&&(e, _)| discts[e as usize] || occ.iter().filter(|o| o.0 == e).count() == 1)
        .map(|o| o.1)
        .collect();
    (ends.len() == 2).then(|| (ends[0], ends[1]))
}

/// The child level of `l` (uniform refinement, one level). Child vertex order: vertex children, edge
/// children, face children (OpenSubdiv `QuadRefinement`: the order does not change the values).
/// `ngon_scale`: the ptex grid size of the n-gon ptex faces (used on the base level only).
fn refine(l: &Lvl, t: &Topo, rules: &[Rule], inf_e: &[bool], nonman_e: &[bool], s: &Settings, base: bool, ngon_scale: u32) -> (Lvl, Vec<bool>, Vec<bool>) {
    let nv = l.nv();
    let ne = t.edges.len();
    let nf = l.nf();
    // face points
    let fpts: Vec<[f64; 3]> = (0..nf)
        .map(|f| {
            let (a, b) = (l.fo[f] as usize, l.fo[f + 1] as usize);
            let w = 1.0 / (b - a) as f64;
            let mut p = [0.0; 3];
            for c in a..b {
                p = add3(p, scale3(l.pos[l.fv[c] as usize], w));
            }
            p
        })
        .collect();
    let mut pos = Vec::with_capacity(nv + ne + nf);
    for v in 0..nv {
        let p = l.pos[v];
        let np = if s.simple || t.v_edges(v).is_empty() {
            p
        } else {
            match rules[v] {
                Rule::Corner => p,
                Rule::Crease(a, b) => add3(scale3(p, 0.75), scale3(add3(l.pos[a as usize], l.pos[b as usize]), 0.125)),
                Rule::Smooth => {
                    let cs = t.v_corners(v);
                    let n = cs.len() as f64;
                    let vw = (n - 2.0) / n;
                    let fw = 1.0 / (n * n);
                    let mut q = scale3(p, vw);
                    for &e in t.v_edges(v) {
                        q = add3(q, scale3(l.pos[t.other(e, v as u32) as usize], fw));
                    }
                    for &c in cs {
                        q = add3(q, scale3(fpts[t.cf[c as usize] as usize], fw));
                    }
                    q
                }
            }
        };
        pos.push(np);
    }
    for e in 0..ne {
        let [a, b] = t.edges[e];
        let cs = t.edge_corners(e);
        let p = if s.simple || inf_e[e] || cs.len() != 2 {
            scale3(add3(l.pos[a as usize], l.pos[b as usize]), 0.5)
        } else {
            let f0 = fpts[t.cf[cs[0] as usize] as usize];
            let f1 = fpts[t.cf[cs[1] as usize] as usize];
            add3(add3(scale3(l.pos[a as usize], 0.25), scale3(l.pos[b as usize], 0.25)), add3(scale3(f0, 0.25), scale3(f1, 0.25)))
        };
        pos.push(p);
    }
    pos.extend_from_slice(&fpts);
    // child faces: corner k of face f -> (v_k, e_k, f, e_{k-1})
    let total: usize = l.fv.len();
    let mut fo = Vec::with_capacity(total + 1);
    let mut fv = Vec::with_capacity(total * 4);
    let mut fp = Vec::with_capacity(total);
    let mut fxy = Vec::with_capacity(total * 4);
    fo.push(0u32);
    for f in 0..nf {
        let (a, b) = (l.fo[f] as usize, l.fo[f + 1] as usize);
        let n = b - a;
        let fc = (nv + ne + f) as u32;
        let quad_ptex = !(base && n != 4);
        let cxy: Vec<[u32; 2]> = (a..b).map(|c| l.fxy[c]).collect();
        let center = if quad_ptex && n == 4 {
            [(cxy[0][0] + cxy[1][0] + cxy[2][0] + cxy[3][0]) / 4, (cxy[0][1] + cxy[1][1] + cxy[2][1] + cxy[3][1]) / 4]
        } else {
            [0, 0]
        };
        for k in 0..n {
            let c = a + k;
            let cp = if k == 0 { b - 1 } else { c - 1 };
            fv.extend_from_slice(&[l.fv[c], nv as u32 + t.ce[c], fc, nv as u32 + t.ce[cp]]);
            if quad_ptex {
                let (p0, p1, p3) = (cxy[k], cxy[(k + 1) % n], cxy[(k + n - 1) % n]);
                fp.push(l.fp[f]);
                fxy.extend_from_slice(&[p0, [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2], center, [(p0[0] + p3[0]) / 2, (p0[1] + p3[1]) / 2]]);
            } else {
                let g = ngon_scale;
                fp.push(l.fp[f] + k as u32);
                fxy.extend_from_slice(&[[0, 0], [g, 0], [g, g], [0, g]]);
            }
            fo.push(fv.len() as u32);
        }
    }
    // sharpness of the child vertices and edges
    let mut inf_v = Vec::with_capacity(nv + ne + nf);
    inf_v.extend_from_slice(&l.inf_v);
    inf_v.extend(std::iter::repeat_n(false, ne + nf));
    let mut nonman_v = Vec::with_capacity(nv + ne + nf);
    nonman_v.extend_from_slice(&l.nonman_v);
    nonman_v.extend((0..ne).map(|e| nonman_e[e]));
    nonman_v.extend(std::iter::repeat_n(false, nf));
    // face-varying values
    let mut uv = Vec::with_capacity(l.uv.len());
    for ch in &l.uv {
        let discts = fvar_discts(l, t, ch);
        // child value of each parent value at a vertex (a value belongs to one vertex)
        let mut val: Vec<[f64; 2]> = Vec::new();
        let mut tag: Vec<VTag> = Vec::new();
        let mut vmap: HashMap<u32, u32> = HashMap::new();
        let fval: Vec<[f64; 2]> = (0..nf)
            .map(|f| {
                let (a, b) = (l.fo[f] as usize, l.fo[f + 1] as usize);
                let w = 1.0 / (b - a) as f64;
                let mut p = [0.0; 2];
                for c in a..b {
                    p = add2(p, scale2(ch.val[ch.cv[c] as usize], w));
                }
                p
            })
            .collect();
        // vertex children
        for v in 0..nv {
            let cs = t.v_corners(v);
            if cs.is_empty() {
                continue;
            }
            if ch.tag[ch.cv[cs[0] as usize] as usize] == VTag::Match && !s.simple {
                let pv = ch.cv[cs[0] as usize];
                let p = ch.val[pv as usize];
                // the value of the other end of an edge, seen from a face of that edge
                let other_val = |e: u32| -> [f64; 2] {
                    let c = t.edge_corners(e as usize)[0] as usize;
                    let n = l.next(c);
                    let o = if l.fv[c] == v as u32 { n } else { c };
                    ch.val[ch.cv[o] as usize]
                };
                let q = match rules[v] {
                    Rule::Corner => p,
                    Rule::Crease(a, b) => {
                        let ea = t.v_edges(v).iter().copied().find(|&e| t.other(e, v as u32) == a).unwrap();
                        let eb = t.v_edges(v).iter().copied().find(|&e| t.other(e, v as u32) == b && e != ea).unwrap();
                        add2(scale2(p, 0.75), scale2(add2(other_val(ea), other_val(eb)), 0.125))
                    }
                    Rule::Smooth => {
                        let n = cs.len() as f64;
                        let fw = 1.0 / (n * n);
                        let mut q = scale2(p, (n - 2.0) / n);
                        for &e in t.v_edges(v) {
                            q = add2(q, scale2(other_val(e), fw));
                        }
                        for &c in cs {
                            q = add2(q, scale2(fval[t.cf[c as usize] as usize], fw));
                        }
                        q
                    }
                };
                vmap.insert(pv, val.len() as u32);
                val.push(q);
                tag.push(VTag::Match);
            } else {
                // propagateValueTags: the vertex child values keep the parent value tags
                for &c in cs {
                    let pv = ch.cv[c as usize];
                    if vmap.contains_key(&pv) {
                        continue;
                    }
                    let p = ch.val[pv as usize];
                    let pt = ch.tag[pv as usize];
                    let q = match (pt, s.simple) {
                        (VTag::Crease, false) => match crease_ends(l, t, ch, &discts, v, pv) {
                            Some((a, b)) => add2(scale2(p, 0.75), scale2(add2(ch.val[a as usize], ch.val[b as usize]), 0.125)),
                            None => p,
                        },
                        _ => p,
                    };
                    vmap.insert(pv, val.len() as u32);
                    val.push(q);
                    tag.push(pt);
                }
            }
        }
        // edge children: per (edge, side) -> value id; side = the face corner of the edge
        let mut emap: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut ecorner_val = vec![0u32; l.fv.len()];
        for e in 0..ne {
            let cs = t.edge_corners(e);
            let continuous = !discts[e] && s.uv_mode != FvarMode::All;
            // propagateValueTags: split edges (mismatched, or linear on a boundary) give mismatched values
            let split = !continuous || (s.uv_mode == FvarMode::Boundaries && cs.len() < 2);
            let etag = if !split {
                VTag::Match
            } else if s.uv_mode.smooth_boundaries() {
                VTag::Crease
            } else {
                VTag::Corner
            };
            for (i, &c) in cs.iter().enumerate() {
                let c = c as usize;
                let n = l.next(c);
                let (va, vb) = (ch.cv[c], ch.cv[n]);
                let key = if continuous { (e as u32, u32::MAX, u32::MAX) } else { (e as u32, va.min(vb), va.max(vb)) };
                let id = *emap.entry(key).or_insert_with(|| {
                    let (pa, pb) = (ch.val[va as usize], ch.val[vb as usize]);
                    let q = if continuous && !s.simple && !inf_e[e] && cs.len() == 2 {
                        let f0 = fval[t.cf[cs[0] as usize] as usize];
                        let f1 = fval[t.cf[cs[1] as usize] as usize];
                        add2(add2(scale2(pa, 0.25), scale2(pb, 0.25)), add2(scale2(f0, 0.25), scale2(f1, 0.25)))
                    } else {
                        scale2(add2(pa, pb), 0.5)
                    };
                    val.push(q);
                    tag.push(etag);
                    (val.len() - 1) as u32
                });
                let _ = i;
                ecorner_val[c] = id;
            }
        }
        // face children
        let fbase = val.len() as u32;
        val.extend_from_slice(&fval);
        tag.extend(std::iter::repeat_n(VTag::Match, fval.len()));
        let mut cv = Vec::with_capacity(total * 4);
        for f in 0..nf {
            let (a, b) = (l.fo[f] as usize, l.fo[f + 1] as usize);
            for c in a..b {
                let cp = if c == a { b - 1 } else { c - 1 };
                cv.extend_from_slice(&[vmap[&ch.cv[c]], ecorner_val[c], fbase + f as u32, ecorner_val[cp]]);
            }
        }
        uv.push(Fvar { cv, val, tag });
    }
    let child = Lvl { pos, fo, fv, fp, fxy, inf_v, nonman_v, uv };
    // child edge sharpness: (vertex child, edge child) edges keep the parent edge sharpness
    let ct = child.topo();
    let inf_ce: Vec<bool> = ct
        .edges
        .iter()
        .map(|&[a, b]| {
            let (lo, hi) = (a.min(b) as usize, a.max(b) as usize);
            lo < nv && hi >= nv && hi < nv + ne && inf_e[hi - nv]
        })
        .collect();
    let nonman_ce: Vec<bool> = ct
        .edges
        .iter()
        .map(|&[a, b]| {
            let (lo, hi) = (a.min(b) as usize, a.max(b) as usize);
            lo < nv && hi >= nv && hi < nv + ne && nonman_e[hi - nv]
        })
        .collect();
    (child, inf_ce, nonman_ce)
}

/// Catmark limit positions (`assignCornerLimitMask`, `assignCreaseLimitMask`, `assignSmoothLimitMask`).
/// An interior vertex of valence 2 uses the smooth mask n / (n + 5) too: Blender evaluates the Gregory patch
/// corner there (`CatmarkLimits::ComputeInteriorPointWeights`), not the Sdc corner mask of valence 2.
fn limit_positions(l: &Lvl, t: &Topo, rules: &[Rule], corners: &HashMap<u32, [f64; 3]>) -> Vec<[f64; 3]> {
    (0..l.nv())
        .map(|v| {
            let p = l.pos[v];
            if t.v_edges(v).is_empty() {
                return p;
            }
            if let Some(&q) = corners.get(&(v as u32)) {
                return q;
            }
            match rules[v] {
                Rule::Corner => p,
                Rule::Crease(a, b) => add3(scale3(p, 2.0 / 3.0), scale3(add3(l.pos[a as usize], l.pos[b as usize]), 1.0 / 6.0)),
                Rule::Smooth => {
                    let cs = t.v_corners(v);
                    let n = cs.len();
                    let (vw, ew, fw) = if n == 4 {
                        (4.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0)
                    } else {
                        let nn = n as f64;
                        let fw = 1.0 / (nn * (nn + 5.0));
                        (1.0 - nn * (4.0 * fw + fw), 4.0 * fw, fw)
                    };
                    let mut q = scale3(p, vw);
                    for &e in t.v_edges(v) {
                        q = add3(q, scale3(l.pos[t.other(e, v as u32) as usize], ew));
                    }
                    for &c in cs {
                        // the opposite corner of the quad
                        let o = l.next(l.next(c as usize));
                        q = add3(q, scale3(l.pos[l.fv[o] as usize], fw));
                    }
                    q
                }
            }
        })
        .collect()
}

/// The value of a smooth boundary corner of the face-varying patches (`approxSmoothCornerWithSharp`, the
/// fvar feature is isolated to `quality`, `considerFVarChannels`): the crease rule on the boundary curve
/// from the last level to level `quality`.
fn fvar_smooth_corner(mut c: [f64; 2], mut pa: [f64; 2], mut pb: [f64; 2], steps: u32) -> [f64; 2] {
    for _ in 0..steps {
        let nc = add2(scale2(c, 0.75), scale2(add2(pa, pb), 0.125));
        pa = scale2(add2(c, pa), 0.5);
        pb = scale2(add2(c, pb), 0.5);
        c = nc;
    }
    c
}

/// Face-varying limit values (the corners of the face-varying patches). Matching values use the vertex
/// limit mask, sharp values do not move, smooth boundary values use the crease limit mask. A smooth corner
/// (one face, not sharp) uses its value at level `quality`.
fn limit_fvar(l: &Lvl, t: &Topo, rules: &[Rule], ch: &Fvar, s: &Settings, smooth_corners: &HashMap<u32, [f64; 3]>) -> Vec<[f64; 2]> {
    let mut out = ch.val.clone();
    let steps = s.quality.saturating_sub(s.levels);
    let discts = fvar_discts(l, t, ch);
    for v in 0..l.nv() {
        let cs = t.v_corners(v);
        if cs.is_empty() {
            continue;
        }
        if ch.tag[ch.cv[cs[0] as usize] as usize] != VTag::Match {
            for &c in cs {
                let x = ch.cv[c as usize];
                if ch.tag[x as usize] != VTag::Crease {
                    continue;
                }
                let Some((a, b)) = crease_ends(l, t, ch, &discts, v, x) else { continue };
                let (p, pa, pb) = (ch.val[x as usize], ch.val[a as usize], ch.val[b as usize]);
                let one_face = cs.iter().filter(|&&d| ch.cv[d as usize] == x).count() == 1;
                out[x as usize] = if one_face {
                    fvar_smooth_corner(p, pa, pb, steps)
                } else {
                    add2(scale2(p, 2.0 / 3.0), scale2(add2(pa, pb), 1.0 / 6.0))
                };
            }
            continue;
        }
        let pv = ch.cv[cs[0] as usize] as usize;
        let p = ch.val[pv];
        let other_val = |e: u32| -> [f64; 2] {
            let c = t.edge_corners(e as usize)[0] as usize;
            let n = l.next(c);
            let o = if l.fv[c] == v as u32 { n } else { c };
            ch.val[ch.cv[o] as usize]
        };
        out[pv] = match rules[v] {
            Rule::Corner => p,
            Rule::Crease(a, b) => {
                let ea = t.v_edges(v).iter().copied().find(|&e| t.other(e, v as u32) == a).unwrap();
                let eb = t.v_edges(v).iter().copied().find(|&e| t.other(e, v as u32) == b && e != ea).unwrap();
                if smooth_corners.contains_key(&(v as u32)) {
                    fvar_smooth_corner(p, other_val(ea), other_val(eb), steps)
                } else {
                    add2(scale2(p, 2.0 / 3.0), scale2(add2(other_val(ea), other_val(eb)), 1.0 / 6.0))
                }
            }
            Rule::Smooth => {
                let n = cs.len();
                let (vw, ew, fw) = if n == 4 {
                    (4.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0)
                } else {
                    let nn = n as f64;
                    let fw = 1.0 / (nn * (nn + 5.0));
                    (1.0 - nn * (4.0 * fw + fw), 4.0 * fw, fw)
                };
                let mut q = scale2(p, vw);
                for &e in t.v_edges(v) {
                    q = add2(q, scale2(other_val(e), ew));
                }
                for &c in cs {
                    let o = l.next(l.next(c as usize));
                    q = add2(q, scale2(ch.val[ch.cv[o] as usize], fw));
                }
                q
            }
        };
    }
    out
}

/// `BKE_mesh_uv_vert_map_create(..., STD_UV_CONNECT_LIMIT, use_winding = true)` and
/// `precalc_uv_layer`: the face-varying value id of each corner.
fn uv_islands(m: &TopoMesh, uv: &[[f32; 2]]) -> (Vec<u32>, usize) {
    let nf = m.faces_len();
    let winding: Vec<bool> = (0..nf)
        .map(|f| {
            // cross_poly_v2 < 0
            let r = m.face(f);
            let n = r.len();
            let mut cross = 0.0f32;
            let mut prev = uv[r.start + n - 1];
            for c in r {
                let cur = uv[c];
                cross += (prev[1] + cur[1]) * (prev[0] - cur[0]);
                prev = cur;
            }
            cross < 0.0
        })
        .collect();
    let nv = m.verts_len();
    // per vertex list of corners, newest first (the C linked list)
    let mut head: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for f in 0..nf {
        for c in m.face(f) {
            head[m.corner_verts[c] as usize].push(c as u32);
        }
    }
    let cf: Vec<u32> = {
        let mut v = vec![0u32; m.corners_len()];
        for f in 0..nf {
            for c in m.face(f) {
                v[c] = f as u32;
            }
        }
        v
    };
    let mut ids = vec![0u32; m.corners_len()];
    let mut count: i64 = -1;
    for list in head.iter_mut() {
        let mut vlist: Vec<u32> = list.iter().rev().copied().collect(); // newest first
        let mut newvlist: Vec<(u32, bool)> = Vec::new(); // (corner, separate), head first
        while !vlist.is_empty() {
            let v = vlist.remove(0);
            newvlist.insert(0, (v, false));
            let uv0 = uv[v as usize];
            let mut keep = Vec::with_capacity(vlist.len());
            for &iv in &vlist {
                let uv2 = uv[iv as usize];
                if (uv0[0] - uv2[0]).abs() < UV_CONNECT_LIMIT && (uv0[1] - uv2[1]).abs() < UV_CONNECT_LIMIT && winding[cf[iv as usize] as usize] == winding[cf[v as usize] as usize] {
                    newvlist.insert(0, (iv, false));
                } else {
                    keep.push(iv);
                }
            }
            vlist = keep;
            newvlist[0].1 = true;
        }
        for &(c, sep) in &newvlist {
            if sep {
                count += 1;
            }
            ids[c as usize] = count.max(0) as u32;
        }
    }
    (ids, (count + 1).max(0) as usize)
}

// ------------------------------------------------------------------------------------------------
// The Blender result mesh (subdiv_foreach.cc + subdiv_mesh.cc)
// ------------------------------------------------------------------------------------------------

/// Where the data of a result vertex comes from.
#[derive(Clone, Copy)]
enum VSrc {
    None,
    Corner(u32),
    /// coarse face, ptex corner (n-gons), ptex (u, v) as f32 (Blender `quad_weights_from_uv`).
    Interp(u32, u32, f32, f32),
    LooseEdge(u32, f32),
}

#[derive(Clone, Copy)]
struct LSrc {
    face: u32,
    corner: u32,
    u: f32,
    v: f32,
    ptex: u32,
    xy: [u32; 2],
}

fn quad_weights(u: f32, v: f32) -> [f32; 4] {
    [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]
}

/// Blender `key_curve_position_weights(t, KEY_BSPLINE)`.
fn bspline_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.16666666 * t3 + 0.5 * t2 - 0.5 * t + 0.16666666,
        0.5 * t3 - t2 + 0.66666666,
        -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.16666666,
        0.16666666 * t3,
    ]
}

struct Layout {
    res: u32,
    vsrc: Vec<VSrc>,
    vkey: Vec<Option<(u32, [u32; 2])>>,
    edges: Vec<[u32; 2]>,
    /// coarse edge of each result edge (u32::MAX = none)
    edge_src: Vec<u32>,
    corner_verts: Vec<u32>,
    corner_edges: Vec<u32>,
    lsrc: Vec<LSrc>,
    face_src: Vec<u32>,
}

#[allow(clippy::too_many_lines)]
fn layout(m: &TopoMesh, levels: u32) -> Layout {
    let res = (1u32 << levels) + 1;
    let nv = m.verts_len();
    let ne = m.edges.len();
    let nf = m.faces_len();
    let fsize = |f: usize| m.face(f).len();
    let no_quad_res = (res >> 1) + 1;
    let per_edge_v = res - 2;
    let per_edge_e = res - 1;
    let num_edges_per_ptex = |r: u32| 2 * (r - 1) * r;
    let num_inner_edges_per_ptex = |r: u32| if r < 2 { 0 } else { (r - 2) * r + (r - 1) * (r - 1) };
    let faces_per_ptex = |r: u32| (r - 1) * (r - 1);
    // offsets
    let mut vert_off = vec![0u32; nf];
    let mut edge_off = vec![0u32; nf];
    let mut face_off = vec![0u32; nf + 1];
    let mut ptex_off = vec![0u32; nf + 1];
    let (mut vo, mut eo, mut fo) = (0u32, 0u32, 0u32);
    for f in 0..nf {
        let n = fsize(f) as u32;
        vert_off[f] = vo;
        edge_off[f] = eo;
        face_off[f] = fo;
        ptex_off[f + 1] = ptex_off[f] + if n == 4 { 1 } else { n };
        if n == 4 {
            vo += (res - 2) * (res - 2);
            eo += num_edges_per_ptex(res - 2) + 4 * per_edge_v;
            fo += faces_per_ptex(res);
        } else {
            vo += 1 + n * (no_quad_res - 2) * (no_quad_res - 1);
            eo += n * (num_inner_edges_per_ptex(no_quad_res - 1) + (no_quad_res - 2) + per_edge_v);
            if no_quad_res >= 3 {
                eo += n;
            }
            fo += n * faces_per_ptex(no_quad_res);
        }
    }
    face_off[nf] = fo;
    let vertices_edge_offset = nv as u32;
    let vertices_inner_offset = vertices_edge_offset + ne as u32 * per_edge_v;
    let edge_inner_offset = ne as u32 * per_edge_e;
    let total_v = (vertices_inner_offset + vo) as usize;
    let total_e = (edge_inner_offset + eo) as usize;
    let total_f = fo as usize;
    let mut out = Layout {
        res,
        vsrc: vec![VSrc::None; total_v],
        vkey: vec![None; total_v],
        edges: vec![[0, 0]; total_e],
        edge_src: vec![u32::MAX; total_e],
        corner_verts: vec![0; total_f * 4],
        corner_edges: vec![0; total_f * 4],
        lsrc: vec![LSrc { face: 0, corner: 0, u: 0.0, v: 0.0, ptex: 0, xy: [0, 0] }; total_f * 4],
        face_src: vec![0; total_f],
    };
    let cv = &m.corner_verts;
    let cedge = &m.corner_edges;
    let medges = &m.edges;
    let quad_s = res - 1;
    let ngon_s = no_quad_res - 1;
    // corner and edge vertices (single thread, first face wins)
    let mut v_used = vec![false; nv];
    let mut e_used = vec![false; ne];
    let corner_w: [[u32; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];
    for f in 0..nf {
        let r = m.face(f);
        let n = r.len();
        let ptex = ptex_off[f];
        for corner in 0..n {
            let v = cv[r.start + corner] as usize;
            if v_used[v] {
                continue;
            }
            v_used[v] = true;
            out.vsrc[v] = VSrc::Corner(v as u32);
            out.vkey[v] = Some(if n == 4 {
                (ptex, [corner_w[corner][0] * quad_s, corner_w[corner][1] * quad_s])
            } else {
                (ptex + corner as u32, [0, 0])
            });
        }
        if n == 4 {
            let inv = 1.0f32 / (res - 1) as f32;
            for corner in 0..4usize {
                let v = cv[r.start + corner];
                let e = cedge[r.start + corner] as usize;
                if e_used[e] {
                    continue;
                }
                e_used[e] = true;
                let flip = medges[e][1] == v;
                let mut idx = vertices_edge_offset + e as u32 * per_edge_v;
                for vi in 0..per_edge_v {
                    let mut fac = (vi + 1) as f32 * inv;
                    let mut ifac = vi + 1;
                    if flip {
                        fac = 1.0 - fac;
                        ifac = quad_s - ifac;
                    }
                    if corner >= 2 {
                        fac = 1.0 - fac;
                        ifac = quad_s - ifac;
                    }
                    let (u, vv, xy) = if corner & 1 == 0 {
                        let y = if corner == 2 { 1.0 } else { 0.0 };
                        (fac, y, [ifac, if corner == 2 { quad_s } else { 0 }])
                    } else {
                        let x = if corner == 1 { 1.0 } else { 0.0 };
                        (x, fac, [if corner == 1 { quad_s } else { 0 }, ifac])
                    };
                    out.vsrc[idx as usize] = VSrc::Interp(f as u32, 0, u, vv);
                    out.vkey[idx as usize] = Some((ptex, xy));
                    idx += 1;
                }
            }
        } else {
            let inv = 1.0f32 / (no_quad_res - 1) as f32;
            for corner in 0..n {
                let v = cv[r.start + corner];
                let e = cedge[r.start + corner] as usize;
                if e_used[e] {
                    continue;
                }
                e_used[e] = true;
                let flip = medges[e][1] == v;
                let mut idx = (vertices_edge_offset + e as u32 * per_edge_v) as i64;
                let delta: i64 = if flip {
                    idx += per_edge_v as i64 - 1;
                    -1
                } else {
                    1
                };
                for vi in 1..no_quad_res {
                    let u = vi as f32 * inv;
                    out.vsrc[idx as usize] = VSrc::Interp(f as u32, corner as u32, u, 0.0);
                    out.vkey[idx as usize] = Some((ptex + corner as u32, [vi, 0]));
                    idx += delta;
                }
                let next = (corner + 1) % n;
                for vi in 1..no_quad_res - 1 {
                    let vv = 1.0 - vi as f32 * inv;
                    out.vsrc[idx as usize] = VSrc::Interp(f as u32, next as u32, 0.0, vv);
                    out.vkey[idx as usize] = Some((ptex + next as u32, [0, ngon_s - vi]));
                    idx += delta;
                }
            }
        }
    }
    // per face: inner vertices, edges, loops (subdiv_foreach_task)
    for f in 0..nf {
        let r = m.face(f);
        let n = r.len();
        let ptex = ptex_off[f];
        let start_vert = vertices_inner_offset + vert_off[f];
        let start_edge = edge_inner_offset + edge_off[f];
        let mut eidx = start_edge;
        let mut push_edge = |out: &mut Layout, eidx: &mut u32, src: u32, a: u32, b: u32| {
            out.edges[*eidx as usize] = [a, b];
            out.edge_src[*eidx as usize] = src;
            *eidx += 1;
        };
        let start_face = face_off[f];
        let mut lidx = start_face * 4;
        for k in start_face..face_off[f + 1] {
            out.face_src[k as usize] = f as u32;
        }
        let push_loop = |out: &mut Layout, lidx: &mut u32, ptex: u32, corner: u32, rot: u32, vs: [u32; 4], es: [u32; 4], u: f32, v: f32, d: f32, xy: [u32; 2]| {
            let r = rot as usize;
            let vr = [vs[(4 - r) % 4], vs[(5 - r) % 4], vs[(6 - r) % 4], vs[(7 - r) % 4]];
            let er = [es[(4 - r) % 4], es[(5 - r) % 4], es[(6 - r) % 4], es[(7 - r) % 4]];
            let uvs = [(u, v), (u + d, v), (u + d, v + d), (u, v + d)];
            let xys = [xy, [xy[0] + 1, xy[1]], [xy[0] + 1, xy[1] + 1], [xy[0], xy[1] + 1]];
            for i in 0..4 {
                let li = *lidx as usize + i;
                out.corner_verts[li] = vr[i];
                out.corner_edges[li] = er[i];
                out.lsrc[li] = LSrc { face: f as u32, corner, u: uvs[i].0, v: uvs[i].1, ptex, xy: xys[i] };
            }
            *lidx += 4;
        };
        if n == 4 {
            // inner vertices
            let inv = 1.0f32 / (res - 1) as f32;
            let mut vi = start_vert;
            for y in 1..res - 1 {
                let v = y as f32 * inv;
                for x in 1..res - 1 {
                    let u = x as f32 * inv;
                    out.vsrc[vi as usize] = VSrc::Interp(f as u32, 0, u, v);
                    out.vkey[vi as usize] = Some((ptex, [x, y]));
                    vi += 1;
                }
            }
            // edges (subdiv_foreach_edges_all_patches_regular)
            let row = |out: &mut Layout, eidx: &mut u32, start: u32, num: u32, push: &mut dyn FnMut(&mut Layout, &mut u32, u32, u32, u32)| {
                for i in 0..num.saturating_sub(1) {
                    push(out, eidx, u32::MAX, start + i, start + i + 1);
                }
            };
            let col = |out: &mut Layout, eidx: &mut u32, start: u32, num: u32, push: &mut dyn FnMut(&mut Layout, &mut u32, u32, u32, u32)| {
                for i in 0..num {
                    push(out, eidx, u32::MAX, start + i, start + i + num);
                }
            };
            row(&mut out, &mut eidx, start_vert, res - 2, &mut push_edge);
            for rw in 0..res.saturating_sub(3) {
                let srow = start_vert + rw * (res - 2);
                col(&mut out, &mut eidx, srow, res - 2, &mut push_edge);
                row(&mut out, &mut eidx, srow + res - 2, res - 2, &mut push_edge);
            }
            for corner in 0..4usize {
                let cvert = cv[r.start + corner];
                let ce = cedge[r.start + corner];
                let start_edge_vert = vertices_edge_offset + ce * per_edge_v;
                let flip = medges[ce as usize][1] == cvert;
                let (ss, st): (i64, i64) = match corner {
                    0 => (start_vert as i64, 1),
                    1 => (start_vert as i64 + res as i64 - 3, res as i64 - 2),
                    2 => (start_vert as i64 + (per_edge_v * per_edge_v) as i64 - 1, -1),
                    _ => (start_vert as i64 + (per_edge_v * (per_edge_v - 1)) as i64, -(res as i64 - 2)),
                };
                for i in 0..res - 2 {
                    let v1 = if flip { start_edge_vert + (res - i - 3) } else { start_edge_vert + i };
                    let v2 = (ss + st * i as i64) as u32;
                    push_edge(&mut out, &mut eidx, u32::MAX, v1, v2);
                }
            }
            // loops (subdiv_foreach_loops_regular)
            let pres = res;
            let pin = pres - 2;
            let d = 1.0f32 / (pres - 1) as f32;
            for y in 1..pres.saturating_sub(2) {
                let v = y as f32 * d;
                let iy = y - 1;
                for x in 1..pres - 2 {
                    let ix = x - 1;
                    let u = x as f32 * d;
                    let v0 = start_vert + (iy * pin + ix);
                    let e0 = start_edge + (iy * (2 * pin - 1) + ix);
                    let vs = [v0, v0 + 1, v0 + pin + 1, v0 + pin];
                    let es = [e0, e0 + pin, e0 + (2 * pin - 1), e0 + pin - 1];
                    let corner = loops_corner_index(u, v, d, d);
                    push_loop(&mut out, &mut lidx, ptex, corner, 0, vs, es, u, v, d, [x, y]);
                }
            }
            let mut prev = 3usize;
            for corner in 0..4usize {
                let cvert = cv[r.start + corner];
                let ce = cedge[r.start + corner];
                let pvert = cv[r.start + prev];
                let pe = cedge[r.start + prev];
                let start_edge_vert = vertices_edge_offset + ce * per_edge_v;
                let flip = medges[ce as usize][1] == cvert;
                let mut v0 = cvert;
                let (mut v3, mut e3) = if pvert == medges[pe as usize][0] {
                    (vertices_edge_offset + pe * per_edge_v + per_edge_v - 1, pe * per_edge_e + per_edge_e - 1)
                } else {
                    (vertices_edge_offset + pe * per_edge_v, pe * per_edge_e)
                };
                let nepp = num_edges_per_ptex(res - 2) as i64;
                let (ss, st, e2o, e2s, u0, v0f, du, dv, x0, y0, dx, dy): (i64, i64, i64, i64, f32, f32, f32, f32, i64, i64, i64, i64) = match corner {
                    0 => (start_vert as i64, 1, 0, 1, 0.0, 0.0, d, 0.0, 0, 0, 1, 0),
                    1 => (start_vert as i64 + res as i64 - 3, res as i64 - 2, 2 * per_edge_e as i64 - 4, 2 * per_edge_e as i64 - 3, 1.0 - d, 0.0, 0.0, d, quad_s as i64 - 1, 0, 0, 1),
                    2 => (start_vert as i64 + (per_edge_v * per_edge_v) as i64 - 1, -1, nepp - 1, -1, 1.0 - d, 1.0 - d, -d, 0.0, quad_s as i64 - 1, quad_s as i64 - 1, -1, 0),
                    _ => (
                        start_vert as i64 + (per_edge_v * (per_edge_v - 1)) as i64,
                        -(res as i64 - 2),
                        nepp - (2 * per_edge_e as i64 - 3),
                        -(2 * per_edge_e as i64 - 3),
                        0.0,
                        1.0 - d,
                        0.0,
                        -d,
                        0,
                        quad_s as i64 - 1,
                        0,
                        -1,
                    ),
                };
                for i in 0..res - 2 {
                    let v1 = if flip { start_edge_vert + (res - i - 3) } else { start_edge_vert + i };
                    let v2 = (ss + st * i as i64) as u32;
                    let e0 = if flip { ce * per_edge_e + per_edge_e - i - 1 } else { ce * per_edge_e + i };
                    let e1 = start_edge + num_edges_per_ptex(res - 2) + corner as u32 * per_edge_v + i;
                    let e2 = if i == 0 {
                        start_edge + num_edges_per_ptex(res - 2) + ((corner + 3) % 4) as u32 * per_edge_v + per_edge_v - 1
                    } else {
                        (start_edge as i64 + e2o + e2s * (i as i64 - 1)) as u32
                    };
                    let lu = u0 + du * i as f32;
                    let lv = v0f + dv * i as f32;
                    let xy = [(x0 + dx * i as i64) as u32, (y0 + dy * i as i64) as u32];
                    let ci = loops_corner_index(lu, lv, d, d);
                    push_loop(&mut out, &mut lidx, ptex, ci, corner as u32, [v0, v1, v2, v3], [e0, e1, e2, e3], lu, lv, d, xy);
                    v0 = v1;
                    v3 = v2;
                    e3 = e1;
                }
                prev = corner;
            }
        } else {
            let pres = no_quad_res;
            let pin = pres - 2;
            let inv = 1.0f32 / (pres - 1) as f32;
            let center = start_vert;
            let sv = center + 1;
            let n32 = n as u32;
            let inner_v_per_ptex = (pres - 1) * (pres - 2);
            let inner_e_per_ptex = num_inner_edges_per_ptex(pin + 1);
            // inner vertices
            out.vsrc[center as usize] = VSrc::Interp(f as u32, 0, 1.0, 1.0);
            out.vkey[center as usize] = Some((ptex, [ngon_s, ngon_s]));
            let mut vi = sv;
            for corner in 0..n32 {
                for y in 1..pres - 1 {
                    let v = y as f32 * inv;
                    for x in 1..pres {
                        let u = x as f32 * inv;
                        out.vsrc[vi as usize] = VSrc::Interp(f as u32, corner, u, v);
                        out.vkey[vi as usize] = Some((ptex + corner, [x, y]));
                        vi += 1;
                    }
                }
            }
            // edges (subdiv_foreach_edges_all_patches_special)
            for corner in 0..n32 {
                let s0 = sv + corner * inner_v_per_ptex;
                for i in 0..pin {
                    push_edge(&mut out, &mut eidx, u32::MAX, s0 + i, s0 + i + 1);
                }
                for rw in 0..pin.saturating_sub(1) {
                    let srow = s0 + rw * (pin + 1);
                    for i in 0..pin + 1 {
                        push_edge(&mut out, &mut eidx, u32::MAX, srow + i, srow + i + pin + 1);
                    }
                    let srow2 = srow + pin + 1;
                    for i in 0..pin {
                        push_edge(&mut out, &mut eidx, u32::MAX, srow2 + i, srow2 + i + 1);
                    }
                }
            }
            for corner in 0..n32 {
                let next = (corner + 1) % n32;
                let mut cur = sv + corner * inner_v_per_ptex + pin;
                let mut nxt = sv + next * inner_v_per_ptex + inner_v_per_ptex - pres + 1;
                for _ in 0..pin {
                    push_edge(&mut out, &mut eidx, u32::MAX, cur, nxt);
                    cur += pin + 1;
                    nxt += 1;
                }
            }
            if pres >= 3 {
                for corner in 0..n32 {
                    let end = sv + corner * inner_v_per_ptex + inner_v_per_ptex - 1;
                    push_edge(&mut out, &mut eidx, u32::MAX, center, end);
                }
            }
            let mut prev = n - 1;
            for corner in 0..n {
                let cvert = cv[r.start + corner];
                let ce = cedge[r.start + corner];
                let pe = cedge[r.start + prev];
                {
                    let sev = vertices_edge_offset + ce * per_edge_v;
                    let flip = medges[ce as usize][1] == cvert;
                    let ss = if pres >= 3 { sv + inner_v_per_ptex * corner as u32 } else { center };
                    for i in 0..pres - 1 {
                        let v1 = if flip { sev + (res - i - 3) } else { sev + i };
                        push_edge(&mut out, &mut eidx, u32::MAX, v1, ss + i);
                    }
                }
                if pres >= 3 {
                    let sev = vertices_edge_offset + pe * per_edge_v;
                    let flip = medges[pe as usize][1] == cvert;
                    let ss = sv + inner_v_per_ptex * corner as u32;
                    for i in 0..pres - 2 {
                        let v1 = if flip { sev + (res - i - 3) } else { sev + i };
                        push_edge(&mut out, &mut eidx, u32::MAX, v1, ss + (pin + 1) * i);
                    }
                }
                prev = corner;
            }
            // loops (subdiv_foreach_loops_special)
            let d = inv;
            let start_inner_vert = sv;
            for corner in 0..n32 {
                let cvi = sv + corner * inner_v_per_ptex;
                let cei = start_edge + corner * inner_e_per_ptex;
                for y in 1..pin {
                    let v = y as f32 * d;
                    let iy = y - 1;
                    for x in 1..pin + 1 {
                        let ix = x - 1;
                        let u = x as f32 * d;
                        let v0 = cvi + (iy * (pin + 1) + ix);
                        let e0 = cei + (iy * (2 * pin + 1) + ix);
                        push_loop(&mut out, &mut lidx, ptex + corner, corner, 0, [v0, v0 + 1, v0 + pin + 2, v0 + pin + 1], [e0, e0 + pin + 1, e0 + (2 * pin + 1), e0 + pin], u, v, d, [x, y]);
                    }
                }
            }
            for corner in 0..n32 {
                let next = (corner + 1) % n32;
                let cei = start_edge + corner * inner_e_per_ptex;
                let ncei = start_edge + next * inner_e_per_ptex;
                let mut cur = start_inner_vert + corner * inner_v_per_ptex + pin;
                let mut nxt = start_inner_vert + next * inner_v_per_ptex + inner_v_per_ptex - pres + 1;
                let mut v0 = cur;
                let mut v1 = nxt;
                cur += pin + 1;
                nxt += 1;
                let mut e0 = start_edge + n32 * inner_e_per_ptex + corner * (pres - 2);
                let mut e1 = ncei + inner_e_per_ptex - pres + 2;
                let mut e3 = cei + 2 * pres - 4;
                for row in 1..pin {
                    let v2 = nxt;
                    let v3 = cur;
                    let e2 = e0 + 1;
                    let u = row as f32 * d;
                    let v = 1.0 - d;
                    push_loop(&mut out, &mut lidx, ptex + next, next, 3, [v0, v1, v2, v3], [e0, e1, e2, e3], u, v, d, [row, ngon_s - 1]);
                    cur += pin + 1;
                    nxt += 1;
                    v0 = v3;
                    v1 = v2;
                    e0 = e2;
                    e1 += 1;
                    e3 += 2 * pres - 3;
                }
            }
            if pres >= 3 {
                let start_center_edge = start_edge + (inner_e_per_ptex + pin) * n32;
                let start_boundary_edge = start_edge + n32 * inner_e_per_ptex + pin - 1;
                let mut prevc = n32 - 1;
                for corner in 0..n32 {
                    let cei = start_edge + corner * inner_e_per_ptex;
                    let cur_end = sv + corner * inner_v_per_ptex + inner_v_per_ptex - 1;
                    let prev_end = sv + prevc * inner_v_per_ptex + inner_v_per_ptex - 1;
                    let vs = [center, prev_end, cur_end - 1, cur_end];
                    let es = [start_center_edge + prevc, start_boundary_edge + prevc * pin, cei + inner_e_per_ptex - 1, start_center_edge + corner];
                    push_loop(&mut out, &mut lidx, ptex + corner, corner, 2, vs, es, 1.0 - d, 1.0 - d, d, [ngon_s - 1, ngon_s - 1]);
                    prevc = corner;
                }
            }
            let mut prevc = n - 1;
            for corner in 0..n {
                let cvert = cv[r.start + corner];
                let ce = cedge[r.start + corner];
                let pvert = cv[r.start + prevc];
                let pe = cedge[r.start + prevc];
                let flip = medges[ce as usize][1] == cvert;
                let sev = vertices_edge_offset + ce * per_edge_v;
                let c32 = corner as u32;
                let cvi = sv + c32 * inner_v_per_ptex;
                let cei = start_edge + c32 * inner_e_per_ptex;
                let mut v0 = cvert;
                let (mut v3, mut e3) = if pvert == medges[pe as usize][0] {
                    (vertices_edge_offset + pe * per_edge_v + per_edge_v - 1, pe * per_edge_e + per_edge_e - 1)
                } else {
                    (vertices_edge_offset + pe * per_edge_v, pe * per_edge_e)
                };
                for i in 0..=pin {
                    let v1 = if flip { sev + (res - i - 3) } else { sev + i };
                    let v2 = if pin >= 1 { cvi + i } else { center };
                    let e0 = if flip { ce * per_edge_e + per_edge_e - i - 1 } else { ce * per_edge_e + i };
                    let mut e1 = start_edge + c32 * (2 * pin + 1);
                    if pres >= 3 {
                        e1 += n32 * (inner_e_per_ptex + pin + 1) + i;
                    }
                    let e2 = if i == 0 && pres >= 3 {
                        start_edge + n32 * (inner_e_per_ptex + pin + 1) + c32 * (2 * pin + 1) + pin + 1
                    } else if i == 0 {
                        start_edge + prevc as u32 * (2 * pin + 1)
                    } else {
                        cei + i - 1
                    };
                    let u = d * i as f32;
                    push_loop(&mut out, &mut lidx, ptex + c32, c32, 0, [v0, v1, v2, v3], [e0, e1, e2, e3], u, 0.0, d, [i, 0]);
                    v0 = v1;
                    v3 = v2;
                    e3 = e1;
                }
                let flip_prev = medges[pe as usize][1] == cvert;
                v0 = cvi;
                v3 = if pvert == medges[pe as usize][0] { vertices_edge_offset + pe * per_edge_v + per_edge_v - 1 } else { vertices_edge_offset + pe * per_edge_v };
                e3 = start_edge + n32 * (inner_e_per_ptex + pin + 1) + c32 * (2 * pin + 1) + pin + 1;
                for i in 0..pin {
                    let (v1, e0, e1);
                    if i == pin - 1 {
                        v1 = sv + prevc as u32 * inner_v_per_ptex + pin;
                        e1 = start_edge + n32 * (inner_e_per_ptex + pin + 1) + prevc as u32 * (2 * pin + 1) + pin;
                        e0 = start_edge + n32 * inner_e_per_ptex + prevc as u32 * pin;
                    } else {
                        v1 = v0 + pin + 1;
                        e0 = cei + pin + i * (2 * pin + 1);
                        e1 = e3 + 1;
                    }
                    let v2 = if flip_prev { v3 - 1 } else { v3 + 1 };
                    let e2 = if flip_prev { pe * per_edge_e + per_edge_e - 2 - i } else { pe * per_edge_e + 1 + i };
                    let v = d * (i + 1) as f32;
                    push_loop(&mut out, &mut lidx, ptex + c32, c32, 1, [v0, v1, v2, v3], [e0, e1, e2, e3], 0.0, v, d, [0, i + 1]);
                    v0 = v1;
                    v3 = v2;
                    e3 = e1;
                }
                prevc = corner;
            }
        }
    }
    // loose vertices and the vertices of loose edges
    for v in 0..nv {
        if !v_used[v] {
            out.vsrc[v] = VSrc::Corner(v as u32);
        }
    }
    let inv = 1.0f32 / (res - 1) as f32;
    for e in 0..ne {
        if e_used[e] {
            continue;
        }
        for i in 0..res {
            let u = i as f32 * inv;
            let idx = if i == 0 {
                medges[e][0]
            } else if i == res - 1 {
                medges[e][1]
            } else {
                vertices_edge_offset + e as u32 * per_edge_v + (i - 1)
            };
            // the end points get the curve position; their data stays the copy of the coarse vertex
            out.vsrc[idx as usize] = VSrc::LooseEdge(e as u32, u);
        }
    }
    // boundary edges (each coarse edge)
    for e in 0..ne {
        let mut ei = e as u32 * per_edge_e;
        let mut last = medges[e][0];
        for i in 0..per_edge_e - 1 {
            let v2 = vertices_edge_offset + e as u32 * per_edge_v + i;
            out.edges[ei as usize] = [last, v2];
            out.edge_src[ei as usize] = e as u32;
            last = v2;
            ei += 1;
        }
        out.edges[ei as usize] = [last, medges[e][1]];
        out.edge_src[ei as usize] = e as u32;
    }
    out
}

fn loops_corner_index(u: f32, v: f32, du: f32, dv: f32) -> u32 {
    if u + du <= 0.5 && v + dv <= 0.5 {
        0
    } else if u >= 0.5 && v + dv <= 0.5 {
        1
    } else if u >= 0.5 && v >= 0.5 {
        2
    } else {
        3
    }
}

/// Blender `mix_deform_verts`: weighted sum per group, sorted by group index; a zero factor still adds
/// the group.
fn mix_dverts(src: &[&[(u32, f32)]], w: &[f32]) -> Vec<(u32, f32)> {
    if src.len() == 1 {
        return src[0].to_vec();
    }
    let mut out: Vec<(u32, f32)> = Vec::new();
    for (i, d) in src.iter().enumerate() {
        for &(g, x) in d.iter() {
            let k = match out.iter().position(|o| o.0 == g) {
                Some(k) => k,
                None => {
                    out.push((g, 0.0));
                    out.len() - 1
                }
            };
            out[k].1 += x * w[i];
        }
    }
    out.sort_by_key(|a| a.0);
    out
}

/// One item of float data (one vertex or corner of a layer), mixed in f32 in the C order.
fn mix_f32(vals: &[&[f32]], w: &[f32]) -> Vec<f32> {
    let c = vals[0].len();
    (0..c)
        .map(|k| {
            let mut acc = vals[0][k] * w[0];
            for i in 1..vals.len() {
                acc += vals[i][k] * w[i];
            }
            acc
        })
        .collect()
}

/// Subdivide `m` like the Blender Subdivision Surface modifier. Errors name what is not ported.
pub fn subdivide(m: &TopoMesh, s: &Settings) -> Result<TopoMesh, String> {
    if s.levels == 0 || m.faces_len() == 0 {
        return Ok(m.clone());
    }
    if s.levels > 6 {
        return Err(format!("SUBSURF modifier: levels {} is above the hcsmith limit 6", s.levels));
    }
    if s.limit && !s.simple && s.levels > s.quality {
        return Err(format!("SUBSURF modifier: levels {} above quality {} with use_limit_surface evaluates the limit patches inside the faces; this is not ported yet (set quality >= levels or use_limit_surface = False)", s.levels, s.quality));
    }
    if s.simple && s.limit && s.levels > 1 {
        return Err("SUBSURF modifier: SIMPLE with use_limit_surface and levels > 1 evaluates the cubic patches of level 1 inside the faces; this is not ported yet (set use_limit_surface = False)".into());
    }
    for a in &m.attrs {
        if (a.name == "crease_edge" || a.name == "crease_vert") && a.get_f64().iter().any(|&x| x != 0.0) {
            return Err(format!("SUBSURF modifier: the mesh has '{}' values (semi-sharp creases are not ported yet; set use_creases = False or clear the crease)", a.name));
        }
    }
    let nv = m.verts_len();
    let nf = m.faces_len();
    let lay = layout(m, s.levels);
    // --- refinement of the coarse mesh (vertices without faces are not in the OpenSubdiv topology) ---
    let quad_s = 1u32 << s.levels;
    let ngon_s = quad_s / 2;
    let mut l = Lvl {
        pos: m.positions.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect(),
        fo: m.face_offsets.clone(),
        fv: m.corner_verts.clone(),
        fp: Vec::with_capacity(nf),
        fxy: Vec::with_capacity(m.corners_len()),
        inf_v: vec![false; nv],
        nonman_v: vec![false; nv],
        uv: Vec::new(),
    };
    let mut ptex = 0u32;
    for f in 0..nf {
        let n = m.face(f).len();
        l.fp.push(ptex);
        if n == 4 {
            l.fxy.extend_from_slice(&[[0, 0], [quad_s, 0], [quad_s, quad_s], [0, quad_s]]);
            ptex += 1;
        } else {
            l.fxy.extend(std::iter::repeat_n([0, 0], n));
            ptex += n as u32;
        }
    }
    for layer in &m.uv_layers {
        let (cv, count) = uv_islands(m, &layer.data);
        let mut val = vec![[0.0f64; 2]; count];
        for (c, &id) in cv.iter().enumerate() {
            let u = layer.data[c];
            val[id as usize] = [u[0] as f64, u[1] as f64];
        }
        l.uv.push(Fvar { cv, val, tag: Vec::new() });
    }
    let t0 = l.topo();
    let nonman_e0 = nonmanifold_edges(&l, &t0);
    let nonman_v0 = nonmanifold_verts(&l, &t0, &nonman_e0);
    // Blender converter: the vertices of loose edges are infinitely sharp
    let face_edge: Vec<bool> = {
        let mut used = vec![false; m.edges.len()];
        for &e in &m.corner_edges {
            used[e as usize] = true;
        }
        used
    };
    for (e, ed) in m.edges.iter().enumerate() {
        if !face_edge[e] {
            l.inf_v[ed[0] as usize] = true;
            l.inf_v[ed[1] as usize] = true;
        }
    }
    let mut inf_e: Vec<bool> = (0..t0.edges.len()).map(|e| t0.edge_corners(e).len() < 2 || nonman_e0[e]).collect();
    for v in 0..nv {
        let (ne_v, nf_v) = (t0.v_edges(v).len(), t0.v_corners(v).len());
        if s.keep_corners && nf_v == 1 && ne_v == 2 {
            l.inf_v[v] = true;
        } else if nonman_v0[v] && !l.inf_v[v] {
            let nm = t0.v_edges(v).iter().filter(|&&e| nonman_e0[e as usize]).count();
            let bd = t0.v_edges(v).iter().filter(|&&e| t0.edge_corners(e as usize).len() < 2).count();
            let crease = nm == 2 && bd == 0 && nf_v > ne_v && test_nonmanifold_crease(v as u32, &l, &t0, &nonman_e0);
            if !crease {
                l.inf_v[v] = true;
            }
        }
    }
    l.nonman_v = nonman_v0;
    if s.simple {
        // BUGGY_SIMPLE_SCHEME_WORKAROUND: Catmark with all coarse edges sharp and all coarse vertices
        // infinitely sharp. OpenSubdiv refines to level 1 only and evaluates the patches of level 1.
        // Without the limit surface these are bilinear: the refinement stays linear at all levels.
        inf_e.iter_mut().for_each(|x| *x = true);
        l.inf_v.iter_mut().for_each(|x| *x = true);
    }
    let mut uv = std::mem::take(&mut l.uv);
    for ch in &mut uv {
        split_osd_siblings(&l, &t0, ch);
    }
    l.uv = uv;
    let tags0: Vec<Vec<VTag>> = l.uv.iter().map(|ch| fvar_tags0(&l, &t0, ch, &inf_e, s)).collect();
    for (ch, tg) in l.uv.iter_mut().zip(tags0) {
        ch.tag = tg;
    }
    // OpenSubdiv `approxSmoothCornerWithSharp` (PatchTableFactory default): a smooth corner (a boundary
    // vertex with one face) is isolated to level `quality` and gets a sharp corner patch there. The patch
    // corner is the position of the vertex at level `quality`: the crease rule on the boundary curve.
    let mut smooth_corners: HashMap<u32, [f64; 3]> = HashMap::new();
    if s.limit && !s.simple {
        let rules0 = vertex_rules(&l, &t0, &inf_e);
        for v in 0..nv {
            let (es, cs) = (t0.v_edges(v), t0.v_corners(v));
            if l.inf_v[v] || l.nonman_v[v] || cs.len() != 1 || es.len() != 2 || es.iter().any(|&e| t0.edge_corners(e as usize).len() != 1) {
                continue;
            }
            if let Rule::Crease(a, b) = rules0[v] {
                let (mut c, mut pa, mut pb) = (l.pos[v], l.pos[a as usize], l.pos[b as usize]);
                for _ in 0..s.quality {
                    let nc = add3(scale3(c, 0.75), scale3(add3(pa, pb), 0.125));
                    pa = scale3(add3(c, pa), 0.5);
                    pb = scale3(add3(c, pb), 0.5);
                    c = nc;
                }
                smooth_corners.insert(v as u32, c);
            }
        }
    }
    let mut nonman_e = nonman_e0;
    let mut t = t0;
    for lev in 0..s.levels {
        let rules = vertex_rules(&l, &t, &inf_e);
        let (child, ie, ne) = refine(&l, &t, &rules, &inf_e, &nonman_e, s, lev == 0, ngon_s);
        l = child;
        t = l.topo();
        inf_e = ie;
        nonman_e = ne;
        if s.simple && !s.limit {
            inf_e.iter_mut().for_each(|x| *x = true);
            l.inf_v.iter_mut().for_each(|x| *x = true);
        }
    }
    let rules = vertex_rules(&l, &t, &inf_e);
    let (pos_l, uv_l): (Vec<[f64; 3]>, Vec<Vec<[f64; 2]>>) = if s.limit {
        (limit_positions(&l, &t, &rules, &smooth_corners), l.uv.iter().map(|ch| limit_fvar(&l, &t, &rules, ch, s, &smooth_corners)).collect())
    } else {
        (l.pos.clone(), l.uv.iter().map(|ch| ch.val.clone()).collect())
    };
    // ptex point -> level vertex and corner
    let mut at: HashMap<(u32, u32, u32), u32> = HashMap::with_capacity(l.fv.len());
    for f in 0..l.nf() {
        for c in l.fo[f] as usize..l.fo[f + 1] as usize {
            at.insert((l.fp[f], l.fxy[c][0], l.fxy[c][1]), c as u32);
        }
    }
    // --- result mesh ---
    let tv = lay.vsrc.len();
    let mut out = TopoMesh::new(&m.name);
    out.materials = m.materials.clone();
    out.vertex_groups = m.vertex_groups.clone();
    out.uv_active = m.uv_active.clone();
    out.uv_default = m.uv_default.clone();
    out.extras = m.extras.clone();
    let mut positions = vec![[0.0f32; 3]; tv];
    for i in 0..tv {
        match (lay.vsrc[i], lay.vkey[i]) {
            (_, Some((p, xy))) => {
                let c = *at.get(&(p, xy[0], xy[1])).ok_or_else(|| format!("SUBSURF modifier: internal error, ptex point {p} {xy:?} not found"))?;
                let q = pos_l[l.fv[c as usize] as usize];
                positions[i] = [q[0] as f32, q[1] as f32, q[2] as f32];
            }
            (VSrc::Corner(v), None) => positions[i] = m.positions[v as usize],
            _ => {}
        }
    }
    // loose edge vertices: the B-spline of the edge and its single neighbours (all points, ends too)
    let loose: Vec<usize> = (0..m.edges.len()).filter(|&e| !face_edge[e]).collect();
    if !loose.is_empty() {
        let mut v2e: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (e, ed) in m.edges.iter().enumerate() {
            v2e[ed[0] as usize].push(e as u32);
            v2e[ed[1] as usize].push(e as u32);
        }
        let res = lay.res;
        let inv = 1.0f32 / (res - 1) as f32;
        let per_edge_v = res - 2;
        let p = |v: u32| m.positions[v as usize];
        for &e in &loose {
            let ed = m.edges[e];
            let nb = |v: u32| -> Option<u32> {
                let l = &v2e[v as usize];
                if l.len() != 2 {
                    return None;
                }
                let o = if l[0] as usize == e { l[1] } else { l[0] };
                let oe = m.edges[o as usize];
                Some(if oe[0] == v { oe[1] } else { oe[0] })
            };
            let p1 = p(ed[0]);
            let p2 = p(ed[1]);
            let p0 = nb(ed[0]).map(p).unwrap_or([p1[0] * 2.0 - p2[0], p1[1] * 2.0 - p2[1], p1[2] * 2.0 - p2[2]]);
            let p3 = nb(ed[1]).map(p).unwrap_or([p2[0] * 2.0 - p1[0], p2[1] * 2.0 - p1[1], p2[2] * 2.0 - p1[2]]);
            for i in 0..res {
                let u = i as f32 * inv;
                let idx = if i == 0 {
                    ed[0]
                } else if i == res - 1 {
                    ed[1]
                } else {
                    nv as u32 + e as u32 * per_edge_v + (i - 1)
                };
                let q = if s.simple {
                    [p1[0] * (1.0 - u) + p2[0] * u, p1[1] * (1.0 - u) + p2[1] * u, p1[2] * (1.0 - u) + p2[2] * u]
                } else {
                    let w = bspline_weights(u);
                    std::array::from_fn(|k| p0[k] * w[0] + p1[k] * w[1] + p2[k] * w[2] + p3[k] * w[3])
                };
                positions[idx as usize] = q;
            }
        }
    }
    out.positions = positions;
    out.edges = lay.edges.clone();
    let tf = lay.face_src.len();
    out.face_offsets = (0..=tf as u32).map(|i| i * 4).collect();
    out.corner_verts = lay.corner_verts.clone();
    out.corner_edges = lay.corner_edges.clone();
    out.material_index = if m.material_index.is_empty() { Vec::new() } else { lay.face_src.iter().map(|&f| m.material_index[f as usize]).collect() };
    out.sharp_face = if m.sharp_face.is_empty() { Vec::new() } else { lay.face_src.iter().map(|&f| m.sharp_face[f as usize]).collect() };
    out.sharp_edge = if m.sharp_edge.is_empty() {
        Vec::new()
    } else {
        lay.edge_src.iter().map(|&e| if e == u32::MAX { false } else { m.sharp_edge[e as usize] }).collect()
    };
    out.custom_normals = None;
    out.vertex_normals = None;
    // UV maps: the face-varying value at each loop
    for (k, layer) in m.uv_layers.iter().enumerate() {
        let data: Result<Vec<[f32; 2]>, String> = lay
            .lsrc
            .iter()
            .map(|ls| {
                let c = *at.get(&(ls.ptex, ls.xy[0], ls.xy[1])).ok_or("SUBSURF modifier: internal error, loop point not found")?;
                let q = uv_l[k][l.uv[k].cv[c as usize] as usize];
                Ok([q[0] as f32, q[1] as f32])
            })
            .collect();
        out.uv_layers.push(UvLayer { name: layer.name.clone(), data: data? });
    }
    // --- vertex data (bilinear in the ptex face of the first face) ---
    let vert_srcs = |i: usize| -> Option<([usize; 4], [f32; 4], u32)> {
        match lay.vsrc[i] {
            VSrc::Interp(f, corner, u, v) => {
                let r = m.face(f as usize);
                let w = quad_weights(u, v);
                if r.len() == 4 {
                    Some(([m.corner_verts[r.start] as usize, m.corner_verts[r.start + 1] as usize, m.corner_verts[r.start + 2] as usize, m.corner_verts[r.start + 3] as usize], w, f))
                } else {
                    Some(([corner as usize, usize::MAX, usize::MAX, usize::MAX], w, f))
                }
            }
            _ => None,
        }
    };
    // vertex-domain float data: point colors and generic point attributes
    let point_layer = |get: &dyn Fn(usize) -> Vec<f32>| -> Vec<Vec<f32>> {
        (0..tv)
            .map(|i| match lay.vsrc[i] {
                VSrc::Corner(v) => get(v as usize),
                VSrc::LooseEdge(e, u) => {
                    let ed = m.edges[e as usize];
                    if u == 0.0 {
                        get(ed[0] as usize)
                    } else if u == 1.0 {
                        get(ed[1] as usize)
                    } else {
                        let a = get(ed[0] as usize);
                        let b = get(ed[1] as usize);
                        a.iter().zip(&b).map(|(x, y)| x * (1.0 - u) + y * u).collect()
                    }
                }
                VSrc::Interp(..) => {
                    let (src, w, f) = vert_srcs(i).unwrap();
                    let r = m.face(f as usize);
                    if r.len() == 4 {
                        let vals: Vec<Vec<f32>> = src.iter().map(|&v| get(v)).collect();
                        let refs: Vec<&[f32]> = vals.iter().map(|x| x.as_slice()).collect();
                        mix_f32(&refs, &w)
                    } else {
                        let n = r.len();
                        let corner = src[0];
                        let vk = |k: usize| m.corner_verts[r.start + k] as usize;
                        let a = get(vk(corner));
                        let b = get(vk((corner + 1) % n));
                        let cprev = get(vk((corner + n - 1) % n));
                        let mid1: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * 0.5 + y * 0.5).collect();
                        let mid3: Vec<f32> = a.iter().zip(&cprev).map(|(x, y)| x * 0.5 + y * 0.5).collect();
                        let wn = 1.0f32 / n as f32;
                        let all: Vec<Vec<f32>> = (0..n).map(&vk).map(get).collect();
                        let mut cen = vec![0.0f32; a.len()];
                        for item in &all {
                            for (c, x) in cen.iter_mut().zip(item) {
                                *c += x * wn;
                            }
                        }
                        mix_f32(&[&a, &mid1, &cen, &mid3], &w)
                    }
                }
                VSrc::None => get(0).iter().map(|_| 0.0).collect(),
            })
            .collect()
    };
    for cl in &m.color_layers {
        if cl.domain == Domain::Point {
            let d = point_layer(&|v| cl.data[v].to_vec());
            out.color_layers.push(ColorLayer { name: cl.name.clone(), domain: Domain::Point, data: d.iter().map(|x| [x[0], x[1], x[2], x[3]]).collect(), byte: cl.byte });
        }
    }
    // corner-domain data: corner colors (bilinear from the coarse face corners)
    let corner_layer = |get: &dyn Fn(usize) -> Vec<f32>| -> Vec<Vec<f32>> {
        lay.lsrc
            .iter()
            .map(|ls| {
                let r = m.face(ls.face as usize);
                let w = quad_weights(ls.u, ls.v);
                if r.len() == 4 {
                    let vals: Vec<Vec<f32>> = (0..4).map(|k| get(r.start + k)).collect();
                    let refs: Vec<&[f32]> = vals.iter().map(|x| x.as_slice()).collect();
                    mix_f32(&refs, &w)
                } else {
                    let n = r.len();
                    let k = ls.corner as usize;
                    let a = get(r.start + k);
                    let b = get(r.start + (k + 1) % n);
                    let cl = get(r.start + (k + n - 1) % n);
                    let mid1: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * 0.5 + y * 0.5).collect();
                    let mid3: Vec<f32> = cl.iter().zip(&a).map(|(x, y)| x * 0.5 + y * 0.5).collect();
                    let wn = 1.0f32 / n as f32;
                    let mut cen = vec![0.0f32; a.len()];
                    for j in 0..n {
                        for (c, x) in cen.iter_mut().zip(get(r.start + j)) {
                            *c += x * wn;
                        }
                    }
                    mix_f32(&[&a, &mid1, &cen, &mid3], &w)
                }
            })
            .collect()
    };
    for cl in &m.color_layers {
        if cl.domain == Domain::Corner {
            let d = corner_layer(&|c| cl.data[c].to_vec());
            out.color_layers.push(ColorLayer { name: cl.name.clone(), domain: Domain::Corner, data: d.iter().map(|x| [x[0], x[1], x[2], x[3]]).collect(), byte: cl.byte });
        }
    }
    // generic attributes
    for a in &m.attrs {
        if a.name == "crease_edge" || a.name == "crease_vert" {
            continue;
        }
        let comps = a.comps();
        let float_like = a.data_type.is_float();
        let mut na = GenericAttr::new(&a.name, a.domain, a.data_type, 0);
        match a.domain {
            AttrDomain::Face => {
                let mut g = a.clone();
                g.gather(&lay.face_src.iter().map(|&f| f as usize).collect::<Vec<_>>());
                na = g;
            }
            AttrDomain::Edge => {
                let mut g = a.clone();
                g.gather_opt(&lay.edge_src.iter().map(|&e| if e == u32::MAX { None } else { Some(e as usize) }).collect::<Vec<_>>());
                na = g;
            }
            AttrDomain::Point | AttrDomain::Corner if float_like => {
                let get = |i: usize| -> Vec<f32> { a.data[i * comps..(i + 1) * comps].iter().map(|&b| f32::from_bits(b)).collect() };
                let d = if a.domain == AttrDomain::Point { point_layer(&get) } else { corner_layer(&get) };
                na.data = d.iter().flat_map(|x| x.iter().map(|f| f.to_bits())).collect();
            }
            AttrDomain::Point | AttrDomain::Corner => {
                // integer, boolean and byte color: the value of the nearest source (gap: Blender mixes)
                let n = if a.domain == AttrDomain::Point { tv } else { lay.lsrc.len() };
                let src: Vec<usize> = (0..n)
                    .map(|i| {
                        if a.domain == AttrDomain::Point {
                            match lay.vsrc[i] {
                                VSrc::Corner(v) => v as usize,
                                VSrc::LooseEdge(e, u) => m.edges[e as usize][(u >= 0.5) as usize] as usize,
                                VSrc::Interp(f, corner, _, _) => {
                                    let r = m.face(f as usize);
                                    m.corner_verts[r.start + if r.len() == 4 { 0 } else { corner as usize }] as usize
                                }
                                VSrc::None => 0,
                            }
                        } else {
                            let ls = lay.lsrc[i];
                            let r = m.face(ls.face as usize);
                            r.start + if r.len() == 4 { 0 } else { ls.corner as usize }
                        }
                    })
                    .collect();
                let mut g = a.clone();
                g.gather(&src);
                na = g;
            }
        }
        out.attrs.push(na);
    }
    // deform weights (mix_deform_verts)
    if !m.dverts.is_empty() {
        let dv = |v: usize| -> &[(u32, f32)] { m.dverts.get(v).map(|x| x.as_slice()).unwrap_or(&[]) };
        let mut dverts = vec![Vec::new(); tv];
        for (i, slot) in dverts.iter_mut().enumerate() {
            *slot = match lay.vsrc[i] {
                VSrc::Corner(v) => dv(v as usize).to_vec(),
                VSrc::LooseEdge(e, u) => {
                    let ed = m.edges[e as usize];
                    if u == 0.0 {
                        dv(ed[0] as usize).to_vec()
                    } else if u == 1.0 {
                        dv(ed[1] as usize).to_vec()
                    } else {
                        mix_dverts(&[dv(ed[0] as usize), dv(ed[1] as usize)], &[1.0 - u, u])
                    }
                }
                VSrc::Interp(f, corner, u, v) => {
                    let r = m.face(f as usize);
                    let w = quad_weights(u, v);
                    if r.len() == 4 {
                        let s4: Vec<&[(u32, f32)]> = (0..4).map(|k| dv(m.corner_verts[r.start + k] as usize)).collect();
                        mix_dverts(&s4, &w)
                    } else {
                        let n = r.len();
                        let k = corner as usize;
                        let vk = |j: usize| m.corner_verts[r.start + j] as usize;
                        let a = dv(vk(k)).to_vec();
                        let mid1 = mix_dverts(&[dv(vk(k)), dv(vk((k + 1) % n))], &[0.5, 0.5]);
                        let mid3 = mix_dverts(&[dv(vk(k)), dv(vk((k + n - 1) % n))], &[0.5, 0.5]);
                        let all: Vec<&[(u32, f32)]> = (0..n).map(|j| dv(vk(j))).collect();
                        let cen = mix_dverts(&all, &vec![1.0 / n as f32; n]);
                        mix_dverts(&[&a, &mid1, &cen, &mid3], &w)
                    }
                }
                VSrc::None => Vec::new(),
            };
        }
        out.dverts = dverts;
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------
// The helper bmesh op
// ------------------------------------------------------------------------------------------------

/// `_mod_subsurf`: the SUBSURF modifier on the whole BMesh. Args: levels, subdivision_type
/// (CATMULL_CLARK | SIMPLE), use_limit_surface, boundary_smooth (ALL | PRESERVE_CORNERS), uv_smooth
/// (PRESERVE_BOUNDARIES | NONE).
pub fn op_mod_subsurf(bm: &mut crate::bm::BMesh, args: &serde_json::Value) -> Result<serde_json::Value, String> {
    use serde_json::Value;
    let levels = args.get("levels").and_then(Value::as_u64).unwrap_or(1) as u32;
    let simple = args.get("subdivision_type").and_then(Value::as_str) == Some("SIMPLE");
    let limit = args.get("use_limit_surface").and_then(Value::as_bool).unwrap_or(true);
    let keep_corners = args.get("boundary_smooth").and_then(Value::as_str) == Some("PRESERVE_CORNERS");
    let uv_smooth = args.get("uv_smooth").and_then(Value::as_str).unwrap_or("PRESERVE_BOUNDARIES");
    let uv_mode = match uv_smooth {
        "SMOOTH_ALL" => FvarMode::None,
        "PRESERVE_CORNERS" => FvarMode::CornersOnly,
        "PRESERVE_CORNERS_AND_JUNCTIONS" => FvarMode::CornersPlus1,
        "PRESERVE_CORNERS_JUNCTIONS_AND_CONCAVE" => FvarMode::CornersPlus2,
        "PRESERVE_BOUNDARIES" => FvarMode::Boundaries,
        "NONE" => FvarMode::All,
        other => return Err(format!("SUBSURF modifier: uv_smooth {other:?} is not a Blender value")),
    };
    let quality = args.get("quality").and_then(Value::as_u64).unwrap_or(3) as u32;
    let s = Settings { levels, simple, limit, quality, keep_corners, uv_mode };
    let mut m = bm.to_topo();
    if !args.get("use_creases").and_then(Value::as_bool).unwrap_or(true) {
        m.attrs.retain(|a| a.name != "crease_edge" && a.name != "crease_vert");
    }
    let out = subdivide(&m, &s)?;
    let mut nb = crate::bm::BMesh::new(bm.use_toolflags);
    nb.from_topo(&out);
    *bm = nb;
    Ok(serde_json::json!({"verts": out.verts_len(), "faces": out.faces_len()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> TopoMesh {
        let v = [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]];
        let f = vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4], vec![1, 2, 6, 5], vec![2, 3, 7, 6], vec![3, 0, 4, 7]];
        TopoMesh::from_pydata("cube", &v, &[], &f).unwrap()
    }

    #[test]
    fn cube_counts_and_limit() {
        let m = cube();
        for levels in 1..=3u32 {
            let s = Settings { levels, simple: false, limit: true, quality: 3, keep_corners: false, uv_mode: FvarMode::Boundaries };
            let o = subdivide(&m, &s).unwrap();
            let r = (1u32 << levels) as usize;
            assert_eq!(o.faces_len(), 6 * r * r);
            assert_eq!(o.verts_len(), 6 * r * r + 2);
            // the limit of a cube corner (valence 3) is on the sphere-like surface: all coordinates equal
            let p = o.positions[0];
            assert!((p[0].abs() - p[1].abs()).abs() < 1e-6 && (p[1].abs() - p[2].abs()).abs() < 1e-6, "{p:?}");
        }
    }

    #[test]
    fn simple_keeps_corners() {
        let m = cube();
        for (levels, limit) in [(1, true), (2, false), (3, false)] {
            let s = Settings { levels, simple: true, limit, quality: 3, keep_corners: false, uv_mode: FvarMode::Boundaries };
            let o = subdivide(&m, &s).unwrap();
            assert_eq!(o.positions[0], [-1.0, -1.0, -1.0]);
        }
        // SIMPLE with the limit surface over level 1 is a reported gap.
        let s = Settings { levels: 2, simple: true, limit: true, quality: 3, keep_corners: false, uv_mode: FvarMode::Boundaries };
        assert!(subdivide(&m, &s).is_err());
    }

    #[test]
    fn ngon_and_triangle() {
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 1.0, 0.0], [0.5, 1.5, 0.0], [-0.5, 1.0, 0.0], [2.0, -1.0, 0.0]];
        let f = vec![vec![0, 1, 2, 3, 4], vec![1, 5, 2]];
        let m = TopoMesh::from_pydata("ng", &v, &[], &f).unwrap();
        for levels in 1..=2u32 {
            let s = Settings { levels, simple: false, limit: false, quality: 3, keep_corners: false, uv_mode: FvarMode::Boundaries };
            let o = subdivide(&m, &s).unwrap();
            let r = 1usize << (levels - 1);
            assert_eq!(o.faces_len(), 8 * r * r);
        }
    }
}
