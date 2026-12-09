//! Ports of the Blender 5.2 BMesh walkers that lane M2-A ops use (`bmesh_walkers.cc`,
//! `bmesh_walkers_impl.cc`), and the custom data math (`CustomData_data_*`) of the layer types
//! with math (float2/UV, color, byte color).
//!
//! A walker keeps its visit set between `begin` calls, like `BMW_begin` on one `BMW_init`.
//! `BMW_BREADTH_FIRST` adds a state at the tail, `BMW_DEPTH_FIRST` at the head; the current state
//! is the head.

use std::collections::{HashSet, VecDeque};

use super::mesh::*;

/// `BMW_VERT_SHELL` (breadth first): edges that connect through vertices. `mask_edge` is a tool
/// flag of the current op layer (0: no mask).
pub struct VertShellWalker {
    pub mask_edge: u16,
    states: VecDeque<u32>,
    visit: HashSet<u32>,
}

impl VertShellWalker {
    pub fn new(mask_edge: u16) -> Self {
        VertShellWalker { mask_edge, states: VecDeque::new(), visit: HashSet::new() }
    }
    fn visit_edge(&mut self, bm: &BMesh, e: u32) {
        if self.visit.contains(&e) {
            return;
        }
        if self.mask_edge != 0 && !bm.eo_test(e, self.mask_edge) {
            return;
        }
        self.states.push_back(e);
        self.visit.insert(e);
    }
    /// `BMW_begin` from a vertex: the first edge, or `None`.
    pub fn begin_vert(&mut self, bm: &BMesh, v: u32) -> Option<u32> {
        for e in bm.vert_edges(v) {
            self.visit_edge(bm, e);
        }
        self.step(bm)
    }
    /// `BMW_step`.
    pub fn step(&mut self, bm: &BMesh) -> Option<u32> {
        let e = self.states.pop_front()?;
        let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
        for v in [v1, v2] {
            for e2 in bm.vert_edges(v) {
                self.visit_edge(bm, e2);
            }
        }
        Some(e)
    }
}

/// `BMW_ISLAND` / `BMW_ISLAND_MANIFOLD` (breadth first): faces that connect through edges.
pub struct IslandWalker {
    pub mask_edge: u16,
    pub mask_face: u16,
    pub only_manifold: bool,
    states: VecDeque<u32>,
    visit: HashSet<u32>,
}

impl IslandWalker {
    pub fn new(mask_edge: u16, mask_face: u16, only_manifold: bool) -> Self {
        IslandWalker { mask_edge, mask_face, only_manifold, states: VecDeque::new(), visit: HashSet::new() }
    }
    fn face_ok(&self, bm: &BMesh, f: u32) -> bool {
        self.mask_face == 0 || bm.fo_test(f, self.mask_face)
    }
    fn edge_ok(&self, bm: &BMesh, e: u32) -> bool {
        self.mask_edge == 0 || bm.eo_test(e, self.mask_edge)
    }
    pub fn begin(&mut self, bm: &BMesh, f: u32) -> Option<u32> {
        if self.face_ok(bm, f) {
            self.states.push_back(f);
            self.visit.insert(f);
        }
        self.step(bm)
    }
    pub fn step(&mut self, bm: &BMesh) -> Option<u32> {
        let cur = self.states.pop_front()?;
        let l_first = bm.f[cur].l_first;
        let mut l_iter = l_first;
        loop {
            let e = bm.l[l_iter].e;
            let mut skip = !self.edge_ok(bm, e);
            if !skip && self.only_manifold && bm.l[l_iter].radial_next != l_iter {
                let mut face_count = 1;
                let mut lr = bm.l[l_iter].radial_next;
                loop {
                    if self.face_ok(bm, bm.l[lr].f) {
                        face_count += 1;
                        if face_count == 3 {
                            break;
                        }
                    }
                    lr = bm.l[lr].radial_next;
                    if lr == l_iter {
                        break;
                    }
                }
                if face_count != 2 {
                    skip = true;
                }
            }
            if !skip {
                let mut lr = l_iter;
                loop {
                    lr = bm.l[lr].radial_next;
                    if lr == l_iter {
                        break;
                    }
                    let f = bm.l[lr].f;
                    if !self.face_ok(bm, f) || f == cur || self.visit.contains(&f) {
                        continue;
                    }
                    self.states.push_back(f);
                    self.visit.insert(f);
                    break;
                }
            }
            l_iter = bm.l[l_iter].next;
            if l_iter == l_first {
                break;
            }
        }
        Some(cur)
    }
}

/// `CustomData_data_equals` for a loop layer (`layer` index in `bm.ldata`).
pub fn cd_equals(t: CdType, a: &[u32], b: &[u32]) -> bool {
    match t {
        CdType::Float2 => {
            let dx = f32::from_bits(a[0]) - f32::from_bits(b[0]);
            let dy = f32::from_bits(a[1]) - f32::from_bits(b[1]);
            dx * dx + dy * dy < 0.00001
        }
        CdType::Color => {
            let mut tot = 0f32;
            for i in 0..4 {
                let c = f32::from_bits(a[i]) - f32::from_bits(b[i]);
                tot += c * c;
            }
            tot < 0.001
        }
        CdType::ByteColor => {
            let mut tot = 0f32;
            for i in 0..4 {
                let c = (a[i] as i32 - b[i] as i32) as f32;
                tot += c * c;
            }
            tot < 0.001
        }
        _ => a == b,
    }
}

/// `BMW_LOOPDATA_ISLAND` (`bmw_UVEdgeWalker`, depth first): loops with equal data in loop layer
/// `layer` that connect through edges with the tool flag `mask_edge`.
pub struct LoopDataWalker {
    pub mask_edge: u16,
    pub layer: usize,
    states: VecDeque<u32>,
    visit: HashSet<u32>,
}

impl LoopDataWalker {
    pub fn new(mask_edge: u16, layer: usize) -> Self {
        LoopDataWalker { mask_edge, layer, states: VecDeque::new(), visit: HashSet::new() }
    }
    fn edge_ok(&self, bm: &BMesh, e: u32) -> bool {
        self.mask_edge == 0 || bm.eo_test(e, self.mask_edge)
    }
    pub fn begin(&mut self, bm: &BMesh, l: u32) -> Option<u32> {
        if !self.visit.contains(&l) {
            self.states.push_front(l);
            self.visit.insert(l);
        }
        self.step(bm)
    }
    pub fn step(&mut self, bm: &BMesh) -> Option<u32> {
        let l = self.states.pop_front()?;
        if !self.edge_ok(bm, bm.l[l].e) {
            return Some(l);
        }
        let layer = &bm.ldata.layers[self.layer];
        let t = layer.role.cd_type();
        for i in 0..2 {
            let l_pivot = if i == 1 { bm.l[l].next } else { l };
            let pv = bm.l[l_pivot].v;
            let data_pivot = layer.get(l_pivot).to_vec();
            for l_radial_first in bm.vert_loops(pv) {
                let mut l_radial = l_radial_first;
                loop {
                    let mut take = !self.visit.contains(&l_radial);
                    if take && bm.l[l_radial].v != pv && !self.edge_ok(bm, bm.l[l_radial].e) {
                        take = false;
                    }
                    if take {
                        let l_other = if bm.l[l_radial].v != pv { bm.l[l_radial].next } else { l_radial };
                        if cd_equals(t, &data_pivot, layer.get(l_other)) {
                            self.states.push_front(l_radial);
                            self.visit.insert(l_radial);
                        }
                    }
                    l_radial = bm.l[l_radial].radial_next;
                    if l_radial == l_radial_first {
                        break;
                    }
                }
                if self.mask_edge != 0 {
                    let l_boundary = bm.l[l_radial_first].prev;
                    let eb = bm.l[l_boundary].e;
                    if bm.edge_is_boundary(eb) && self.edge_ok(bm, eb) && self.visit.insert(l_boundary) {
                        self.states.push_front(l_boundary);
                    }
                }
            }
        }
        Some(l)
    }
}

/// `CustomData_data_initminmax` + `dominmax` + `multiply(0.5)` + `add`: the middle of the
/// bounds of `values` (the value that `bmo_collapse_uvs` and `average_vert_facedata` write).
pub fn cd_minmax_mid(t: CdType, values: &[Vec<u32>]) -> Vec<u32> {
    match t {
        CdType::Float2 | CdType::Color => {
            let n = if t == CdType::Float2 { 2 } else { 4 };
            // INIT_MINMAX2: min FLT_MAX, max -FLT_MAX; propcol: min FLT_MAX, max FLT_MIN.
            let mut mn = vec![f32::MAX; n];
            let mut mx = vec![if t == CdType::Float2 { -f32::MAX } else { f32::MIN_POSITIVE }; n];
            for v in values {
                for k in 0..n {
                    let x = f32::from_bits(v[k]);
                    if t == CdType::Float2 {
                        mn[k] = mn[k].min(x);
                        mx[k] = mx[k].max(x);
                    } else {
                        if mn[k] > x {
                            mn[k] = x;
                        }
                        if mx[k] < x {
                            mx[k] = x;
                        }
                    }
                }
            }
            (0..n).map(|k| (mn[k] * 0.5 + mx[k] * 0.5).to_bits()).collect()
        }
        CdType::ByteColor => {
            let mut mn = [255u8; 4];
            let mut mx = [0u8; 4];
            for v in values {
                for k in 0..4 {
                    let x = v[k] as u8;
                    mn[k] = mn[k].min(x);
                    mx[k] = mx[k].max(x);
                }
            }
            // layerMultiply_mloopcol: float multiply, then the uchar store truncates;
            // layerAdd_mloopcol: uchar add.
            (0..4).map(|k| (((mn[k] as f32 * 0.5) as u8).wrapping_add((mx[k] as f32 * 0.5) as u8)) as u32).collect()
        }
        _ => values.first().cloned().unwrap_or_default(),
    }
}
