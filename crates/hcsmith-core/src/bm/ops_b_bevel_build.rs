//! Bevel port, part 4: the BevVert construction, the rebuild of the old faces, the edge
//! polygons and `BM_mesh_bevel` (`bmesh_bevel.cc` `edge_face_angle` .. `BM_mesh_bevel`).

use super::math::*;
use super::*;

#[inline]
fn etag_test(bm: &BMesh, e: u32) -> bool {
    bm.e[e].api_flag & API_FLAG_OVERLAP != 0
}
#[inline]
fn etag_enable(bm: &mut BMesh, e: u32) {
    bm.e[e].api_flag |= API_FLAG_OVERLAP;
}
#[inline]
fn etag_disable(bm: &mut BMesh, e: u32) {
    bm.e[e].api_flag &= !API_FLAG_OVERLAP;
}

impl Bev {
    /// `edge_face_angle`.
    pub fn edge_face_angle(&self, bm: &BMesh, e: Eh) -> f32 {
        let eh = self.e(e);
        if eh.fprev != NIL && eh.fnext != NIL {
            return std::f32::consts::PI - angle_normalized_v3v3(bm.f[eh.fprev].no, bm.f[eh.fnext].no);
        }
        0.0
    }

    /// `bevel_edge_order_extend`.
    fn bevel_edge_order_extend(&mut self, bm: &mut BMesh, bv: usize, i: usize) -> usize {
        let bvv = self.bvs[bv].v;
        let bme = self.bvs[bv].edges[i].e;
        let mut sucs = Vec::new();
        for l in bm.edge_loops(bme) {
            let bme2 = if bm.l[l].v == bvv { bm.l[bm.l[l].prev].e } else { bm.l[bm.l[l].next].e };
            if !etag_test(bm, bme2) {
                sucs.push(bme2);
            }
        }
        let mut save_path: Vec<u32> = Vec::new();
        let mut bestj = i;
        let j = i;
        for nextbme in sucs {
            self.bvs[bv].edges[j + 1].e = nextbme;
            etag_enable(bm, nextbme);
            let tryj = self.bevel_edge_order_extend(bm, bv, j + 1);
            if tryj > bestj || (tryj == bestj && edges_face_connected_at_vert(bm, self.bvs[bv].edges[tryj].e, self.bvs[bv].edges[0].e)) {
                bestj = tryj;
                save_path.clear();
                for k in j + 1..=bestj {
                    save_path.push(self.bvs[bv].edges[k].e);
                }
            }
            for k in j + 1..=tryj {
                let e = self.bvs[bv].edges[k].e;
                etag_disable(bm, e);
                self.bvs[bv].edges[k].e = NIL;
            }
        }
        if bestj > j {
            for k in j + 1..=bestj {
                let e = save_path[k - (j + 1)];
                self.bvs[bv].edges[k].e = e;
                etag_enable(bm, e);
            }
        }
        bestj
    }

    /// `fast_bevel_edge_order` (the default variant, without `FASTER_FASTORDER`).
    fn fast_bevel_edge_order(&mut self, bm: &mut BMesh, bv: usize) -> bool {
        let ntot = self.bvs[bv].edgecount as usize;
        let bvv = self.bvs[bv].v;
        let mut bme = self.bvs[bv].edges[0].e;
        if bm.e[bme].l == NIL {
            return false;
        }
        for i in 1..ntot {
            let mut num_shared_face = 0;
            let mut first_suc = NIL;
            for bme2 in bm.vert_edges(bvv) {
                if etag_test(bm, bme2) {
                    continue;
                }
                for f in bm.edge_faces(bme2) {
                    if face_edge_share_loop(bm, f, bme) != NIL {
                        num_shared_face += 1;
                        if first_suc == NIL {
                            first_suc = bme2;
                        }
                    }
                }
                if num_shared_face >= 3 {
                    break;
                }
            }
            if num_shared_face == 1 || (i == 1 && num_shared_face == 2) {
                bme = first_suc;
                self.bvs[bv].edges[i].e = bme;
                etag_enable(bm, bme);
            } else {
                for k in 1..i {
                    let e = self.bvs[bv].edges[k].e;
                    etag_disable(bm, e);
                    self.bvs[bv].edges[k].e = NIL;
                }
                return false;
            }
        }
        true
    }

    /// `find_bevel_edge_order`.
    fn find_bevel_edge_order(&mut self, bm: &mut BMesh, bv: usize, first_bme: u32) {
        let ntot = self.bvs[bv].edgecount as usize;
        let bvv = self.bvs[bv].v;
        let mut first_bme = first_bme;
        let mut i = 0usize;
        loop {
            self.bvs[bv].edges[i].e = first_bme;
            etag_enable(bm, first_bme);
            if i == 0 && self.fast_bevel_edge_order(bm, bv) {
                break;
            }
            i = self.bevel_edge_order_extend(bm, bv, i);
            i += 1;
            if i >= ntot {
                break;
            }
            first_bme = NIL;
            for bme in bm.vert_edges(bvv) {
                if etag_test(bm, bme) {
                    continue;
                }
                if first_bme == NIL {
                    first_bme = bme;
                }
                if bm.edge_face_count(bme) == 1 {
                    first_bme = bme;
                    break;
                }
            }
        }
        for i in 0..ntot {
            let i2 = if i == ntot - 1 { 0 } else { i + 1 };
            let bme = self.bvs[bv].edges[i].e;
            let bme2 = self.bvs[bv].edges[i2].e;
            if self.bvs[bv].edges[i].fnext != NIL || self.bvs[bv].edges[i2].fprev != NIL {
                continue;
            }
            let mut bestf = NIL;
            for l in bm.edge_loops(bme) {
                let f = bm.l[l].f;
                if bm.l[bm.l[l].prev].e == bme2 || bm.l[bm.l[l].next].e == bme2 {
                    if bestf == NIL || bm.l[l].v == bvv {
                        bestf = f;
                    }
                }
                if bestf != NIL {
                    self.bvs[bv].edges[i].fnext = bestf;
                    self.bvs[bv].edges[i2].fprev = bestf;
                }
            }
        }
    }

    /// `bevel_vert_construct`.
    pub fn bevel_vert_construct(&mut self, bm: &mut BMesh, v: u32) -> Option<usize> {
        let mut nsel = 0;
        let mut tot_edges = 0;
        let mut tot_wire = 0;
        let mut first_bme = NIL;
        let verts_only = self.affect_type == AFFECT_VERTICES;
        for bme in bm.vert_edges(v) {
            let face_count = bm.edge_face_count(bme);
            etag_disable(bm, bme);
            if bm.e[bme].hflag & TAG != 0 && !verts_only {
                nsel += 1;
                if first_bme == NIL {
                    first_bme = bme;
                }
            }
            if face_count == 1 {
                first_bme = bme;
            }
            if face_count > 0 || verts_only {
                tot_edges += 1;
            }
            if bm.edge_is_wire(bme) {
                tot_wire += 1;
                if !verts_only {
                    etag_enable(bm, bme);
                }
            }
        }
        if first_bme == NIL {
            first_bme = bm.v[v].e;
        }
        if (nsel == 0 && !verts_only) || (tot_edges < 2 && verts_only) {
            bm.v[v].hflag &= !TAG;
            return None;
        }
        let bv = self.bvs.len();
        self.bvs.push(BevVert {
            v,
            edgecount: tot_edges,
            selcount: nsel,
            wirecount: tot_wire,
            offset: self.offset,
            any_seam: false,
            visited: false,
            edges: vec![EdgeHalf::default(); tot_edges as usize],
            wire_edges: Vec::new(),
            vmesh: VMesh { seg: self.seg, ..Default::default() },
        });
        self.vert_hash.entry(v).or_insert(bv);
        self.find_bevel_edge_order(bm, bv, first_bme);
        let n = tot_edges as usize;
        for i in 0..n {
            let bme = self.bvs[bv].edges[i].e;
            let sel = bm.e[bme].hflag & TAG != 0 && !verts_only;
            let seg = self.seg;
            let e = &mut self.bvs[bv].edges[i];
            e.is_bev = sel;
            e.seg = if sel { seg } else { 0 };
            e.is_rev = bm.e[bme].v2 == v;
            e.leftv = None;
            e.rightv = None;
            e.profile_index = 0;
        }
        for bme in bm.vert_edges(v) {
            etag_disable(bm, bme);
        }
        if n > 1 {
            let mut ccw_test_sum = 0;
            for i in 0..n {
                let es = &self.bvs[bv].edges;
                ccw_test_sum += bev_ccw_test(bm, es[i].e, es[(i + 1) % n].e, es[i].fnext);
            }
            if ccw_test_sum < 0 {
                let es = &mut self.bvs[bv].edges;
                for i in 0..n / 2 {
                    es.swap(i, n - i - 1);
                    let a = &mut es[i];
                    std::mem::swap(&mut a.fprev, &mut a.fnext);
                    let b = &mut es[n - i - 1];
                    std::mem::swap(&mut b.fprev, &mut b.fnext);
                }
                if n % 2 == 1 {
                    let a = &mut es[n / 2];
                    std::mem::swap(&mut a.fprev, &mut a.fnext);
                }
            }
        }
        let mut vert_axis = [0f32; 3];
        let vco = co(bm, v);
        if verts_only {
            if let (true, Some(d)) = (self.vertex_group != -1, &bm.vdata.dvert) {
                let w = d[v as usize].iter().find(|x| x.0 as i32 == self.vertex_group).map(|x| x.1).unwrap_or(0.0);
                self.bvs[bv].offset *= w;
            } else if self.use_weights {
                let w = match self.bweight_offset_vert {
                    None => 0.0,
                    Some(li) => cd_float(&bm.vdata, li, v),
                };
                self.bvs[bv].offset *= w;
            }
            if self.offset_type == AMT_WIDTH || self.offset_type == AMT_DEPTH {
                for i in 0..n {
                    let v2 = bm.edge_other_vert(self.bvs[bv].edges[i].e, v);
                    let edge_dir = normalize(sub(vco, co(bm, v2)));
                    vert_axis = add(vert_axis, edge_dir);
                }
            }
        }
        let bvoffset = self.bvs[bv].offset;
        for i in 0..n {
            let eh = Eh { bv, i };
            let (ls, rs);
            if self.e(eh).is_bev {
                let mut l;
                let mut r = 0.0f32;
                match self.offset_type {
                    AMT_WIDTH => {
                        let z = (2.0 * (self.edge_face_angle(bm, eh) / 2.0).sin()).abs();
                        l = if z < BEVEL_EPSILON { 0.01 * self.offset } else { self.offset / z };
                    }
                    AMT_DEPTH => {
                        let z = (self.edge_face_angle(bm, eh) / 2.0).cos().abs();
                        l = if z < BEVEL_EPSILON { 0.01 * self.offset } else { self.offset / z };
                    }
                    AMT_PERCENT => {
                        l = bm.edge_calc_length(self.e(self.eprev(eh)).e) * self.offset / 100.0;
                        r = bm.edge_calc_length(self.e(self.enext(eh)).e) * self.offset / 100.0;
                    }
                    AMT_ABSOLUTE => {
                        l = self.offset;
                        r = self.offset;
                    }
                    _ => {
                        l = self.offset;
                    }
                }
                if self.offset_type != AMT_PERCENT && self.offset_type != AMT_ABSOLUTE {
                    r = l;
                }
                if self.use_weights {
                    let w = match self.bweight_offset_edge {
                        None => 0.0,
                        Some(li) => cd_float(&bm.edata, li, self.e(eh).e),
                    };
                    l *= w;
                    r *= w;
                }
                ls = l;
                rs = r;
            } else if verts_only {
                let be = self.e(eh).e;
                let l = match self.offset_type {
                    AMT_WIDTH => {
                        let edge_dir = sub(vco, co(bm, bm.edge_other_vert(be, v)));
                        let z = (2.0 * angle_v3v3(vert_axis, edge_dir).sin()).abs();
                        if z < BEVEL_EPSILON {
                            0.01 * self.offset
                        } else {
                            self.offset / z
                        }
                    }
                    AMT_DEPTH => {
                        let edge_dir = sub(vco, co(bm, bm.edge_other_vert(be, v)));
                        let z = angle_v3v3(vert_axis, edge_dir).cos().abs();
                        if z < BEVEL_EPSILON {
                            0.01 * self.offset
                        } else {
                            self.offset / z
                        }
                    }
                    AMT_PERCENT => bm.edge_calc_length(be) * bvoffset / 100.0,
                    _ => bvoffset,
                };
                ls = l;
                rs = l;
            } else {
                ls = 0.0;
                rs = 0.0;
            }
            let (fp, fnx, be) = (self.e(eh).fprev, self.e(eh).fnext, self.e(eh).e);
            let is_seam = if fp != NIL && fnx != NIL { !contig_ldata_across_edge(bm, be, fp, fnx) } else { true };
            let e = self.em(eh);
            e.offset_l_spec = ls;
            e.offset_r_spec = rs;
            e.offset_l = ls;
            e.offset_r = rs;
            e.is_seam = is_seam;
        }
        if tot_wire != 0 {
            let w: Vec<u32> = bm.vert_edges(v).into_iter().filter(|&e| bm.edge_is_wire(e)).collect();
            self.bvs[bv].wire_edges = w;
        }
        Some(bv)
    }

    /// `bev_rebuild_polygon`: (rebuilt, new face).
    pub fn bev_rebuild_polygon(&mut self, bm: &mut BMesh, f: u32) -> (bool, u32) {
        let mut do_rebuild = false;
        let mut vv: Vec<u32> = Vec::new();
        let mut ee: Vec<u32> = Vec::new();
        let mut nv_bv_map: HashMap<u32, u32> = HashMap::new();
        for l in bm.face_loops(f) {
            let lv = bm.l[l].v;
            if bm.v[lv].hflag & TAG != 0 {
                let lprev = bm.l[l].prev;
                let bv = self.find_bevvert(lv).unwrap();
                let e = self.find_edge_half(bv, bm.l[l].e).unwrap();
                let bme = self.e(e).e;
                let eprev = self.find_edge_half(bv, bm.l[lprev].e).unwrap();
                let go_ccw = if self.eprev(e) == eprev {
                    if self.eprev(eprev) == e {
                        self.e(e).fnext != f
                    } else {
                        true
                    }
                } else if self.eprev(eprev) == e {
                    false
                } else {
                    self.count_ccw_edges_between(eprev, e) < self.count_ccw_edges_between(e, eprev)
                };
                let mut on_profile_start = false;
                let (mut vstart, vend);
                if go_ccw {
                    vstart = self.e(eprev).rightv.unwrap();
                    vend = self.e(e).leftv.unwrap();
                    if self.e(e).profile_index > 0 {
                        vstart = self.bnd[vstart].prev;
                        on_profile_start = true;
                    }
                } else {
                    vstart = self.e(eprev).leftv.unwrap();
                    vend = self.e(e).rightv.unwrap();
                    if self.e(eprev).profile_index > 0 {
                        vstart = self.bnd[vstart].next;
                        on_profile_start = true;
                    }
                }
                let mut v = vstart;
                if !on_profile_start {
                    let nvv = self.bnd[v].nv.v;
                    vv.push(nvv);
                    ee.push(bme);
                    nv_bv_map.entry(nvv).or_insert(lv);
                }
                let vmseg = self.bvs[bv].vmesh.seg;
                while v != vend {
                    if go_ccw {
                        let i = self.bnd[v].index;
                        let kstart = if on_profile_start {
                            on_profile_start = false;
                            self.e(e).profile_index
                        } else {
                            1
                        };
                        let kend = if self.e(eprev).rightv == Some(v) && self.e(eprev).profile_index > 0 { self.e(eprev).profile_index } else { vmseg };
                        for k in kstart..=kend {
                            let bmv = self.bvs[bv].vmesh.mv(i, 0, k).v;
                            if bmv != NIL {
                                vv.push(bmv);
                                ee.push(bme);
                                nv_bv_map.entry(bmv).or_insert(lv);
                            }
                        }
                        v = self.bnd[v].next;
                    } else {
                        let vp = self.bnd[v].prev;
                        let i = self.bnd[vp].index;
                        let kstart = if on_profile_start {
                            on_profile_start = false;
                            self.e(eprev).profile_index
                        } else {
                            vmseg - 1
                        };
                        let kend = if self.e(e).rightv == Some(vp) && self.e(e).profile_index > 0 { self.e(e).profile_index } else { 0 };
                        let mut k = kstart;
                        while k >= kend {
                            let bmv = self.bvs[bv].vmesh.mv(i, 0, k).v;
                            if bmv != NIL {
                                vv.push(bmv);
                                ee.push(bme);
                                nv_bv_map.entry(bmv).or_insert(lv);
                            }
                            k -= 1;
                        }
                        v = vp;
                    }
                }
                do_rebuild = true;
            } else {
                vv.push(lv);
                ee.push(bm.l[l].e);
                nv_bv_map.entry(lv).or_insert(lv);
            }
        }
        let mut f_new = NIL;
        if do_rebuild {
            let n = vv.len();
            f_new = self.bev_create_ngon(bm, &vv, None, f, None, NIL, Some(&nv_bv_map), -1, true);
            let mut bme_prev = ee[n - 1];
            for k in 0..n {
                let bme_new = bm.edge_exists(vv[k], vv[(k + 1) % n]);
                if ee[k] != bme_new {
                    bm.edge_attrs_copy(ee[k], bme_new);
                    if k < n - 1 && ee[k] == ee[k + 1] {
                        if bm.e[ee[k]].hflag & SEAM != 0 && bm.e[bme_prev].hflag & SEAM == 0 {
                            bm.e[bme_new].hflag &= !SEAM;
                        }
                        if bm.e[ee[k]].hflag & SMOOTH == 0 && bm.e[bme_prev].hflag & SMOOTH != 0 {
                            bm.e[bme_new].hflag |= SMOOTH;
                        }
                    } else {
                        bme_prev = ee[k];
                    }
                }
            }
            if f_new != NIL {
                self.record_face_kind(f_new, FKind::Recon);
                bm.f[f_new].hflag &= !TAG;
                for bme in bm.face_edges(f_new) {
                    let keep = bm.edge_faces(bme).iter().any(|&fo| bm.f[fo].hflag & TAG != 0);
                    if !keep {
                        Bev::disable_flag_out_edge(bm, bme);
                    }
                }
            }
        }
        (do_rebuild, f_new)
    }

    /// `bevel_rebuild_existing_polygons`.
    pub fn bevel_rebuild_existing_polygons(&mut self, bm: &mut BMesh, v: u32, rebuilt: &mut Vec<u32>, rebuilt_set: &mut std::collections::HashSet<u32>) {
        for f in bm.vert_faces(v) {
            if !rebuilt_set.contains(&f) {
                let (ok, _) = self.bev_rebuild_polygon(bm, f);
                if ok {
                    rebuilt_set.insert(f);
                    rebuilt.push(f);
                }
            }
        }
    }

    /// `bevel_reattach_wires`.
    pub fn bevel_reattach_wires(&mut self, bm: &mut BMesh, v: u32) {
        let bv = match self.find_bevvert(v) {
            Some(b) => b,
            None => return,
        };
        if self.bvs[bv].wirecount == 0 || self.bvs[bv].vmesh.boundstart.is_none() {
            return;
        }
        for i in 0..self.bvs[bv].wire_edges.len() {
            let e = self.bvs[bv].wire_edges[i];
            let mut vclosest = NIL;
            let mut dclosest = f32::MAX;
            let mut votherclosest = NIL;
            let vother = bm.edge_other_vert(e, v);
            let mut bvother = None;
            if bm.v[vother].hflag & TAG != 0 {
                match self.find_bevvert(vother) {
                    Some(b) if self.bvs[b].vmesh.boundstart.is_some() => bvother = Some(b),
                    _ => return,
                }
            }
            let bs = self.bvs[bv].vmesh.boundstart.unwrap();
            let mut bndv = bs;
            loop {
                if let Some(bo) = bvother {
                    let bso = self.bvs[bo].vmesh.boundstart.unwrap();
                    let mut bndvother = bso;
                    loop {
                        let d = len_sq_v3v3(self.bnd[bndvother].nv.co, self.bnd[bndv].nv.co);
                        if d < dclosest {
                            vclosest = self.bnd[bndv].nv.v;
                            votherclosest = self.bnd[bndvother].nv.v;
                            dclosest = d;
                        }
                        bndvother = self.bnd[bndvother].next;
                        if bndvother == bso {
                            break;
                        }
                    }
                } else {
                    let d = len_sq_v3v3(co(bm, vother), self.bnd[bndv].nv.co);
                    if d < dclosest {
                        vclosest = self.bnd[bndv].nv.v;
                        votherclosest = vother;
                        dclosest = d;
                    }
                }
                bndv = self.bnd[bndv].next;
                if bndv == bs {
                    break;
                }
            }
            if vclosest != NIL {
                bm.edge_create(vclosest, votherclosest, Some(e), true);
            }
        }
    }

    /// `bevvert_is_weld_cross`.
    pub fn bevvert_is_weld_cross(&self, bv: usize) -> bool {
        let b = &self.bvs[bv];
        b.edgecount == 4 && b.selcount == 2 && ((b.edges[0].is_bev && b.edges[2].is_bev) || (b.edges[1].is_bev && b.edges[3].is_bev))
    }
    /// `weld_cross_attrs_copy` (on the vmesh of `vmbv`).
    pub fn weld_cross_attrs_copy(&self, bm: &mut BMesh, bv: usize, vmbv: usize, vmindex: i32, e: Eh) {
        let mut bme_prev = NIL;
        let mut bme_next = NIL;
        for i in 0..4 {
            if (Eh { bv, i }) == e {
                bme_prev = self.bvs[bv].edges[(i + 3) % 4].e;
                bme_next = self.bvs[bv].edges[(i + 1) % 4].e;
                break;
            }
        }
        let disable_seam = (bm.e[bme_prev].hflag & SEAM != 0) != (bm.e[bme_next].hflag & SEAM != 0);
        let enable_smooth = (bm.e[bme_prev].hflag & SMOOTH != 0) != (bm.e[bme_next].hflag & SMOOTH != 0);
        let nseg = self.e(e).seg;
        let vm = &self.bvs[vmbv].vmesh;
        for i in 0..nseg {
            let bme = bm.edge_exists(vm.mv(vmindex, 0, i).v, vm.mv(vmindex, 0, i + 1).v);
            bm.edge_attrs_copy(bme_prev, bme);
            if disable_seam {
                bm.e[bme].hflag &= !SEAM;
            }
            if enable_smooth {
                bm.e[bme].hflag |= SMOOTH;
            }
        }
    }
}

/// `BM_ELEM_LONG_TAG`.
pub const LONG_TAG: u8 = 1 << 6;

impl Bev {
    /// `bevel_build_edge_polygons`.
    pub fn bevel_build_edge_polygons(&mut self, bm: &mut BMesh, bme: u32) {
        let mat_nr = self.mat_nr;
        if !bm.edge_is_manifold(bme) {
            return;
        }
        let (ev1, ev2) = bm.edge_verts(bme);
        let bv1 = self.find_bevvert(ev1).unwrap();
        let bv2 = self.find_bevvert(ev2).unwrap();
        let e1 = self.find_edge_half(bv1, bme).unwrap();
        let e2 = self.find_edge_half(bv2, bme).unwrap();
        let nseg = self.e(e1).seg;
        let bmv1 = self.bnd[self.e(e1).leftv.unwrap()].nv.v;
        let bmv4 = self.bnd[self.e(e1).rightv.unwrap()].nv.v;
        let bmv2 = self.bnd[self.e(e2).rightv.unwrap()].nv.v;
        let bmv3 = self.bnd[self.e(e2).leftv.unwrap()].nv.v;
        let f1 = self.e(e1).fprev;
        let f2 = self.e(e1).fnext;
        let faces = [f1, f1, f2, f2];
        let i1 = self.bnd[self.e(e1).leftv.unwrap()].index;
        let i2 = self.bnd[self.e(e2).leftv.unwrap()].index;
        let bvv1 = self.bvs[bv1].v;
        let bvv2 = self.bvs[bv2].v;
        let mut verts = [bmv1, bmv2, NIL, NIL];
        let mut map: HashMap<u32, u32> = HashMap::new();
        map.entry(verts[0]).or_insert(bvv1);
        map.entry(verts[1]).or_insert(bvv2);
        let odd = nseg % 2;
        let mid = nseg / 2;
        let mut f_choice = NIL;
        let mut center_adj_k = -1;
        let e1_seam = self.e(e1).is_seam;
        if odd != 0 && e1_seam {
            f_choice = self.choose_rep_face(bm, &[f1, f2]);
            if nseg > 1 {
                center_adj_k = if f_choice == f1 { mid + 2 } else { mid };
            }
        }
        for k in 1..=nseg {
            verts[3] = self.bvs[bv1].vmesh.mv(i1, 0, k).v;
            verts[2] = self.bvs[bv2].vmesh.mv(i2, 0, nseg - k).v;
            map.entry(verts[3]).or_insert(bvv1);
            map.entry(verts[2]).or_insert(bvv2);
            let r_f;
            if odd != 0 && k == mid + 1 {
                if e1_seam {
                    let edges = if f_choice == f1 { [NIL, NIL, bme, bme] } else { [bme, bme, NIL, NIL] };
                    r_f = self.bev_create_ngon(bm, &verts, None, f_choice, Some(&edges[..]), NIL, Some(&map), mat_nr, true);
                } else {
                    r_f = self.bev_create_ngon(bm, &verts, Some(&faces[..]), f_choice, None, NIL, Some(&map), mat_nr, true);
                }
            } else if odd != 0 && k == center_adj_k && e1_seam {
                let (edges, f_interp) = if k == mid { ([NIL, NIL, bme, bme], f1) } else { ([bme, bme, NIL, NIL], f2) };
                r_f = self.bev_create_ngon(bm, &verts, None, f_interp, Some(&edges[..]), NIL, Some(&map), mat_nr, true);
            } else if odd == 0 && k == mid {
                r_f = self.bev_create_ngon(bm, &verts, None, f1, Some(&[NIL, NIL, bme, bme][..]), NIL, Some(&map), mat_nr, true);
            } else if odd == 0 && k == mid + 1 {
                r_f = self.bev_create_ngon(bm, &verts, None, f2, Some(&[bme, bme, NIL, NIL][..]), NIL, Some(&map), mat_nr, true);
            } else {
                let f = if k <= mid { f1 } else { f2 };
                r_f = self.bev_create_ngon(bm, &verts, None, f, None, NIL, Some(&map), mat_nr, true);
            }
            self.record_face_kind(r_f, FKind::Edge);
            for l in bm.face_loops(r_f) {
                let lv = bm.l[l].v;
                if lv == verts[0] || lv == verts[2] {
                    bm.l[l].hflag |= LONG_TAG;
                }
            }
            verts[0] = verts[3];
            verts[1] = verts[2];
        }
        let bme1 = bm.edge_exists(bmv1, bmv2);
        let bme2 = bm.edge_exists(bmv3, bmv4);
        bm.edge_attrs_copy(bme, bme1);
        bm.edge_attrs_copy(bme, bme2);
        if self.bevvert_is_weld_cross(bv1) {
            self.weld_cross_attrs_copy(bm, bv1, bv1, i1, e1);
        }
        if self.bevvert_is_weld_cross(bv2) {
            self.weld_cross_attrs_copy(bm, bv2, bv2, i2, e2);
        }
    }
}

/// `MOD_WEIGHTEDNORMALS_FACEWEIGHT_CDLAYER_ID`.
pub const FACEWEIGHT_LAYER: &str = "__mod_weightednormals_faceweight";

impl Bev {
    /// `bevel_set_weighted_normal_face_strength`.
    pub fn bevel_set_weighted_normal_face_strength(&self, bm: &mut BMesh) {
        let mode = self.face_strength_mode;
        let role = Role::Attr(FACEWEIGHT_LAYER.to_string(), crate::topomesh::AttrType::Int);
        let li = match bm.pdata.find(&role) {
            Some(i) => i,
            None => {
                let cap = bm.f.capacity();
                let mut l = CdLayer::new(role.clone(), vec![0]);
                l.data = vec![0; cap];
                bm.pdata.layers.push(l);
                if !bm.meta.attr_order.iter().any(|x| x.0 == FACEWEIGHT_LAYER) {
                    bm.meta.attr_order.push((FACEWEIGHT_LAYER.to_string(), crate::topomesh::AttrDomain::Face));
                }
                bm.pdata.layers.len() - 1
            }
        };
        for f in bm.faces() {
            let (strength, set): (i32, bool) = match self.get_face_kind(f) {
                FKind::Vert => (-16384, mode >= FACE_STRENGTH_NEW),
                FKind::Edge => (0, mode >= FACE_STRENGTH_NEW),
                FKind::Recon => (16384, mode >= FACE_STRENGTH_AFFECTED),
                FKind::Orig => (16384, mode == FACE_STRENGTH_ALL),
                FKind::None => (0, false),
            };
            if set {
                bm.pdata.layers[li].set(f, &[strength as u32]);
            }
        }
    }

    /// `BM_mesh_bevel` (after the parameters are set). `limit_offset` is `clamp_overlap`.
    pub fn mesh_bevel(&mut self, bm: &mut BMesh) -> Result<(), String> {
        if self.offset <= 0.0 {
            return Ok(());
        }
        if self.vmesh_method == VMESH_CUTOFF {
            self.miter_outer = MITER_SHARP;
            self.miter_inner = MITER_SHARP;
        }
        if self.profile >= 0.950 {
            self.pro_super_r = PRO_SQUARE_R;
        } else if (((self.pro_super_r - PRO_CIRCLE_R).abs()) as f64) < 1e-4 {
            self.pro_super_r = PRO_CIRCLE_R;
        } else if (((self.pro_super_r - PRO_LINE_R).abs()) as f64) < 1e-4 {
            self.pro_super_r = PRO_LINE_R;
        } else if (self.pro_super_r as f64) < 1e-4 {
            self.pro_super_r = PRO_SQUARE_IN_R;
        }
        self.set_profile_spacing(false);
        if self.seg > 1 {
            self.pro_spacing.fullness = self.find_profile_fullness();
        }
        self.face_hash = Some(HashMap::new());
        self.math_layer_info_init(bm);
        self.uv_layers = (0..bm.ldata.layers.len()).filter(|&i| bm.ldata.layers[i].role.cd_type() == CdType::Float2).collect();
        self.uv_vert_maps = vec![UVVertMap::default(); self.uv_layers.len()];
        for v in bm.verts() {
            if bm.v[v].hflag & TAG != 0 {
                let bv = self.bevel_vert_construct(bm, v);
                if !self.limit_offset {
                    if let Some(bv) = bv {
                        self.build_boundary(bm, bv, true);
                        self.determine_uv_vert_connectivity(bm, v);
                    }
                }
            }
        }
        if self.limit_offset {
            self.bevel_limit_offset(bm);
            for v in bm.verts() {
                if bm.v[v].hflag & TAG != 0 {
                    if let Some(bv) = self.find_bevvert(v) {
                        self.build_boundary(bm, bv, true);
                        self.determine_uv_vert_connectivity(bm, v);
                    }
                }
            }
        }
        if self.offset_adjust {
            self.adjust_offsets(bm);
        }
        for v in bm.verts() {
            if bm.v[v].hflag & TAG != 0 {
                if let Some(bv) = self.find_bevvert(v) {
                    self.build_vmesh(bm, bv);
                }
            }
        }
        if self.affect_type != AFFECT_VERTICES {
            for e in bm.edges() {
                if bm.e.is_used(e) && bm.e[e].hflag & TAG != 0 {
                    self.bevel_build_edge_polygons(bm, e);
                }
            }
        }
        for v in bm.verts() {
            if bm.v[v].hflag & TAG != 0 {
                if let Some(bv) = self.find_bevvert(v) {
                    self.bevel_extend_edge_data(bm, bv);
                }
            }
        }
        let mut rebuilt = Vec::new();
        let mut rebuilt_set = std::collections::HashSet::new();
        for v in bm.verts() {
            if bm.v[v].hflag & TAG != 0 {
                self.bevel_rebuild_existing_polygons(bm, v, &mut rebuilt, &mut rebuilt_set);
                self.bevel_reattach_wires(bm, v);
            }
        }
        // `Set<BMFace *>` order is the pointer hash order in Blender; this uses insert order
        // (it changes only the order of the free list).
        for f in rebuilt {
            bm.face_kill(f);
        }
        for v in bm.verts() {
            if bm.v[v].hflag & TAG != 0 {
                self.uv_vert_map_pop(v);
                bm.vert_kill(v);
            }
        }
        self.bevel_merge_uvs(bm);
        if self.harden_normals {
            self.bevel_harden_normals(bm)?;
        }
        if self.face_strength_mode != FACE_STRENGTH_NONE {
            self.bevel_set_weighted_normal_face_strength(bm);
        }
        if bm.use_toolflags {
            for v in bm.verts() {
                if bm.vo_test(v, VERT_OUT) {
                    bm.v[v].hflag |= TAG;
                }
            }
            for e in bm.edges() {
                if bm.eo_test(e, EDGE_OUT) {
                    bm.e[e].hflag |= TAG;
                }
            }
        }
        for f in bm.faces() {
            if self.get_face_kind(f) != FKind::Edge {
                continue;
            }
            for l in bm.face_loops(f) {
                bm.l[l].hflag &= !LONG_TAG;
            }
        }
        Ok(())
    }

    /// `bevel_edges_sharp_boundary`.
    fn bevel_edges_sharp_boundary(&self, bm: &mut BMesh) {
        for f in bm.faces() {
            if bm.f[f].hflag & SMOOTH == 0 {
                continue;
            }
            if self.get_face_kind(f) != FKind::Recon {
                continue;
            }
            for l in bm.face_loops(f) {
                let lother = bm.l[l].radial_next;
                if lother != l {
                    let fk = self.get_face_kind(bm.l[lother].f);
                    if fk == FKind::Edge || fk == FKind::Vert {
                        let e = bm.l[l].e;
                        bm.e[e].hflag &= !SMOOTH;
                    }
                }
            }
        }
    }

    /// `bevel_harden_normals`. `BM_lnorspace_update` is done with the mesh code of the core
    /// (`TopoMesh::normals_calc_corners` with the fan spaces) on the same topology, with the BMesh
    /// face normals; the corner index is `BM_elem_index_get(l)` (face order).
    pub fn bevel_harden_normals(&mut self, bm: &mut BMesh) -> Result<(), String> {
        if self.offset == 0.0 || !self.harden_normals {
            return Ok(());
        }
        crate::bm::ops_a::normals_update(bm);
        let had_layer = bm.ldata.find(&Role::CustomNormal).is_some();
        if !had_layer {
            self.bevel_edges_sharp_boundary(bm);
            // `BM_data_layer_ensure_named(..., CD_PROP_INT16_2D, "custom_normal")`: zero data.
            let cap = bm.l.capacity();
            let mut layer = CdLayer::new(Role::CustomNormal, vec![0, 0]);
            layer.data = vec![0; cap * 2];
            bm.ldata.layers.push(layer);
        }
        let li = bm.ldata.find(&Role::CustomNormal).unwrap();
        // `BM_lnorspace_update` (no space array yet): `BM_lnorspacearr_store`, with the BMesh fan code.
        let (space_of_loop, spaces) = bm_lnorspace_store(bm, li);
        let kind =|b: &Bev, l: Option<u32>, bm: &BMesh| match l {
            Some(l) => b.get_face_kind(bm.l[l].f),
            None => FKind::None,
        };
        for f in bm.faces() {
            let fkind = self.get_face_kind(f);
            if fkind == FKind::Orig || fkind == FKind::Recon {
                continue;
            }
            for l in bm.face_loops(f) {
                let mut estep = bm.l[bm.l[l].prev].e;
                let lprev = bm.vert_step_fan_loop(l, &mut estep);
                estep = bm.l[l].e;
                let lnext = bm.vert_step_fan_loop(l, &mut estep);
                let fprevkind = kind(self, lprev, bm);
                let fnextkind = kind(self, lnext, bm);
                let fno = |x: u32| bm.f[bm.l[x].f].no;
                let long = |x: u32| bm.l[x].hflag & LONG_TAG != 0;
                let mut pnorm: Option<V3> = None;
                let mut summed = false;
                if fkind == FKind::Edge {
                    if fprevkind == FKind::Edge && long(l) {
                        pnorm = Some(add(bm.f[f].no, fno(lprev.unwrap())));
                        summed = true;
                    } else if fnextkind == FKind::Edge && long(lnext.unwrap()) {
                        pnorm = Some(add(bm.f[f].no, fno(lnext.unwrap())));
                        summed = true;
                    } else if fprevkind == FKind::Recon && long(l) {
                        pnorm = Some(fno(lprev.unwrap()));
                    } else if fnextkind == FKind::Recon && long(bm.l[l].prev) {
                        pnorm = Some(fno(lnext.unwrap()));
                    }
                } else if fkind == FKind::Vert {
                    if fprevkind == FKind::Vert && fnextkind == FKind::Vert {
                        pnorm = Some(bm.v[bm.l[l].v].no);
                    } else if fprevkind == FKind::Recon {
                        pnorm = Some(fno(lprev.unwrap()));
                    } else if fnextkind == FKind::Recon {
                        pnorm = Some(fno(lnext.unwrap()));
                    } else {
                        let lprevprev = lprev.and_then(|lp| {
                            let mut es = bm.l[bm.l[lp].prev].e;
                            bm.vert_step_fan_loop(lp, &mut es)
                        });
                        let lnextnext = lnext.and_then(|ln| {
                            let mut es = bm.l[ln].e;
                            bm.vert_step_fan_loop(ln, &mut es)
                        });
                        let fprevprevkind = kind(self, lprevprev, bm);
                        let fnextnextkind = kind(self, lnextnext, bm);
                        if fprevkind == FKind::Edge && fprevprevkind == FKind::Recon {
                            pnorm = Some(fno(lprevprev.unwrap()));
                        } else if fprevkind == FKind::Edge && fnextkind == FKind::Vert && fprevprevkind == FKind::Edge {
                            pnorm = Some(add(fno(lprev.unwrap()), fno(lprevprev.unwrap())));
                            summed = true;
                        } else if fnextkind == FKind::Edge && fprevkind == FKind::Vert && fnextnextkind == FKind::Edge {
                            pnorm = Some(add(fno(lnext.unwrap()), fno(lnextnext.unwrap())));
                            summed = true;
                        }
                    }
                }
                if let Some(mut n) = pnorm {
                    if summed {
                        n = normalize(n);
                    }
                    let si = space_of_loop[l as usize];
                    if si >= 0 {
                        let d = crate::topomesh::custom_normal_to_data(&spaces[si as usize], n);
                        bm.ldata.layers[li].set(l, &[d[0] as i32 as u32, d[1] as i32 as u32]);
                    }
                }
            }
        }
        Ok(())
    }
}

/// `LNOR_SPACE_TRIGO_THRESHOLD`.
const LNOR_SPACE_TRIGO_THRESHOLD: f32 = 1.0 - 1e-4;

use crate::topomesh::CornerNormalSpace;

/// `BKE_lnor_space_define` (`corner_fan_space_define`), with the BLI f32 arithmetic of
/// `mesh_normals.cc` (`math::normalize` divides by the length).
fn lnor_space_define(lnor: V3, vec_ref: V3, vec_other: V3, edge_vectors: &[V3]) -> CornerNormalSpace {
    let mnorm = crate::topomesh::math_normalize;
    let acos = crate::topomesh::safe_acos_approx;
    let mut sp = CornerNormalSpace::default();
    let pi2 = std::f32::consts::PI * 2.0;
    let dtp_ref = dot(vec_ref, lnor);
    let dtp_other = dot(vec_other, lnor);
    if dtp_ref.abs() >= LNOR_SPACE_TRIGO_THRESHOLD || dtp_other.abs() >= LNOR_SPACE_TRIGO_THRESHOLD {
        return sp;
    }
    sp.vec_lnor = lnor;
    if !edge_vectors.is_empty() {
        let mut alpha = 0f32;
        for v in edge_vectors {
            alpha += acos(dot(*v, lnor));
        }
        sp.ref_alpha = alpha / edge_vectors.len() as f32;
    } else {
        sp.ref_alpha = (acos(dot(vec_ref, lnor)) + acos(dot(vec_other, lnor))) / 2.0;
    }
    sp.vec_ref = mnorm(sub(vec_ref, mul(lnor, dtp_ref)));
    sp.vec_ortho = mnorm(cross(lnor, sp.vec_ref));
    let vec_other_proj = mnorm(sub(vec_other, mul(lnor, dtp_other)));
    let dtp = dot(sp.vec_ref, vec_other_proj);
    if dtp < LNOR_SPACE_TRIGO_THRESHOLD {
        let beta = acos(dtp);
        sp.ref_beta = if dot(sp.vec_ortho, vec_other_proj) < 0.0 { pi2 - beta } else { beta };
    } else {
        sp.ref_beta = pi2;
    }
    sp
}

/// `BM_loop_check_cyclic_smooth_fan`. `ltag` is the loop `BM_ELEM_TAG`.
fn loop_check_cyclic_smooth_fan(bm: &BMesh, l_curr: u32, ltag: &mut [bool]) -> bool {
    let mut lfan_pivot_next = l_curr;
    let mut e_next = bm.l[l_curr].e;
    ltag[l_curr as usize] = true;
    loop {
        match bm.vert_step_fan_loop(lfan_pivot_next, &mut e_next) {
            None => return false,
            Some(n) => {
                if bm.e[e_next].hflag & TAG == 0 {
                    return false;
                }
                if ltag[n as usize] {
                    return n == l_curr;
                }
                ltag[n as usize] = true;
                lfan_pivot_next = n;
            }
        }
    }
}

/// `BM_lnorspacearr_store` for a BMesh with a `custom_normal` loop layer (index `li`) and no space
/// array: `bm_mesh_loops_calc_normals` with `split_angle_cos = -1` and the custom normals.
/// - `bm_mesh_edges_sharp_tag`: each edge with faces gets `BM_ELEM_TAG` = smooth (manifold, same
///   winding, edge and both faces smooth). Wire edges keep their tag.
/// - `bm_mesh_loops_calc_normals_for_loop` on each loop in face order (the threaded path also
///   takes the loops of a vertex in index order): the fan spaces, the fan average of the custom
///   normal data when it is not all equal (`clnors_invalid`), and the vertex tag of each smooth fan.
/// Returns the space of each loop slot (-1: none) and the spaces.
pub(crate) fn bm_lnorspace_store(bm: &mut BMesh, li: usize) -> (Vec<i32>, Vec<CornerNormalSpace>) {
    for e in bm.edges() {
        let la = bm.e[e].l;
        if la == NIL {
            continue;
        }
        let lb = bm.l[la].radial_next;
        let smooth = bm.l[lb].radial_next == la
            && bm.l[la].v != bm.l[lb].v
            && bm.e[e].hflag & SMOOTH != 0
            && bm.f[bm.l[la].f].hflag & SMOOTH != 0
            && bm.f[bm.l[lb].f].hflag & SMOOTH != 0;
        if smooth {
            bm.e[e].hflag |= TAG;
        } else {
            bm.e[e].hflag &= !TAG;
        }
    }
    let cap = bm.l.capacity();
    let mut ltag = vec![false; cap];
    let mut space_of_loop = vec![-1i32; cap];
    let mut spaces: Vec<CornerNormalSpace> = Vec::new();
    let mut index = 0;
    for f in bm.faces() {
        for l in bm.face_loops(f) {
            bm.l[l].index = index;
            index += 1;
        }
    }
    let etag = |bm: &BMesh, e: u32| bm.e[e].hflag & TAG != 0;
    let co = |bm: &BMesh, v: u32| bm.v[v].co;
    let clnor = |bm: &BMesh, l: u32| {
        let d = bm.ldata.layers[li].get(l);
        [d[0] as i32 as i16, d[1] as i32 as i16]
    };
    for f in bm.faces() {
        for l_curr in bm.face_loops(f) {
            let e_curr = bm.l[l_curr].e;
            let e_prev = bm.l[bm.l[l_curr].prev].e;
            if etag(bm, e_curr) && (ltag[l_curr as usize] || !loop_check_cyclic_smooth_fan(bm, l_curr, &mut ltag)) {
                continue;
            }
            let v_pivot = bm.l[l_curr].v;
            let co_pivot = co(bm, v_pivot);
            if !etag(bm, e_curr) && !etag(bm, e_prev) {
                // Simple case: the face normal and a space of one loop.
                let no = bm.f[f].no;
                let vec_curr = normalize(sub(co(bm, bm.l[bm.l[l_curr].next].v), co_pivot));
                let vec_prev = normalize(sub(co(bm, bm.l[bm.l[l_curr].prev].v), co_pivot));
                spaces.push(lnor_space_define(no, vec_curr, vec_prev, &[]));
                space_of_loop[l_curr as usize] = spaces.len() as i32 - 1;
                continue;
            }
            // Fan around the vertex until the next sharp edge.
            let e_org = e_curr;
            let mut e_next = e_curr;
            let mut lfan_pivot = l_curr;
            let mut lnor: V3 = [0.0; 3];
            let mut clnors_avg = [0i32; 2];
            let mut clnor_ref = [0i16; 2];
            let mut clnors_count = 0i32;
            let mut clnors_invalid = false;
            let mut fan: Vec<u32> = Vec::new();
            let vec_org = normalize(sub(co(bm, bm.l[bm.l[lfan_pivot].next].v), co_pivot));
            let mut vec_curr = vec_org;
            let mut vec_next: V3;
            let mut edge_vectors: Vec<V3> = vec![vec_org];
            loop {
                let lfan_pivot_next = bm.vert_step_fan_loop(lfan_pivot, &mut e_next);
                if lfan_pivot_next.is_none() {
                    // The next edge is not manifold.
                    e_next = if bm.l[lfan_pivot].e == e_next { bm.l[bm.l[lfan_pivot].prev].e } else { bm.l[lfan_pivot].e };
                }
                let v_2 = bm.edge_other_vert(e_next, v_pivot);
                vec_next = normalize(sub(co(bm, v_2), co_pivot));
                let fac = crate::topomesh::safe_acos_approx(dot(vec_next, vec_curr));
                lnor = madd(lnor, bm.f[bm.l[lfan_pivot].f].no, fac);
                let c = clnor(bm, lfan_pivot);
                if clnors_count != 0 {
                    clnors_invalid |= clnor_ref != c;
                } else {
                    clnor_ref = c;
                }
                clnors_avg[0] += c[0] as i32;
                clnors_avg[1] += c[1] as i32;
                clnors_count += 1;
                fan.push(lfan_pivot);
                if e_next != e_org {
                    edge_vectors.push(vec_next);
                }
                if !etag(bm, e_next) || e_next == e_org {
                    break;
                }
                vec_curr = vec_next;
                lfan_pivot = lfan_pivot_next.unwrap();
            }
            let (mut lnor_n, lnor_len) = normalize_len(lnor);
            if lnor_len == 0.0 {
                // `r_lnos[lfan_pivot_index]`: the normal array of `BM_lnorspacearr_store` is zero here.
                lnor_n = [0.0; 3];
            }
            spaces.push(lnor_space_define(lnor_n, vec_org, vec_next, &edge_vectors));
            let si = spaces.len() as i32 - 1;
            if clnors_invalid {
                let avg = [(clnors_avg[0] / clnors_count) as i16, (clnors_avg[1] / clnors_count) as i16];
                for &l in &fan {
                    bm.ldata.layers[li].set(l, &[avg[0] as i32 as u32, avg[1] as i32 as u32]);
                }
            }
            for &l in &fan {
                space_of_loop[l as usize] = si;
            }
            bm.v[v_pivot].hflag |= TAG;
        }
    }
    (space_of_loop, spaces)
}
