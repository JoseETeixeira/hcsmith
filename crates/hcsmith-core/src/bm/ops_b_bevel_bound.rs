//! Bevel port, part 2: profiles, the boundary of each BevVert, seams and sharp edges
//! (`bmesh_bevel.cc` `get_profile_point` .. `build_boundary`).

use super::math::*;
use super::*;

/// `superellipse_co`.
pub fn superellipse_co(x: f64, r: f32, rbig: bool) -> f64 {
    let r = r as f64;
    if rbig {
        return (1.0 - x.powf(r)).powf(1.0 / r);
    }
    1.0 - (1.0 - (1.0 - x).powf(r)).powf(1.0 / r)
}

/// `snap_to_superellipsoid`.
#[allow(unused_assignments)] // the C order of assignments is kept
pub fn snap_to_superellipsoid(c: V3, super_r: f32, midline: bool) -> V3 {
    let r = super_r;
    if r == PRO_CIRCLE_R {
        return normalize(c);
    }
    let a = c[0].max(0.0);
    let b = c[1].max(0.0);
    let cc = c[2].max(0.0);
    let (mut x, mut y, mut z) = (a, b, cc);
    if r == PRO_SQUARE_R || r == PRO_SQUARE_IN_R {
        z = 0.0;
        x = x.min(1.0);
        y = y.min(1.0);
        if r == PRO_SQUARE_R {
            let dx = 1.0 - x;
            let dy = 1.0 - y;
            if dx < dy {
                x = 1.0;
                y = if midline { 1.0 } else { y };
            } else {
                y = 1.0;
                x = if midline { 1.0 } else { x };
            }
        } else if x < y {
            x = 0.0;
            y = if midline { 0.0 } else { y };
        } else {
            y = 0.0;
            x = if midline { 0.0 } else { x };
        }
    } else {
        let rinv = 1.0 / r;
        if a == 0.0 {
            if b == 0.0 {
                x = 0.0;
                y = 0.0;
                z = cc.powf(rinv);
            } else {
                x = 0.0;
                y = (1.0 / (1.0 + (cc / b).powf(r))).powf(rinv);
                z = cc * y / b;
            }
        } else {
            x = (1.0 / (1.0 + (b / a).powf(r) + (cc / a).powf(r))).powf(rinv);
            y = b * x / a;
            z = cc * x / a;
        }
    }
    [x, y, z]
}

/// `calculate_profile_segments`.
#[allow(clippy::too_many_arguments)]
fn calculate_profile_segments(pro: &Profile, map: &M4, use_map: bool, reversed: bool, ns: i32, xvals: &[f64], yvals: &[f64]) -> Vec<V3> {
    let mut out = Vec::with_capacity(ns as usize + 1);
    for k in 0..=ns {
        let c;
        if k == 0 {
            c = pro.start;
        } else if k == ns {
            c = pro.end;
        } else if use_map {
            let p = [
                if reversed { yvals[(ns - k) as usize] as f32 } else { xvals[k as usize] as f32 },
                if reversed { xvals[(ns - k) as usize] as f32 } else { yvals[k as usize] as f32 },
                0.0,
            ];
            c = mul_v3_m4v3(map, p);
        } else {
            c = interp(pro.start, pro.end, k as f32 / ns as f32);
        }
        if !is_zero(pro.proj_dir) {
            let co2 = add(c, pro.proj_dir);
            out.push(isect_line_plane_v3(c, co2, pro.plane_co, pro.plane_no).unwrap_or(c));
        } else {
            out.push(c);
        }
    }
    out
}

impl Bev {
    /// `get_profile_point`.
    pub fn get_profile_point(&self, pro: &Profile, i: i32, nseg: i32) -> V3 {
        if self.seg == 1 {
            if i == 0 {
                pro.start
            } else {
                pro.end
            }
        } else if nseg == self.seg {
            pro.prof_co[i as usize]
        } else {
            let ss = self.pro_spacing.seg_2 / nseg;
            pro.prof_co_2[(i * ss) as usize]
        }
    }

    /// `calculate_profile`.
    pub fn calculate_profile(&mut self, bndv: usize, reversed: bool, miter: bool) {
        if self.seg == 1 {
            return;
        }
        let need_2 = self.seg != self.pro_spacing.seg_2;
        let mut pro = std::mem::take(&mut self.bnd[bndv].profile);
        let (use_map, map) = if self.profile_type == PROFILE_SUPERELLIPSE && pro.super_r == PRO_LINE_R {
            (false, [[0f32; 4]; 4])
        } else {
            match make_unit_square_map(pro.start, pro.middle, pro.end) {
                Some(m) => (true, m),
                None => (false, [[0f32; 4]; 4]),
            }
        };
        if self.vmesh_method == VMESH_CUTOFF && use_map {
            let bottom = mul_v3_m4v3(&map, [0.0, 0.0, 0.0]);
            let top = mul_v3_m4v3(&map, [1.0, 1.0, 0.0]);
            pro.height = len_v3v3(bottom, top);
        }
        let ps = if miter { &self.pro_spacing_miter } else { &self.pro_spacing };
        pro.prof_co = calculate_profile_segments(&pro, &map, use_map, reversed, self.seg, &ps.xvals, &ps.yvals);
        if need_2 {
            pro.prof_co_2 = calculate_profile_segments(&pro, &map, use_map, reversed, self.pro_spacing.seg_2, &ps.xvals_2, &ps.yvals_2);
        } else {
            pro.prof_co_2 = pro.prof_co.clone();
        }
        self.bnd[bndv].profile = pro;
    }

    fn hasnot_seamsharp(&self, bm: &BMesh, e: Eh, flag: u8) -> bool {
        let hf = bm.e[self.e(e).e].hflag;
        (flag == SEAM && hf & SEAM == 0) || (flag == SMOOTH && hf & SMOOTH != 0)
    }
    /// `check_edge_data_seam_sharp_edges`.
    pub fn check_edge_data_seam_sharp_edges(&mut self, bm: &BMesh, bv: usize, flag: u8) {
        let mut e = Eh { bv, i: 0 };
        let mut efirst = e;
        while self.hasnot_seamsharp(bm, e, flag) {
            e = self.enext(e);
            if e == efirst {
                break;
            }
        }
        if self.hasnot_seamsharp(bm, e, flag) {
            return;
        }
        efirst = e;
        loop {
            let mut flag_count = 0;
            let mut ne = self.enext(e);
            while self.hasnot_seamsharp(bm, ne, flag) && ne != efirst {
                if self.e(ne).is_bev {
                    flag_count += 1;
                }
                ne = self.enext(ne);
            }
            if ne == e || (ne == efirst && self.hasnot_seamsharp(bm, efirst, flag)) {
                break;
            }
            let rv = self.e(e).rightv.unwrap();
            if flag == SEAM {
                self.bnd[rv].seam_len = flag_count;
            } else if flag == SMOOTH {
                self.bnd[rv].sharp_len = flag_count;
            }
            e = ne;
            if e == efirst {
                break;
            }
        }
    }
    /// `bevel_extend_edge_data_ex`.
    fn bevel_extend_edge_data_ex(&mut self, bm: &mut BMesh, bv: usize, flag: u8) {
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut bcur = bs;
        let mut start = bcur;
        loop {
            let extend_len = if flag == SEAM { self.bnd[bcur].seam_len } else { self.bnd[bcur].sharp_len };
            if extend_len != 0 {
                if self.bnd[bs].seam_len == 0 && start == bs {
                    start = bcur;
                }
                let idx_end = self.bnd[bcur].index + extend_len;
                let mut i = self.bnd[bcur].index;
                while i < idx_end {
                    let vm = &self.bvs[bv].vmesh;
                    let cnt = vm.count;
                    let mut v1 = vm.mv(i % cnt, 0, 0).v;
                    let set_flag = |bm: &mut BMesh, v1: u32, v2: u32| {
                        let mut e = bm.v[v1].e;
                        loop {
                            let (a, b) = bm.edge_verts(e);
                            if a == v2 || b == v2 {
                                break;
                            }
                            e = bm.disk_edge_next(e, v1);
                        }
                        if flag == SEAM {
                            bm.e[e].hflag |= SEAM;
                        } else {
                            bm.e[e].hflag &= !SMOOTH;
                        }
                    };
                    for k in 1..vm.seg {
                        let v2 = vm.mv(i % cnt, 0, k).v;
                        set_flag(bm, v1, v2);
                        v1 = v2;
                    }
                    let v3 = vm.mv((i + 1) % cnt, 0, 0).v;
                    set_flag(bm, v1, v3);
                    bcur = self.bnd[bcur].next;
                    i += 1;
                }
            } else {
                bcur = self.bnd[bcur].next;
            }
            if bcur == start {
                break;
            }
        }
    }
    /// `bevel_extend_edge_data`.
    pub fn bevel_extend_edge_data(&mut self, bm: &mut BMesh, bv: usize) {
        if self.bvs[bv].vmesh.mesh_kind == MeshKind::TriFan || self.bvs[bv].selcount < 2 {
            return;
        }
        self.bevel_extend_edge_data_ex(bm, bv, SEAM);
        self.bevel_extend_edge_data_ex(bm, bv, SMOOTH);
    }

    /// `set_bound_vert_seams`.
    pub fn set_bound_vert_seams(&mut self, bm: &BMesh, bv: usize, mark_seam: bool, mark_sharp: bool) {
        self.bvs[bv].any_seam = false;
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut v = bs;
        loop {
            let mut any = false;
            let mut e = self.bnd[v].efirst;
            while let Some(eh) = e {
                any |= self.e(eh).is_seam;
                if Some(eh) == self.bnd[v].elast {
                    break;
                }
                e = Some(self.enext(eh));
            }
            self.bnd[v].any_seam = any;
            self.bvs[bv].any_seam |= any;
            v = self.bnd[v].next;
            if v == bs {
                break;
            }
        }
        if mark_seam {
            self.check_edge_data_seam_sharp_edges(bm, bv, SEAM);
        }
        if mark_sharp {
            self.check_edge_data_seam_sharp_edges(bm, bv, SMOOTH);
        }
    }

    /// `eh_on_plane`.
    pub fn eh_on_plane(&self, bm: &BMesh, e: Eh) -> bool {
        let eh = self.e(e);
        if eh.fprev != NIL && eh.fnext != NIL {
            let d = dot(bm.f[eh.fprev].no, bm.f[eh.fnext].no);
            if (d + 1.0).abs() <= BEVEL_EPSILON_BIG || (d - 1.0).abs() <= BEVEL_EPSILON_BIG {
                return true;
            }
        }
        false
    }

    /// `calculate_vm_profiles` over the boundary that starts at `bs`.
    pub fn calculate_vm_profiles(&mut self, bm: &BMesh, bv: usize, bs: usize) {
        let mut bndv = bs;
        loop {
            if !self.bnd[bndv].profile.special_params {
                self.set_profile_params(bm, bv, bndv);
            }
            let mut miter_profile = false;
            let mut reverse_profile = false;
            if self.profile_type == PROFILE_CUSTOM {
                let b = &self.bnd[bndv];
                miter_profile = b.is_arc_start || b.is_patch_start;
                reverse_profile = !b.is_profile_start && !miter_profile;
            }
            self.calculate_profile(bndv, reverse_profile, miter_profile);
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
    }

    /// `build_boundary_vertex_only`.
    fn build_boundary_vertex_only(&mut self, bm: &BMesh, bv: usize, construct: bool) {
        let efirst = Eh { bv, i: 0 };
        let mut e = efirst;
        let bvv = self.bvs[bv].v;
        loop {
            let c = self.slide_dist(bm, e, bvv, self.e(e).offset_l);
            if construct {
                let v = self.add_bound_vert_bv(bv, c);
                self.bnd[v].efirst = Some(e);
                self.bnd[v].elast = Some(e);
                self.em(e).leftv = Some(v);
                self.em(e).rightv = Some(v);
            } else {
                let lv = self.e(e).leftv.unwrap();
                self.bnd[lv].nv.co = c;
            }
            e = self.enext(e);
            if e == efirst {
                break;
            }
        }
        if construct {
            self.set_bound_vert_seams(bm, bv, self.mark_seam, self.mark_sharp);
            if self.affect_vertices_odd() && !self.bvs[bv].any_seam && !contig_ldata_around_vert(bm, bvv) {
                self.bvs[bv].any_seam = true;
            }
            let vm = &mut self.bvs[bv].vmesh;
            if vm.count == 2 {
                vm.mesh_kind = MeshKind::None;
            } else if self.seg == 1 {
                vm.mesh_kind = MeshKind::Poly;
            } else {
                vm.mesh_kind = MeshKind::Adj;
            }
        }
    }
    pub fn affect_vertices_odd(&self) -> bool {
        self.affect_type == AFFECT_VERTICES && self.seg % 2 == 1
    }

    fn adjust_or_add(&mut self, bv: usize, construct: bool, existing: Option<usize>, c: V3) -> Option<usize> {
        if construct {
            Some(self.add_bound_vert_bv(bv, c))
        } else {
            self.bnd[existing.unwrap()].nv.co = c;
            None
        }
    }

    /// `build_boundary_terminal_edge`.
    fn build_boundary_terminal_edge(&mut self, bm: &BMesh, bv: usize, efirst: Eh, construct: bool) {
        let mut e = efirst;
        let bvv = self.bvs[bv].v;
        if self.bvs[bv].edgecount == 2 {
            let (fp, fnx) = (self.e(e).fprev, self.e(e).fnext);
            let no = if fp != NIL { Some(bm.f[fp].no) } else if fnx != NIL { Some(bm.f[fnx].no) } else { None };
            let c = self.offset_in_plane(bm, e, no, true);
            if let Some(b) = self.adjust_or_add(bv, construct, self.e(e).leftv, c) {
                self.bnd[b].efirst = Some(e);
                self.bnd[b].elast = Some(e);
                self.bnd[b].ebev = Some(e);
                self.em(e).leftv = Some(b);
            }
            let no = if fnx != NIL { Some(bm.f[fnx].no) } else if fp != NIL { Some(bm.f[fp].no) } else { None };
            let c = self.offset_in_plane(bm, e, no, false);
            if let Some(b) = self.adjust_or_add(bv, construct, self.e(e).rightv, c) {
                self.bnd[b].efirst = Some(e);
                self.bnd[b].elast = Some(e);
                self.em(e).rightv = Some(b);
            }
            let en = self.enext(e);
            let c = self.slide_dist(bm, en, bvv, self.e(e).offset_l);
            if let Some(b) = self.adjust_or_add(bv, construct, self.e(en).leftv, c) {
                self.bnd[b].efirst = Some(en);
                self.bnd[b].elast = Some(en);
                self.em(en).leftv = Some(b);
                self.em(en).rightv = Some(b);
                self.set_bound_vert_seams(bm, bv, self.mark_seam, self.mark_sharp);
            }
        } else {
            let leg_slide = self.offset_type == AMT_PERCENT || self.offset_type == AMT_ABSOLUTE;
            let ep = self.eprev(e);
            let c = if leg_slide {
                self.slide_dist(bm, ep, bvv, self.e(e).offset_l)
            } else {
                self.offset_meet(bm, ep, e, bvv, self.e(e).fprev, false, None)
            };
            if let Some(b) = self.adjust_or_add(bv, construct, self.e(e).leftv, c) {
                self.bnd[b].efirst = Some(ep);
                self.bnd[b].elast = Some(e);
                self.bnd[b].ebev = Some(e);
                self.em(e).leftv = Some(b);
                self.em(ep).leftv = Some(b);
                self.em(ep).rightv = Some(b);
            }
            e = self.enext(e);
            let ep = self.eprev(e);
            let c = if leg_slide {
                self.slide_dist(bm, e, bvv, self.e(ep).offset_r)
            } else {
                self.offset_meet(bm, ep, e, bvv, self.e(e).fprev, false, None)
            };
            if let Some(b) = self.adjust_or_add(bv, construct, self.e(e).leftv, c) {
                self.bnd[b].efirst = Some(ep);
                self.bnd[b].elast = Some(e);
                self.em(e).leftv = Some(b);
                self.em(e).rightv = Some(b);
                self.em(ep).rightv = Some(b);
            }
            let mut d = self.e(efirst).offset_l_spec;
            if self.profile_type == PROFILE_CUSTOM || self.profile < 0.25 {
                d *= 2.0f32.sqrt();
            }
            e = self.enext(e);
            while self.enext(e) != efirst {
                let c = self.slide_dist(bm, e, bvv, d);
                if let Some(b) = self.adjust_or_add(bv, construct, self.e(e).leftv, c) {
                    self.bnd[b].efirst = Some(e);
                    self.bnd[b].elast = Some(e);
                    self.em(e).leftv = Some(b);
                    self.em(e).rightv = Some(b);
                }
                e = self.enext(e);
            }
        }
        if self.bvs[bv].edgecount >= 3 {
            let bndv = self.bvs[bv].vmesh.boundstart.unwrap();
            self.set_profile_params(bm, bv, bndv);
            self.move_profile_plane(bndv, co(bm, bvv));
        }
        if construct {
            self.set_bound_vert_seams(bm, bv, self.mark_seam, self.mark_sharp);
            let count = self.bvs[bv].vmesh.count;
            let kind = if count == 2 && self.bvs[bv].edgecount == 3 {
                MeshKind::None
            } else if count == 3 {
                let mut use_tri_fan = true;
                if self.profile_type == PROFILE_CUSTOM {
                    let lv = self.e(efirst).leftv.unwrap();
                    let plane = plane_from_point_normal_v3(self.bnd[lv].profile.plane_co, self.bnd[lv].profile.plane_no);
                    let b = self.bnd[self.e(efirst).rightv.unwrap()].next;
                    if dist_squared_to_plane_v3(self.bnd[b].nv.co, &plane) < BEVEL_EPSILON_BIG {
                        use_tri_fan = false;
                    }
                }
                if use_tri_fan {
                    MeshKind::TriFan
                } else {
                    MeshKind::Poly
                }
            } else {
                MeshKind::Poly
            };
            self.bvs[bv].vmesh.mesh_kind = kind;
        }
    }

    /// `adjust_miter_coords`.
    fn adjust_miter_coords(&mut self, bm: &BMesh, bv: usize, emiter: Eh) {
        let bvv = self.bvs[bv].v;
        let v1 = self.e(emiter).rightv.unwrap();
        let v3 = if self.miter_outer == MITER_PATCH { self.bnd[self.bnd[v1].next].next } else { self.bnd[v1].next };
        let v1prev = self.bnd[v1].prev;
        let v3next = self.bnd[v3].next;
        let co2 = self.bnd[v1].nv.co;
        if self.bnd[v1].is_arc_start {
            self.bnd[v1].profile.middle = co2;
        }
        let vother = bm.edge_other_vert(self.e(emiter).e, bvv);
        let mut edge_dir = normalize(sub(co(bm, bvv), co(bm, vother)));
        let d = self.offset / (self.seg as f32 / 2.0);
        let mut line_p = madd(co2, edge_dir, d);
        let co1 = isect_line_plane_v3(co2, line_p, self.bnd[v1prev].nv.co, edge_dir).unwrap_or(line_p);
        self.bnd[v1].nv.co = co1;
        let emiter_other = self.bnd[v3].elast.unwrap();
        let vother = bm.edge_other_vert(self.e(emiter_other).e, bvv);
        edge_dir = normalize(sub(co(bm, bvv), co(bm, vother)));
        line_p = madd(co2, edge_dir, d);
        // Blender leaves `co3` unset when there is no intersection (it writes `co1`).
        let co3 = isect_line_plane_v3(co2, line_p, self.bnd[v3next].nv.co, edge_dir).unwrap_or(line_p);
        self.bnd[v3].nv.co = co3;
    }

    /// `adjust_miter_inner_coords`.
    fn adjust_miter_inner_coords(&mut self, bm: &BMesh, bv: usize, emiter: Option<Eh>) {
        let bvv = self.bvs[bv].v;
        let vstart = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut v = vstart;
        loop {
            if self.bnd[v].is_arc_start {
                let v3 = self.bnd[v].next;
                let e = self.bnd[v].efirst;
                if e != emiter {
                    let c = self.bnd[v].nv.co;
                    let vother = bm.edge_other_vert(self.e(e.unwrap()).e, bvv);
                    let edge_dir = normalize(sub(co(bm, vother), co(bm, bvv)));
                    self.bnd[v].nv.co = madd(c, edge_dir, self.spread);
                    let e3 = self.bnd[v3].elast.unwrap();
                    let vother = bm.edge_other_vert(self.e(e3).e, bvv);
                    let edge_dir = normalize(sub(co(bm, vother), co(bm, bvv)));
                    self.bnd[v3].nv.co = madd(c, edge_dir, self.spread);
                }
                v = self.bnd[v3].next;
            } else {
                v = self.bnd[v].next;
            }
            if v == vstart {
                break;
            }
        }
    }

    /// `build_boundary`.
    pub fn build_boundary(&mut self, bm: &BMesh, bv: usize, construct: bool) {
        if self.bvs[bv].edgecount <= 1 {
            return;
        }
        if self.affect_type == AFFECT_VERTICES {
            self.build_boundary_vertex_only(bm, bv, construct);
            return;
        }
        let efirst = self.next_bev(bv, None).unwrap();
        if self.bvs[bv].selcount == 1 {
            self.build_boundary_terminal_edge(bm, bv, efirst, construct);
            return;
        }
        let bvv = self.bvs[bv].v;
        let miter_outer = if self.bvs[bv].selcount >= 3 { self.miter_outer } else { MITER_SHARP };
        let miter_inner = self.miter_inner;
        let mut emiter: Option<Eh> = None;
        let mut e = efirst;
        loop {
            let mut eon = None;
            let mut in_plane = 0;
            let mut not_in_plane = 0;
            let mut enip = None;
            let mut eip = None;
            let mut e2 = self.enext(e);
            while !self.e(e2).is_bev {
                if self.eh_on_plane(bm, e2) {
                    in_plane += 1;
                    eip = Some(e2);
                } else {
                    not_in_plane += 1;
                    enip = Some(e2);
                }
                e2 = self.enext(e2);
            }
            let mut r = 1.0f32;
            let c;
            if in_plane == 0 && not_in_plane == 0 {
                c = self.offset_meet(bm, e, e2, bvv, self.e(e).fnext, false, None);
            } else if not_in_plane > 0 {
                if self.loop_slide && not_in_plane == 1 && self.good_offset_on_edge_between(bm, e, e2, enip.unwrap(), bvv) {
                    let (ok, m, sr) = self.offset_on_edge_between(bm, e, e2, enip.unwrap(), bvv);
                    c = m;
                    if ok {
                        eon = enip;
                    }
                    if let Some(s) = sr {
                        r = s;
                    }
                } else {
                    c = self.offset_meet(bm, e, e2, bvv, NIL, true, eip);
                }
            } else if self.loop_slide && in_plane == 1 && self.good_offset_on_edge_between(bm, e, e2, eip.unwrap(), bvv) {
                let (ok, m, sr) = self.offset_on_edge_between(bm, e, e2, eip.unwrap(), bvv);
                c = m;
                if ok {
                    eon = eip;
                }
                if let Some(s) = sr {
                    r = s;
                }
            } else {
                c = self.offset_meet(bm, e, e2, bvv, self.e(e).fnext, false, None);
            }
            let ang_kind = self.edges_angle_kind(bm, e, e2, bvv);
            let do_miter = (miter_outer != MITER_SHARP && emiter.is_none() && ang_kind == AngleKind::Larger)
                || (miter_inner != MITER_SHARP && ang_kind == AngleKind::Smaller);
            if construct {
                let v = self.add_bound_vert_bv(bv, c);
                self.bnd[v].efirst = Some(e);
                self.bnd[v].elast = Some(e2);
                self.bnd[v].ebev = Some(e2);
                self.bnd[v].eon = eon;
                if eon.is_some() {
                    self.bnd[v].sinratio = r;
                }
                self.em(e).rightv = Some(v);
                self.em(e2).leftv = Some(v);
                let mut e3 = self.enext(e);
                while e3 != e2 {
                    self.em(e3).leftv = Some(v);
                    self.em(e3).rightv = Some(v);
                    e3 = self.enext(e3);
                }
                if do_miter {
                    if ang_kind == AngleKind::Larger {
                        emiter = Some(e);
                    }
                    let v1 = v;
                    self.bnd[v1].ebev = None;
                    let patch = ang_kind == AngleKind::Larger && miter_outer == MITER_PATCH;
                    let v2 = if patch { Some(self.add_bound_vert_bv(bv, c)) } else { None };
                    let v3 = self.add_bound_vert_bv(bv, c);
                    self.bnd[v3].ebev = Some(e2);
                    self.bnd[v3].efirst = Some(e2);
                    self.bnd[v3].elast = Some(e2);
                    self.bnd[v3].eon = None;
                    self.em(e2).leftv = Some(v3);
                    if patch {
                        let v2 = v2.unwrap();
                        self.bnd[v1].is_patch_start = true;
                        self.bnd[v2].eon = self.bnd[v1].eon;
                        self.bnd[v2].sinratio = self.bnd[v1].sinratio;
                        self.bnd[v2].ebev = None;
                        self.bnd[v1].eon = None;
                        self.bnd[v1].sinratio = 1.0;
                        self.bnd[v1].elast = Some(e);
                        if self.enext(e) == e2 {
                            self.bnd[v2].efirst = None;
                            self.bnd[v2].elast = None;
                        } else {
                            self.bnd[v2].efirst = Some(self.enext(e));
                            let mut e3 = self.enext(e);
                            while e3 != e2 {
                                self.em(e3).leftv = Some(v2);
                                self.em(e3).rightv = Some(v2);
                                self.bnd[v2].elast = Some(e3);
                                e3 = self.enext(e3);
                            }
                        }
                    } else {
                        self.bnd[v1].is_arc_start = true;
                        self.bnd[v1].profile.middle = c;
                        if self.enext(e) == e2 {
                            self.bnd[v1].elast = self.bnd[v1].efirst;
                        } else {
                            let between = in_plane + not_in_plane;
                            let bet2 = between / 2;
                            let betodd = between % 2 == 1;
                            let mut i = 0;
                            let mut e3 = self.enext(e);
                            while e3 != e2 {
                                self.bnd[v1].elast = Some(e3);
                                let pi = if i < bet2 {
                                    0
                                } else if betodd && i == bet2 {
                                    self.seg / 2
                                } else {
                                    self.seg
                                };
                                self.em(e3).profile_index = pi;
                                i += 1;
                                e3 = self.enext(e3);
                            }
                        }
                    }
                }
            } else if do_miter {
                if ang_kind == AngleKind::Larger {
                    emiter = Some(e);
                }
                let v1 = self.e(e).rightv.unwrap();
                let (v2, v3) = if ang_kind == AngleKind::Larger && miter_outer == MITER_PATCH {
                    let v2 = self.bnd[v1].next;
                    (Some(v2), self.bnd[v2].next)
                } else {
                    (None, self.bnd[v1].next)
                };
                self.bnd[v1].nv.co = c;
                if let Some(v2) = v2 {
                    self.bnd[v2].nv.co = c;
                }
                self.bnd[v3].nv.co = c;
            } else {
                let rv = self.e(e).rightv.unwrap();
                self.bnd[rv].nv.co = c;
            }
            e = e2;
            if e == efirst {
                break;
            }
        }
        if miter_inner != MITER_SHARP {
            self.adjust_miter_inner_coords(bm, bv, emiter);
        }
        if let Some(em) = emiter {
            self.adjust_miter_coords(bm, bv, em);
        }
        if construct {
            self.set_bound_vert_seams(bm, bv, self.mark_seam, self.mark_sharp);
            let count = self.bvs[bv].vmesh.count;
            let kind = if count == 2 {
                MeshKind::None
            } else if self.e(efirst).seg == 1 {
                MeshKind::Poly
            } else if self.vmesh_method == VMESH_CUTOFF {
                MeshKind::Cutoff
            } else {
                MeshKind::Adj
            };
            self.bvs[bv].vmesh.mesh_kind = kind;
        }
    }
}

/// `EIG_linear_least_squares_solver`: solve `MᵀM x = Mᵀb` in double precision (Blender uses a
/// sparse LU of `MᵀM`; this is a dense LU with partial pivots).
pub fn least_squares(nrows: usize, ncols: usize, entries: &[(usize, usize, f64)], rhs: &[f64]) -> Option<Vec<f64>> {
    let mut m = vec![vec![0f64; ncols]; nrows];
    for &(r, c, v) in entries {
        m[r][c] += v;
    }
    let mut a = vec![vec![0f64; ncols]; ncols];
    let mut b = vec![0f64; ncols];
    for i in 0..ncols {
        for j in 0..ncols {
            let mut s = 0.0;
            for r in 0..nrows {
                s += m[r][i] * m[r][j];
            }
            a[i][j] = s;
        }
        let mut s = 0.0;
        for r in 0..nrows {
            s += m[r][i] * rhs[r];
        }
        b[i] = s;
    }
    let n = ncols;
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if a[i][k].abs() > a[p][k].abs() {
                p = i;
            }
        }
        if a[p][k] == 0.0 {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            if f != 0.0 {
                for j in k..n {
                    a[i][j] -= f * a[k][j];
                }
                b[i] -= f * b[k];
            }
        }
    }
    let mut x = vec![0f64; n];
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in k + 1..n {
            s -= a[k][j] * x[j];
        }
        x[k] = s / a[k][k];
    }
    Some(x)
}

impl Bev {
    fn chain_iter(&self, vstart: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut v = Some(vstart);
        while let Some(x) = v {
            out.push(x);
            v = self.bnd[x].adjchain;
            if v == Some(vstart) {
                break;
            }
        }
        out
    }

    /// `adjust_the_cycle_or_chain_fast` (only with FAST_ADJUST_CODE, which Blender does not define).
    #[allow(dead_code)]
    fn adjust_the_cycle_or_chain_fast(&mut self, vstart: usize, np: usize, iscycle: bool) -> bool {
        let chain = self.chain_iter(vstart);
        let mut g = vec![0f32; np];
        let mut g_prod = vec![0f32; np];
        let mut spec_sum = 0f32;
        for (i, &v) in chain.iter().enumerate() {
            g[i] = self.bnd[v].sinratio;
            if iscycle || self.bnd[v].adjchain.is_some() {
                spec_sum += self.e(self.bnd[v].efirst.unwrap()).offset_r;
            } else {
                spec_sum += self.e(self.bnd[v].elast.unwrap()).offset_l;
            }
        }
        let mut gprod = 1.0f32;
        let mut gprod_sum = 1.0f32;
        for i in (1..np).rev() {
            gprod *= g[i];
            g_prod[i] = gprod;
            gprod_sum += gprod;
        }
        g_prod[0] = 1.0;
        if iscycle {
            gprod *= g[0];
            if (gprod - 1.0).abs() > BEVEL_EPSILON {
                return false;
            }
        }
        if gprod_sum == 0.0 {
            return false;
        }
        let p = spec_sum / gprod_sum;
        for (i, &v) in chain.iter().enumerate() {
            if iscycle || self.bnd[v].adjchain.is_some() {
                let eright = self.bnd[v].efirst.unwrap();
                let eleft = self.bnd[v].elast.unwrap();
                self.em(eright).offset_r = g_prod[(i + 1) % np] * p;
                if iscycle || v != vstart {
                    self.em(eleft).offset_l = self.bnd[v].sinratio * self.e(eright).offset_r;
                }
            } else {
                let eleft = self.bnd[v].elast.unwrap();
                self.em(eleft).offset_l = p;
            }
        }
        true
    }

    /// `adjust_the_cycle_or_chain`.
    fn adjust_the_cycle_or_chain(&mut self, vstart: usize, iscycle: bool) {
        let chain = self.chain_iter(vstart);
        let np = chain.len();
        // Blender does not define FAST_ADJUST_CODE, so `adjust_the_cycle_or_chain_fast` is not called.
        let nrows = if iscycle { 3 * np } else { 3 * np - 3 };
        let mut ent: Vec<(usize, usize, f64)> = Vec::new();
        let mut rhs = vec![0f64; nrows];
        let weight = BEVEL_MATCH_SPEC_WEIGHT;
        for (i, &v) in chain.iter().enumerate() {
            if iscycle || i < np - 1 {
                let eright = self.bnd[v].efirst.unwrap();
                let adj = self.bnd[v].adjchain.unwrap();
                let enextleft = self.bnd[adj].elast.unwrap();
                ent.push((i, i, 1.0));
                if iscycle {
                    ent.push((if i > 0 { i - 1 } else { np - 1 }, i, -(self.bnd[v].sinratio as f64)));
                } else if i > 0 {
                    ent.push((i - 1, i, -(self.bnd[v].sinratio as f64)));
                }
                let mut row = if iscycle { np + 2 * i } else { np - 1 + 2 * i };
                ent.push((row, i, weight));
                rhs[row] += weight * self.e(eright).offset_r as f64;
                row += 1;
                ent.push((row, if i == np - 1 { 0 } else { i + 1 }, weight * self.bnd[adj].sinratio as f64));
                rhs[row] += weight * self.e(enextleft).offset_l as f64;
            } else {
                ent.push((i - 1, i, -1.0));
            }
        }
        let x = match least_squares(nrows, np, &ent, &rhs) {
            Some(x) => x,
            None => vec![0.0; np],
        };
        for (i, &v) in chain.iter().enumerate() {
            let val = x[i];
            if iscycle || i < np - 1 {
                let eright = self.bnd[v].efirst.unwrap();
                let eleft = self.bnd[v].elast.unwrap();
                self.em(eright).offset_r = val as f32;
                if iscycle || v != vstart {
                    self.em(eleft).offset_l = (self.bnd[v].sinratio as f64 * val) as f32;
                }
            } else {
                let eleft = self.bnd[v].elast.unwrap();
                self.em(eleft).offset_l = val as f32;
            }
        }
    }

    /// `adjust_offsets`.
    pub fn adjust_offsets(&mut self, bm: &BMesh) {
        for bmv in bm.verts() {
            if bm.v[bmv].hflag & TAG == 0 {
                continue;
            }
            let bv = match self.find_bevvert(bmv) {
                Some(b) => b,
                None => continue,
            };
            let bs = self.bvs[bv].vmesh.boundstart.unwrap();
            let mut vanchor = bs;
            loop {
                if !(self.bnd[vanchor].visited || self.bnd[vanchor].eon.is_none()) {
                    let mut v = vanchor;
                    let mut vchainstart = vanchor;
                    let mut vchainend = vanchor;
                    let mut iscycle = false;
                    let mut chainlen = 1;
                    while self.bnd[v].eon.is_some() && !self.bnd[v].visited && !iscycle {
                        self.bnd[v].visited = true;
                        let ef = match self.bnd[v].efirst {
                            Some(e) => e,
                            None => break,
                        };
                        let enext = match self.find_other_end_edge_half(bm, ef) {
                            Some((e, _)) => e,
                            None => break,
                        };
                        let vnext = self.e(enext).leftv.unwrap();
                        self.bnd[v].adjchain = Some(vnext);
                        vchainend = vnext;
                        chainlen += 1;
                        if self.bnd[vnext].visited {
                            if vnext != vchainstart {
                                break;
                            }
                            self.adjust_the_cycle_or_chain(vchainstart, true);
                            iscycle = true;
                        }
                        v = vnext;
                    }
                    if !iscycle {
                        self.bnd[v].adjchain = None;
                        v = vchainstart;
                        loop {
                            self.bnd[v].visited = true;
                            let el = match self.bnd[v].elast {
                                Some(e) => e,
                                None => break,
                            };
                            let enext = match self.find_other_end_edge_half(bm, el) {
                                Some((e, _)) => e,
                                None => break,
                            };
                            let vnext = self.e(enext).rightv.unwrap();
                            self.bnd[vnext].adjchain = Some(v);
                            chainlen += 1;
                            vchainstart = vnext;
                            v = vnext;
                            if !(!self.bnd[v].visited && self.bnd[v].eon.is_some()) {
                                break;
                            }
                        }
                        if chainlen >= 3 && self.bnd[vchainstart].eon.is_none() && self.bnd[vchainend].eon.is_none() {
                            self.adjust_the_cycle_or_chain(vchainstart, false);
                        }
                    }
                }
                vanchor = self.bnd[vanchor].next;
                if vanchor == bs {
                    break;
                }
            }
        }
        for bmv in bm.verts() {
            if bm.v[bmv].hflag & TAG != 0 {
                if let Some(bv) = self.find_bevvert(bmv) {
                    self.build_boundary(bm, bv, false);
                }
            }
        }
    }
}

const M_SQRT2: f64 = std::f64::consts::SQRT_2;

/// `find_superellipse_chord_endpoint`.
fn find_superellipse_chord_endpoint(x0: f64, dtarget: f64, r: f32, rbig: bool) -> f64 {
    let y0 = superellipse_co(x0, r, rbig);
    let tol = 1e-13;
    let maxiter = 10;
    let mut xmin = (x0 + M_SQRT2 / 2.0 * dtarget).min(1.0);
    let mut xmax = (x0 + dtarget).min(1.0);
    let ymin = superellipse_co(xmin, r, rbig);
    let ymax = superellipse_co(xmax, r, rbig);
    let mut dmaxerr = ((xmax - x0).powi(2) + (ymax - y0).powi(2)).sqrt() - dtarget;
    let mut dminerr = ((xmin - x0).powi(2) + (ymin - y0).powi(2)).sqrt() - dtarget;
    let mut xnew = xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr);
    let mut lastupdated_upper = true;
    for _ in 0..maxiter {
        let ynew = superellipse_co(xnew, r, rbig);
        let dnewerr = ((xnew - x0).powi(2) + (ynew - y0).powi(2)).sqrt() - dtarget;
        if dnewerr.abs() < tol {
            break;
        }
        if dnewerr < 0.0 {
            xmin = xnew;
            dminerr = dnewerr;
            if !lastupdated_upper {
                xnew = (dmaxerr / 2.0 * xmin - dminerr * xmax) / (dmaxerr / 2.0 - dminerr);
            } else {
                xnew = xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr);
            }
            lastupdated_upper = false;
        } else {
            xmax = xnew;
            dmaxerr = dnewerr;
            if lastupdated_upper {
                xnew = (dmaxerr * xmin - dminerr / 2.0 * xmax) / (dmaxerr - dminerr / 2.0);
            } else {
                xnew = xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr);
            }
            lastupdated_upper = true;
        }
    }
    xnew
}

/// `find_even_superellipse_chords_general`.
fn find_even_superellipse_chords_general(seg: i32, r: f32, xvals: &mut [f64], yvals: &mut [f64]) {
    let smoothitermax = 10;
    let error_tol = 1e-7;
    let imax = ((seg + 1) / 2 - 1) as usize;
    let seg_odd = seg % 2 == 1;
    let (rbig, mx) = if r > 1.0 { (true, 0.5f64.powf(1.0 / r as f64)) } else { (false, 1.0 - 0.5f64.powf(1.0 / r as f64)) };
    for i in 0..=imax {
        xvals[i] = i as f64 * mx / seg as f64 * 2.0;
        yvals[i] = superellipse_co(xvals[i], r, rbig);
    }
    yvals[0] = 1.0;
    for _ in 0..smoothitermax {
        let mut sum = 0.0;
        let mut dmin = 2.0f64;
        let mut dmax = 0.0f64;
        for i in 0..imax {
            let d = ((xvals[i + 1] - xvals[i]).powi(2) + (yvals[i + 1] - yvals[i]).powi(2)).sqrt();
            sum += d;
            dmax = d.max(dmax);
            dmin = d.min(dmin);
        }
        let davg;
        if seg_odd {
            sum += M_SQRT2 / 2.0 * (yvals[imax] - xvals[imax]);
            davg = sum / (imax as f64 + 0.5);
        } else {
            sum += ((xvals[imax] - mx).powi(2) + (yvals[imax] - mx).powi(2)).sqrt();
            davg = sum / (imax as f64 + 1.0);
        }
        let mut precision_reached = true;
        if dmax - davg > error_tol {
            precision_reached = false;
        }
        if dmin - davg < error_tol {
            precision_reached = false;
        }
        if precision_reached {
            break;
        }
        for i in 1..=imax {
            xvals[i] = find_superellipse_chord_endpoint(xvals[i - 1], davg, r, rbig);
            yvals[i] = superellipse_co(xvals[i], r, rbig);
        }
    }
    if !seg_odd {
        xvals[imax + 1] = mx;
        yvals[imax + 1] = mx;
    }
    let s = seg as usize;
    for i in imax + 1..=s {
        yvals[i] = xvals[s - i];
        xvals[i] = yvals[s - i];
    }
    if !rbig {
        for i in 0..=s {
            let temp = xvals[i];
            xvals[i] = 1.0 - yvals[i];
            yvals[i] = 1.0 - temp;
        }
    }
}

/// `find_even_superellipse_chords`.
pub fn find_even_superellipse_chords(n: i32, r: f32, xvals: &mut [f64], yvals: &mut [f64]) {
    let seg_odd = n % 2 == 1;
    let n2 = (n / 2) as usize;
    let nu = n as usize;
    if r == PRO_LINE_R {
        for i in 0..=nu {
            xvals[i] = i as f64 / n as f64;
            yvals[i] = 1.0 - i as f64 / n as f64;
        }
        return;
    }
    if r == PRO_CIRCLE_R {
        let temp = std::f64::consts::FRAC_PI_2 / n as f64;
        for i in 0..=nu {
            xvals[i] = (i as f64 * temp).sin();
            yvals[i] = (i as f64 * temp).cos();
        }
        return;
    }
    if r == PRO_SQUARE_IN_R {
        let temp = if seg_odd { 1.0 / (n2 as f64 + M_SQRT2 / 2.0) } else { 0.0 };
        for i in 0..=n2 {
            xvals[i] = 0.0;
            yvals[i] = if seg_odd { 1.0 - i as f64 * temp } else { 1.0 - i as f64 / n2 as f64 };
            xvals[nu - i] = yvals[i];
            yvals[nu - i] = xvals[i];
        }
        return;
    }
    if r == PRO_SQUARE_R {
        let temp = if seg_odd { 1.0 / (n2 as f64 + M_SQRT2 / 2.0) } else { 0.0 };
        for i in 0..=n2 {
            xvals[i] = if seg_odd { i as f64 * temp } else { i as f64 / n2 as f64 };
            yvals[i] = 1.0;
            xvals[nu - i] = yvals[i];
            yvals[nu - i] = xvals[i];
        }
        return;
    }
    find_even_superellipse_chords_general(n, r, xvals, yvals);
}

impl Bev {
    /// `find_profile_fullness` (superellipse profiles).
    pub fn find_profile_fullness(&self) -> f32 {
        let nseg = self.seg;
        const CF: [f32; 11] = [0.0, 0.559, 0.642, 0.551, 0.646, 0.624, 0.646, 0.619, 0.647, 0.639, 0.647];
        if self.pro_super_r == PRO_LINE_R {
            0.0
        } else if self.pro_super_r == PRO_CIRCLE_R && nseg > 0 && nseg <= 11 {
            CF[(nseg - 1) as usize]
        } else if nseg % 2 == 0 {
            2.4506 * self.profile - 0.00000300 * nseg as f32 - 0.6266
        } else {
            2.3635 * self.profile + 0.000152 * nseg as f32 - 0.6060
        }
    }

    /// `set_profile_spacing` (superellipse; `miter` selects `pro_spacing_miter`).
    pub fn set_profile_spacing(&mut self, miter: bool) {
        let seg = self.seg;
        if seg <= 1 {
            let ps = if miter { &mut self.pro_spacing_miter } else { &mut self.pro_spacing };
            ps.xvals.clear();
            ps.yvals.clear();
            ps.xvals_2.clear();
            ps.yvals_2.clear();
            ps.seg_2 = 0;
            return;
        }
        let seg_2 = power_of_2_max_i(seg).max(4);
        self.pro_spacing.seg_2 = seg_2;
        let r = self.pro_super_r;
        let ps = if miter { &mut self.pro_spacing_miter } else { &mut self.pro_spacing };
        if seg_2 != seg {
            ps.xvals_2 = vec![0.0; seg_2 as usize + 1];
            ps.yvals_2 = vec![0.0; seg_2 as usize + 1];
            find_even_superellipse_chords(seg_2, r, &mut ps.xvals_2, &mut ps.yvals_2);
        }
        ps.xvals = vec![0.0; seg as usize + 1];
        ps.yvals = vec![0.0; seg as usize + 1];
        find_even_superellipse_chords(seg, r, &mut ps.xvals, &mut ps.yvals);
    }
}

impl Bev {
    /// `geometry_collide_offset`.
    fn geometry_collide_offset(&self, bm: &BMesh, eb: Eh) -> f32 {
        let no_collide_offset = (self.offset as f64 + 1e6) as f32;
        let mut limit = no_collide_offset;
        if self.offset == 0.0 {
            return no_collide_offset;
        }
        let mut kb = self.e(eb).offset_l_spec;
        let ea = self.enext(eb);
        let ka = self.e(ea).offset_r_spec;
        let (ebv1, ebv2) = bm.edge_verts(self.e(eb).e);
        let (vb, mut vc) = if self.e(eb).is_rev { (ebv2, ebv1) } else { (ebv1, ebv2) };
        let (eav1, eav2) = bm.edge_verts(self.e(ea).e);
        let va = if self.e(ea).is_rev { eav1 } else { eav2 };
        let other = self.find_other_end_edge_half(bm, eb);
        if self.offset_type == AMT_PERCENT || self.offset_type == AMT_ABSOLUTE {
            if let Some((ebother, _)) = other {
                if self.e(ea).is_bev && self.e(self.eprev(ebother)).is_bev {
                    if self.offset_type == AMT_PERCENT {
                        return 50.0;
                    }
                    let blen = bm.edge_calc_length(self.e(eb).e);
                    return if self.offset > blen / 2.0 { blen / 2.0 } else { blen };
                }
            }
            return no_collide_offset;
        }
        let (ec, vd, kc);
        if let Some((ebother, bvc)) = other {
            let e = self.eprev(ebother);
            ec = Some(e);
            vc = self.bvs[bvc].v;
            kc = self.e(e).offset_l_spec;
            let (a, b) = bm.edge_verts(self.e(e).e);
            vd = if self.e(e).is_rev { a } else { b };
        } else {
            kc = 0.0;
            ec = None;
            let fnx = self.e(eb).fnext;
            if fnx == NIL {
                return no_collide_offset;
            }
            let lb = face_edge_share_loop(bm, fnx, self.e(eb).e);
            if lb == NIL {
                return no_collide_offset;
            }
            if bm.l[bm.l[lb].next].v == vc {
                vd = bm.l[bm.l[bm.l[lb].next].next].v;
            } else if bm.l[lb].v == vc {
                vd = bm.l[bm.l[lb].prev].v;
            } else {
                return no_collide_offset;
            }
        }
        if self.e(ea).e == self.e(eb).e || ec.map(|x| self.e(x).e == self.e(eb).e).unwrap_or(false) {
            return no_collide_offset;
        }
        let th1 = angle_v3v3v3(co(bm, va), co(bm, vb), co(bm, vc));
        let th2 = angle_v3v3v3(co(bm, vb), co(bm, vc), co(bm, vd));
        let (sin1, sin2, cos1, cos2) = (th1.sin(), th2.sin(), th1.cos(), th2.cos());
        let mut opb = safe_divide(ka + cos1 * kb, sin1) + safe_divide(kc + cos2 * kb, sin2);
        if opb > BEVEL_EPSILON {
            opb = self.offset * (len_v3v3(co(bm, vb), co(bm, vc)) / opb);
            if opb > BEVEL_EPSILON {
                limit = opb;
            }
        }
        let pi = std::f32::consts::PI;
        if kb > f32::EPSILON && (ka == 0.0 || kc == 0.0) {
            kb = self.offset / kb;
            let fnx = self.e(eb).fnext;
            if ka == 0.0 {
                let mut la = if fnx == NIL { NIL } else { face_edge_share_loop(bm, fnx, self.e(ea).e) };
                if la != NIL {
                    let mut a_side_slide = 0f32;
                    let mut exterior_angle = 0f32;
                    let mut first = true;
                    while exterior_angle < 0.0001 {
                        if first {
                            exterior_angle = pi - th1;
                            first = false;
                        } else {
                            la = bm.l[la].prev;
                            let n1 = bm.l[la].next;
                            let n2 = bm.l[n1].next;
                            exterior_angle += pi - angle_v3v3v3(co(bm, bm.l[la].v), co(bm, bm.l[n1].v), co(bm, bm.l[n2].v));
                        }
                        a_side_slide += bm.edge_calc_length(bm.l[la].e) * exterior_angle.sin();
                    }
                    limit = (a_side_slide * kb).min(limit);
                }
            }
            if kc == 0.0 {
                let mut lc = if fnx == NIL { NIL } else { face_edge_share_loop(bm, fnx, self.e(eb).e) };
                if lc != NIL {
                    lc = bm.l[lc].next;
                    let mut c_side_slide = 0f32;
                    let mut exterior_angle = 0f32;
                    let mut first = true;
                    while exterior_angle < 0.0001 {
                        if first {
                            exterior_angle = pi - th2;
                            first = false;
                        } else {
                            lc = bm.l[lc].next;
                            let p = bm.l[lc].prev;
                            let n = bm.l[lc].next;
                            exterior_angle += pi - angle_v3v3v3(co(bm, bm.l[p].v), co(bm, bm.l[lc].v), co(bm, bm.l[n].v));
                        }
                        c_side_slide += bm.edge_calc_length(bm.l[lc].e) * exterior_angle.sin();
                    }
                    limit = (c_side_slide * kb).min(limit);
                }
            }
        }
        limit
    }

    /// `vertex_collide_offset`.
    fn vertex_collide_offset(&self, bm: &BMesh, ea: Eh) -> f32 {
        let no_collide_offset = (self.offset as f64 + 1e6) as f32;
        if self.offset == 0.0 {
            return no_collide_offset;
        }
        let ka = self.e(ea).offset_l_spec / self.offset;
        let kb = match self.find_other_end_edge_half(bm, ea) {
            Some((eb, _)) => self.e(eb).offset_l_spec / self.offset,
            None => 0.0,
        };
        let kab = ka + kb;
        let la = bm.edge_calc_length(self.e(ea).e);
        if kab <= 0.0 {
            return no_collide_offset;
        }
        la / kab
    }

    /// `bevel_limit_offset`.
    pub fn bevel_limit_offset(&mut self, bm: &BMesh) {
        let mut limited_offset = self.offset;
        let tagged: Vec<usize> = bm.verts().into_iter().filter(|&v| bm.v[v].hflag & TAG != 0).filter_map(|v| self.find_bevvert(v)).collect();
        for &bv in &tagged {
            for i in 0..self.bvs[bv].edges.len() {
                let c = if self.affect_type == AFFECT_VERTICES {
                    self.vertex_collide_offset(bm, Eh { bv, i })
                } else {
                    self.geometry_collide_offset(bm, Eh { bv, i })
                };
                limited_offset = c.min(limited_offset);
            }
        }
        if limited_offset < self.offset {
            let f = limited_offset / self.offset;
            for &bv in &tagged {
                for e in self.bvs[bv].edges.iter_mut() {
                    e.offset_l_spec *= f;
                    e.offset_r_spec *= f;
                    e.offset_l *= f;
                    e.offset_r *= f;
                }
            }
            self.offset = limited_offset;
        }
    }
}
