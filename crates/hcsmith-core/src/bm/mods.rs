//! Ports of the Blender 5.2 BMesh functions that join, split and collapse elements
//! (`bmesh_core.cc`, `bmesh_mods.cc`, `bmesh_structure.cc`, `bmesh_interp.cc`,
//! `bmesh_construct.cc`, `bmesh_query.cc`). The functions keep the Blender order of the slots
//! that they free and take.

use super::mesh::*;

impl BMesh {
    // ------------------------------------------------------------------ queries

    /// `BM_vert_is_edge_pair`.
    pub fn vert_is_edge_pair(&self, v: u32) -> bool {
        let e = self.v[v].e;
        if e != NIL {
            let o = self.disk_edge_next(e, v);
            return o != e && self.disk_edge_next(o, v) == e;
        }
        false
    }
    /// `BM_vert_edge_pair`.
    pub fn vert_edge_pair(&self, v: u32) -> Option<(u32, u32)> {
        let a = self.v[v].e;
        if a != NIL {
            let b = self.disk_edge_next(a, v);
            if b != a && self.disk_edge_next(b, v) == a {
                return Some((a, b));
            }
        }
        None
    }
    /// `BM_edge_loop_pair`.
    pub fn edge_loop_pair(&self, e: u32) -> Option<(u32, u32)> {
        let la = self.e[e].l;
        if la == NIL {
            return None;
        }
        let lb = self.l[la].radial_next;
        if la != lb && self.l[lb].radial_next == la {
            Some((la, lb))
        } else {
            None
        }
    }
    /// `BM_edge_face_pair`.
    pub fn edge_face_pair(&self, e: u32) -> Option<(u32, u32)> {
        self.edge_loop_pair(e).map(|(a, b)| (self.l[a].f, self.l[b].f))
    }
    /// The loops of the face of `l`, from `l` in `next` order.
    pub fn face_loops_from(&self, l: u32) -> Vec<u32> {
        let mut out = vec![l];
        let mut it = self.l[l].next;
        while it != l {
            out.push(it);
            it = self.l[it].next;
        }
        out
    }
    /// `BM_loop_other_edge_loop`.
    pub fn loop_other_edge_loop(&self, l: u32, v: u32) -> u32 {
        if self.l[l].v == v {
            self.l[l].prev
        } else {
            self.l[l].next
        }
    }
    /// `bmesh_disk_count_at_most`.
    pub fn disk_count_at_most(&self, v: u32, max: usize) -> usize {
        let mut n = 0;
        let first = self.v[v].e;
        if first != NIL {
            let mut e = first;
            loop {
                n += 1;
                if n == max {
                    break;
                }
                e = self.disk_edge_next(e, v);
                if e == first {
                    break;
                }
            }
        }
        n
    }
    /// `BM_edge_face_count_at_most`.
    pub fn edge_face_count_at_most(&self, e: u32, max: usize) -> usize {
        let mut n = 0;
        let first = self.e[e].l;
        if first != NIL {
            let mut l = first;
            loop {
                n += 1;
                if n == max {
                    break;
                }
                l = self.l[l].radial_next;
                if l == first {
                    break;
                }
            }
        }
        n
    }
    /// `BM_edge_in_face`.
    pub fn edge_in_face(&self, e: u32, f: u32) -> bool {
        self.edge_loops(e).iter().any(|&l| self.l[l].f == f)
    }
    /// `BM_verts_in_edge`.
    pub fn verts_in_edge(&self, a: u32, b: u32, e: u32) -> bool {
        let (v1, v2) = (self.e[e].v1, self.e[e].v2);
        (v1 == a && v2 == b) || (v1 == b && v2 == a)
    }
    /// `BM_face_find_double`.
    pub fn face_find_double(&self, f: u32) -> u32 {
        let l_first = self.f[f].l_first;
        let len = self.f[f].len;
        let mut l_iter = self.l[l_first].radial_next;
        while l_iter != l_first {
            if self.f[self.l[l_iter].f].len == len {
                let fwd = self.l[l_iter].v == self.l[l_first].v;
                if self.all_edges_equal(l_first, l_iter, fwd) {
                    return self.l[l_iter].f;
                }
            }
            l_iter = self.l[l_iter].radial_next;
        }
        NIL
    }
    fn all_edges_equal(&self, la0: u32, lb0: u32, fwd: bool) -> bool {
        let (mut la, mut lb) = (la0, lb0);
        loop {
            if self.l[la].e != self.l[lb].e {
                return false;
            }
            la = if fwd { self.l[la].next } else { self.l[la].prev };
            lb = self.l[lb].next;
            if lb == lb0 {
                return true;
            }
        }
    }

    // ------------------------------------------------------------------ structure

    /// `bmesh_disk_vert_swap`.
    pub fn disk_vert_swap(&mut self, e: u32, v_dst: u32, v_src: u32) {
        let ed = &mut self.e[e];
        if ed.v1 == v_src {
            ed.v1 = v_dst;
            ed.v1_disk = DiskLink::default();
        } else if ed.v2 == v_src {
            ed.v2 = v_dst;
            ed.v2_disk = DiskLink::default();
        }
    }
    /// `bmesh_disk_vert_replace`.
    pub fn disk_vert_replace(&mut self, e: u32, v_dst: u32, v_src: u32) {
        self.disk_edge_remove(e, v_src);
        self.disk_vert_swap(e, v_dst, v_src);
        self.disk_edge_append(e, v_dst);
    }
    /// `bmesh_edge_vert_swap`.
    pub fn edge_vert_swap(&mut self, e: u32, v_dst: u32, v_src: u32) {
        let first = self.e[e].l;
        if first != NIL {
            let mut l = first;
            loop {
                if self.l[l].v == v_src {
                    self.l[l].v = v_dst;
                } else {
                    let n = self.l[l].next;
                    if self.l[n].v == v_src {
                        self.l[n].v = v_dst;
                    }
                }
                l = self.l[l].radial_next;
                if l == first {
                    break;
                }
            }
        }
        self.disk_vert_replace(e, v_dst, v_src);
    }
    /// `BM_edge_splice`: the loops of `e_src` go to `e_dst`, then `e_src` is killed.
    pub fn edge_splice(&mut self, e_dst: u32, e_src: u32) -> bool {
        let (d1, d2) = (self.e[e_dst].v1, self.e[e_dst].v2);
        if !self.vert_in_edge(e_src, d1) || !self.vert_in_edge(e_src, d2) {
            return false;
        }
        while self.e[e_src].l != NIL {
            let l = self.e[e_src].l;
            self.radial_loop_remove(e_src, l);
            self.radial_loop_append(e_dst, l);
        }
        self.edge_kill(e_src);
        true
    }

    // ------------------------------------------------------------------ interpolation

    /// `bm_data_interp_from_elem` for vertices (`BM_data_interp_from_verts`).
    pub fn data_interp_from_verts(&mut self, v1: u32, v2: u32, dst: u32, fac: f32) {
        if fac <= 0.0 {
            if v1 != dst {
                self.vdata.copy(v1, dst);
            }
        } else if fac >= 1.0 {
            if v2 != dst {
                self.vdata.copy(v2, dst);
            }
        } else {
            self.vdata.interp(&[v1, v2], Some(&[1.0 - fac, fac]), dst);
        }
    }
    /// `BM_data_interp_face_vert_edge`.
    pub fn data_interp_face_vert_edge(&mut self, v_src_1: u32, v: u32, e: u32, fac: f32) {
        let first = self.e[e].l;
        if first == NIL {
            return;
        }
        let w = [fac, 1.0 - fac];
        let (mut l_v1, mut l_v, mut l_v2) = (NIL, NIL, NIL);
        let mut l_iter = first;
        loop {
            if self.l[l_iter].v == v_src_1 {
                l_v1 = l_iter;
                l_v = self.l[l_v1].next;
                l_v2 = self.l[l_v].next;
            } else if self.l[l_iter].v == v {
                l_v1 = self.l[l_iter].next;
                l_v = l_iter;
                l_v2 = self.l[l_iter].prev;
            }
            if l_v1 == NIL || l_v2 == NIL {
                return;
            }
            self.ldata.interp(&[l_v1, l_v2], Some(&w), l_v);
            l_iter = self.l[l_iter].radial_next;
            if l_iter == first {
                break;
            }
        }
    }

    // ------------------------------------------------------------------ split edge

    /// `bmesh_kernel_split_edge_make_vert`: returns `(v_new, e_new)`.
    pub fn kernel_split_edge_make_vert(&mut self, tv: u32, e: u32) -> (u32, u32) {
        let co = self.v[tv].co;
        let v_new = self.vert_create(co, Some(tv), false);
        let e_new = self.edge_create(tv, v_new, Some(e), false);
        self.disk_edge_remove(e_new, tv);
        self.disk_edge_remove(e_new, v_new);
        self.disk_vert_replace(e, v_new, tv);
        self.disk_edge_append(e_new, v_new);
        self.disk_edge_append(e_new, tv);

        let mut l_next = self.e[e].l;
        self.e[e].l = NIL;
        if l_next != NIL {
            let mut is_first = true;
            while l_next != NIL {
                let l = l_next;
                let f = self.l[l].f;
                self.f[f].len += 1;
                l_next = if l_next != self.l[l_next].radial_next { self.l[l_next].radial_next } else { NIL };
                self.radial_loop_unlink(l);
                let l_new = self.loop_create(NIL, NIL, f, Some(l), false);
                let nx = self.l[l].next;
                self.l[l_new].prev = l;
                self.l[l_new].next = nx;
                self.l[l].next = l_new;
                self.l[nx].prev = l_new;
                self.l[l_new].v = v_new;
                let nv = self.l[self.l[l_new].next].v;
                if self.verts_in_edge(v_new, nv, e) {
                    self.l[l_new].e = NIL;
                    self.l[l].e = NIL;
                    if is_first {
                        is_first = false;
                        self.l[l].radial_next = NIL;
                        self.l[l].radial_prev = NIL;
                    }
                    self.radial_loop_append(e, l_new);
                    self.radial_loop_append(e_new, l);
                } else if self.verts_in_edge(v_new, nv, e_new) {
                    self.l[l_new].e = NIL;
                    self.l[l].e = NIL;
                    if is_first {
                        is_first = false;
                        self.l[l].radial_next = NIL;
                        self.l[l].radial_prev = NIL;
                    }
                    self.radial_loop_append(e_new, l_new);
                    self.radial_loop_append(e, l);
                }
            }
        }
        (v_new, e_new)
    }
    /// `BM_edge_split`: a new vertex on `e` at `fac` from `v`. Returns `(v_new, e_new)`;
    /// `e_new` joins `v` and `v_new`.
    pub fn edge_split(&mut self, e: u32, v: u32, fac: f32) -> (u32, u32) {
        let v_other = self.edge_other_vert(e, v);
        let (v_new, e_new) = self.kernel_split_edge_make_vert(v, e);
        let (a, b) = (self.v[v].co, self.v[v_other].co);
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        self.v[v_new].co = [a[0] + d[0] * fac, a[1] + d[1] * fac, a[2] + d[2] * fac];
        self.e[e_new].hflag = self.e[e].hflag;
        self.edge_attrs_copy(e, e_new);
        self.data_interp_face_vert_edge(v_other, v_new, e, fac);
        self.data_interp_from_verts(v, v_other, v_new, fac);
        (v_new, e_new)
    }

    // ------------------------------------------------------------------ join / collapse

    /// `bmesh_kernel_join_edge_kill_vert`: returns the edge that stays (`e_old`) or `NIL`.
    pub fn kernel_join_edge_kill_vert(&mut self, e_kill: u32, v_kill: u32, do_del: bool, check_edge_exists: bool, kill_degenerate_faces: bool, kill_duplicate_faces: bool) -> u32 {
        if !self.vert_in_edge(e_kill, v_kill) {
            return NIL;
        }
        if self.disk_count_at_most(v_kill, 3) != 2 {
            return NIL;
        }
        let e_old = self.disk_edge_next(e_kill, v_kill);
        let v_target = self.edge_other_vert(e_kill, v_kill);
        let v_old = self.edge_other_vert(e_old, v_kill);
        if self.verts_in_edge(v_kill, v_target, e_old) {
            return NIL;
        }
        let mut faces_degenerate: Vec<u32> = Vec::new();
        let mut faces_duplicate: Vec<u32> = Vec::new();
        let e_splice = if check_edge_exists { self.edge_exists(v_target, v_old) } else { NIL };
        self.disk_vert_replace(e_old, v_target, v_kill);
        self.disk_edge_remove(e_kill, v_target);
        let first = self.e[e_kill].l;
        if first != NIL {
            let mut l_kill = first;
            loop {
                let nx = self.l[l_kill].next;
                let pv = self.l[l_kill].prev;
                if self.l[nx].v == v_kill {
                    self.l[nx].v = v_target;
                }
                self.l[nx].prev = pv;
                self.l[pv].next = nx;
                let f = self.l[l_kill].f;
                if self.f[f].l_first == l_kill {
                    self.f[f].l_first = nx;
                }
                self.f[f].len -= 1;
                if kill_degenerate_faces && self.f[f].len < 3 {
                    faces_degenerate.push(f);
                } else if kill_duplicate_faces {
                    faces_duplicate.push(f);
                }
                let l_kill_next = self.l[l_kill].radial_next;
                self.kill_only_loop(l_kill);
                l_kill = l_kill_next;
                if l_kill == first {
                    break;
                }
            }
        }
        self.kill_only_edge(e_kill);
        if do_del {
            self.kill_only_vert(v_kill);
        } else {
            self.v[v_kill].e = NIL;
        }
        if check_edge_exists && e_splice != NIL {
            self.edge_splice(e_old, e_splice);
        }
        if kill_degenerate_faces {
            // BLI_SMALLSTACK_POP: the last pushed face first.
            while let Some(f) = faces_degenerate.pop() {
                self.face_kill(f);
            }
        }
        if kill_duplicate_faces {
            while let Some(f) = faces_duplicate.pop() {
                if self.face_find_double(f) != NIL {
                    self.face_kill(f);
                }
            }
        }
        e_old
    }
    /// `bmesh_kernel_join_vert_kill_edge`: returns `v_target`.
    pub fn kernel_join_vert_kill_edge(&mut self, e_kill: u32, v_kill: u32, do_del: bool, check_edge_exists: bool, kill_degenerate_faces: bool) -> u32 {
        let mut faces_degenerate: Vec<u32> = Vec::new();
        let v_target = self.edge_other_vert(e_kill, v_kill);
        let first = self.e[e_kill].l;
        if first != NIL {
            let mut l_kill = first;
            loop {
                let nx = self.l[l_kill].next;
                let pv = self.l[l_kill].prev;
                if self.l[nx].v == v_kill {
                    self.l[nx].v = v_target;
                }
                self.l[nx].prev = pv;
                self.l[pv].next = nx;
                let f = self.l[l_kill].f;
                if self.f[f].l_first == l_kill {
                    self.f[f].l_first = nx;
                }
                self.f[f].len -= 1;
                if kill_degenerate_faces && self.f[f].len < 3 {
                    faces_degenerate.push(f);
                }
                let l_kill_next = self.l[l_kill].radial_next;
                self.kill_only_loop(l_kill);
                l_kill = l_kill_next;
                if l_kill == first {
                    break;
                }
            }
            self.e[e_kill].l = NIL;
        }
        self.edge_kill(e_kill);
        if self.v[v_target].e != NIL && self.v[v_kill].e != NIL {
            while self.v[v_kill].e != NIL {
                let e = self.v[v_kill].e;
                let e_target = if check_edge_exists { self.edge_exists(v_target, self.edge_other_vert(e, v_kill)) } else { NIL };
                self.edge_vert_swap(e, v_target, v_kill);
                if check_edge_exists && e_target != NIL {
                    self.edge_splice(e_target, e);
                }
            }
        }
        if kill_degenerate_faces {
            while let Some(f) = faces_degenerate.pop() {
                self.face_kill(f);
            }
        }
        if do_del {
            self.kill_only_vert(v_kill);
        }
        v_target
    }
    /// `BM_edge_collapse`.
    pub fn edge_collapse(&mut self, e_kill: u32, v_kill: u32, do_del: bool, kill_degenerate_faces: bool) -> u32 {
        self.kernel_join_vert_kill_edge(e_kill, v_kill, do_del, true, kill_degenerate_faces)
    }
    /// `BM_vert_collapse_faces`.
    #[allow(clippy::too_many_arguments)]
    pub fn vert_collapse_faces(&mut self, e_kill: u32, v_kill: u32, fac: f32, do_del: bool, join_faces: bool, kill_degenerate_faces: bool, kill_duplicate_faces: bool) -> u32 {
        let mut e_new = NIL;
        let tv = self.edge_other_vert(e_kill, v_kill);
        let first = self.e[e_kill].l;
        if first != NIL {
            let w = [1.0 - fac, fac];
            let mut l_iter = first;
            loop {
                let nx = self.l[l_iter].next;
                if self.l[l_iter].v == tv && self.l[nx].v == v_kill {
                    let (tvloop, kvloop) = (l_iter, nx);
                    self.ldata.interp(&[kvloop, tvloop], Some(&w), kvloop);
                }
                l_iter = self.l[l_iter].radial_next;
                if l_iter == first {
                    break;
                }
            }
        }
        self.data_interp_from_verts(v_kill, tv, v_kill, fac);
        let e2 = self.disk_edge_next(e_kill, v_kill);
        let tv2 = self.edge_other_vert(e2, v_kill);
        if join_faces {
            let faces = self.vert_faces(v_kill);
            if faces.len() >= 2 {
                let (f2, f_double) = self.faces_join(&faces, true);
                if f2 != NIL {
                    if kill_duplicate_faces && f_double != NIL {
                        self.face_kill(f_double);
                    }
                    let l_a = self.face_vert_share_loop(f2, tv);
                    let l_b = self.face_vert_share_loop(f2, tv2);
                    if l_a != NIL && l_b != NIL {
                        let (_, l_new) = self.face_split(f2, l_a, l_b, None, false);
                        if l_new != NIL {
                            e_new = self.l[l_new].e;
                        }
                    }
                }
            }
        } else {
            e_new = self.kernel_join_edge_kill_vert(e_kill, v_kill, do_del, true, kill_degenerate_faces, kill_duplicate_faces);
        }
        e_new
    }
    /// `BM_vert_collapse_edge`.
    pub fn vert_collapse_edge(&mut self, e_kill: u32, v_kill: u32, do_del: bool, kill_degenerate_faces: bool, kill_duplicate_faces: bool) -> u32 {
        self.vert_collapse_faces(e_kill, v_kill, 1.0, do_del, false, kill_degenerate_faces, kill_duplicate_faces)
    }

    // ------------------------------------------------------------------ join faces

    /// `bm_edges_sort_winding` + `BM_face_create_ngon`.
    pub fn face_create_ngon(&mut self, v1: u32, v2: u32, edges: &[u32], example: Option<u32>) -> u32 {
        let len = edges.len();
        for &e in edges {
            self.e[e].api_flag |= API_FLAG_MF;
            let (a, b) = (self.e[e].v1, self.e[e].v2);
            self.v[a].api_flag |= API_FLAG_MV;
            self.v[b].api_flag |= API_FLAG_MV;
        }
        let mut edges_sort = Vec::with_capacity(len);
        let mut verts_sort = Vec::with_capacity(len);
        let mut ok = false;
        let mut v_iter = v1;
        let mut e_iter = self.v[v1].e;
        let mut e_first = e_iter;
        let mut found = false;
        if e_iter != NIL {
            loop {
                if self.e[e_iter].api_flag & API_FLAG_MF != 0 && self.edge_other_vert(e_iter, v_iter) == v2 {
                    found = true;
                    break;
                }
                e_iter = self.disk_edge_next(e_iter, v_iter);
                if e_iter == e_first {
                    break;
                }
            }
        }
        if found {
            loop {
                if self.e[e_iter].api_flag & API_FLAG_MF != 0 {
                    if self.v[v_iter].api_flag & API_FLAG_MV == 0 {
                        break;
                    }
                    self.e[e_iter].api_flag &= !API_FLAG_MF;
                    edges_sort.push(e_iter);
                    self.v[v_iter].api_flag &= !API_FLAG_MV;
                    verts_sort.push(v_iter);
                    v_iter = self.edge_other_vert(e_iter, v_iter);
                    if edges_sort.len() == len {
                        ok = v_iter == verts_sort[0];
                        break;
                    }
                    e_first = e_iter;
                }
                e_iter = self.disk_edge_next(e_iter, v_iter);
                if e_iter == e_first {
                    break;
                }
            }
        }
        if !ok {
            for &e in edges {
                self.e[e].api_flag &= !API_FLAG_MF;
                let (a, b) = (self.e[e].v1, self.e[e].v2);
                self.v[a].api_flag &= !API_FLAG_MV;
                self.v[b].api_flag &= !API_FLAG_MV;
            }
            return NIL;
        }
        self.face_create(&verts_sort, &edges_sort, example, false)
    }
    /// `bm_vert_is_manifold_flagged`.
    fn vert_is_manifold_flagged(&self, v: u32, api_flag: u8) -> bool {
        let first = self.v[v].e;
        if first == NIL {
            return false;
        }
        let mut e = first;
        loop {
            let l0 = self.e[e].l;
            if l0 == NIL {
                return false;
            }
            if self.edge_is_boundary(e) {
                return false;
            }
            let mut l = l0;
            loop {
                if self.f[self.l[l].f].api_flag & api_flag == 0 {
                    return false;
                }
                l = self.l[l].radial_next;
                if l == l0 {
                    break;
                }
            }
            e = self.disk_edge_next(e, v);
            if e == first {
                break;
            }
        }
        true
    }
    /// `BM_faces_join` with `r_double`: `(f_new, f_double)`.
    pub fn faces_join(&mut self, faces: &[u32], do_del: bool) -> (u32, u32) {
        self.faces_join_ex(faces, do_del, true)
    }
    /// `BM_faces_join` without `r_double`.
    pub fn faces_join_no_double(&mut self, faces: &[u32], do_del: bool) -> u32 {
        self.faces_join_ex(faces, do_del, false).0
    }
    /// `BM_faces_join`. With `want_double` (the caller gives `r_double`) the result is
    /// `(f_new, f_double)` and a double is not removed; without it a face that exists with the
    /// same loops replaces the new face (`f_double` is then `NIL`).
    pub fn faces_join_ex(&mut self, faces: &[u32], do_del: bool, want_double: bool) -> (u32, u32) {
        let totface = faces.len();
        if totface == 0 {
            return (NIL, NIL);
        }
        if totface == 1 {
            return (faces[0], NIL);
        }
        for &f in faces {
            self.f[f].api_flag |= API_FLAG_JF;
        }
        let clear = |bm: &mut BMesh| {
            for &f in faces {
                bm.f[f].api_flag &= !API_FLAG_JF;
            }
        };
        let mut edges: Vec<u32> = Vec::new();
        let mut deledges: Vec<u32> = Vec::new();
        let mut delverts: Vec<u32> = Vec::new();
        let (mut v1, mut v2) = (NIL, NIL);
        for &f in faces {
            let l_first = self.f[f].l_first;
            let mut l_iter = l_first;
            loop {
                let mut rlen = 0;
                let mut li = l_iter;
                loop {
                    if self.f[self.l[li].f].api_flag & API_FLAG_JF != 0 {
                        rlen += 1;
                    }
                    li = self.l[li].radial_next;
                    if li == l_iter {
                        break;
                    }
                }
                let e = self.l[l_iter].e;
                if rlen > 2 {
                    clear(self);
                    return (NIL, NIL);
                }
                if rlen == 1 {
                    edges.push(e);
                    if v1 == NIL {
                        v1 = self.l[l_iter].v;
                        v2 = self.edge_other_vert(e, v1);
                    }
                } else if rlen == 2 {
                    let (ev1, ev2) = (self.e[e].v1, self.e[e].v2);
                    let d1 = self.vert_is_manifold_flagged(ev1, API_FLAG_JF);
                    let d2 = self.vert_is_manifold_flagged(ev2, API_FLAG_JF);
                    if !d1 && !d2 && self.e[e].api_flag & API_FLAG_JF == 0 {
                        if self.edge_face_count_at_most(e, 3) != 3 {
                            if do_del {
                                deledges.push(e);
                            }
                            self.e[e].api_flag |= API_FLAG_JF;
                        }
                    } else {
                        if d1 && self.v[ev1].api_flag & API_FLAG_JF == 0 {
                            if do_del {
                                delverts.push(ev1);
                            }
                            self.v[ev1].api_flag |= API_FLAG_JF;
                        }
                        if d2 && self.v[ev2].api_flag & API_FLAG_JF == 0 {
                            if do_del {
                                delverts.push(ev2);
                            }
                            self.v[ev2].api_flag |= API_FLAG_JF;
                        }
                    }
                }
                l_iter = self.l[l_iter].next;
                if l_iter == l_first {
                    break;
                }
            }
        }
        let mut f_new = if !edges.is_empty() { self.face_create_ngon(v1, v2, &edges, Some(faces[0])) } else { NIL };
        if f_new == NIL {
            clear(self);
            return (NIL, NIL);
        }
        let f_existing = self.face_find_double(f_new);
        let mut r_double = NIL;
        if f_existing != NIL && want_double {
            r_double = f_existing;
        }
        if f_existing != NIL && !want_double {
            self.face_kill(f_new);
            f_new = f_existing;
        } else {
            let l_first = self.f[f_new].l_first;
            let mut l_iter = l_first;
            loop {
                let mut l2 = self.l[l_iter].radial_next;
                loop {
                    if self.f[self.l[l2].f].api_flag & API_FLAG_JF != 0 {
                        break;
                    }
                    l2 = self.l[l2].radial_next;
                    if l2 == l_iter {
                        break;
                    }
                }
                if l2 != l_iter {
                    if self.l[l2].v != self.l[l_iter].v {
                        l2 = self.l[l2].next;
                    }
                    self.loop_attrs_copy(l2, l_iter);
                }
                l_iter = self.l[l_iter].next;
                if l_iter == l_first {
                    break;
                }
            }
        }
        clear(self);
        self.f[f_new].api_flag &= !API_FLAG_JF;
        if do_del {
            for e in deledges {
                self.edge_kill(e);
            }
            for v in delverts {
                self.vert_kill(v);
            }
        } else {
            for &f in faces {
                self.face_kill(f);
            }
        }
        (f_new, r_double)
    }
    /// `BM_faces_join_pair` (no `r_double`).
    pub fn faces_join_pair(&mut self, l_a: u32, l_b: u32, do_del: bool) -> u32 {
        if self.l[l_a].v == self.l[l_b].v {
            let fb = self.l[l_b].f;
            self.loop_reverse(fb);
        }
        let faces = [self.l[l_a].f, self.l[l_b].f];
        self.faces_join_no_double(&faces, do_del)
    }

    // ------------------------------------------------------------------ separate

    /// `bm_edge_supports_separate`: the edge has 2 or more faces.
    pub fn edge_supports_separate(&self, e: u32) -> bool {
        let l = self.e[e].l;
        l != NIL && self.l[l].radial_next != l
    }
    /// `bmesh_kernel_edge_separate` (`copy_select = false`).
    pub fn kernel_edge_separate(&mut self, e: u32, l_sep: u32) {
        if self.edge_is_boundary(e) {
            return;
        }
        if l_sep == self.e[e].l {
            self.e[e].l = self.l[l_sep].radial_next;
        }
        let (v1, v2) = (self.e[e].v1, self.e[e].v2);
        let e_new = self.edge_create(v1, v2, Some(e), false);
        self.radial_loop_remove(e, l_sep);
        self.radial_loop_append(e_new, l_sep);
        self.l[l_sep].e = e_new;
    }
    /// `bmesh_kernel_vert_separate` (`copy_select = false`): the result is `v` and then the new
    /// vertices (last made first, `BLI_SMALLSTACK_AS_TABLE`).
    pub fn kernel_vert_separate(&mut self, v: u32) -> Vec<u32> {
        let mut verts_new: Vec<u32> = Vec::new();
        let mut edges: Vec<u32> = Vec::new();
        let mut edges_search: Vec<u32> = Vec::new();
        let mut v_edges_num = 0;
        let mut edges_found = 0;
        if self.v[v].e != NIL {
            let e_first = self.v[v].e;
            let mut e_iter = e_first;
            loop {
                v_edges_num += 1;
                self.e[e_iter].api_flag |= API_FLAG_WALK;
                e_iter = self.disk_edge_next(e_iter, v);
                if e_iter == e_first {
                    break;
                }
            }
            loop {
                let mut e = self.v[v].e;
                self.e[e].api_flag &= !API_FLAG_WALK;
                loop {
                    edges.push(e);
                    edges_found += 1;
                    let l_first = self.e[e].l;
                    if l_first != NIL {
                        let mut l_iter = l_first;
                        loop {
                            let l_adj = if self.l[l_iter].v == v { self.l[l_iter].prev } else { self.l[l_iter].next };
                            let ea = self.l[l_adj].e;
                            if self.e[ea].api_flag & API_FLAG_WALK != 0 {
                                self.e[ea].api_flag &= !API_FLAG_WALK;
                                edges_search.push(ea);
                            }
                            l_iter = self.l[l_iter].radial_next;
                            if l_iter == l_first {
                                break;
                            }
                        }
                    }
                    match edges_search.pop() {
                        Some(x) => e = x,
                        None => break,
                    }
                }
                if edges_found == v_edges_num {
                    break;
                }
                let co = self.v[v].co;
                let v_new = self.vert_create(co, Some(v), false);
                while let Some(e) = edges.pop() {
                    self.edge_vert_swap(e, v_new, v);
                }
                verts_new.push(v_new);
            }
        }
        let mut out = vec![v];
        out.extend(verts_new.iter().rev());
        out
    }
    /// `bmesh_kernel_vert_separate__cleanup`: each list starts with the original edge.
    fn kernel_vert_separate_cleanup(&mut self, edges_separate: &[Vec<u32>]) {
        for list in edges_separate {
            let mut list = list.clone();
            let mut oi = 0;
            loop {
                let e_orig = list[oi];
                let mut si = oi + 1;
                while si < list.len() {
                    let e = list[si];
                    if self.e[e].v1 == self.e[e_orig].v1 && self.e[e].v2 == self.e[e_orig].v2 && self.edge_splice(e_orig, e) {
                        list.remove(si);
                    } else {
                        si += 1;
                    }
                }
                oi += 1;
                if !(oi < list.len() && oi + 1 < list.len()) {
                    break;
                }
            }
        }
    }
    /// `BM_vert_separate_hflag` (`copy_select = false`).
    pub fn vert_separate_hflag(&mut self, v: u32, hflag: u8) -> Vec<u32> {
        // Lists in prepend order (`BLI_linklist_prepend_alloca`): the last made list is first.
        let mut edges_separate: Vec<Vec<u32>> = Vec::new();
        let mut e_first = self.v[v].e;
        let mut e_iter = e_first;
        loop {
            if self.e[e_iter].hflag & hflag != 0 {
                let e = e_iter;
                if self.edge_supports_separate(e) {
                    let mut edges_orig: Vec<u32> = Vec::new();
                    loop {
                        let l_sep = self.e[e].l;
                        self.kernel_edge_separate(e, l_sep);
                        if edges_separate.is_empty() && edges_orig.is_empty() {
                            e_first = self.l[l_sep].e;
                        }
                        edges_orig.insert(0, self.l[l_sep].e);
                        if !self.edge_supports_separate(e) {
                            break;
                        }
                    }
                    edges_orig.insert(0, e);
                    edges_separate.insert(0, edges_orig);
                }
            }
            e_iter = self.disk_edge_next(e_iter, v);
            if e_iter == e_first {
                break;
            }
        }
        let out = self.kernel_vert_separate(v);
        if !edges_separate.is_empty() {
            self.kernel_vert_separate_cleanup(&edges_separate);
        }
        out
    }
}
