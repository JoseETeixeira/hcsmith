//! Bevel port, part 3: the vertex meshes (`bmesh_bevel.cc` `pipe_test` .. `build_vmesh`).

use super::bound::snap_to_superellipsoid;
use super::math::*;
use super::*;

/// `new_adj_vmesh` (the arena is zero-filled).
pub fn new_adj_vmesh(count: i32, seg: i32, bounds: Option<usize>) -> VMesh {
    VMesh {
        mesh: vec![NewVert::default(); (count * (1 + seg / 2) * (1 + seg)) as usize],
        boundstart: bounds,
        count,
        seg,
        mesh_kind: MeshKind::Adj,
    }
}

/// `mesh_vert_canon`: the (i, j, k) of the canonical vertex.
pub fn canon(vm: &VMesh, i: i32, j: i32, k: i32) -> (i32, i32, i32) {
    let n = vm.count;
    let ns = vm.seg;
    let ns2 = ns / 2;
    let odd = ns % 2;
    if odd == 0 && j == ns2 && k == ns2 {
        return (0, j, k);
    }
    if j <= ns2 - 1 + odd && k <= ns2 {
        return (i, j, k);
    }
    if k <= ns2 {
        return ((i + n - 1) % n, k, ns - j);
    }
    ((i + 1) % n, ns - k, j)
}
pub fn mvc(vm: &VMesh, i: i32, j: i32, k: i32) -> NewVert {
    let (a, b, c) = canon(vm, i, j, k);
    *vm.mv(a, b, c)
}
/// `is_canon`.
pub fn is_canon(vm: &VMesh, i: i32, j: i32, k: i32) -> bool {
    let ns2 = vm.seg / 2;
    if vm.seg % 2 == 1 {
        return j <= ns2 && k <= ns2;
    }
    (j < ns2 && k <= ns2) || (j == ns2 && k == ns2 && i == 0)
}
/// `vmesh_copy_equiv_verts`.
pub fn vmesh_copy_equiv_verts(vm: &mut VMesh) {
    let n = vm.count;
    let ns = vm.seg;
    let ns2 = ns / 2;
    for i in 0..n {
        for j in 0..=ns2 {
            for k in 0..=ns {
                if is_canon(vm, i, j, k) {
                    continue;
                }
                let v0 = mvc(vm, i, j, k);
                let v1 = vm.mvm(i, j, k);
                v1.co = v0.co;
                v1.v = v0.v;
            }
        }
    }
}
/// `vmesh_center`.
pub fn vmesh_center(vm: &VMesh) -> V3 {
    let n = vm.count;
    let ns2 = vm.seg / 2;
    if vm.seg % 2 != 0 {
        let mut c = [0f32; 3];
        for i in 0..n {
            c = add(c, vm.mv(i, ns2, ns2).co);
        }
        mul(c, 1.0 / n as f32)
    } else {
        vm.mv(0, ns2, ns2).co
    }
}
/// `avg4`.
pub fn avg4(v0: V3, v1: V3, v2: V3, v3: V3) -> V3 {
    mul(add(add(add(v0, v1), v2), v3), 0.25)
}
/// `sabin_gamma`.
pub fn sabin_gamma(n: i32) -> f32 {
    if n < 3 {
        return 0.0;
    }
    match n {
        3 => return 0.065247584,
        4 => return 0.25,
        5 => return 0.401983447,
        6 => return 0.523423277,
        _ => {}
    }
    let k = (std::f64::consts::PI / n as f64).cos();
    let k2 = k * k;
    let k4 = k2 * k2;
    let k6 = k4 * k2;
    let m_sqrt3 = 1.73205080756887729352744634151_f64;
    let y = (m_sqrt3 * (64.0 * k6 - 144.0 * k4 + 135.0 * k2 - 27.0).sqrt() + 9.0 * k).powf(1.0 / 3.0);
    let x = 0.480749856769136 * y - (0.231120424783545 * (12.0 * k2 - 9.0)) / y;
    ((k * x + 2.0 * k2 - 1.0) / (x * x * (k * x + 1.0))) as f32
}
/// `fill_vmesh_fracs`.
pub fn fill_vmesh_fracs(vm: &VMesh, i: i32) -> Vec<f32> {
    let ns = vm.seg;
    let mut frac = vec![0f32; ns as usize + 1];
    let mut total = 0f32;
    for k in 0..ns {
        total += len_v3v3(vm.mv(i, 0, k).co, vm.mv(i, 0, k + 1).co);
        frac[k as usize + 1] = total;
    }
    if total > 0.0 {
        for k in 1..=ns as usize {
            frac[k] /= total;
        }
    } else {
        frac[ns as usize] = 1.0;
    }
    frac
}
/// `interp_range`: (index, rest).
pub fn interp_range(frac: &[f32], n: i32, f: f32) -> (i32, f32) {
    for i in 0..n {
        let iu = i as usize;
        if f <= frac[iu + 1] {
            let rest = f - frac[iu];
            let mut r = if rest == 0.0 { 0.0 } else { rest / (frac[iu + 1] - frac[iu]) };
            let mut i = i;
            if i == n - 1 && r == 1.0 {
                i = n;
                r = 0.0;
            }
            return (i, r);
        }
    }
    (n, 0.0)
}

impl Bev {
    /// `pipe_test`.
    pub fn pipe_test(&self, bm: &BMesh, bv: usize) -> Option<usize> {
        let vm = &self.bvs[bv].vmesh;
        let b = &self.bvs[bv];
        if vm.count < 3 || vm.count > 4 || b.selcount < 3 || b.selcount > 4 {
            return None;
        }
        let bvco = co(bm, b.v);
        let bs = vm.boundstart.unwrap();
        let mut v1 = bs;
        let mut epipe = None;
        let mut dir1 = [0f32; 3];
        loop {
            let v2 = self.bnd[v1].next;
            let v3 = self.bnd[v2].next;
            if let (Some(e1), Some(_), Some(e3)) = (self.bnd[v1].ebev, self.bnd[v2].ebev, self.bnd[v3].ebev) {
                dir1 = normalize(sub(bvco, co(bm, bm.edge_other_vert(self.e(e1).e, b.v))));
                let dir3 = normalize(sub(co(bm, bm.edge_other_vert(self.e(e3).e, b.v)), bvco));
                if angle_normalized_v3v3(dir1, dir3) < bevel_epsilon_ang() {
                    epipe = Some(e1);
                    break;
                }
            }
            v1 = self.bnd[v1].next;
            if v1 == bs {
                break;
            }
        }
        epipe?;
        for e in &b.edges {
            if e.fnext != NIL && dot(dir1, bm.f[e.fnext].no).abs() > BEVEL_EPSILON_BIG {
                return None;
            }
        }
        Some(v1)
    }

    /// `fill_profile_fracs`.
    pub fn fill_profile_fracs(&self, bndv: usize, ns: i32) -> Vec<f32> {
        let mut frac = vec![0f32; ns as usize + 1];
        let mut total = 0f32;
        let mut c = self.bnd[bndv].nv.co;
        for k in 0..ns {
            let nextco = self.get_profile_point(&self.bnd[bndv].profile, k + 1, ns);
            total += len_v3v3(c, nextco);
            frac[k as usize + 1] = total;
            c = nextco;
        }
        if total > 0.0 {
            for k in 1..=ns as usize {
                frac[k] /= total;
            }
        } else {
            frac[ns as usize] = 1.0;
        }
        frac
    }

    /// `interp_vmesh`.
    pub fn interp_vmesh(&self, vm_in: &VMesh, nseg: i32) -> VMesh {
        let n_bndv = vm_in.count;
        let ns_in = vm_in.seg;
        let nseg2 = nseg / 2;
        let odd = nseg % 2;
        let mut vm_out = new_adj_vmesh(n_bndv, nseg, vm_in.boundstart);
        let mut prev_frac = fill_vmesh_fracs(vm_in, n_bndv - 1);
        let mut bndv = vm_in.boundstart.unwrap();
        let mut prev_new_frac = self.fill_profile_fracs(self.bnd[bndv].prev, nseg);
        for i in 0..n_bndv {
            let frac = fill_vmesh_fracs(vm_in, i);
            let new_frac = self.fill_profile_fracs(bndv, nseg);
            for j in 0..=(nseg2 - 1 + odd) {
                for k in 0..=nseg2 {
                    let (k_in, restk) = interp_range(&frac, ns_in, new_frac[k as usize]);
                    let (k_in_prev, restkprev) = interp_range(&prev_frac, ns_in, prev_new_frac[(nseg - j) as usize]);
                    let mut j_in = ns_in - k_in_prev;
                    let mut restj = -restkprev;
                    if restj > -BEVEL_EPSILON {
                        restj = 0.0;
                    } else {
                        j_in -= 1;
                        restj += 1.0;
                    }
                    let c = if restj < BEVEL_EPSILON && restk < BEVEL_EPSILON {
                        mvc(vm_in, i, j_in, k_in).co
                    } else {
                        let j0inc = if restj < BEVEL_EPSILON || j_in == ns_in { 0 } else { 1 };
                        let k0inc = if restk < BEVEL_EPSILON || k_in == ns_in { 0 } else { 1 };
                        let quad = [
                            mvc(vm_in, i, j_in, k_in).co,
                            mvc(vm_in, i, j_in, k_in + k0inc).co,
                            mvc(vm_in, i, j_in + j0inc, k_in + k0inc).co,
                            mvc(vm_in, i, j_in + j0inc, k_in).co,
                        ];
                        interp_bilinear_quad_v3(&quad, restk, restj)
                    };
                    vm_out.mvm(i, j, k).co = c;
                }
            }
            bndv = self.bnd[bndv].next;
            prev_frac = frac;
            prev_new_frac = new_frac;
        }
        if odd == 0 {
            let center = vmesh_center(vm_in);
            vm_out.mvm(0, nseg2, nseg2).co = center;
        }
        vmesh_copy_equiv_verts(&mut vm_out);
        vm_out
    }
}

impl Bev {
    /// `cubic_subdiv` (it changes `vm_in` too, as Blender does).
    pub fn cubic_subdiv(&self, vm_in: &mut VMesh) -> VMesh {
        let n_boundary = vm_in.count;
        let ns_in = vm_in.seg;
        let ns_in2 = ns_in / 2;
        let ns_out = 2 * ns_in;
        let mut vm_out = new_adj_vmesh(n_boundary, ns_out, vm_in.boundstart);
        let custom = self.profile_type == PROFILE_CUSTOM;
        let set_canon = |vm: &mut VMesh, i: i32, j: i32, k: i32, c: V3| {
            let (a, b, d) = canon(vm, i, j, k);
            vm.mvm(a, b, d).co = c;
        };
        for i in 0..n_boundary {
            vm_out.mvm(i, 0, 0).co = vm_in.mv(i, 0, 0).co;
            for k in 1..ns_in {
                let mut c = vm_in.mv(i, 0, k).co;
                if !custom {
                    let co1 = vm_in.mv(i, 0, k - 1).co;
                    let co2 = vm_in.mv(i, 0, k + 1).co;
                    let acc = madd(add(co1, co2), c, -2.0);
                    c = madd(c, acc, -1.0 / 6.0);
                }
                set_canon(&mut vm_out, i, 0, 2 * k, c);
            }
        }
        let mut bndv = vm_out.boundstart.unwrap();
        for i in 0..n_boundary {
            let mut k = 1;
            while k < ns_out {
                let mut c = self.get_profile_point(&self.bnd[bndv].profile, k, ns_out);
                if !custom {
                    let co1 = mvc(&vm_out, i, 0, k - 1).co;
                    let co2 = mvc(&vm_out, i, 0, k + 1).co;
                    let acc = madd(add(co1, co2), c, -2.0);
                    c = madd(c, acc, -1.0 / 6.0);
                }
                set_canon(&mut vm_out, i, 0, k, c);
                k += 2;
            }
            bndv = self.bnd[bndv].next;
        }
        vmesh_copy_equiv_verts(&mut vm_out);
        for i in 0..n_boundary {
            for k in 0..ns_in {
                vm_in.mvm(i, 0, k).co = vm_out.mv(i, 0, 2 * k).co;
            }
        }
        vmesh_copy_equiv_verts(vm_in);
        for i in 0..n_boundary {
            for j in 0..ns_in2 {
                for k in 0..ns_in2 {
                    let c = avg4(vm_in.mv(i, j, k).co, vm_in.mv(i, j, k + 1).co, vm_in.mv(i, j + 1, k).co, vm_in.mv(i, j + 1, k + 1).co);
                    vm_out.mvm(i, 2 * j + 1, 2 * k + 1).co = c;
                }
            }
        }
        for i in 0..n_boundary {
            for j in 0..ns_in2 {
                for k in 1..=ns_in2 {
                    let c = avg4(
                        vm_in.mv(i, j, k).co,
                        vm_in.mv(i, j + 1, k).co,
                        mvc(&vm_out, i, 2 * j + 1, 2 * k - 1).co,
                        mvc(&vm_out, i, 2 * j + 1, 2 * k + 1).co,
                    );
                    vm_out.mvm(i, 2 * j + 1, 2 * k).co = c;
                }
            }
        }
        for i in 0..n_boundary {
            for j in 1..ns_in2 {
                for k in 0..ns_in2 {
                    let c = avg4(
                        vm_in.mv(i, j, k).co,
                        vm_in.mv(i, j, k + 1).co,
                        mvc(&vm_out, i, 2 * j - 1, 2 * k + 1).co,
                        mvc(&vm_out, i, 2 * j + 1, 2 * k + 1).co,
                    );
                    vm_out.mvm(i, 2 * j, 2 * k + 1).co = c;
                }
            }
        }
        let mut gamma = 0.25f32;
        let mut beta = -gamma;
        for i in 0..n_boundary {
            for j in 1..ns_in2 {
                for k in 1..=ns_in2 {
                    let co1 = avg4(
                        mvc(&vm_out, i, 2 * j, 2 * k - 1).co,
                        mvc(&vm_out, i, 2 * j, 2 * k + 1).co,
                        mvc(&vm_out, i, 2 * j - 1, 2 * k).co,
                        mvc(&vm_out, i, 2 * j + 1, 2 * k).co,
                    );
                    let co2 = avg4(
                        mvc(&vm_out, i, 2 * j - 1, 2 * k - 1).co,
                        mvc(&vm_out, i, 2 * j + 1, 2 * k - 1).co,
                        mvc(&vm_out, i, 2 * j - 1, 2 * k + 1).co,
                        mvc(&vm_out, i, 2 * j + 1, 2 * k + 1).co,
                    );
                    let mut c = madd(co1, co2, beta);
                    c = madd(c, vm_in.mv(i, j, k).co, gamma);
                    vm_out.mvm(i, 2 * j, 2 * k).co = c;
                }
            }
        }
        vmesh_copy_equiv_verts(&mut vm_out);
        gamma = sabin_gamma(n_boundary);
        beta = -gamma;
        let mut co1 = [0f32; 3];
        let mut co2 = [0f32; 3];
        for i in 0..n_boundary {
            co1 = add(co1, vm_out.mv(i, ns_in, ns_in - 1).co);
            co2 = add(co2, vm_out.mv(i, ns_in - 1, ns_in - 1).co);
            co2 = add(co2, vm_out.mv(i, ns_in - 1, ns_in + 1).co);
        }
        let mut c = mul(co1, 1.0 / n_boundary as f32);
        c = madd(c, co2, beta / (2.0 * n_boundary as f32));
        c = madd(c, vm_in.mv(0, ns_in2, ns_in2).co, gamma);
        for i in 0..n_boundary {
            vm_out.mvm(i, ns_in, ns_in).co = c;
        }
        let mut bndv = vm_out.boundstart.unwrap();
        for i in 0..n_boundary {
            let inext = (i + 1) % n_boundary;
            for k in 0..=ns_out {
                let c = self.get_profile_point(&self.bnd[bndv].profile, k, ns_out);
                vm_out.mvm(i, 0, k).co = c;
                if k >= ns_in && k < ns_out {
                    vm_out.mvm(inext, ns_out - k, 0).co = c;
                }
            }
            bndv = self.bnd[bndv].next;
        }
        vm_out
    }

    fn cube_corner_base(&mut self, nseg: i32) -> VMesh {
        let mut vm = new_adj_vmesh(3, nseg, None);
        vm.count = 0;
        for i in 0..3 {
            let mut c = [0f32; 3];
            c[i] = 1.0;
            self.add_new_bound_vert(&mut vm, c);
        }
        vm
    }
    /// `make_cube_corner_square`.
    fn make_cube_corner_square(&mut self, nseg: i32) -> VMesh {
        let ns2 = nseg / 2;
        let mut vm = self.cube_corner_base(nseg);
        for i in 0..3 {
            for j in 0..=ns2 {
                for k in 0..=ns2 {
                    if !is_canon(&vm, i, j, k) {
                        continue;
                    }
                    let mut c = [0f32; 3];
                    c[i as usize] = 1.0;
                    c[((i + 1) % 3) as usize] = k as f32 * 2.0 / nseg as f32;
                    c[((i + 2) % 3) as usize] = j as f32 * 2.0 / nseg as f32;
                    vm.mvm(i, j, k).co = c;
                }
            }
        }
        vmesh_copy_equiv_verts(&mut vm);
        vm
    }
    /// `make_cube_corner_square_in`.
    fn make_cube_corner_square_in(&mut self, nseg: i32) -> VMesh {
        let ns2 = nseg / 2;
        let odd = nseg % 2;
        let mut vm = self.cube_corner_base(nseg);
        let b = if odd != 0 { 2.0 / (2.0 * ns2 as f32 + std::f32::consts::SQRT_2) } else { 2.0 / nseg as f32 };
        for i in 0..3i32 {
            for k in 0..=ns2 {
                let mut c = [0f32; 3];
                let iu = i as usize;
                c[iu] = 1.0 - k as f32 * b;
                c[((i + 1) % 3) as usize] = 0.0;
                c[((i + 2) % 3) as usize] = 0.0;
                vm.mvm(i, 0, k).co = c;
                c[((i + 1) % 3) as usize] = 1.0 - k as f32 * b;
                c[((i + 2) % 3) as usize] = 0.0;
                c[iu] = 0.0;
                vm.mvm(i, 0, nseg - k).co = c;
            }
        }
        vm
    }
    /// `make_cube_corner_adj_vmesh`.
    pub fn make_cube_corner_adj_vmesh(&mut self) -> VMesh {
        let nseg = self.seg;
        let r = self.pro_super_r;
        if self.profile_type != PROFILE_CUSTOM {
            if r == PRO_SQUARE_R {
                return self.make_cube_corner_square(nseg);
            }
            if r == PRO_SQUARE_IN_R {
                return self.make_cube_corner_square_in(nseg);
            }
        }
        let mut vm0 = new_adj_vmesh(3, 2, None);
        vm0.count = 0;
        for i in 0..3 {
            let mut c = [0f32; 3];
            c[i] = 1.0;
            self.add_new_bound_vert(&mut vm0, c);
        }
        let mut bndv = vm0.boundstart.unwrap();
        for i in 0..3i32 {
            let mut coc = [0f32; 3];
            coc[i as usize] = 1.0;
            coc[((i + 1) % 3) as usize] = 1.0;
            coc[((i + 2) % 3) as usize] = 0.0;
            let next_co = self.bnd[self.bnd[bndv].next].nv.co;
            {
                let b = &mut self.bnd[bndv];
                b.profile.super_r = r;
                b.profile.start = b.nv.co;
                b.profile.end = next_co;
                b.profile.middle = coc;
                b.profile.plane_co = b.profile.start;
                b.profile.plane_no = cross(b.profile.start, b.profile.end);
                b.profile.proj_dir = b.profile.plane_no;
            }
            vm0.mvm(i, 0, 0).co = self.bnd[bndv].profile.start;
            self.calculate_profile(bndv, false, false);
            vm0.mvm(i, 0, 1).co = self.get_profile_point(&self.bnd[bndv].profile, 1, 2);
            bndv = self.bnd[bndv].next;
        }
        let m_sqrt1_3 = 0.57735026918962576451_f64 as f32;
        let mut c = [m_sqrt1_3; 3];
        if nseg > 2 {
            if r > 1.5 {
                c = mul(c, 1.4);
            } else if r < 0.75 {
                c = mul(c, 0.6);
            }
        }
        vm0.mvm(0, 1, 1).co = c;
        vmesh_copy_equiv_verts(&mut vm0);
        let mut vm1 = vm0;
        while vm1.seg < nseg {
            vm1 = self.cubic_subdiv(&mut vm1);
        }
        if vm1.seg != nseg {
            vm1 = self.interp_vmesh(&vm1, nseg);
        }
        let ns2 = nseg / 2;
        for i in 0..3 {
            for j in 0..=ns2 {
                for k in 0..=nseg {
                    let p = vm1.mv(i, j, k).co;
                    vm1.mvm(i, j, k).co = snap_to_superellipsoid(p, r, false);
                }
            }
        }
        vm1
    }
}

/// `BM_edge_is_convex`.
pub fn edge_is_convex(bm: &BMesh, e: u32) -> bool {
    if bm.edge_is_manifold(e) {
        let l1 = bm.e[e].l;
        let l2 = bm.l[l1].radial_next;
        let (n1, n2) = (bm.f[bm.l[l1].f].no, bm.f[bm.l[l2].f].no);
        if n1 != n2 {
            let cr = cross(n1, n2);
            let l_dir = sub(co(bm, bm.l[bm.l[l1].next].v), co(bm, bm.l[l1].v));
            return dot(l_dir, cr) > 0.0;
        }
    }
    true
}
/// `BM_edge_calc_face_angle_signed_ex`.
pub fn edge_calc_face_angle_signed_ex(bm: &BMesh, e: u32, fallback: f32) -> f32 {
    if bm.edge_is_manifold(e) {
        let l1 = bm.e[e].l;
        let l2 = bm.l[l1].radial_next;
        let angle = angle_normalized_v3v3(bm.f[bm.l[l1].f].no, bm.f[bm.l[l2].f].no);
        return if edge_is_convex(bm, e) { angle } else { -angle };
    }
    fallback
}
/// `BM_face_point_inside_test`.
pub fn face_point_inside_test(bm: &BMesh, f: u32, c: V3) -> bool {
    let r = axis_dominant_rows(bm.f[f].no);
    let co_2d = proj2(&r, c);
    let pv: Vec<[f32; 2]> = bm.face_loops(f).iter().map(|&l| proj2(&r, co(bm, bm.l[l].v))).collect();
    isect_point_poly_v2(co_2d, &pv)
}
/// `get_incident_edges`.
pub fn get_incident_edges(bm: &BMesh, f: u32, v: u32) -> (u32, u32) {
    let (mut e1, mut e2) = (NIL, NIL);
    if f == NIL {
        return (e1, e2);
    }
    for e in bm.face_edges(f) {
        let (a, b) = bm.edge_verts(e);
        if a == v || b == v {
            if e1 == NIL {
                e1 = e;
            } else if e2 == NIL {
                e2 = e;
            }
        }
    }
    (e1, e2)
}
/// `find_closer_edge`.
pub fn find_closer_edge(bm: &BMesh, c: V3, e1: u32, e2: u32) -> u32 {
    let (a1, b1) = bm.edge_verts(e1);
    let (a2, b2) = bm.edge_verts(e2);
    let dsq1 = dist_squared_to_line_segment_v3(c, co(bm, a1), co(bm, b1));
    let dsq2 = dist_squared_to_line_segment_v3(c, co(bm, a2), co(bm, b2));
    if dsq1 < dsq2 {
        e1
    } else {
        e2
    }
}

impl Bev {
    /// `tri_corner_test`.
    pub fn tri_corner_test(&self, bm: &BMesh, bv: usize) -> i32 {
        let mut in_plane_e = 0;
        if self.affect_type == AFFECT_VERTICES || self.profile_type == PROFILE_CUSTOM {
            return -1;
        }
        let b = &self.bvs[bv];
        if b.vmesh.count != 3 {
            return 0;
        }
        let offset = b.edges[0].offset_l;
        let mut totang = 0f32;
        let m_pi_4 = std::f64::consts::FRAC_PI_4;
        for e in &b.edges {
            let ang = edge_calc_face_angle_signed_ex(bm, e.e, 0.0);
            let absang = ang.abs();
            if absang as f64 <= m_pi_4 {
                in_plane_e += 1;
            } else if absang >= 3.0 * (m_pi_4 as f32) {
                return -1;
            }
            if e.is_bev && !compare_ff(e.offset_l, offset, BEVEL_EPSILON) {
                return -1;
            }
            totang += ang;
        }
        if in_plane_e != b.edgecount - 3 {
            return -1;
        }
        let angdiff = (totang.abs() - 3.0 * std::f32::consts::FRAC_PI_2).abs();
        if (self.pro_super_r == PRO_SQUARE_R && angdiff > std::f32::consts::PI / 16.0) || angdiff > std::f32::consts::FRAC_PI_4 {
            return -1;
        }
        if b.edgecount != 3 || b.selcount != 3 {
            return 0;
        }
        1
    }

    /// `tri_corner_adj_vmesh`.
    pub fn tri_corner_adj_vmesh(&mut self, bm: &BMesh, bv: usize) -> VMesh {
        let mut bndv = self.bvs[bv].vmesh.boundstart.unwrap();
        let co0 = self.bnd[bndv].nv.co;
        bndv = self.bnd[bndv].next;
        let co1 = self.bnd[bndv].nv.co;
        bndv = self.bnd[bndv].next;
        let co2 = self.bnd[bndv].nv.co;
        let mat = make_unit_cube_map(co0, co1, co2, co(bm, self.bvs[bv].v));
        let ns = self.seg;
        let ns2 = ns / 2;
        let mut vm = self.make_cube_corner_adj_vmesh();
        for i in 0..3 {
            for j in 0..=ns2 {
                for k in 0..=ns {
                    let c = vm.mv(i, j, k).co;
                    let v = mul_m4_v4(&mat, [c[0], c[1], c[2], 1.0]);
                    vm.mvm(i, j, k).co = [v[0], v[1], v[2]];
                }
            }
        }
        vm
    }

    /// `adj_vmesh`.
    pub fn adj_vmesh(&mut self, bm: &BMesh, bv: usize) -> VMesh {
        let n_bndv = self.bvs[bv].vmesh.count;
        if n_bndv == 3 && self.tri_corner_test(bm, bv) != -1 && self.pro_super_r != PRO_SQUARE_IN_R {
            return self.tri_corner_adj_vmesh(bm, bv);
        }
        let nseg = self.bvs[bv].vmesh.seg;
        let mut vm0 = new_adj_vmesh(n_bndv, 2, self.bvs[bv].vmesh.boundstart);
        let mut bndv = vm0.boundstart.unwrap();
        let mut center = [0f32; 3];
        for i in 0..n_bndv {
            vm0.mvm(i, 0, 0).co = self.bnd[bndv].nv.co;
            vm0.mvm(i, 0, 1).co = self.get_profile_point(&self.bnd[bndv].profile, 1, 2);
            center = add(center, self.bnd[bndv].nv.co);
            bndv = self.bnd[bndv].next;
        }
        center = mul(center, 1.0 / n_bndv as f32);
        let original_vertex = co(bm, self.bvs[bv].v);
        let negative_fullest = add(sub(center, original_vertex), center);
        let mut fullness = self.pro_spacing.fullness;
        let center_direction = sub(original_vertex, center);
        if len_sq(center_direction) > BEVEL_EPSILON_SQ {
            if self.profile_type == PROFILE_CUSTOM {
                fullness *= 2.0;
                vm0.mvm(0, 1, 1).co = madd(negative_fullest, center_direction, fullness);
            } else {
                vm0.mvm(0, 1, 1).co = madd(center, center_direction, fullness);
            }
        } else {
            vm0.mvm(0, 1, 1).co = center;
        }
        vmesh_copy_equiv_verts(&mut vm0);
        let mut vm1 = vm0;
        loop {
            vm1 = self.cubic_subdiv(&mut vm1);
            if vm1.seg >= nseg {
                break;
            }
        }
        if vm1.seg != nseg {
            vm1 = self.interp_vmesh(&vm1, nseg);
        }
        vm1
    }

    /// `snap_to_pipe_profile`.
    pub fn snap_to_pipe_profile(&self, bm: &BMesh, vpipe: usize, midline: bool, c: V3) -> V3 {
        let pro = &self.bnd[vpipe].profile;
        let e = self.bnd[vpipe].ebev.unwrap();
        if compare_v3v3(pro.start, pro.end, BEVEL_EPSILON_D as f32) {
            return pro.start;
        }
        let (v1, v2) = bm.edge_verts(self.e(e).e);
        let edir = sub(co(bm, v1), co(bm, v2));
        let plane = plane_from_point_normal_v3(c, edir);
        let start_plane = closest_to_plane_v3(&plane, pro.start);
        let end_plane = closest_to_plane_v3(&plane, pro.end);
        let middle_plane = closest_to_plane_v3(&plane, pro.middle);
        if let Some(m) = make_unit_square_map(start_plane, middle_plane, end_plane) {
            if let Some(minv) = invert_m4_m4(&m) {
                let p = mul_v3_m4v3(&minv, c);
                let p = snap_to_superellipsoid(p, pro.super_r, midline);
                return mul_v3_m4v3(&m, p);
            }
        }
        closest_to_line_segment_v3(c, start_plane, end_plane)
    }

    /// `pipe_adj_vmesh`.
    pub fn pipe_adj_vmesh(&mut self, bm: &BMesh, bv: usize, vpipe: usize) -> VMesh {
        let mut vm = self.adj_vmesh(bm, bv);
        let n_bndv = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let half_ns = ns / 2;
        let ipipe1 = self.bnd[vpipe].index;
        let ipipe2 = self.bnd[self.bnd[self.bnd[vpipe].next].next].index;
        for i in 0..n_bndv {
            for j in 1..=half_ns {
                for k in 0..=half_ns {
                    if !is_canon(&vm, i, j, k) {
                        continue;
                    }
                    if self.profile_type == PROFILE_CUSTOM {
                        let (p1, p2, f);
                        if i == ipipe1 || i == ipipe2 {
                            if n_bndv == 3 && i == ipipe1 {
                                let ring = j.max(k);
                                p2 = vm.mv(i, 0, ring).co;
                                p1 = vm.mv(i, ring, 0).co;
                                f = (if k < j { j.min(k) as f32 } else { 2.0 * ring as f32 - j as f32 }) / (2.0 * ring as f32);
                            } else {
                                p1 = vm.mv(i, 0, k).co;
                                p2 = vm.mv(if i == ipipe1 { ipipe2 } else { ipipe1 }, 0, ns - k).co;
                                f = j as f32 / ns as f32;
                            }
                        } else {
                            p1 = vm.mv(i, j, 0).co;
                            p2 = vm.mv(i, j, ns).co;
                            f = k as f32 / ns as f32;
                        }
                        vm.mvm(i, j, k).co = interp(p1, p2, f);
                    } else {
                        let even = ns % 2 == 0;
                        let midline = even && k == half_ns && ((i == 0 && j == half_ns) || i == ipipe1 || i == ipipe2);
                        let c = vm.mv(i, j, k).co;
                        vm.mvm(i, j, k).co = self.snap_to_pipe_profile(bm, vpipe, midline, c);
                    }
                }
            }
        }
        vm
    }

    /// `find_face_internal_boundverts`.
    pub fn find_face_internal_boundverts(&self, bm: &BMesh, bv: usize, f: u32) -> Vec<usize> {
        let mut out = Vec::new();
        if f == NIL {
            return out;
        }
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut v = bs;
        loop {
            if face_point_inside_test(bm, f, self.bnd[v].nv.co) {
                out.push(v);
                if out.len() == 3 {
                    break;
                }
            }
            v = self.bnd[v].next;
            if v == bs {
                break;
            }
        }
        out
    }
}

impl Bev {
    /// `projected_boundary_area`.
    pub fn projected_boundary_area(&self, bm: &BMesh, bv: usize, f: u32) -> f32 {
        let vm = &self.bvs[bv].vmesh;
        let r = axis_dominant_rows(bm.f[f].no);
        let (e1, e2) = get_incident_edges(bm, f, self.bvs[bv].v);
        let unsnapped = self.find_face_internal_boundverts(bm, bv, f);
        let bs = vm.boundstart.unwrap();
        let mut v = bs;
        let mut proj: Vec<[f32; 2]> = Vec::with_capacity(vm.count as usize);
        loop {
            let c = co(bm, self.bnd[v].nv.v);
            if unsnapped.contains(&v) {
                proj.push(proj2(&r, c));
            } else {
                let (a1, b1) = bm.edge_verts(e1);
                let (a2, b2) = bm.edge_verts(e2);
                let snap1 = closest_to_line_segment_v3(c, co(bm, a1), co(bm, b1));
                let snap2 = closest_to_line_segment_v3(c, co(bm, a2), co(bm, b2));
                if len_sq_v3v3(snap1, c) <= len_sq_v3v3(snap2, c) {
                    proj.push(proj2(&r, snap1));
                } else {
                    proj.push(proj2(&r, snap2));
                }
            }
            v = self.bnd[v].next;
            if v == bs {
                break;
            }
        }
        area_poly_v2(&proj)
    }

    /// `frep_for_center_poly`.
    pub fn frep_for_center_poly(&self, bm: &BMesh, bv: usize) -> u32 {
        let mut any_bmf = NIL;
        let consider_all_faces = self.bvs[bv].selcount == 1 || self.affect_vertices_odd();
        let mut fchoices: Vec<u32> = Vec::new();
        for i in 0..self.bvs[bv].edges.len() {
            let eh = &self.bvs[bv].edges[i];
            if !eh.is_bev && !consider_all_faces {
                continue;
            }
            let bmf = self.choose_rep_face(bm, &[eh.fprev, eh.fnext]);
            if bmf != NIL {
                if any_bmf == NIL {
                    any_bmf = bmf;
                }
                if !fchoices.contains(&bmf) {
                    if self.has_math_layers && self.projected_boundary_area(bm, bv, bmf) < BEVEL_EPSILON_BIG {
                        continue;
                    }
                    fchoices.push(bmf);
                }
            }
        }
        if fchoices.is_empty() {
            return any_bmf;
        }
        self.choose_rep_face(bm, &fchoices)
    }

    /// `build_center_ngon`.
    pub fn build_center_ngon(&mut self, bm: &mut BMesh, bv: usize, mat_nr: i32) {
        let ns2 = self.bvs[bv].vmesh.seg / 2;
        let bvv = self.bvs[bv].v;
        let (frep, fe1, fe2, unsnapped) = if self.bvs[bv].any_seam {
            let frep = self.frep_for_center_poly(bm, bv);
            let (a, b) = get_incident_edges(bm, frep, bvv);
            (frep, a, b, self.find_face_internal_boundverts(bm, bv, frep))
        } else {
            (NIL, NIL, NIL, Vec::new())
        };
        let mut vv = Vec::new();
        let mut vf = Vec::new();
        let mut ve = Vec::new();
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut v = bs;
        loop {
            let i = self.bnd[v].index;
            let mv = self.bvs[bv].vmesh.mv(i, ns2, ns2).v;
            vv.push(mv);
            if frep != NIL {
                vf.push(frep);
                if unsnapped.contains(&v) {
                    ve.push(NIL);
                } else {
                    ve.push(find_closer_edge(bm, co(bm, mv), fe1, fe2));
                }
            } else {
                vf.push(self.boundvert_rep_face(v).0);
                ve.push(NIL);
            }
            v = self.bnd[v].next;
            if v == bs {
                break;
            }
        }
        let f = self.bev_create_ngon(bm, &vv, Some(&vf[..]), frep, Some(&ve[..]), bvv, None, mat_nr, true);
        self.record_face_kind(f, FKind::Vert);
    }

    /// `build_square_in_vmesh`.
    pub fn build_square_in_vmesh(&mut self, bm: &mut BMesh, bv: usize, vm1: &VMesh) {
        let bvv = self.bvs[bv].v;
        let vm = &mut self.bvs[bv].vmesh;
        let n = vm.count;
        let ns = vm.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        for i in 0..n {
            for k in 1..ns {
                vm.mvm(i, 0, k).co = vm1.mv(i, 0, k).co;
                if i > 0 && k <= ns2 {
                    vm.mvm(i, 0, k).v = vm.mv(i - 1, 0, ns - k).v;
                } else if i == n - 1 && k > ns2 {
                    vm.mvm(i, 0, k).v = vm.mv(0, 0, ns - k).v;
                } else {
                    Bev::create_mesh_bmvert(bm, vm, i, 0, k, bvv);
                }
            }
        }
        if odd != 0 {
            for i in 0..n {
                vm.mvm(i, ns2, ns2).v = vm.mv(i, 0, ns2).v;
            }
            let m = self.mat_nr;
            self.build_center_ngon(bm, bv, m);
        }
    }
}

/// `closer_v3_v3v3v3`.
pub fn closer_v3_v3v3v3(a: V3, b: V3, v: V3) -> V3 {
    if len_sq_v3v3(a, v) <= len_sq_v3v3(b, v) {
        a
    } else {
        b
    }
}

impl Bev {
    /// `square_out_adj_vmesh` (Blender calls it only for an even segment count).
    pub fn square_out_adj_vmesh(&self, bm: &BMesh, bv: usize) -> VMesh {
        let n_bndv = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        let mut ns2inv = 1.0f32 / ns2 as f32;
        let mut vm = new_adj_vmesh(n_bndv, ns, self.bvs[bv].vmesh.boundstart);
        let nb = n_bndv as usize;
        let cl_n = ns2 as usize + 1;
        let mut cl = vec![vec![[0f32; 3]; cl_n]; nb];
        let mut cset = vec![false; nb];
        let bvv = self.bvs[bv].v;
        let bvco = co(bm, bvv);
        let ecos = |e: Eh| {
            let (a, b) = bm.edge_verts(self.e(e).e);
            (co(bm, a), co(bm, b))
        };
        let mut bndv = vm.boundstart.unwrap();
        let mut i = 0usize;
        while i < nb {
            let bndco = self.bnd[bndv].nv.co;
            let e1 = self.bnd[bndv].efirst;
            let e2 = self.bnd[bndv].elast;
            let mut ang_kind = AngleKind::Straight;
            if let (Some(a), Some(b)) = (e1, e2) {
                ang_kind = self.edges_angle_kind(bm, a, b, bvv);
            }
            if self.bnd[bndv].is_patch_start {
                cl[i][0] = mid(self.bnd[bndv].nv.co, self.bnd[self.bnd[bndv].next].nv.co);
                cset[i] = true;
                bndv = self.bnd[bndv].next;
                i += 1;
                // Blender writes past the array when the patch starts at the last index.
                if i < nb {
                    cl[i][0] = mid(self.bnd[bndv].nv.co, self.bnd[self.bnd[bndv].next].nv.co);
                    cset[i] = true;
                }
                bndv = self.bnd[bndv].next;
                i += 1;
            } else if self.bnd[bndv].is_arc_start {
                cl[i][0] = self.bnd[bndv].profile.middle;
                bndv = self.bnd[bndv].next;
                cset[i] = true;
                i += 1;
            } else if ang_kind == AngleKind::Smaller {
                let (e1a, e1b) = ecos(e1.unwrap());
                let (e2a, e2b) = ecos(e2.unwrap());
                let dir1 = sub(e1a, e1b);
                let dir2 = sub(e2a, e2b);
                let co1 = add(bndco, dir1);
                let co2 = add(bndco, dir2);
                let (k1, m1, _) = isect_line_line_v3(e1a, e1b, bndco, co2);
                let (k2, m2, _) = isect_line_line_v3(e2a, e2b, bndco, co1);
                let iprev = if i == 0 { nb - 1 } else { i - 1 };
                if k2 != 0 {
                    if cset[i] {
                        cl[i][0] = closer_v3_v3v3v3(cl[i][0], m2, bvco);
                    } else {
                        cl[i][0] = m2;
                        cset[i] = true;
                    }
                }
                if k1 != 0 {
                    if cset[iprev] {
                        cl[iprev][0] = closer_v3_v3v3v3(cl[iprev][0], m1, bvco);
                    } else {
                        cl[iprev][0] = m1;
                        cset[iprev] = true;
                    }
                }
            }
            bndv = self.bnd[bndv].next;
            i += 1;
        }
        bndv = vm.boundstart.unwrap();
        for i in 0..nb {
            if !cset[i] {
                let e1 = self.bnd[self.bnd[bndv].next].efirst;
                let co1 = self.bnd[bndv].nv.co;
                let co2 = self.bnd[self.bnd[bndv].next].nv.co;
                if let Some(e1) = e1 {
                    let (ea, eb) = ecos(e1);
                    let prev_arc = self.bnd[self.bnd[bndv].prev].is_arc_start;
                    if prev_arc && self.bnd[self.bnd[bndv].next].is_arc_start {
                        let (k, m1, _) = isect_line_line_v3(ea, eb, co1, co2);
                        if k != 0 {
                            cl[i][0] = m1;
                            cset[i] = true;
                        }
                    } else {
                        cl[i][0] = if prev_arc { closest_to_line_segment_v3(co1, ea, eb) } else { closest_to_line_segment_v3(co2, ea, eb) };
                        cset[i] = true;
                    }
                }
                if !cset[i] {
                    cl[i][0] = mid(co1, co2);
                    cset[i] = true;
                }
            }
            bndv = self.bnd[bndv].next;
        }
        // Blender reads an unset `co1` here for an odd count; that path is not used.
        let mut co1 = [0f32; 3];
        let co2 = bvco;
        bndv = vm.boundstart.unwrap();
        for i in 0..nb {
            if odd != 0 {
                let ang = 0.5 * angle_v3v3v3(self.bnd[bndv].nv.co, co1, self.bnd[self.bnd[bndv].next].nv.co);
                let finalfrac = if ang > bevel_small_ang() { (0.5 / ang.sin()).min(0.8) } else { 0.8 };
                ns2inv = 1.0 / (ns2 as f32 + finalfrac);
            }
            co1 = cl[i][0];
            for j in 1..=ns2 as usize {
                cl[i][j] = interp(co1, co2, j as f32 * ns2inv);
            }
            bndv = self.bnd[bndv].next;
        }
        bndv = vm.boundstart.unwrap();
        for i in 0..nb {
            let c1 = self.bnd[bndv].nv.co;
            let c2 = cl[if i == 0 { nb - 1 } else { i - 1 }][0];
            for j in 0..(ns2 + odd) {
                vm.mvm(i as i32, j, 0).co = interp(c1, c2, j as f32 * ns2inv);
            }
            let c2 = cl[i][0];
            for k in 1..=ns2 {
                vm.mvm(i as i32, 0, k).co = interp(c1, c2, k as f32 * ns2inv);
            }
            bndv = self.bnd[bndv].next;
        }
        if odd == 0 {
            vm.mvm(0, ns2, ns2).co = bvco;
        }
        vmesh_copy_equiv_verts(&mut vm);
        for i in 0..nb {
            let im1 = if i == 0 { nb - 1 } else { i - 1 };
            let ii = i as i32;
            for j in 1..(ns2 + odd) {
                for k in 1..=ns2 {
                    let (kind, m1, m2) = isect_line_line_v3(vm.mv(ii, 0, k).co, cl[im1][k as usize], vm.mv(ii, j, 0).co, cl[i][j as usize]);
                    let c = if kind == 0 {
                        interp(vm.mv(ii, 0, k).co, cl[im1][k as usize], j as f32 * ns2inv)
                    } else if kind == 1 {
                        m1
                    } else {
                        mid(m1, m2)
                    };
                    vm.mvm(ii, j, k).co = c;
                }
            }
        }
        vmesh_copy_equiv_verts(&mut vm);
        vm
    }
}

/// `snap_edge_for_center_vmesh_vert`.
fn snap_edge_for_center_vmesh_vert(i: i32, n_bndv: i32, eprev: u32, enext: u32, rep: &[u32], center_frep: u32, beats: &[bool]) -> u32 {
    let previ = ((i + n_bndv - 1) % n_bndv) as usize;
    let nexti = ((i + 1) % n_bndv) as usize;
    if beats[previ] && rep[previ] == center_frep {
        return eprev;
    }
    if !beats[i as usize] && rep[nexti] == center_frep {
        return enext;
    }
    NIL
}
/// `snap_edges_for_vmesh_vert`.
#[allow(clippy::too_many_arguments)]
pub fn snap_edges_for_vmesh_vert(i: i32, j: i32, k: i32, ns: i32, ns2: i32, n_bndv: i32, eprev: u32, enext: u32, enextnext: u32, rep: &[u32], center_frep: u32, beats: &[bool]) -> [u32; 4] {
    let mut r = [NIL; 4];
    for corner in 0..4 {
        if ns % 2 == 0 {
            continue;
        }
        let previ = ((i + n_bndv - 1) % n_bndv) as usize;
        let jj = if corner < 2 { j } else { j + 1 };
        let kk = if corner == 0 || corner == 3 { k } else { k + 1 };
        if jj < ns2 && kk < ns2 {
        } else if jj < ns2 && kk == ns2 {
            if !beats[i as usize] {
                r[corner] = enext;
            }
        } else if jj < ns2 && kk == ns2 + 1 {
            if beats[i as usize] {
                r[corner] = enext;
            }
        } else if jj == ns2 && kk < ns2 {
            if beats[previ] {
                r[corner] = eprev;
            }
        } else if jj == ns2 && kk == ns2 {
            r[corner] = snap_edge_for_center_vmesh_vert(i, n_bndv, eprev, enext, rep, center_frep, beats);
        } else if jj == ns2 && kk == ns2 + 1 {
            let nexti = (i + 1) % n_bndv;
            r[corner] = snap_edge_for_center_vmesh_vert(nexti, n_bndv, enext, enextnext, rep, center_frep, beats);
        }
    }
    r
}

impl Bev {
    /// `bevel_build_rings`.
    #[allow(unused_assignments)] // the C order of assignments is kept
    pub fn bevel_build_rings(&mut self, bm: &mut BMesh, bv: usize, vpipe: Option<usize>) {
        let mat_nr = self.mat_nr;
        let n_bndv = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        let bvv = self.bvs[bv].v;
        let vm1 = if self.pro_super_r == PRO_SQUARE_R && self.bvs[bv].selcount >= 3 && odd == 0 && self.profile_type != PROFILE_CUSTOM {
            self.square_out_adj_vmesh(bm, bv)
        } else if let Some(vp) = vpipe {
            self.pipe_adj_vmesh(bm, bv, vp)
        } else if self.tri_corner_test(bm, bv) == 1 {
            let vm1 = self.tri_corner_adj_vmesh(bm, bv);
            if self.pro_super_r == PRO_SQUARE_IN_R && self.profile_type != PROFILE_CUSTOM {
                self.build_square_in_vmesh(bm, bv, &vm1);
                return;
            }
            vm1
        } else {
            self.adj_vmesh(bm, bv)
        };
        {
            let vm = &mut self.bvs[bv].vmesh;
            for i in 0..n_bndv {
                for j in 0..=ns2 {
                    for k in 0..=ns {
                        if j == 0 && (k == 0 || k == ns) {
                            continue;
                        }
                        if !is_canon(vm, i, j, k) {
                            continue;
                        }
                        vm.mvm(i, j, k).co = vm1.mv(i, j, k).co;
                        Bev::create_mesh_bmvert(bm, vm, i, j, k, bvv);
                    }
                }
            }
            vmesh_copy_equiv_verts(vm);
        }
        let nb = n_bndv as usize;
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut rep = vec![NIL; nb];
        let mut bndv = bs;
        loop {
            rep[self.bnd[bndv].index as usize] = self.boundvert_rep_face(bndv).0;
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        let edge_odd = odd != 0 && self.affect_type == AFFECT_EDGES;
        let mut center_verts = vec![NIL; nb];
        let mut center_edge_snaps = vec![NIL; nb];
        let mut center_face_interps = vec![NIL; nb];
        let mut beats = vec![false; nb];
        let mut center_frep = NIL;
        if edge_odd {
            center_frep = self.frep_for_center_poly(bm, bv);
            for i in 0..nb {
                let inext = (i + 1) % nb;
                let fwinner = self.choose_rep_face(bm, &[rep[i], rep[inext]]);
                beats[i] = fwinner == rep[i];
            }
        }
        let ebe = |s: &Bev, e: Option<Eh>| e.map(|x| s.e(x).e).unwrap_or(NIL);
        bndv = bs;
        loop {
            let i = self.bnd[bndv].index;
            let iu = i as usize;
            let inext = self.bnd[self.bnd[bndv].next].index as usize;
            let f = rep[iu];
            let f2 = rep[inext];
            let fc = if edge_odd { if beats[iu] { f } else { f2 } } else { NIL };
            let (e, eprev, enext) = if self.affect_type == AFFECT_VERTICES {
                (self.bnd[bndv].efirst, self.bnd[self.bnd[bndv].prev].efirst, self.bnd[self.bnd[bndv].next].efirst)
            } else {
                (self.bnd[bndv].ebev, self.bnd[self.bnd[bndv].prev].ebev, self.bnd[self.bnd[bndv].next].ebev)
            };
            let bme = ebe(self, e);
            let bmeprev = ebe(self, eprev);
            let bmenext = ebe(self, enext);
            for j in 0..ns2 {
                for k in 0..(ns2 + odd) {
                    let vm = &self.bvs[bv].vmesh;
                    let bmvs = [vm.mv(i, j, k).v, vm.mv(i, j, k + 1).v, vm.mv(i, j + 1, k + 1).v, vm.mv(i, j + 1, k).v];
                    let mut fr = [NIL; 4];
                    let mut se = [NIL; 4];
                    if self.affect_type == AFFECT_VERTICES {
                        fr = [f2; 4];
                        if j < k {
                            if k == ns2 && j == ns2 - 1 {
                                se[2] = ebe(self, self.bnd[self.bnd[bndv].next].efirst);
                                se[3] = bme;
                            }
                        } else if j == k {
                            se[0] = bme;
                            se[2] = bme;
                            if !self.e(e.unwrap()).is_seam {
                                fr[3] = f;
                            }
                        }
                    } else {
                        fr = [f; 4];
                        if odd != 0 {
                            let b1 = if eprev.map(|x| self.e(x).is_seam).unwrap_or(false) { bmeprev } else { NIL };
                            let b2 = if e.map(|x| self.e(x).is_seam).unwrap_or(false) { bme } else { NIL };
                            let b3 = if enext.map(|x| self.e(x).is_seam).unwrap_or(false) { bmenext } else { NIL };
                            se = snap_edges_for_vmesh_vert(i, j, k, ns, ns2, n_bndv, b1, b2, b3, &rep, center_frep, &beats);
                            if k == ns2 {
                                if e.map(|x| self.e(x).is_seam).unwrap_or(true) {
                                    fr = [fc; 4];
                                } else {
                                    fr = [f, f2, f2, f];
                                }
                                if j == ns2 - 1 {
                                    center_verts[iu] = bmvs[3];
                                    center_edge_snaps[iu] = se[3];
                                    center_face_interps[iu] = if self.bvs[bv].any_seam { center_frep } else { f };
                                }
                            }
                        } else {
                            if k == ns2 - 1 {
                                se[1] = bme;
                            }
                            if j == ns2 - 1 && self.bnd[self.bnd[bndv].prev].ebev.is_some() {
                                se[3] = bmeprev;
                            }
                            se[2] = if se[1] != NIL { se[1] } else { se[3] };
                        }
                    }
                    let r_f = self.bev_create_ngon(bm, &bmvs, Some(&fr[..]), NIL, Some(&se[..]), bvv, None, mat_nr, true);
                    self.record_face_kind(r_f, FKind::Vert);
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        if odd != 0 {
            if self.affect_type == AFFECT_EDGES {
                let frep = if self.bvs[bv].any_seam { self.frep_for_center_poly(bm, bv) } else { NIL };
                let cen_f = self.bev_create_ngon(bm, &center_verts, Some(&center_face_interps[..]), frep, Some(&center_edge_snaps[..]), bvv, None, mat_nr, true);
                self.record_face_kind(cen_f, FKind::Vert);
            } else {
                self.build_center_ngon(bm, bv, mat_nr);
            }
        }
    }
}

impl Bev {
    /// `bevel_build_cutoff`.
    pub fn bevel_build_cutoff(&mut self, bm: &mut BMesh, bv: usize) {
        let n_bndv = self.bvs[bv].vmesh.count;
        let bvv = self.bvs[bv].v;
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut bndv = bs;
        loop {
            let i = self.bnd[bndv].index;
            let prev = self.bnd[bndv].prev;
            let mut down = cross(self.bnd[bndv].profile.plane_no, self.bnd[prev].profile.plane_no);
            if dot(down, bm.v[bvv].no) > 0.0 {
                down = neg(down);
            }
            let length = (self.bnd[bndv].profile.height / 2.0f32.sqrt() + self.bnd[prev].profile.height / 2.0f32.sqrt()) / 2.0;
            let new_vert = madd(self.bnd[bndv].nv.co, down, length);
            let pi = self.bnd[prev].index;
            let vm = &mut self.bvs[bv].vmesh;
            vm.mvm(i, 1, 0).co = new_vert;
            vm.mvm(pi, 1, 1).co = new_vert;
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        let mut build_center_face = true;
        {
            let vm = &self.bvs[bv].vmesh;
            if n_bndv == 3 {
                build_center_face &= len_sq_v3v3(vm.mv(0, 1, 0).co, vm.mv(1, 1, 0).co) > BEVEL_EPSILON;
                build_center_face &= len_sq_v3v3(vm.mv(0, 1, 0).co, vm.mv(2, 1, 0).co) > BEVEL_EPSILON;
                build_center_face &= len_sq_v3v3(vm.mv(1, 1, 0).co, vm.mv(2, 1, 0).co) > BEVEL_EPSILON;
            }
        }
        if build_center_face {
            loop {
                let i = self.bnd[bndv].index;
                let pi = self.bnd[self.bnd[bndv].prev].index;
                let vm = &mut self.bvs[bv].vmesh;
                Bev::create_mesh_bmvert(bm, vm, i, 1, 0, bvv);
                vm.mvm(pi, 1, 1).v = vm.mv(i, 1, 0).v;
                bndv = self.bnd[bndv].next;
                if bndv == bs {
                    break;
                }
            }
        } else {
            let vm = &mut self.bvs[bv].vmesh;
            Bev::create_mesh_bmvert(bm, vm, 0, 1, 0, bvv);
            for i in 1..n_bndv {
                vm.mvm(i, 1, 0).v = vm.mv(0, 1, 0).v;
            }
        }
        bndv = bs;
        let seg = self.seg;
        let mat = self.mat_nr;
        loop {
            let i = self.bnd[bndv].index;
            let vm = &self.bvs[bv].vmesh;
            let mut fv = vec![vm.mv(i, 1, 0).v];
            for k in 0..seg + 1 {
                fv.push(vm.mv(i, 0, k).v);
            }
            if build_center_face {
                fv.push(vm.mv(i, 1, 1).v);
            }
            self.bev_create_ngon(bm, &fv, None, NIL, None, bvv, None, mat, true);
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        if build_center_face {
            let fv: Vec<u32> = (0..n_bndv).map(|i| self.bvs[bv].vmesh.mv(i, 1, 0).v).collect();
            self.bev_create_ngon(bm, &fv, None, NIL, None, bvv, None, mat, true);
        }
    }

    /// `bevel_build_poly`.
    pub fn bevel_build_poly(&mut self, bm: &mut BMesh, bv: usize) -> u32 {
        let bvv = self.bvs[bv].v;
        let (repface, re1, re2, unsnapped) = if self.bvs[bv].any_seam {
            let r = self.frep_for_center_poly(bm, bv);
            let (a, b) = get_incident_edges(bm, r, bvv);
            (r, a, b, self.find_face_internal_boundverts(bm, bv, r))
        } else {
            (NIL, NIL, NIL, Vec::new())
        };
        let mut bmverts = Vec::new();
        let mut bmedges = Vec::new();
        let mut bmfaces = Vec::new();
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut bndv = bs;
        loop {
            let nvv = self.bnd[bndv].nv.v;
            bmverts.push(nvv);
            if repface != NIL {
                bmfaces.push(repface);
                if unsnapped.contains(&bndv) {
                    bmedges.push(NIL);
                } else {
                    bmedges.push(find_closer_edge(bm, co(bm, nvv), re1, re2));
                }
            } else {
                bmfaces.push(self.boundvert_rep_face(bndv).0);
                bmedges.push(NIL);
            }
            if let Some(eb) = self.bnd[bndv].ebev {
                let seg = self.e(eb).seg;
                if seg > 1 {
                    for k in 1..seg {
                        let mv = self.bvs[bv].vmesh.mv(self.bnd[bndv].index, 0, k).v;
                        bmverts.push(mv);
                        if repface != NIL {
                            bmfaces.push(repface);
                            let fe = find_closer_edge(bm, co(bm, mv), re1, re2);
                            bmedges.push(if k < seg / 2 { NIL } else { fe });
                        } else {
                            bmfaces.push(self.boundvert_rep_face(bndv).0);
                            bmedges.push(NIL);
                        }
                    }
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        if bmverts.len() > 2 {
            let mat = self.mat_nr;
            let f = self.bev_create_ngon(bm, &bmverts, Some(&bmfaces[..]), repface, Some(&bmedges[..]), bvv, None, mat, true);
            self.record_face_kind(f, FKind::Vert);
            f
        } else {
            NIL
        }
    }

    /// `bevel_build_trifan`.
    pub fn bevel_build_trifan(&mut self, bm: &mut BMesh, bv: usize) {
        let mut f = self.bevel_build_poly(bm, bv);
        if f == NIL {
            return;
        }
        let mut l_fan = bm.l[bm.f[f].l_first].prev;
        let v_fan = bm.l[l_fan].v;
        while bm.f[f].len > 3 {
            let lb = bm.l[bm.l[l_fan].next].next;
            let (f_new, l_new) = bm.face_split(f, l_fan, lb, None, false);
            Bev::flag_out_edge(bm, bm.l[l_new].e);
            if bm.f[f_new].len > bm.f[f].len {
                f = f_new;
                if bm.l[l_new].v == v_fan {
                    l_fan = l_new;
                } else if bm.l[bm.l[l_new].next].v == v_fan {
                    l_fan = bm.l[l_new].next;
                } else if bm.l[bm.l[l_new].prev].v == v_fan {
                    l_fan = bm.l[l_new].prev;
                }
            } else if bm.l[l_fan].v == v_fan {
            } else if bm.l[bm.l[l_fan].next].v == v_fan {
                l_fan = bm.l[l_fan].next;
            } else if bm.l[bm.l[l_fan].prev].v == v_fan {
                l_fan = bm.l[l_fan].prev;
            }
            self.record_face_kind(f_new, FKind::Vert);
        }
    }

    /// `bevel_vert_two_edges`.
    pub fn bevel_vert_two_edges(&mut self, bm: &mut BMesh, bv: usize) {
        let bvv = self.bvs[bv].v;
        let ns = self.bvs[bv].vmesh.seg;
        let v1 = self.bvs[bv].vmesh.mv(0, 0, 0).v;
        let v2 = self.bvs[bv].vmesh.mv(1, 0, 0).v;
        if ns > 1 {
            let bndv = self.bvs[bv].vmesh.boundstart.unwrap();
            {
                let pro = &mut self.bnd[bndv].profile;
                pro.super_r = self.pro_super_r;
                pro.start = co(bm, v1);
                pro.end = co(bm, v2);
                pro.middle = co(bm, bvv);
                pro.plane_co = [0.0; 3];
                pro.plane_no = [0.0; 3];
                pro.proj_dir = [0.0; 3];
            }
            for k in 1..ns {
                let c = self.get_profile_point(&self.bnd[bndv].profile, k, ns);
                let vm = &mut self.bvs[bv].vmesh;
                vm.mvm(0, 0, k).co = c;
                Bev::create_mesh_bmvert(bm, vm, 0, 0, k, bvv);
            }
            let vm = &mut self.bvs[bv].vmesh;
            vm.mvm(0, 0, ns).co = co(bm, v2);
            for k in 1..ns {
                vm.copy_mesh_vert(1, 0, ns - k, 0, 0, k);
            }
        }
        let has_face = bm.vert_edges(bvv).iter().any(|&e| bm.e[e].l != NIL);
        if !has_face {
            let e_eg = self.bvs[bv].edges[0].e;
            for k in 0..ns {
                let a = self.bvs[bv].vmesh.mv(0, 0, k).v;
                let b = self.bvs[bv].vmesh.mv(0, 0, k + 1).v;
                let bme = bm.edge_create(a, b, Some(e_eg), true);
                if bme != NIL {
                    Bev::flag_out_edge(bm, bme);
                }
            }
        }
    }
}

impl Bev {
    /// `build_vmesh`.
    pub fn build_vmesh(&mut self, bm: &mut BMesh, bv: usize) {
        let bvv = self.bvs[bv].v;
        let n = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let ns2 = ns / 2;
        self.bvs[bv].vmesh.mesh = vec![NewVert::default(); (n * (ns2 + 1) * (ns + 1)) as usize];
        let weld = self.bvs[bv].selcount == 2 && self.bvs[bv].vmesh.count == 2;
        let mut weld1: Option<usize> = None;
        let mut weld2: Option<usize> = None;
        let bs = self.bvs[bv].vmesh.boundstart.unwrap();
        let mut bndv = bs;
        loop {
            let i = self.bnd[bndv].index;
            let c = self.bnd[bndv].nv.co;
            {
                let vm = &mut self.bvs[bv].vmesh;
                vm.mvm(i, 0, 0).co = c;
                Bev::create_mesh_bmvert(bm, vm, i, 0, 0, bvv);
            }
            self.bnd[bndv].nv.v = self.bvs[bv].vmesh.mv(i, 0, 0).v;
            if weld && self.bnd[bndv].ebev.is_some() {
                if weld1.is_none() {
                    weld1 = Some(bndv);
                } else {
                    weld2 = Some(bndv);
                    self.set_profile_params(bm, bv, weld1.unwrap());
                    self.set_profile_params(bm, bv, bndv);
                    self.move_weld_profile_planes(co(bm, bvv), weld1.unwrap(), bndv);
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        self.calculate_vm_profiles(bm, bv, bs);
        bndv = bs;
        loop {
            let i = self.bnd[bndv].index;
            let ni = self.bnd[self.bnd[bndv].next].index;
            self.bvs[bv].vmesh.copy_mesh_vert(i, 0, ns, ni, 0, 0);
            if self.bvs[bv].vmesh.mesh_kind != MeshKind::Adj {
                for k in 1..ns {
                    if self.bnd[bndv].ebev.is_some() {
                        let c = self.get_profile_point(&self.bnd[bndv].profile, k, ns);
                        let vm = &mut self.bvs[bv].vmesh;
                        vm.mvm(i, 0, k).co = c;
                        if !weld {
                            Bev::create_mesh_bmvert(bm, vm, i, 0, k, bvv);
                        }
                    } else if n == 2 {
                        self.bvs[bv].vmesh.copy_mesh_vert(i, 0, k, 1 - i, 0, ns - k);
                    }
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == bs {
                break;
            }
        }
        if weld {
            let (w1, w2) = (weld1.unwrap(), weld2.unwrap());
            let (i1, i2) = (self.bnd[w1].index, self.bnd[w2].index);
            let (r1, r2) = (self.bnd[w1].profile.super_r, self.bnd[w2].profile.super_r);
            let custom = self.profile_type == PROFILE_CUSTOM;
            let vm = &mut self.bvs[bv].vmesh;
            vm.mesh_kind = MeshKind::None;
            for k in 1..ns {
                let a = vm.mv(i1, 0, k).co;
                let b = vm.mv(i2, 0, ns - k).co;
                let c = if custom {
                    mid(a, b)
                } else if r1 == PRO_LINE_R && r2 != PRO_LINE_R {
                    b
                } else if r2 == PRO_LINE_R && r1 != PRO_LINE_R {
                    a
                } else {
                    mid(a, b)
                };
                vm.mvm(i1, 0, k).co = c;
                Bev::create_mesh_bmvert(bm, vm, i1, 0, k, bvv);
            }
            for k in 1..ns {
                vm.copy_mesh_vert(i2, 0, ns - k, i1, 0, k);
            }
        }
        let mut vpipe = None;
        let cnt = self.bvs[bv].vmesh.count;
        if (cnt == 3 || cnt == 4) && self.seg > 1 {
            vpipe = self.pipe_test(bm, bv);
            if vpipe.is_some() {
                self.bvs[bv].vmesh.mesh_kind = MeshKind::Adj;
            }
        }
        match self.bvs[bv].vmesh.mesh_kind {
            MeshKind::None => {
                if n == 2 && self.affect_type == AFFECT_VERTICES {
                    self.bevel_vert_two_edges(bm, bv);
                }
            }
            MeshKind::Poly => {
                self.bevel_build_poly(bm, bv);
            }
            MeshKind::Adj => self.bevel_build_rings(bm, bv, vpipe),
            MeshKind::TriFan => self.bevel_build_trifan(bm, bv),
            MeshKind::Cutoff => self.bevel_build_cutoff(bm, bv),
        }
    }
}
