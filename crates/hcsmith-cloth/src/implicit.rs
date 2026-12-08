//! Port of `source/blender/simulation/intern/implicit_blender.cc` (Blender fbe6228, GPL-2.0-or-later):
//! the sparse symmetric 3x3-block matrix, the filtered conjugate gradient (`cg_filtered`),
//! implicit Euler velocity solve and the cloth forces with their Jacobians.
//! The cloth root frame is the identity (`SIM_mass_spring_set_rest_transform` with `I3`), so the
//! world/root transforms are left out. Hair-only code is not ported.

use crate::geom::*;

/// `fmatrix3x3`: one 3x3 block at (row r, column c).
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub m: M3,
    pub r: u32,
    pub c: u32,
}

/// Big sparse matrix: `vcount` diagonal blocks then `scount` off-diagonal blocks.
#[derive(Clone, Debug)]
pub struct BigMatrix {
    pub b: Vec<Block>,
    pub vcount: usize,
    pub scount: usize,
}

impl BigMatrix {
    /// `create_bfmatrix`
    pub fn new(verts: usize, springs: usize) -> BigMatrix {
        let mut b = vec![Block { m: Z3, r: 0, c: 0 }; verts + springs];
        for (i, blk) in b.iter_mut().enumerate().take(verts) {
            blk.r = i as u32;
            blk.c = i as u32;
        }
        BigMatrix { b, vcount: verts, scount: springs }
    }
}

/// Solver result (`ImplicitSolverResult`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SolverResult {
    pub success: bool,
    pub iterations: u32,
    pub error: f32,
}

/// `Implicit_Data`
pub struct ImplicitData {
    pub m: BigMatrix,
    pub f: Vec<V3>,
    pub dfdv: BigMatrix,
    pub dfdx: BigMatrix,
    pub num_blocks: usize,
    pub x: Vec<V3>,
    pub xnew: Vec<V3>,
    pub v: Vec<V3>,
    pub vnew: Vec<V3>,
    pub b: Vec<V3>,
    pub a: BigMatrix,
    pub dv: Vec<V3>,
    pub z: Vec<V3>,
    /// Filter matrix S: diagonal blocks only.
    pub s: Vec<M3>,
}

/// `dot_lfvector` (serial, float accumulator, like Blender).
#[inline]
fn dot_lf(a: &[V3], b: &[V3]) -> f32 {
    let mut t = 0.0f32;
    for i in 0..a.len() {
        t += dot(a[i], b[i]);
    }
    t
}

/// `muladd_fmatrix_fvector`
#[inline(always)]
fn muladd_m(to: &mut V3, m: &M3, from: V3) {
    to[0] += dot(m[0], from);
    to[1] += dot(m[1], from);
    to[2] += dot(m[2], from);
}
/// `muladd_fmatrixT_fvector`
#[inline(always)]
fn muladd_mt(to: &mut V3, m: &M3, f: V3) {
    to[0] += m[0][0] * f[0] + m[1][0] * f[1] + m[2][0] * f[2];
    to[1] += m[0][1] * f[0] + m[1][1] * f[1] + m[2][1] * f[2];
    to[2] += m[0][2] * f[0] + m[1][2] * f[1] + m[2][2] * f[2];
}

/// `mul_bfmatrix_lfvector`: sparse symmetric matrix times long vector.
pub fn mul_bf_lf(to: &mut [V3], from: &BigMatrix, v: &[V3], temp: &mut [V3]) {
    let vc = from.vcount;
    for t in to.iter_mut() {
        *t = ZERO3;
    }
    for t in temp.iter_mut() {
        *t = ZERO3;
    }
    for blk in &from.b[vc..vc + from.scount] {
        muladd_mt(&mut to[blk.c as usize], &blk.m, v[blk.r as usize]);
    }
    for blk in &from.b[..vc + from.scount] {
        muladd_m(&mut temp[blk.r as usize], &blk.m, v[blk.c as usize]);
    }
    for i in 0..vc {
        to[i] = add(to[i], temp[i]);
    }
}

/// `filter`: V[i] = S[i] * V[i]
#[inline]
fn filter(v: &mut [V3], s: &[M3]) {
    for i in 0..s.len() {
        v[i] = m3_mul_v3(&s[i], v[i]);
    }
}

impl ImplicitData {
    /// `SIM_mass_spring_solver_create`
    pub fn new(numverts: usize, numsprings: usize) -> ImplicitData {
        ImplicitData {
            m: BigMatrix::new(numverts, numsprings),
            f: vec![ZERO3; numverts],
            dfdv: BigMatrix::new(numverts, numsprings),
            dfdx: BigMatrix::new(numverts, numsprings),
            num_blocks: 0,
            x: vec![ZERO3; numverts],
            xnew: vec![ZERO3; numverts],
            v: vec![ZERO3; numverts],
            vnew: vec![ZERO3; numverts],
            b: vec![ZERO3; numverts],
            a: BigMatrix::new(numverts, numsprings),
            dv: vec![ZERO3; numverts],
            z: vec![ZERO3; numverts],
            s: vec![Z3; numverts],
        }
    }
    pub fn n(&self) -> usize {
        self.x.len()
    }

    /// `SIM_mass_spring_set_vertex_mass`
    pub fn set_vertex_mass(&mut self, i: usize, mass: f32) {
        self.m.b[i].m = m3_mul_f(&I3, mass);
    }

    /// `SIM_mass_spring_clear_constraints`
    pub fn clear_constraints(&mut self) {
        for i in 0..self.n() {
            self.s[i] = I3;
            self.z[i] = ZERO3;
        }
    }
    /// `SIM_mass_spring_add_constraint_ndof0`
    pub fn add_constraint_ndof0(&mut self, i: usize, dv: V3) {
        self.s[i] = Z3;
        self.z[i] = dv;
    }

    /// `SIM_mass_spring_clear_forces`
    pub fn clear_forces(&mut self) {
        for f in self.f.iter_mut() {
            *f = ZERO3;
        }
        for blk in self.dfdx.b.iter_mut() {
            blk.m = Z3;
        }
        for blk in self.dfdv.b.iter_mut() {
            blk.m = Z3;
        }
        self.num_blocks = 0;
    }

    /// `SIM_mass_spring_add_block`
    fn add_block(&mut self, v1: usize, v2: usize) -> usize {
        let s = self.m.vcount + self.num_blocks;
        assert!(s < self.m.vcount + self.m.scount, "cloth: more matrix blocks than springs (internal error)");
        self.num_blocks += 1;
        for mat in [&mut self.m, &mut self.dfdx, &mut self.dfdv, &mut self.a] {
            mat.b[s].r = v1 as u32;
            mat.b[s].c = v2 as u32;
        }
        s
    }

    /// `SIM_mass_spring_solve_velocities`: A = M - dt dF/dV - dt^2 dF/dX, B = dt (F + dt dF/dX V).
    pub fn solve_velocities(&mut self, dt: f32) -> SolverResult {
        let n = self.n();
        let mut dfdxmv = vec![ZERO3; n];
        let mut temp = vec![ZERO3; n];
        for d in self.dv.iter_mut() {
            *d = ZERO3;
        }
        // cp_bfmatrix(A, M)
        self.a.b.copy_from_slice(&self.m.b);
        // subadd_bfmatrixS_bfmatrixS(A, dFdV, dt, dFdX, dt*dt)
        let dt2 = dt * dt;
        for i in 0..self.a.b.len() {
            let a = &mut self.a.b[i].m;
            let fv = &self.dfdv.b[i].m;
            let fx = &self.dfdx.b[i].m;
            for r in 0..3 {
                for c in 0..3 {
                    a[r][c] -= fv[r][c] * dt + fx[r][c] * dt2;
                }
            }
        }
        mul_bf_lf(&mut dfdxmv, &self.dfdx, &self.v, &mut temp);
        for i in 0..n {
            let f = self.f[i];
            let d = dfdxmv[i];
            self.b[i] = [f[0] * dt + d[0] * dt2, f[1] * dt + d[1] * dt2, f[2] * dt + d[2] * dt2];
        }
        let res = cg_filtered(&mut self.dv, &self.a, &self.b, &self.z, &self.s);
        for i in 0..n {
            self.vnew[i] = add(self.v[i], self.dv[i]);
        }
        res
    }

    /// `SIM_mass_spring_solve_positions`
    pub fn solve_positions(&mut self, dt: f32) {
        for i in 0..self.n() {
            let x = self.x[i];
            let v = self.vnew[i];
            self.xnew[i] = [x[0] + v[0] * dt, x[1] + v[1] * dt, x[2] + v[2] * dt];
        }
    }
    /// `SIM_mass_spring_apply_result`
    pub fn apply_result(&mut self) {
        self.x.copy_from_slice(&self.xnew);
        self.v.copy_from_slice(&self.vnew);
    }

    // ------------------------------------------------------------ forces

    /// `SIM_mass_spring_force_gravity`
    pub fn force_gravity(&mut self, i: usize, mass: f32, g: V3) {
        let f = mul(g, mass);
        add_to(&mut self.f[i], f);
    }

    /// `SIM_mass_spring_force_drag`
    pub fn force_drag(&mut self, drag: f32) {
        for i in 0..self.n() {
            madd(&mut self.f[i], self.v[i], -drag);
            let tmp = m3_mul_f(&I3, -drag);
            self.dfdv.b[i].m = m3_add(&self.dfdv.b[i].m, &tmp);
        }
    }

    /// `spring_length`: (extent, dir, length, vel)
    #[inline]
    fn spring_length(&self, i: usize, j: usize) -> (V3, f32, V3) {
        let extent = sub(self.x[j], self.x[i]);
        let vel = sub(self.v[j], self.v[i]);
        let length = len(extent);
        let dir = if length > ALMOST_ZERO { mul(extent, 1.0 / length) } else { ZERO3 };
        (dir, length, vel)
    }

    /// `apply_spring`
    fn apply_spring(&mut self, i: usize, j: usize, f: V3, dfdx: &M3, dfdv: &M3) {
        let block_ij = self.add_block(i, j);
        add_to(&mut self.f[i], f);
        sub_from(&mut self.f[j], f);
        self.dfdx.b[i].m = m3_add(&self.dfdx.b[i].m, dfdx);
        self.dfdx.b[j].m = m3_add(&self.dfdx.b[j].m, dfdx);
        self.dfdx.b[block_ij].m = m3_sub(&self.dfdx.b[block_ij].m, dfdx);
        self.dfdv.b[i].m = m3_add(&self.dfdv.b[i].m, dfdv);
        self.dfdv.b[j].m = m3_add(&self.dfdv.b[j].m, dfdv);
        self.dfdv.b[block_ij].m = m3_sub(&self.dfdv.b[block_ij].m, dfdv);
    }

    /// `SIM_mass_spring_force_spring_linear`
    #[allow(clippy::too_many_arguments)]
    pub fn force_spring_linear(
        &mut self,
        i: usize,
        j: usize,
        restlen: f32,
        stiffness_tension: f32,
        damping_tension: f32,
        stiffness_compression: f32,
        damping_compression: f32,
        resist_compress: bool,
        new_compress: bool,
        clamp_force: f32,
    ) -> bool {
        let (dir, length, vel) = self.spring_length(i, j);
        let damping;
        let mut f;
        let dfdx;
        if (length >= restlen && length > 0.0) || resist_compress {
            damping = damping_tension;
            let mut stretch_force = stiffness_tension * (length - restlen);
            if clamp_force > 0.0 && stretch_force > clamp_force {
                stretch_force = clamp_force;
            }
            f = mul(dir, stretch_force);
            dfdx = dfdx_spring(dir, length, restlen, stiffness_tension);
        } else if new_compress {
            let kb = stiffness_compression;
            let cb = kb;
            damping = damping_compression;
            f = mul(dir, fbstar(length, restlen, kb, cb));
            dfdx = m3_mul_f(&outer(dir, dir), fbstar_jacobi(length, restlen, kb, cb));
        } else {
            return false;
        }
        madd(&mut f, dir, damping * dot(vel, dir));
        let dfdv = dfdv_damp(dir, damping);
        self.apply_spring(i, j, f, &dfdx, &dfdv);
        true
    }

    /// `SIM_mass_spring_force_spring_bending` (Choi and Ko 2005, linear bending model).
    pub fn force_spring_bending(&mut self, i: usize, j: usize, restlen: f32, kb: f32, cb: f32) -> bool {
        let (dir, length, _vel) = self.spring_length(i, j);
        if length < restlen {
            let f = mul(dir, fbstar(length, restlen, kb, cb));
            let dfdx = m3_mul_f(&outer(dir, dir), fbstar_jacobi(length, restlen, kb, cb));
            self.apply_spring(i, j, f, &dfdx, &Z3);
            return true;
        }
        false
    }

    /// `poly_avg`
    #[inline]
    fn poly_avg(data: &[V3], inds: &[u32]) -> V3 {
        let fact = 1.0 / inds.len() as f32;
        let mut r = ZERO3;
        for &k in inds {
            madd(&mut r, data[k as usize], fact);
        }
        r
    }

    /// `SIM_mass_spring_force_spring_angular` (explicit force, no Jacobian, like Blender).
    #[allow(clippy::too_many_arguments)]
    pub fn force_spring_angular(&mut self, i: usize, j: usize, i_a: &[u32], i_b: &[u32], restang: f32, stiffness: f32, damping: f32) -> bool {
        // spring_angle
        let mid_a = Self::poly_avg(&self.x, i_a);
        let dir_a = normal_tri(self.x[j], self.x[i], mid_a).0;
        let mid_b = Self::poly_avg(&self.x, i_b);
        let dir_b = normal_tri(self.x[i], self.x[j], mid_b).0;
        let dir_e = normalize(sub(self.x[i], self.x[j])).0;
        let angle = bend_angle(dir_a, dir_b, dir_e);
        let mut vel_a = Self::poly_avg(&self.v, i_a);
        let mut vel_b = Self::poly_avg(&self.v, i_b);
        let vi = self.v[i];
        let vj = self.v[j];
        let vel_e = [(vi[0] + vj[0]) * 0.5, (vi[1] + vj[1]) * 0.5, (vi[2] + vj[2]) * 0.5];
        sub_from(&mut vel_a, vel_e);
        sub_from(&mut vel_b, vel_e);

        let mut force = stiffness * (angle - restang);
        force += -damping * (dot(vel_a, dir_a) + dot(vel_b, dir_b));
        let f_a = mul(dir_a, force / i_a.len() as f32);
        let f_b = mul(dir_b, force / i_b.len() as f32);
        for &x in i_a {
            add_to(&mut self.f[x as usize], f_a);
        }
        for &x in i_b {
            add_to(&mut self.f[x as usize], f_b);
        }
        let f_a = mul(dir_a, force * 0.5);
        let f_b = mul(dir_b, force * 0.5);
        let f_e = add(f_a, f_b);
        sub_from(&mut self.f[i], f_e);
        sub_from(&mut self.f[j], f_e);
        true
    }

    /// `SIM_mass_spring_force_spring_goal`
    pub fn force_spring_goal(&mut self, i: usize, goal_x: V3, goal_v: V3, stiffness: f32, damping: f32) -> bool {
        let extent = sub(goal_x, self.x[i]);
        let vel = sub(goal_v, self.v[i]);
        let (dir, length) = normalize(extent);
        if length > ALMOST_ZERO {
            let mut f = mul(dir, stiffness * length);
            madd(&mut f, dir, damping * dot(vel, dir));
            let dfdx = dfdx_spring(dir, length, 0.0, stiffness);
            let dfdv = dfdv_damp(dir, damping);
            add_to(&mut self.f[i], f);
            self.dfdx.b[i].m = m3_add(&self.dfdx.b[i].m, &dfdx);
            self.dfdv.b[i].m = m3_add(&self.dfdv.b[i].m, &dfdv);
            return true;
        }
        false
    }
}

/// `bend_angle`
#[inline]
pub fn bend_angle(dir_a: V3, dir_b: V3, dir_e: V3) -> f32 {
    let cos = dot(dir_a, dir_b);
    let tmp = cross(dir_a, dir_b);
    let sin = dot(tmp, dir_e);
    sin.atan2(cos)
}

/// `dfdx_spring`
#[inline]
fn dfdx_spring(dir: V3, length: f32, l: f32, k: f32) -> M3 {
    let mut to = outer(dir, dir);
    to = m3_sub(&I3, &to);
    to = m3_mul_f(&to, l / length);
    to = m3_sub(&to, &I3);
    m3_mul_f(&to, k)
}
/// `dfdv_damp`
#[inline]
fn dfdv_damp(dir: V3, damping: f32) -> M3 {
    m3_mul_f(&outer(dir, dir), -damping)
}
#[inline]
fn fb(length: f32, l: f32) -> f32 {
    let x = length / l;
    let xx = x * x;
    let xxx = xx * x;
    let xxxx = xxx * x;
    -11.541 * xxxx + 34.193 * xxx - 39.083 * xx + 23.116 * x - 9.713
}
#[inline]
fn fbderiv(length: f32, l: f32) -> f32 {
    let x = length / l;
    let xx = x * x;
    let xxx = xx * x;
    -46.164 * xxx + 102.579 * xx - 78.166 * x + 23.116
}
#[inline]
fn fbstar(length: f32, l: f32, kb: f32, cb: f32) -> f32 {
    let tempfb = kb * fb(length, l);
    let fbstar = cb * (length - l);
    if tempfb < fbstar { fbstar } else { tempfb }
}
#[inline]
fn fbstar_jacobi(length: f32, l: f32, kb: f32, cb: f32) -> f32 {
    let tempfb = kb * fb(length, l);
    let fbstar = cb * (length - l);
    if tempfb < fbstar { -cb } else { -kb * fbderiv(length, l) }
}

/// `cg_filtered`: conjugate gradient with the constraint filter S (Baraff and Witkin 1998).
/// Tolerance 0.01 (relative), at most 100 iterations, like Blender.
pub fn cg_filtered(ldv: &mut [V3], la: &BigMatrix, lb: &[V3], z: &[V3], s: &[M3]) -> SolverResult {
    let looplimit = 100u32;
    let eps = 0.01f32;
    let n = la.vcount;
    let mut fb = lb.to_vec();
    let mut adv = vec![ZERO3; n];
    let mut r = vec![ZERO3; n];
    let mut q = vec![ZERO3; n];
    let mut temp = vec![ZERO3; n];
    ldv.copy_from_slice(z);
    filter(&mut fb, s);
    let bnorm2 = dot_lf(&fb, &fb);
    let delta_target = eps * eps * bnorm2;
    mul_bf_lf(&mut adv, la, ldv, &mut temp);
    for i in 0..n {
        r[i] = sub(lb[i], adv[i]);
    }
    filter(&mut r, s);
    let mut c = r.clone();
    filter(&mut c, s);
    let mut delta_new = dot_lf(&r, &c);
    let mut count = 0u32;
    while delta_new > delta_target && count < looplimit {
        mul_bf_lf(&mut q, la, &c, &mut temp);
        filter(&mut q, s);
        let alpha = delta_new / dot_lf(&c, &q);
        for i in 0..n {
            ldv[i] = madd3(ldv[i], c[i], alpha);
        }
        for i in 0..n {
            r[i] = madd3(r[i], q[i], -alpha);
        }
        // s = P^-1 r with P = I
        let delta_old = delta_new;
        delta_new = dot_lf(&r, &r);
        let k = delta_new / delta_old;
        for i in 0..n {
            c[i] = madd3(r[i], c[i], k);
        }
        filter(&mut c, s);
        count += 1;
    }
    SolverResult { success: count < looplimit, iterations: count, error: if bnorm2 > 0.0 { (delta_new / bnorm2).sqrt() } else { 0.0 } }
}
