//! Stroke cache, symmetry passes and the brush kernels (`calc_faces` variants only).
//!
//! Ported from Blender 5.2 (fbe6228), GPL-2.0-or-later. Source: `source/blender/editors/sculpt_paint/mesh/`:
//! - sculpt.cc: `calc_factors_common_mesh_indexed` (6911), `calc_area_normal_and_center` + node fn (1522-2300),
//!   `calc_brush_plane` (3048), `update_sculpt_normal` (2720), `do_brush_action` (3405),
//!   `cache_calc_brushdata_symm` (3676), `do_symmetrical_brush_actions` (3844), `brush_delta_update` (4220),
//!   `restore_from_undo_step_if_necessary` (5169), `project_translations` (7711), `clip_and_lock_translations` (7737, locks only).
//! - brushes/draw.cc, inflate.cc, smooth.cc (+ sculpt_smooth.cc), crease.cc, clay_strips.cc, plane.cc, grab.cc,
//!   pinch.cc, layer.cc, mask.cc.
//! Not ported: radial symmetry, tiling, symmetry feather, brush textures, auto-masking, hidden faces, tilt,
//! plane stabilizer (identity at the preset values 0), mirror-modifier clipping, grids and BMesh variants.

use crate::brush::{Brush, BrushType, apply_hardness, cube_distance};
use crate::mesh::SculptMesh;
use glam::DVec3;

/// One dab, in object local Z-up space.
#[derive(Clone, Copy, Debug)]
pub struct Dab {
    pub location: DVec3,
    pub pressure: f64,
    pub radius: f64,
    /// Unit vector from the surface toward the viewer (Blender `view_normal`).
    pub view_normal: DVec3,
}

#[derive(Clone, Debug, Default)]
pub struct StrokeCache {
    pub radius: f64,
    pub pressure: f64,
    pub bstrength: f64,
    pub location: DVec3,
    pub location_symm: DVec3,
    pub grab_delta: DVec3,
    pub grab_delta_symm: DVec3,
    pub old_grab_location: DVec3,
    pub orig_grab_location: DVec3,
    pub view_normal: DVec3,
    pub view_normal_symm: DVec3,
    pub sculpt_normal: DVec3,
    pub sculpt_normal_symm: DVec3,
    pub last_center: DVec3,
    pub mirror_pass: u8,
    pub first_time: bool,
    pub initial_direction_flipped: bool,
    pub layer_disp: Vec<f64>,
    pub orig_pos: Vec<DVec3>,
    pub orig_nor: Vec<DVec3>,
    pub lock: [bool; 3],
    /// `surface_smooth_laplacian_disp` (all vertices, zero at the stroke start).
    pub surface_disp: Vec<DVec3>,
}

pub fn symmetry_flip(v: DVec3, symm: u8) -> DVec3 {
    DVec3::new(
        if symm & 1 != 0 { -v.x } else { v.x },
        if symm & 2 != 0 { -v.y } else { v.y },
        if symm & 4 != 0 { -v.z } else { v.z },
    )
}

/// Mirror passes for the symmetry bits (X=1, Y=2, Z=4): every subset of the bits (`is_symmetry_iteration_valid`).
pub fn symmetry_passes(symm: u8) -> Vec<u8> {
    (0..=symm).filter(|&i| i & !symm == 0).collect()
}

pub struct Sculptor<'a> {
    pub m: &'a mut SculptMesh,
    pub brush: Brush,
    pub cache: StrokeCache,
    pub symm: u8,
    nb_buf: Vec<u32>,
}

fn smoothstep_weight(distance: f64, radius_inv: f64) -> f64 {
    let p = 1.0 - distance * radius_inv;
    (3.0 * p * p - 2.0 * p * p * p).clamp(0.0, 1.0)
}

fn normalize_or_zero(v: DVec3) -> DVec3 {
    let l = v.length();
    if l > 1e-35 { v / l } else { DVec3::ZERO }
}

impl<'a> Sculptor<'a> {
    pub fn new(m: &'a mut SculptMesh, brush: Brush, symm: u8, lock: [bool; 3]) -> Sculptor<'a> {
        let orig_nor = m.normals().to_vec();
        let cache = StrokeCache {
            first_time: true,
            initial_direction_flipped: brush.flip() < 0.0,
            layer_disp: vec![0.0; m.len()],
            orig_pos: m.pos.clone(),
            orig_nor,
            lock,
            ..Default::default()
        };
        Sculptor { m, brush, cache, symm, nb_buf: Vec::new() }
    }

    /// One stroke step (`SculptPaintStroke::update_step`). `grab_location` is the dab location for all
    /// brushes but grab; for grab it is the free 3D target of this step.
    pub fn step(&mut self, dab: &Dab, grab_location: DVec3, overlap: f64) {
        let c = &mut self.cache;
        c.radius = dab.radius;
        c.pressure = dab.pressure;
        c.view_normal = dab.view_normal;
        // brush_delta_update
        let is_grab = self.brush.ty == BrushType::Grab;
        if c.first_time {
            c.location = dab.location;
            c.orig_grab_location = c.location;
        } else if !is_grab {
            c.location = dab.location;
        }
        if self.brush.uses_grab_delta() {
            if !c.first_time {
                if is_grab {
                    c.grab_delta += grab_location - c.old_grab_location;
                } else {
                    c.grab_delta = grab_location - c.old_grab_location;
                }
            } else {
                c.grab_delta = DVec3::ZERO;
            }
            c.old_grab_location = grab_location;
            if is_grab {
                c.location = c.orig_grab_location;
            }
        }
        // restore_from_undo_step_if_necessary
        if is_grab {
            self.m.pos.copy_from_slice(&self.cache.orig_pos);
            self.m.tag_positions_changed();
        }
        self.cache.bstrength = self.brush.bstrength(self.cache.pressure, overlap);
        for pass in symmetry_passes(self.symm) {
            let c = &mut self.cache;
            c.mirror_pass = pass;
            c.location_symm = symmetry_flip(c.location, pass);
            c.grab_delta_symm = symmetry_flip(c.grab_delta, pass);
            c.view_normal_symm = symmetry_flip(c.view_normal, pass);
            self.do_brush_action();
        }
        self.cache.first_time = false;
    }

    fn is_main_pass(&self) -> bool {
        self.cache.mirror_pass == 0
    }

    /// `fill_factor_from_hide_and_mask` + front face + distances + radius filter + hardness + curve.
    /// Returns (vertex, factor, distance) for the vertices with a factor above 0.
    fn common_factors(&self, dist_pos: &[DVec3], normals: &[DVec3], use_mask: bool) -> Vec<(u32, f64)> {
        let c = &self.cache;
        let r = c.radius;
        let r2 = r * r;
        let mut out = Vec::new();
        for (v, p) in dist_pos.iter().enumerate() {
            let d2 = (*p - c.location_symm).length_squared();
            if d2 >= r2 {
                continue;
            }
            let mut f = if use_mask { 1.0 - self.m.mask[v] } else { 1.0 };
            if self.brush.front_face {
                f *= c.view_normal_symm.dot(normals[v]).max(0.0);
            }
            let d = apply_hardness(r, self.brush.hardness, d2.sqrt());
            f *= self.brush.curve.strength(d, r);
            if f != 0.0 {
                out.push((v as u32, f));
            }
        }
        out
    }

    fn apply(&mut self, v: u32, mut t: DVec3) {
        for a in 0..3 {
            if self.cache.lock[a] {
                t[a] = 0.0;
            }
        }
        self.m.pos[v as usize] += t;
    }

    /// `calc_area_normal_and_center` (flag All) or `calc_area_normal` (flag Normal) with the node function
    /// `calc_area_normal_and_center_node_mesh`. Returns (normal or None, center).
    fn area_normal_center(&mut self, want_center: bool) -> (Option<DVec3>, DVec3) {
        let use_orig = !self.brush.accum();
        if !use_orig {
            self.m.normals();
        }
        let (pos, nor): (&[DVec3], &[DVec3]) = if use_orig { (&self.cache.orig_pos, &self.cache.orig_nor) } else { (&self.m.pos, self.m.normals_cached()) };
        let c = &self.cache;
        let normal_radius = c.radius * self.brush.normal_radius_factor;
        let position_radius = if self.brush.ty == BrushType::Plane && self.brush.area_radius_factor > 0.0 {
            let mut r = c.radius * self.brush.area_radius_factor;
            if self.brush.area_radius_pressure {
                r *= c.pressure;
            }
            r
        } else {
            c.radius * self.brush.normal_radius_factor
        };
        let (nr2, pr2) = (normal_radius * normal_radius, position_radius * position_radius);
        let (nr_inv, pr_inv) = (1.0 / normal_radius, 1.0 / position_radius);
        let loc = c.location_symm;
        let mut area_cos = [DVec3::ZERO; 2];
        let mut count_co = [0usize; 2];
        let mut area_nos = [DVec3::ZERO; 2];
        let mut count_no = [0usize; 2];
        for v in 0..pos.len() {
            let d2 = (pos[v] - loc).length_squared();
            let needs_normal = d2 <= nr2;
            let needs_center = want_center && d2 <= pr2;
            if !needs_normal && !needs_center {
                continue;
            }
            let n = nor[v];
            let d = d2.sqrt();
            let fi = if c.view_normal_symm.dot(n) <= 0.0 { 1 } else { 0 };
            if needs_center {
                let p = 1.0 - d * pr_inv;
                let afactor = (3.0 * p * p - 2.0 * p * p * p).clamp(0.0, 1.0);
                area_cos[fi] += loc + (pos[v] - loc) * (1.0 - afactor);
                count_co[fi] += 1;
            }
            if needs_normal {
                area_nos[fi] += n * smoothstep_weight(d, nr_inv);
                count_no[fi] += 1;
            }
        }
        let mut center = DVec3::ZERO;
        if want_center {
            let mut found = false;
            for k in 0..2 {
                if count_co[k] != 0 {
                    center = area_cos[k] / count_co[k] as f64;
                    found = true;
                    break;
                }
            }
            if !found {
                center = loc;
            }
        }
        let mut normal = None;
        for k in 0..2 {
            if count_no[k] != 0 || want_center {
                let n = normalize_or_zero(area_nos[k]);
                if n != DVec3::ZERO {
                    normal = Some(n);
                    break;
                }
            }
        }
        (normal, center)
    }

    /// `calc_brush_plane` (sculpt_plane = AREA, no original plane/normal flags).
    fn calc_brush_plane(&mut self) -> (DVec3, DVec3) {
        if self.is_main_pass() {
            let (n, co) = self.area_normal_center(true);
            let n = n.unwrap_or(DVec3::ZERO);
            self.cache.sculpt_normal = n;
            self.cache.last_center = co;
            (n, co)
        } else {
            let p = self.cache.mirror_pass;
            (symmetry_flip(self.cache.sculpt_normal, p), symmetry_flip(self.cache.last_center, p))
        }
    }

    /// `update_sculpt_normal`.
    fn update_sculpt_normal(&mut self, plane_normal: Option<DVec3>) {
        let update_normal = self.brush.ty != BrushType::Grab;
        if self.is_main_pass() && (self.cache.first_time || update_normal) {
            self.cache.sculpt_normal = match plane_normal {
                Some(n) => n,
                None => self.area_normal_center(false).0.unwrap_or(DVec3::ZERO),
            };
            self.cache.sculpt_normal_symm = self.cache.sculpt_normal;
        } else {
            self.cache.sculpt_normal_symm = symmetry_flip(self.cache.sculpt_normal, self.cache.mirror_pass);
        }
    }

    fn any_vertex_in_sphere(&self, pos: &[DVec3], center: DVec3, r: f64) -> bool {
        let r2 = r * r;
        pos.iter().any(|p| (*p - center).length_squared() <= r2)
    }

    /// `do_brush_action` for the ported brush types.
    fn do_brush_action(&mut self) {
        let use_orig = matches!(self.brush.ty, BrushType::Grab | BrushType::Layer | BrushType::Smooth) || !self.brush.accum();
        // Node mask (cursor sample). Node bounds are replaced by a vertex test.
        let mut plane: Option<(DVec3, DVec3)> = None;
        match self.brush.ty {
            BrushType::ClayStrips => {
                let flip = self.cache.bstrength < 0.0;
                let displace = self.cache.radius * self.brush.plane_offset * if flip { -1.0 } else { 1.0 };
                let (n, mut co) = self.calc_brush_plane();
                co += n * displace;
                if self.cache.grab_delta_symm == DVec3::ZERO || n == DVec3::ZERO {
                    return;
                }
                plane = Some((n, co));
            }
            BrushType::Plane => {
                let (n, co) = self.calc_brush_plane();
                let pos = if use_orig { &self.cache.orig_pos } else { &self.m.pos };
                if !self.any_vertex_in_sphere(pos, co, self.cache.radius) {
                    return;
                }
                plane = Some((n, co));
            }
            _ => {
                let pos = if use_orig { &self.cache.orig_pos } else { &self.m.pos };
                if !self.any_vertex_in_sphere(pos, self.cache.location_symm, self.cache.radius) {
                    return;
                }
            }
        }
        if self.brush.needs_normal() {
            self.update_sculpt_normal(plane.map(|p| p.0));
        }
        match self.brush.ty {
            BrushType::Draw => self.do_draw(),
            BrushType::Inflate => self.do_inflate(),
            BrushType::Smooth if self.brush.smooth_surface => self.do_surface_smooth(),
            BrushType::Smooth => {
                let s = self.cache.bstrength.clamp(0.0, 1.0);
                self.do_smooth(s);
            }
            BrushType::Crease => self.do_crease_or_blob(false),
            BrushType::Blob => self.do_crease_or_blob(true),
            BrushType::ClayStrips => {
                let (n, co) = plane.unwrap();
                self.do_clay_strips(n, co);
            }
            BrushType::Plane => {
                let (n, co) = plane.unwrap();
                self.do_plane(n, co);
            }
            BrushType::Grab => self.do_grab(),
            BrushType::Pinch => self.do_pinch(),
            BrushType::Layer => self.do_layer(),
            BrushType::Mask => self.do_mask(),
        }
        if !matches!(self.brush.ty, BrushType::Smooth | BrushType::Mask) && self.brush.auto_smooth > 0.0 {
            self.do_smooth(self.brush.auto_smooth);
        }
    }

    fn current_factors(&mut self) -> Vec<(u32, f64)> {
        let normals = if self.brush.front_face { self.m.normals().to_vec() } else { Vec::new() };
        let pos = std::mem::take(&mut self.m.pos);
        let f = self.common_factors(&pos, &normals, true);
        self.m.pos = pos;
        f
    }

    /// draw.cc `do_draw_brush`: offset = sculpt normal × radius × bstrength.
    fn do_draw(&mut self) {
        let c = &self.cache;
        let offset = c.sculpt_normal_symm * c.radius * c.bstrength;
        for (v, f) in self.current_factors() {
            self.apply(v, offset * f);
        }
        self.m.tag_positions_changed();
    }

    /// inflate.cc: translation = vertex normal × radius × bstrength × factor.
    fn do_inflate(&mut self) {
        let scale = self.cache.radius * self.cache.bstrength;
        let normals = self.m.normals().to_vec();
        for (v, f) in self.current_factors() {
            self.apply(v, normals[v as usize] * scale * f);
        }
        self.m.tag_positions_changed();
    }

    /// smooth.cc `do_smooth_brush_mesh` with `iteration_strengths`.
    pub fn do_smooth(&mut self, brush_strength: f64) {
        let clamped = brush_strength.min(1.0);
        let count = (clamped * 4.0) as usize;
        let last = 4.0 * (clamped - count as f64 / 4.0);
        let mut its = vec![1.0; count];
        its.push(last);
        for strength in its {
            let factors: Vec<(u32, f64)> = self.current_factors().into_iter().map(|(v, f)| (v, f * strength)).collect();
            let mut new_pos = Vec::with_capacity(factors.len());
            let mut nb = std::mem::take(&mut self.nb_buf);
            for &(v, f) in &factors {
                if f == 0.0 {
                    new_pos.push(self.m.pos[v as usize]);
                    continue;
                }
                self.m.interior_neighbors(v as usize, &mut nb);
                if nb.is_empty() {
                    new_pos.push(self.m.pos[v as usize]);
                } else {
                    let mut s = DVec3::ZERO;
                    for &x in &nb {
                        s += self.m.pos[x as usize];
                    }
                    new_pos.push(s / nb.len() as f64);
                }
            }
            self.nb_buf = nb;
            for (k, &(v, f)) in factors.iter().enumerate() {
                let t = (new_pos[k] - self.m.pos[v as usize]) * f;
                self.apply(v, t);
            }
            self.m.tag_positions_changed();
        }
    }

    /// surface_smooth.cc `do_surface_smooth_brush_mesh` with sculpt_smooth.cc `surface_smooth_laplacian_step`
    /// and `surface_smooth_displace_step` (HC Laplacian: the shape stays). The factors come once per dab; each
    /// step reads the positions before the step (Blender runs the nodes in parallel).
    fn do_surface_smooth(&mut self) {
        if self.cache.surface_disp.len() != self.m.len() {
            self.cache.surface_disp = vec![DVec3::ZERO; self.m.len()];
        }
        let bs = self.cache.bstrength;
        let factors: Vec<(u32, f64)> = self.current_factors().into_iter().map(|(v, f)| (v, (f * bs).clamp(0.0, 1.0))).collect();
        let (alpha, beta) = (self.brush.surface_alpha, self.brush.surface_beta);
        let mean = |nb: &[u32], src: &[DVec3], own: DVec3| -> DVec3 {
            if nb.is_empty() {
                return own;
            }
            nb.iter().map(|&x| src[x as usize]).sum::<DVec3>() / nb.len() as f64
        };
        for _ in 0..self.brush.surface_iterations {
            let avg: Vec<DVec3> = factors.iter().map(|&(v, _)| mean(self.m.neighbors(v as usize), &self.m.pos, self.m.pos[v as usize])).collect();
            for (k, &(v, f)) in factors.iter().enumerate() {
                let vi = v as usize;
                let p = self.m.pos[vi];
                self.cache.surface_disp[vi] = avg[k] - (self.cache.orig_pos[vi] * alpha + p * (1.0 - alpha));
                self.apply(v, (avg[k] - p) * f);
            }
            let avg_d: Vec<DVec3> = factors.iter().map(|&(v, _)| mean(self.m.neighbors(v as usize), &self.cache.surface_disp, self.cache.surface_disp[v as usize])).collect();
            for (k, &(v, f)) in factors.iter().enumerate() {
                let b = avg_d[k] * (1.0 - beta) + self.cache.surface_disp[v as usize] * beta;
                self.apply(v, -b * f);
            }
            self.m.tag_positions_changed();
        }
    }

    /// crease.cc `do_crease_or_blob_brush`.
    fn do_crease_or_blob(&mut self, invert_strength: bool) {
        let c = &self.cache;
        let offset = c.sculpt_normal_symm * c.radius * c.bstrength;
        let mut crease_correction = self.brush.crease_pinch_factor * self.brush.crease_pinch_factor;
        let brush_alpha = self.brush.strength;
        if brush_alpha > 0.0 {
            crease_correction /= brush_alpha * brush_alpha;
        }
        let strength = c.bstrength.abs() * crease_correction * if invert_strength { -1.0 } else { 1.0 };
        let loc = c.location_symm;
        let plane = c.sculpt_normal_symm;
        let len_sq = plane.length_squared();
        for (v, f) in self.current_factors() {
            let mut t = (loc - self.m.pos[v as usize]) * f * strength;
            if len_sq >= f32::EPSILON as f64 {
                t += plane * t.dot(plane) * (-1.0 / len_sq);
            }
            t += offset * f;
            self.apply(v, t);
        }
        self.m.tag_positions_changed();
    }

    /// Inverse of the brush local matrix (clay_strips.cc `calc_local_matrix`, plane.cc `do_plane_brush`).
    /// None when the frame is degenerate (zero normal, or the stroke runs along the normal): Blender inverts a
    /// singular matrix to zeros there, so every local z is 0 and the dab has no effect.
    fn local_matrix_inv(&self, n: DVec3, center: DVec3, flip_z: bool, scale_y: f64) -> Option<glam::DMat4> {
        let x = n.cross(self.cache.grab_delta_symm);
        let y = n.cross(x);
        let mut z = n;
        if flip_z {
            z = -z;
        }
        let (x, y, z) = (normalize_or_zero(x), normalize_or_zero(y), normalize_or_zero(z));
        let r = self.cache.radius;
        let m = glam::DMat4::from_cols((x * r).extend(0.0), (y * r * scale_y).extend(0.0), (z * r).extend(0.0), center.extend(1.0));
        let det = m.determinant();
        if det.abs() < 1e-300 || !det.is_finite() {
            return None;
        }
        Some(m.inverse())
    }

    /// clay_strips.cc `calc_faces`.
    fn do_clay_strips(&mut self, n: DVec3, center: DVec3) {
        let flip = self.cache.bstrength < 0.0;
        let Some(mat) = self.local_matrix_inv(n, center, !flip, self.brush.tip_scale_x) else { return };
        let offset = n * self.cache.bstrength * self.cache.radius;
        let normals = if self.brush.front_face { self.m.normals().to_vec() } else { Vec::new() };
        let mut trans = Vec::new();
        for v in 0..self.m.len() {
            let mut f = 1.0 - self.m.mask[v];
            if f == 0.0 {
                continue;
            }
            if self.brush.front_face {
                f *= self.cache.view_normal_symm.dot(normals[v]).max(0.0);
            }
            let lp = mat.transform_point3(self.m.pos[v]);
            f *= (lp.z * (1.0 - lp.z)).max(0.0);
            if let Some(trim) = self.brush.plane_trim
                && lp.z > trim
            {
                f = 0.0;
            }
            if f == 0.0 {
                continue;
            }
            let d = cube_distance(self.brush.tip_roundness, lp.x, lp.y);
            if d >= 1.0 {
                continue;
            }
            let d = apply_hardness(1.0, self.brush.hardness, d);
            f *= self.brush.curve.strength(d, 1.0);
            if f != 0.0 {
                trans.push((v as u32, offset * f));
            }
        }
        for (v, t) in trans {
            self.apply(v, t);
        }
        self.m.tag_positions_changed();
    }

    /// plane.cc `do_plane_brush` + `calc_faces`.
    fn do_plane(&mut self, n: DVec3, center: DVec3) {
        if self.cache.grab_delta_symm == DVec3::ZERO {
            return;
        }
        let flip = self.cache.initial_direction_flipped;
        let displace = self.cache.radius * self.brush.plane_offset * if flip { -1.0 } else { 1.0 };
        let center = center + n * displace;
        let Some(mat) = self.local_matrix_inv(n, center, false, 1.0) else { return };
        let mut strength = self.cache.bstrength;
        let (mut height, mut depth) = (self.brush.plane_height, self.brush.plane_depth);
        if flip {
            if self.brush.plane_swap {
                std::mem::swap(&mut height, &mut depth);
            } else {
                strength = -strength;
            }
        }
        let normals = if self.brush.front_face { self.m.normals().to_vec() } else { Vec::new() };
        let offset = -n * self.cache.radius * strength;
        let mut trans = Vec::new();
        for v in 0..self.m.len() {
            let mut f = 1.0 - self.m.mask[v];
            if f == 0.0 {
                continue;
            }
            if self.brush.front_face {
                f *= self.cache.view_normal_symm.dot(normals[v]).max(0.0);
            }
            let lp = mat.transform_point3(self.m.pos[v]);
            let d = if lp.z >= 0.0 {
                if height != 0.0 { DVec3::new(lp.x, lp.y, lp.z / height).length() } else { 1.0 }
            } else if depth != 0.0 {
                DVec3::new(lp.x, lp.y, lp.z / depth).length()
            } else {
                1.0
            };
            if d >= 1.0 {
                continue;
            }
            let d = apply_hardness(1.0, self.brush.hardness, d);
            f *= self.brush.curve.strength(d, 1.0);
            if f == 0.0 {
                continue;
            }
            if !(height == 1.0 || height == 0.0) && lp.z > 0.0 {
                f *= height;
            }
            if !(depth == 0.0 || depth == 1.0) && lp.z < 0.0 {
                f *= depth;
            }
            f *= lp.z;
            trans.push((v as u32, offset * f));
        }
        for (v, t) in trans {
            self.apply(v, t);
        }
        self.m.tag_positions_changed();
    }

    /// grab.cc: factors from the original positions; translation = grab delta × bstrength × factor.
    fn do_grab(&mut self) {
        let offset = self.cache.grab_delta_symm * self.cache.bstrength;
        let orig = std::mem::take(&mut self.cache.orig_pos);
        let onor = std::mem::take(&mut self.cache.orig_nor);
        let f = self.common_factors(&orig, &onor, true);
        self.cache.orig_pos = orig;
        self.cache.orig_nor = onor;
        for (v, f) in f {
            self.apply(v, offset * f);
        }
        self.m.tag_positions_changed();
    }

    /// pinch.cc `do_pinch_brush`.
    fn do_pinch(&mut self) {
        let (area_no, _) = self.calc_brush_plane();
        if self.cache.first_time || self.cache.grab_delta_symm == DVec3::ZERO {
            return;
        }
        let x = normalize_or_zero(area_no.cross(self.cache.grab_delta_symm));
        let z = normalize_or_zero(area_no);
        let loc = self.cache.location_symm;
        let strength = self.cache.bstrength;
        for (v, f) in self.current_factors() {
            let dc = loc - self.m.pos[v as usize];
            let t = x * dc.dot(x) + z * dc.dot(z);
            self.apply(v, t * f * strength);
        }
        self.m.tag_positions_changed();
    }

    /// layer.cc `calc_faces` (no persistent base).
    fn do_layer(&mut self) {
        let orig = std::mem::take(&mut self.cache.orig_pos);
        let onor = std::mem::take(&mut self.cache.orig_nor);
        let normals = if self.brush.front_face { self.m.normals().to_vec() } else { Vec::new() };
        let f = self.common_factors(&orig, &normals, true);
        let s = self.cache.bstrength;
        let h = self.brush.layer_height;
        for (v, f) in f {
            let vi = v as usize;
            let mut d = self.cache.layer_disp[vi];
            d += f * s * (1.05 - d.abs());
            let cm = if self.m.has_mask { 1.0 - self.m.mask[vi] } else { 1.0 };
            d = d.clamp(-cm, cm);
            self.cache.layer_disp[vi] = d;
            let t = (orig[vi] + onor[vi] * h * d - self.m.pos[vi]) * f;
            self.apply(v, t);
        }
        self.cache.orig_pos = orig;
        self.cache.orig_nor = onor;
        self.m.tag_positions_changed();
    }

    /// mask.cc `calc_faces`.
    fn do_mask(&mut self) {
        let normals = if self.brush.front_face { self.m.normals().to_vec() } else { Vec::new() };
        let pos = std::mem::take(&mut self.m.pos);
        let f = self.common_factors(&pos, &normals, false);
        self.m.pos = pos;
        let s = self.cache.bstrength;
        for (v, f) in f {
            let m = self.m.mask[v as usize];
            let cur = if s > 0.0 { 1.0 - m } else { m };
            self.m.mask[v as usize] = (m + f * cur * s).clamp(0.0, 1.0);
        }
        self.m.has_mask = true;
    }
}
