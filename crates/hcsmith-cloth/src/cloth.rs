//! Port of the Blender cloth modifier simulation (Blender fbe6228, GPL-2.0-or-later):
//! `blenkernel/intern/cloth.cc` (setup, springs, frame step) and
//! `simulation/intern/SIM_mass_spring.cc` (`SIM_cloth_solve`, forces, collision step).
//! Units: positions in metres (world, Z-up), time in Blender frames (a substep is 1/quality frame).
//! Like Blender, gravity is scaled by 0.001 (m/s^2 to m/frame^2), so a frame is about 1/31.6 s.

use crate::collision::{self, Collider, CollisionState};
use crate::geom::*;
use crate::implicit::{ImplicitData, SolverResult};

pub const VERT_PINNED: u32 = 1 << 0;
pub const VERT_NOSELFCOLL: u32 = 1 << 1;
pub const VERT_NOOBJCOLL: u32 = 1 << 2;

pub const SPRING_STRUCTURAL: u32 = 1 << 1;
pub const SPRING_SHEAR: u32 = 1 << 2;
pub const SPRING_BENDING: u32 = 1 << 3;
pub const SPRING_GOAL: u32 = 1 << 4;
pub const SPRING_SEWING: u32 = 1 << 5;

const SOFTGOALSNAP: f32 = 0.999;

/// `ClothSimSettings` + `ClothCollSettings` (Blender names, Blender defaults).
#[derive(Clone, Debug)]
pub struct Settings {
    /// Vertex mass in kg (`mass`).
    pub mass: f32,
    /// Steps per frame (`quality`, `stepsPerFrame`).
    pub steps_per_frame: u32,
    /// Air damping (`Cvi`).
    pub air_damping: f32,
    pub tension: f32,
    pub compression: f32,
    pub shear: f32,
    pub bending: f32,
    pub tension_damp: f32,
    pub compression_damp: f32,
    pub shear_damp: f32,
    pub bending_damping: f32,
    /// Stiffness at vertex-group weight 1 (`max_tension`, `max_compression`, `max_shear`, `max_bend`;
    /// Blender `*_stiffness_max`). Spring stiffness = base + weight * |max - base|.
    pub tension_max: f32,
    pub compression_max: f32,
    pub shear_max: f32,
    pub bending_max: f32,
    /// Max sewing force (0 = no clamp).
    pub max_sewing: f32,
    pub shrink_min: f32,
    pub use_sewing: bool,
    /// Pin stiffness (`goalspring`) and pin damping (`goalfrict`).
    pub goalspring: f32,
    pub goalfrict: f32,
    /// A pin weight group is present (`vgroup_mass > 0`).
    pub use_pins: bool,
    /// Fast collision path (not bit-exact with Blender): plane early-out in the narrow phase,
    /// parallel broad phase, cached narrow-phase results of unchanged pairs.
    pub fast: bool,
    /// Gravity in m/s^2 (Z-up world).
    pub gravity: V3,
    // collision
    pub collision: bool,
    pub self_collision: bool,
    /// Cloth collision distance in metres (`epsilon`).
    pub epsilon: f32,
    pub selfepsilon: f32,
    pub self_friction: f32,
    /// Collision rounds (`collision_quality`, `loop_count`).
    pub loop_count: u32,
    pub clamp: f32,
    pub self_clamp: f32,
    /// Not Blender (settle contact): cancel all of the approaching normal velocity at an object
    /// contact (Blender cancels 1/1.5 of it), and scale the push-out (repulse) velocity.
    pub full_contact_cancel: bool,
    pub repulse_scale: f32,
    /// Not Blender (settle contact): Coulomb friction coefficient at object contacts, also in the
    /// push-out (resting) branch where Blender has no friction. 0 = Blender friction only.
    pub contact_mu: f32,
    /// Not Blender (settle contact): the impulse of a vertex is the mean of its pair impulses, not the
    /// largest value of each component.
    pub mean_impulse: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            mass: 0.3,
            steps_per_frame: 5,
            air_damping: 1.0,
            tension: 15.0,
            compression: 15.0,
            shear: 5.0,
            bending: 0.5,
            tension_damp: 5.0,
            compression_damp: 5.0,
            shear_damp: 5.0,
            bending_damping: 0.5,
            tension_max: 15.0,
            compression_max: 15.0,
            shear_max: 5.0,
            bending_max: 0.5,
            max_sewing: 0.0,
            shrink_min: 0.0,
            use_sewing: false,
            goalspring: 1.0,
            goalfrict: 0.0,
            use_pins: false,
            fast: false,
            gravity: [0.0, 0.0, -9.81],
            collision: true,
            self_collision: false,
            epsilon: 0.015,
            selfepsilon: 0.015,
            self_friction: 5.0,
            loop_count: 2,
            clamp: 0.0,
            self_clamp: 0.0,
            full_contact_cancel: false,
            repulse_scale: 1.0,
            contact_mu: 0.0,
            mean_impulse: false,
        }
    }
}

/// `ClothVertex`
#[derive(Clone, Debug, Default)]
pub struct Vertex {
    pub flags: u32,
    pub v: V3,
    pub xconst: V3,
    pub x: V3,
    pub xold: V3,
    pub tx: V3,
    pub txold: V3,
    pub tv: V3,
    pub mass: f32,
    pub goal: f32,
    pub impulse: V3,
    pub xrest: V3,
    pub dcvel: V3,
    pub impulse_count: u32,
    pub shrink_factor: f32,
    /// Vertex-group weights of the stiffness groups (`struct_stiff`, `shear_stiff`, `bend_stiff`).
    pub struct_stiff: f32,
    pub shear_stiff: f32,
    pub bend_stiff: f32,
}

/// `ClothSpring`
#[derive(Clone, Debug, Default)]
pub struct Spring {
    pub ij: u32,
    pub kl: u32,
    pub mn: i32,
    /// Vertices of the first and second face of an angular bending spring (`pa`, `la`, `pb`, `lb`).
    /// Empty when the spring has no bending part.
    pub pa: Vec<u32>,
    pub pb: Vec<u32>,
    pub restlen: f32,
    pub restang: f32,
    pub typ: u32,
    pub flags: u32,
    pub lin_stiffness: f32,
    pub ang_stiffness: f32,
}

/// Input mesh for the cloth (world space, Z-up, metres).
#[derive(Clone, Debug, Default)]
pub struct ClothInput {
    pub positions: Vec<V3>,
    /// Rest positions (`xrest`); None = the start positions.
    pub rest: Option<Vec<V3>>,
    /// Triangles: the collision triangles (Blender `vert_tris`, the mesh corner triangles). When
    /// `faces` is None, each triangle is also a face.
    pub tris: Vec<[u32; 3]>,
    /// The mesh faces (polygons, corner order) for the springs (`cloth_build_springs`): faces with more
    /// than 3 corners add shear springs, and the angular bending springs use the full faces.
    /// None = the triangles are the faces.
    pub faces: Option<Vec<Vec<u32>>>,
    /// Edges in mesh order. Edges that no face uses are loose edges (sewing).
    /// None = make them from the triangles (first use order) plus `loose_edges`.
    pub edges: Option<Vec<[u32; 2]>>,
    pub loose_edges: Vec<[u32; 2]>,
    /// Pin weight per vertex (0..1, the Blender pin group weight). Empty = no pin group.
    pub pin_weight: Vec<f32>,
    /// Weights of the structural, shear and bending stiffness groups (`vertex_group_structural_stiffness`,
    /// `vertex_group_shear_stiffness`, `vertex_group_bending`). Empty = no group.
    pub struct_weight: Vec<f32>,
    pub shear_weight: Vec<f32>,
    pub bend_weight: Vec<f32>,
    /// Self-collision exclusion group (`vertex_group_self_collisions`): weight > 0 sets
    /// `CLOTH_VERT_FLAG_NOSELFCOLL`. Empty = no group.
    pub self_exclude_weight: Vec<f32>,
    /// Object-collision exclusion group (`vertex_group_object_collisions`). Empty = no group.
    pub obj_exclude_weight: Vec<f32>,
}

pub struct Cloth {
    pub s: Settings,
    pub verts: Vec<Vertex>,
    pub springs: Vec<Spring>,
    pub tris: Vec<[u32; 3]>,
    pub avg_spring_len: f32,
    pub sew_edges: std::collections::HashSet<(u32, u32)>,
    pub id: ImplicitData,
    pub coll: CollisionState,
    pub last_result: SolverResult,
    /// Gravity scale for the next frame (gravity ramp).
    pub gravity_scale: f32,
    /// Scene gravity of the next frame as Blender stores it (float32, m/s^2). Set it to copy a
    /// script that changes `scene.gravity` per frame: Blender then uses `gravity * 0.001`.
    pub gravity_frame: Option<V3>,
    /// Seconds spent in force setup, velocity solve (CG) and collision (for reports).
    pub time_s: [f64; 3],
    /// Not Blender: scale of the end velocity of each step, after the collision impulses (1 = Blender).
    /// A value below 1 damps the collision push-out velocity too (air damping acts only before the
    /// collision step).
    pub velocity_scale: f32,
    /// `sim_parms->timescale` of the current step (1, or the frame count of a frame jump).
    pub timescale: f32,
}

fn ordered(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// The edge order of a Blender mesh made with `from_pydata(verts, existing_edges, tris)`
/// (`mesh_calc_edges`, keep existing edges): the existing edges first, as given, then the face edges
/// grouped by hash map (`v_low & (maps - 1)`), each map in face-corner order (`prev`, `corner`).
/// `maps` = 1 below 1000 faces, else the largest power of 2 <= min(8, Blender thread count).
pub fn blender_edges(tris: &[[u32; 3]], existing: &[[u32; 2]], blender_threads: usize) -> Vec<[u32; 2]> {
    let maps = if tris.len() < 1000 {
        1
    } else {
        let t = blender_threads.clamp(1, 8);
        1usize << (usize::BITS - 1 - t.leading_zeros())
    };
    let mask = (maps - 1) as u32;
    let mut seen: Vec<std::collections::HashSet<(u32, u32)>> = vec![Default::default(); maps];
    for e in existing {
        let k = ordered(e[0], e[1]);
        seen[(k.0 & mask) as usize].insert(k);
    }
    let mut new: Vec<Vec<[u32; 2]>> = vec![vec![]; maps];
    for t in tris {
        for i in 0..3 {
            let k = ordered(t[(i + 2) % 3], t[i]);
            let m = (k.0 & mask) as usize;
            if k.0 != k.1 && seen[m].insert(k) {
                new[m].push([k.0, k.1]);
            }
        }
    }
    let mut out: Vec<[u32; 2]> = existing.to_vec();
    for m in new {
        out.extend(m);
    }
    out
}

/// Make the Blender edge list from triangles: each edge at its first use (face order, corner order).
pub fn edges_from_tris(tris: &[[u32; 3]], loose: &[[u32; 2]]) -> Vec<[u32; 2]> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a != b && seen.insert(ordered(a, b)) {
                out.push([a, b]);
            }
        }
    }
    for e in loose {
        if e[0] != e[1] && seen.insert(ordered(e[0], e[1])) {
            out.push(*e);
        }
    }
    out
}

impl Cloth {
    /// `cloth_from_object` + `cloth_build_springs` + `SIM_cloth_solver_init`.
    pub fn new(input: &ClothInput, mut s: Settings) -> Result<Cloth, String> {
        // RNA setters (`rna_ClothSettings_tension_set` and the others) raise the max to the base value.
        s.tension_max = s.tension_max.max(s.tension);
        s.compression_max = s.compression_max.max(s.compression);
        s.shear_max = s.shear_max.max(s.shear);
        s.bending_max = s.bending_max.max(s.bending);
        let n = input.positions.len();
        if n == 0 || input.tris.is_empty() {
            return Err("the cloth mesh has no triangles".into());
        }
        let edges = match &input.edges {
            Some(e) => e.clone(),
            None => edges_from_tris(&input.tris, &input.loose_edges),
        };
        let mut verts = vec![Vertex::default(); n];
        for i in 0..n {
            let v = &mut verts[i];
            v.x = input.positions[i];
            v.xrest = input.rest.as_ref().map(|r| r[i]).unwrap_or(v.x);
            v.mass = s.mass;
            v.xold = v.x;
            v.xconst = v.x;
            v.txold = v.x;
            v.tx = v.x;
        }
        let mut cloth = Cloth {
            id: ImplicitData::new(n, 0),
            s,
            verts,
            springs: vec![],
            tris: input.tris.clone(),
            avg_spring_len: 0.0,
            sew_edges: Default::default(),
            coll: CollisionState::default(),
            last_result: SolverResult::default(),
            gravity_scale: 1.0,
            gravity_frame: None,
            time_s: [0.0; 3],
            velocity_scale: 1.0,
            timescale: 1.0,
        };
        cloth.apply_vgroup(input);
        cloth.build_springs(&edges, input.faces.as_deref())?;
        // SIM_cloth_solver_init
        let nondiag = cloth.springs.iter().map(|sp| if sp.typ == crate::cloth::SPRING_BENDING_HAIR { 3 } else { 1 }).sum::<usize>();
        cloth.id = ImplicitData::new(n, nondiag);
        for i in 0..n {
            cloth.id.set_vertex_mass(i, cloth.verts[i].mass);
            cloth.id.x[i] = cloth.verts[i].x;
            cloth.id.v[i] = ZERO3;
        }
        Ok(cloth)
    }

    /// `cloth_uses_vgroup` + `cloth_apply_vgroup` (pin, stiffness and collision-exclusion groups;
    /// shrink, internal and pressure groups are not ported).
    fn apply_vgroup(&mut self, input: &ClothInput) {
        let selfcol = self.s.self_collision && !input.self_exclude_weight.is_empty();
        let objcol = self.s.collision && !input.obj_exclude_weight.is_empty();
        let uses = selfcol
            || objcol
            || self.s.use_pins
            || !input.struct_weight.is_empty()
            || !input.shear_weight.is_empty()
            || !input.bend_weight.is_empty();
        if !uses {
            return;
        }
        let w = |v: &Vec<f32>, i: usize| -> Option<f32> { v.get(i).copied().filter(|&x| x > 0.0) };
        for (i, v) in self.verts.iter_mut().enumerate() {
            v.goal = 0.0; // defgoal (0) or 0
            v.shrink_factor = 0.0;
            v.flags &= !(VERT_PINNED | VERT_NOSELFCOLL | VERT_NOOBJCOLL);
            // Blender reads only the vertices that are in a group. drape.py and the op add only
            // weights > 0, so a weight 0 is the same as "not in the group".
            if self.s.use_pins {
                if let Some(x) = w(&input.pin_weight, i) {
                    let x2 = x * x;
                    let g = x2 * x2; // pow4f = pow2f(pow2f(x))
                    v.goal = g;
                    if g >= SOFTGOALSNAP {
                        v.flags |= VERT_PINNED;
                    }
                }
            }
            if let Some(x) = w(&input.struct_weight, i) {
                v.struct_stiff = x;
            }
            if let Some(x) = w(&input.shear_weight, i) {
                v.shear_stiff = x;
            }
            if let Some(x) = w(&input.bend_weight, i) {
                v.bend_stiff = x;
            }
            if selfcol && w(&input.self_exclude_weight, i).is_some() {
                v.flags |= VERT_NOSELFCOLL;
            }
            if objcol && w(&input.obj_exclude_weight, i).is_some() {
                v.flags |= VERT_NOOBJCOLL;
            }
        }
    }

    /// `cloth_shrink_factor`
    fn shrink_factor(&self, i1: usize, i2: usize) -> f32 {
        let base = 1.0 - self.s.shrink_min;
        #[allow(clippy::eq_op)] // Blender: shrink_max - shrink_min, and shrink_max = shrink_min (no group)
        let delta = self.s.shrink_min - self.s.shrink_min;
        let k1 = base + delta * self.verts[i1].shrink_factor;
        let k2 = base + delta * self.verts[i2].shrink_factor;
        (k1 * k2).sqrt()
    }

    /// `cloth_spring_angle` (rest angle).
    fn spring_angle_rest(&self, i: usize, j: usize, pa: &[u32], pb: &[u32]) -> f32 {
        let poly_dir = |a: usize, b: usize, inds: &[u32]| -> V3 {
            let mut cent = ZERO3;
            let fact = 1.0 / inds.len() as f32;
            for &x in inds {
                madd(&mut cent, self.verts[x as usize].xrest, fact);
            }
            normal_tri(self.verts[a].xrest, self.verts[b].xrest, cent).0
        };
        let dir_a = poly_dir(j, i, pa);
        let dir_b = poly_dir(i, j, pb);
        let vec_e = normalize(sub(self.verts[i].xrest, self.verts[j].xrest)).0;
        let cos = dot(dir_a, dir_b);
        let tmp = cross(dir_a, dir_b);
        let sin = dot(tmp, vec_e);
        sin.atan2(cos)
    }

    /// `cloth_add_shear_bend_spring(i, j, k)` with the angular bending model: the shear spring between
    /// corners `j` and `k` of face `f`, with the bending data of the two parts of the face
    /// (`pa` = corners j..=k, `pb` = corners 0..=j then k..).
    fn shear_bend_spring(&self, f: &[u32], j: usize, k: usize) -> Spring {
        let (a, b) = ordered(f[j], f[k]);
        let mut sp = Spring { ij: a, kl: b, ..Default::default() };
        let sf = self.shrink_factor(a as usize, b as usize);
        sp.restlen = len_v3v3(self.verts[b as usize].xrest, self.verts[a as usize].xrest) * sf;
        sp.typ |= SPRING_SHEAR;
        sp.lin_stiffness = (self.verts[b as usize].shear_stiff + self.verts[a as usize].shear_stiff) / 2.0;
        sp.typ |= SPRING_BENDING;
        sp.pa = f[j..=k].to_vec();
        sp.pb = f[..=j].iter().chain(f[k..].iter()).copied().collect();
        sp.mn = -1;
        sp.restang = self.spring_angle_rest(a as usize, b as usize, &sp.pa, &sp.pb);
        sp.ang_stiffness = (self.verts[a as usize].bend_stiff + self.verts[b as usize].bend_stiff) / 2.0;
        sp
    }

    /// `cloth_build_springs` with the angular bending model (faces: triangles, quads, n-gons).
    /// Springs are stored in creation order; Blender prepends to a linked list, so all loops
    /// over springs run in reverse order (`iter().rev()`), as Blender does.
    fn build_springs(&mut self, edges: &[[u32; 2]], faces: Option<&[Vec<u32>]>) -> Result<(), String> {
        let n = self.verts.len();
        for e in edges {
            if e[0] as usize >= n || e[1] as usize >= n {
                return Err(format!("edge {:?} uses a vertex index >= {n}", e));
            }
        }
        let faces: Vec<Vec<u32>> = match faces {
            Some(f) => f.to_vec(),
            None => self.tris.iter().map(|t| t.to_vec()).collect(),
        };
        for f in &faces {
            if f.len() < 3 || f.iter().any(|&v| v as usize >= n) {
                return Err(format!("face {:?} has less than 3 corners or a vertex index >= {n}", f));
            }
        }
        // loose edges: edges that no face uses
        let mut face_edges = std::collections::HashSet::new();
        for f in &faces {
            for k in 0..f.len() {
                face_edges.insert(ordered(f[k], f[(k + 1) % f.len()]));
            }
        }
        let mut edge_index = std::collections::HashMap::new();
        for (i, e) in edges.iter().enumerate() {
            edge_index.insert(ordered(e[0], e[1]), i);
        }
        for f in &faces {
            for k in 0..f.len() {
                if !edge_index.contains_key(&ordered(f[k], f[(k + 1) % f.len()])) {
                    return Err(format!("face {:?} has an edge that is not in the edge list", f));
                }
            }
        }
        let mut avg = 0.0f32;
        let mut struct_real = 0u32;
        let mut springs = Vec::with_capacity(edges.len());
        for e in edges {
            let mut sp = Spring::default();
            let (a, b) = ordered(e[0], e[1]);
            sp.ij = a;
            sp.kl = b;
            sp.mn = -1;
            if self.s.use_sewing && !face_edges.contains(&(a, b)) {
                sp.restlen = 0.0;
                sp.lin_stiffness = 1.0;
                sp.typ = SPRING_SEWING;
                self.sew_edges.insert((a, b));
            } else {
                let sf = self.shrink_factor(a as usize, b as usize);
                sp.restlen = len_v3v3(self.verts[b as usize].xrest, self.verts[a as usize].xrest) * sf;
                sp.lin_stiffness = (self.verts[b as usize].struct_stiff + self.verts[a as usize].struct_stiff) / 2.0;
                sp.typ = SPRING_STRUCTURAL;
                avg += sp.restlen;
                struct_real += 1;
            }
            springs.push(sp);
        }
        if struct_real > 0 {
            avg /= struct_real as f32;
        }
        self.avg_spring_len = avg;
        // Per face: the shear springs of faces with more than 3 corners (`cloth_add_shear_bend_spring`,
        // created after the structural springs), then the angular bending data of the structural
        // springs along the face edges (`spring_ref`: the second face adds it, a third face removes it).
        let mut refs: Vec<(u32, usize)> = vec![(0, 0); edges.len()]; // (face count, first face)
        for (fi, f) in faces.iter().enumerate() {
            let nf = f.len();
            if nf > 3 {
                for j in 1..nf - 1 {
                    if j > 1 {
                        let sp = self.shear_bend_spring(f, 0, j);
                        springs.push(sp);
                    }
                    for k in j + 2..nf {
                        let sp = self.shear_bend_spring(f, j, k);
                        springs.push(sp);
                    }
                }
            }
            for k in 0..nf {
                let ei = edge_index[&ordered(f[k], f[(k + 1) % nf])];
                refs[ei].0 += 1;
                if refs[ei].0 == 1 {
                    refs[ei].1 = fi;
                } else if refs[ei].0 == 2 {
                    let (i, j) = (springs[ei].ij as usize, springs[ei].kl as usize);
                    let pa = faces[refs[ei].1].clone();
                    let pb = f.clone();
                    let ra = self.spring_angle_rest(i, j, &pa, &pb);
                    let sp = &mut springs[ei];
                    sp.typ |= SPRING_BENDING;
                    sp.pa = pa;
                    sp.pb = pb;
                    sp.mn = ei as i32;
                    sp.restang = ra;
                    sp.ang_stiffness = (self.verts[i].bend_stiff + self.verts[j].bend_stiff) / 2.0;
                } else if refs[ei].0 == 3 {
                    let sp = &mut springs[ei];
                    sp.typ &= !SPRING_BENDING;
                    sp.pa = Vec::new();
                    sp.pb = Vec::new();
                }
            }
        }
        self.springs = springs;
        Ok(())
    }

    /// `cloth_update_spring_lengths` (used when shrink_min != 0).
    fn update_spring_lengths(&mut self) {
        let mut avg = 0.0f32;
        let mut count = 0u32;
        for k in (0..self.springs.len()).rev() {
            let (i, j, typ) = (self.springs[k].ij as usize, self.springs[k].kl as usize, self.springs[k].typ);
            if typ != SPRING_SEWING {
                let sf = if typ & (SPRING_STRUCTURAL | SPRING_SHEAR | SPRING_BENDING) != 0 { self.shrink_factor(i, j) } else { 1.0 };
                self.springs[k].restlen = len_v3v3(self.verts[j].xrest, self.verts[i].xrest) * sf;
                if typ & SPRING_BENDING != 0 {
                    let ra = self.spring_angle_rest(i, j, &self.springs[k].pa, &self.springs[k].pb);
                    self.springs[k].restang = ra;
                }
            }
            if typ & SPRING_STRUCTURAL != 0 {
                avg += self.springs[k].restlen;
                count += 1;
            }
        }
        if count > 0 {
            avg /= count as f32;
        }
        self.avg_spring_len = avg;
    }

    /// `cloth_calc_spring_force`
    fn calc_spring_force(&mut self, k: usize) {
        let s = &self.s;
        let sp = &self.springs[k];
        let avg = self.avg_spring_len;
        let using_angular = true;
        let resist_compress = false;
        if sp.typ & SPRING_BENDING != 0 && using_angular {
            let scaling = s.bending + sp.ang_stiffness * (s.bending_max - s.bending).abs();
            let kk = scaling * sp.restlen * 0.1;
            let (i, j, damp, restang) = (sp.ij as usize, sp.kl as usize, s.bending_damping, sp.restang);
            self.id.force_spring_angular(i, j, &self.springs[k].pa, &self.springs[k].pb, restang, kk, damp);
        }
        let s = &self.s;
        let sp = &self.springs[k];
        if sp.typ & (SPRING_STRUCTURAL | SPRING_SEWING) != 0 {
            let scaling_tension = s.tension + sp.lin_stiffness * (s.tension_max - s.tension).abs();
            let k_tension = scaling_tension / (avg + f32::EPSILON);
            if sp.typ & SPRING_SEWING != 0 {
                let (i, j, r, td, ms) = (sp.ij as usize, sp.kl as usize, sp.restlen, s.tension_damp, s.max_sewing);
                self.id.force_spring_linear(i, j, r, k_tension, td, 0.0, 0.0, false, false, ms);
            } else {
                let scaling_compression = s.compression + sp.lin_stiffness * (s.compression_max - s.compression).abs();
                let k_compression = scaling_compression / (avg + f32::EPSILON);
                let (i, j, r, td, cd) = (sp.ij as usize, sp.kl as usize, sp.restlen, s.tension_damp, s.compression_damp);
                self.id.force_spring_linear(i, j, r, k_tension, td, k_compression, cd, resist_compress, using_angular, 0.0);
            }
        } else if sp.typ & SPRING_SHEAR != 0 {
            let scaling = s.shear + sp.lin_stiffness * (s.shear_max - s.shear).abs();
            let kk = scaling / (avg + f32::EPSILON);
            let (i, j, r, d) = (sp.ij as usize, sp.kl as usize, sp.restlen, s.shear_damp);
            self.id.force_spring_linear(i, j, r, kk, d, 0.0, 0.0, resist_compress, false, 0.0);
        }
    }

    /// `cloth_calc_force`
    fn calc_force(&mut self, time: f32) {
        let gravity = match self.gravity_frame {
            // mul_v3_v3fl(gravity, scene->physics_settings.gravity, 0.001f * global_gravity)
            Some(g) => [g[0] * 0.001, g[1] * 0.001, g[2] * 0.001],
            None => {
                let g = self.s.gravity;
                let scale = 0.001f32 * self.gravity_scale;
                [g[0] * scale, g[1] * scale, g[2] * scale]
            }
        };
        let drag = self.s.air_damping * 0.01;
        for i in 0..self.verts.len() {
            let mass = self.verts[i].mass;
            self.id.force_gravity(i, mass, gravity);
            let v = &self.verts[i];
            if v.flags & VERT_PINNED == 0 && v.goal > f32::EPSILON {
                let goal_x = interp(v.xold, v.xconst, time);
                let goal_v = sub(v.xconst, v.xold);
                let k = v.goal * self.s.goalspring / (self.avg_spring_len + f32::EPSILON);
                let fr = self.s.goalfrict * 0.01;
                self.id.force_spring_goal(i, goal_x, goal_v, k, fr);
            }
        }
        self.id.force_drag(drag);
        for k in (0..self.springs.len()).rev() {
            self.calc_spring_force(k);
        }
    }

    /// `cloth_setup_constraints`
    fn setup_constraints(&mut self) {
        self.id.clear_constraints();
        for (i, v) in self.verts.iter_mut().enumerate() {
            if v.flags & VERT_PINNED != 0 {
                self.id.add_constraint_ndof0(i, ZERO3);
            }
            v.impulse_count = 0;
        }
    }

    /// `do_step_cloth` + `SIM_cloth_solve`: simulate one frame. The pin goals stay at the
    /// start positions (static base mesh).
    pub fn step_frame(&mut self, colliders: &mut [Collider]) -> SolverResult {
        self.step_frame_scaled(colliders, 1.0)
    }

    /// `SIM_cloth_solver_set_positions`: the solver state from the vertex positions and velocities
    /// (world space), as after a point cache read.
    pub fn set_state(&mut self, x: &[V3], v: &[V3]) {
        for (i, vert) in self.verts.iter_mut().enumerate() {
            vert.x = x[i];
            vert.v = v[i];
            self.id.x[i] = x[i];
            self.id.v[i] = v[i];
        }
    }

    /// `step_frame` with `sim_parms->timescale` (`clothModifier_do`: `timescale *= framenr - simframe`,
    /// one step over a frame jump; `time_scale` = 1).
    pub fn step_frame_scaled(&mut self, colliders: &mut [Collider], timescale: f32) -> SolverResult {
        self.timescale = timescale;
        // do_step_cloth
        for v in self.verts.iter_mut() {
            v.xold = v.xconst;
            v.txold = v.x;
            // xconst = current base mesh position (static: unchanged)
        }
        if self.s.shrink_min != 0.0 {
            self.update_spring_lengths();
        }
        // SIM_cloth_solve
        let steps = self.s.steps_per_frame.max(1);
        let sim_dt = 1.0f32 / steps as f32; // sim_parms->dt
        let dt = sim_dt * timescale;
        let n = self.verts.len();
        let mut worst = SolverResult { success: true, iterations: 0, error: 0.0 };
        if self.s.use_pins {
            for i in 0..n {
                if self.verts[i].flags & VERT_PINNED != 0 {
                    let v = sub(self.verts[i].xconst, self.verts[i].xold);
                    self.id.v[i] = v;
                }
            }
        }
        let mut step = 0.0f32;
        let tf = timescale;
        while step < tf {
            let t0 = std::time::Instant::now();
            self.setup_constraints();
            self.id.clear_forces();
            self.calc_force(step);
            let t1 = std::time::Instant::now();
            let r = self.id.solve_velocities(dt);
            let t2 = std::time::Instant::now();
            worst.success &= r.success;
            worst.iterations = worst.iterations.max(r.iterations);
            worst.error = worst.error.max(r.error);
            self.solve_collisions(colliders, step, dt, timescale);
            if self.velocity_scale != 1.0 {
                let k = self.velocity_scale;
                for v in self.id.vnew.iter_mut() {
                    *v = mul(*v, k);
                }
            }
            let t3 = std::time::Instant::now();
            self.time_s[0] += (t1 - t0).as_secs_f64();
            self.time_s[1] += (t2 - t1).as_secs_f64();
            self.time_s[2] += (t3 - t2).as_secs_f64();
            self.id.solve_positions(dt);
            self.id.apply_result();
            for i in 0..n {
                if self.s.use_pins && self.verts[i].flags & VERT_PINNED != 0 {
                    let x = interp(self.verts[i].xold, self.verts[i].xconst, step + dt);
                    self.id.x[i] = x;
                }
                self.verts[i].txold = self.id.x[i];
            }
            step += dt;
        }
        for i in 0..n {
            self.verts[i].x = self.id.x[i];
            self.verts[i].v = self.id.v[i];
            self.verts[i].txold = self.verts[i].x;
        }
        self.last_result = worst;
        worst
    }

    /// `cloth_solve_collisions`
    fn solve_collisions(&mut self, colliders: &mut [Collider], step: f32, dt: f32, timescale: f32) {
        if !(self.s.collision || self.s.self_collision) {
            return;
        }
        let steps = self.s.steps_per_frame.max(1);
        let time_multiplier = 1.0 / (1.0 / steps as f32 * timescale);
        self.id.solve_positions(dt);
        let n = self.verts.len();
        for i in 0..n {
            self.verts[i].tx = self.id.xnew[i];
            self.verts[i].tv = sub(self.verts[i].tx, self.verts[i].txold);
            self.verts[i].dcvel = ZERO3;
        }
        if collision::cloth_bvh_collision(self, colliders, step / timescale, dt / timescale) != 0 {
            for i in 0..n {
                if self.s.use_pins && self.verts[i].flags & VERT_PINNED != 0 {
                    continue;
                }
                let mut tv = self.id.vnew[i];
                madd(&mut tv, self.verts[i].dcvel, time_multiplier);
                self.id.vnew[i] = tv;
            }
        }
    }

    pub fn positions(&self) -> Vec<V3> {
        self.verts.iter().map(|v| v.x).collect()
    }
}

/// Hair bending spring type (not used for cloth; kept for the block count rule).
pub const SPRING_BENDING_HAIR: u32 = 1 << 6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blender_edge_order_small_mesh() {
        // existing (sewing) edges first, then face edges in face-corner order (prev, corner)
        let e = blender_edges(&[[0, 1, 2], [2, 1, 3]], &[[4, 0]], 4);
        assert_eq!(e, vec![[4, 0], [0, 2], [0, 1], [1, 2], [2, 3], [1, 3]]);
    }

    #[test]
    fn pin_goal_is_pow2_of_pow2_and_snaps() {
        let input = ClothInput {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            tris: vec![[0, 1, 2]],
            pin_weight: vec![0.6, 1.0, 0.0],
            self_exclude_weight: vec![0.0, 0.5, 0.0],
            ..Default::default()
        };
        let s = Settings { use_pins: true, self_collision: true, tension: 30.0, ..Settings::default() };
        let c = Cloth::new(&input, s).unwrap();
        let x2 = 0.6f32 * 0.6f32;
        assert_eq!(c.verts[0].goal.to_bits(), (x2 * x2).to_bits());
        assert!(c.verts[1].flags & VERT_PINNED != 0);
        assert!(c.verts[1].flags & VERT_NOSELFCOLL != 0);
        assert!(c.verts[2].flags & (VERT_PINNED | VERT_NOSELFCOLL) == 0);
        // the RNA setter raises the max stiffness to the base value
        assert_eq!(c.s.tension_max, 30.0);
    }
}
