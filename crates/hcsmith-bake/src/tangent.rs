//! MikkTSpace tangents per triangle corner, with the inputs that Blender gives
//! (`source/blender/blenkernel/intern/mesh_tangent.cc`, commit fbe6228): object-space positions, corner
//! normals, UV in Blender convention (V flipped). Output: xyz tangent, w = +1 (orientation preserved)
//! or -1. Uses the `bevy_mikktspace` crate (MIT/Apache-2.0, port of the reference implementation).

use crate::tess::BakeMesh;
use bevy_mikktspace::{Geometry, TangentSpace, generate_tangents};
use glam::Vec4;

struct Geo<'a> {
    m: &'a BakeMesh,
    set: usize,
    out: Vec<Vec4>,
}

impl Geometry for Geo<'_> {
    fn num_faces(&self) -> usize {
        self.m.tris.len()
    }
    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }
    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.m.pos[self.m.tris[face][vert] as usize].to_array()
    }
    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.m.corner_n[face * 3 + vert].to_array()
    }
    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        self.m.uv_blender(self.set, face * 3 + vert).to_array()
    }
    fn set_tangent(&mut self, ts: Option<TangentSpace>, face: usize, vert: usize) {
        let t = ts.map(|t| t.tangent_encoded()).unwrap_or([1.0, 0.0, 0.0, 1.0]);
        self.out[face * 3 + vert] = Vec4::from_array(t);
    }
}

/// Tangent per corner (`tri * 3 + k`) for UV set `set`. The mesh must have that UV set.
pub fn mikk_tangents(m: &BakeMesh, set: usize) -> Vec<Vec4> {
    let mut g = Geo { m, set, out: vec![Vec4::new(1.0, 0.0, 0.0, 1.0); m.tris.len() * 3] };
    let _ = generate_tangents(&mut g);
    g.out
}
