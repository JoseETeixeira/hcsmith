//! The Manifold library v3.5.2 (<https://github.com/elalish/manifold>, Apache-2.0), vendored in
//! `manifold-3.5.2/` and linked statically. Blender 5.2 links the same version for the MANIFOLD
//! boolean solver (`build_files/build_environment/cmake/versions.cmake`). This crate gives only the
//! calls of Blender's `mesh_boolean_manifold.cc`: a manifold from a triangle mesh (`get_manifold`),
//! `Manifold::BatchBoolean`, `Manifold::TrimByPlane` and `Manifold::GetMeshGL`.

use std::ffi::c_void;

unsafe extern "C" {
    fn hm_manifold_new(pos: *const f32, nvert: usize, tri: *const u32, ntri: usize, face_id: *const u32, mesh_index: u32) -> *mut c_void;
    fn hm_manifold_free(m: *mut c_void);
    fn hm_manifold_status(m: *const c_void) -> i32;
    fn hm_batch_boolean(ms: *const *mut c_void, n: usize, op: i32) -> *mut c_void;
    fn hm_trim_by_plane(m: *const c_void, nx: f64, ny: f64, nz: f64, offset: f64) -> *mut c_void;
    fn hm_get_meshgl(m: *const c_void) -> *mut c_void;
    fn hm_meshgl_free(g: *mut c_void);
    fn hm_meshgl_sizes(g: *const c_void, out7: *mut usize);
    fn hm_meshgl_copy(g: *const c_void, vert: *mut f32, tri: *mut u32, face_id: *mut u32, run_index: *mut u32, run_original_id: *mut u32);
}

/// `manifold::Manifold::Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    NoError,
    NonFiniteVertex,
    NotManifold,
    VertexOutOfBounds,
    PropertiesWrongLength,
    MissingPositionProperties,
    MergeVectorsDifferentLengths,
    MergeIndexOutOfBounds,
    TransformWrongLength,
    RunIndexWrongLength,
    FaceIDWrongLength,
    InvalidConstruction,
    ResultTooLarge,
    InvalidTangents,
    Cancelled,
    /// A C++ exception (no Manifold value).
    Exception,
}

impl Status {
    fn from_i32(v: i32) -> Status {
        use Status::*;
        [
            NoError,
            NonFiniteVertex,
            NotManifold,
            VertexOutOfBounds,
            PropertiesWrongLength,
            MissingPositionProperties,
            MergeVectorsDifferentLengths,
            MergeIndexOutOfBounds,
            TransformWrongLength,
            RunIndexWrongLength,
            FaceIDWrongLength,
            InvalidConstruction,
            ResultTooLarge,
            InvalidTangents,
            Cancelled,
        ]
        .get(v as usize)
        .copied()
        .unwrap_or(Exception)
    }
}

/// `manifold::OpType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpType {
    Add = 0,
    Subtract = 1,
    Intersect = 2,
}

/// `manifold::MeshGL` (float, `numProp` 3 for the meshes of this crate).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshGl {
    pub num_prop: usize,
    pub vert_properties: Vec<f32>,
    pub tri_verts: Vec<u32>,
    pub face_id: Vec<u32>,
    pub run_index: Vec<u32>,
    pub run_original_id: Vec<u32>,
    /// The size of `mergeFromVert` (Blender asserts that it is empty).
    pub merge_len: usize,
}

impl MeshGl {
    pub fn num_vert(&self) -> usize {
        if self.num_prop == 0 { 0 } else { self.vert_properties.len() / self.num_prop }
    }
    pub fn num_tri(&self) -> usize {
        self.tri_verts.len() / 3
    }
}

/// An owned `manifold::Manifold`.
pub struct Manifold(*mut c_void);

impl Drop for Manifold {
    fn drop(&mut self) {
        unsafe { hm_manifold_free(self.0) }
    }
}

impl Manifold {
    /// Blender `get_manifold`: `pos` has 3 floats for each vertex, `tri` 3 vertex indices for each
    /// triangle, `face_id` one value for each triangle; one run with `runOriginalID` = `mesh_index`.
    pub fn from_triangles(pos: &[f32], tri: &[u32], face_id: &[u32], mesh_index: u32) -> Option<Manifold> {
        assert_eq!(pos.len() % 3, 0);
        assert_eq!(tri.len() % 3, 0);
        assert_eq!(face_id.len(), tri.len() / 3);
        let p = unsafe { hm_manifold_new(pos.as_ptr(), pos.len() / 3, tri.as_ptr(), tri.len() / 3, face_id.as_ptr(), mesh_index) };
        (!p.is_null()).then_some(Manifold(p))
    }

    /// `Manifold::Status()`.
    pub fn status(&self) -> Status {
        Status::from_i32(unsafe { hm_manifold_status(self.0) })
    }

    /// `Manifold::BatchBoolean(manifolds, op)`.
    pub fn batch_boolean(ms: &[Manifold], op: OpType) -> Option<Manifold> {
        let ptrs: Vec<*mut c_void> = ms.iter().map(|m| m.0).collect();
        let p = unsafe { hm_batch_boolean(ptrs.as_ptr(), ptrs.len(), op as i32) };
        (!p.is_null()).then_some(Manifold(p))
    }

    /// `Manifold::TrimByPlane(normal, origin_offset)`.
    pub fn trim_by_plane(&self, normal: [f64; 3], origin_offset: f64) -> Option<Manifold> {
        let p = unsafe { hm_trim_by_plane(self.0, normal[0], normal[1], normal[2], origin_offset) };
        (!p.is_null()).then_some(Manifold(p))
    }

    /// `Manifold::GetMeshGL()`.
    pub fn mesh_gl(&self) -> Option<MeshGl> {
        let g = unsafe { hm_get_meshgl(self.0) };
        if g.is_null() {
            return None;
        }
        let mut n = [0usize; 7];
        unsafe { hm_meshgl_sizes(g, n.as_mut_ptr()) };
        let mut out = MeshGl {
            num_prop: n[0],
            vert_properties: vec![0.0; n[1]],
            tri_verts: vec![0; n[2]],
            face_id: vec![0; n[3]],
            run_index: vec![0; n[4]],
            run_original_id: vec![0; n[5]],
            merge_len: n[6],
        };
        unsafe {
            hm_meshgl_copy(
                g,
                out.vert_properties.as_mut_ptr(),
                out.tri_verts.as_mut_ptr(),
                out.face_id.as_mut_ptr(),
                out.run_index.as_mut_ptr(),
                out.run_original_id.as_mut_ptr(),
            );
            hm_meshgl_free(g);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(o: [f32; 3], face_start: u32, k: u32) -> Manifold {
        let mut v = Vec::new();
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    v.extend([o[0] + a as f32, o[1] + b as f32, o[2] + c as f32]);
                }
            }
        }
        let quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
        let mut t = Vec::new();
        let mut f = Vec::new();
        for (i, q) in quads.iter().enumerate() {
            t.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
            f.extend([face_start + i as u32; 2]);
        }
        Manifold::from_triangles(&v, &t, &f, k).unwrap()
    }

    /// The m1 probe (two unit boxes, UNION): manifold3d 3.5.2 gives 20 vertices and 36 triangles.
    #[test]
    fn union_of_two_boxes() {
        let ms = [cube([0.0; 3], 0, 0), cube([0.5, 0.3, 0.0], 6, 1)];
        assert_eq!(ms[0].status(), Status::NoError);
        let r = Manifold::batch_boolean(&ms, OpType::Add).unwrap();
        assert_eq!(r.status(), Status::NoError);
        let g = r.mesh_gl().unwrap();
        assert_eq!((g.num_prop, g.num_vert(), g.num_tri(), g.merge_len), (3, 20, 36, 0));
        assert_eq!(&g.tri_verts[..6], &[0, 4, 1, 0, 1, 10]);
        assert_eq!(&g.face_id[..4], &[4, 4, 2, 2]);
    }

    #[test]
    fn open_mesh_is_not_manifold() {
        let m = Manifold::from_triangles(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[0, 1, 2], &[0], 0).unwrap();
        assert_eq!(m.status(), Status::NotManifold);
    }
}
