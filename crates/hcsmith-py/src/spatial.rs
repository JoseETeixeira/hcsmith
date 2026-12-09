//! `hcsmith.math.kdtree.KDTree` and `hcsmith.math.bvhtree.BVHTree` (mathutils.kdtree and
//! mathutils.bvhtree). The KD-tree is a port of Blender `BLI_kdtree` (same balance and search
//! order). `BVHTree.find_nearest` uses the port of Blender `BLI_kdopbvh` (tree type 4, axis 6,
//! float32), so ties give the same polygon as Blender. `ray_cast` uses the hcsmith BVH (float64);
//! for equal distances it can return another triangle than Blender. N-gons are split as a fan,
//! not with Blender polyfill.

use crate::math::{parse3, parse_floats, vec_obj};
use hcsmith_core::kdopbvh::{
    bvhtree_ray_tri_intersection, bvhtree_sphereray_tri_intersection, closest_on_tri_to_point_v3, isect_tri_tri_v3, len_squared_v3v3,
    normal_tri_v3, normalize_v3, KdopBvh, Nearest, RayHit,
};
use hcsmith_core::kdtree::KdTree;
use hcsmith_core::polyfill::polyfill_calc_poly_v3;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

/// mathutils.kdtree.KDTree(size): insert points, call balance(), then search.
#[pyclass(name = "KDTree", module = "hcsmith.math.kdtree", unsendable)]
pub struct KDTree {
    tree: KdTree,
    size: usize,
}

fn nearest_tuple(py: Python<'_>, n: &hcsmith_core::kdtree::Nearest) -> PyResult<(Py<PyAny>, i64, f64)> {
    Ok((vec_obj(py, n.co.to_vec())?.into_any(), n.index as i64, n.dist as f64))
}

#[pymethods]
impl KDTree {
    #[new]
    fn new(size: usize) -> KDTree {
        KDTree { tree: KdTree::new(size), size }
    }
    /// Insert a point with an index. All inserts must come before balance().
    fn insert(&mut self, co: &Bound<'_, PyAny>, index: i64) -> PyResult<()> {
        if self.tree.len() >= self.size {
            return Err(PyRuntimeError::new_err("Size exceeded"));
        }
        let c = parse3(co, "KDTree.insert(co)")?;
        self.tree.insert(index as i32, c);
        Ok(())
    }
    /// Balance the tree (necessary before a search).
    fn balance(&mut self) {
        self.tree.balance();
    }
    /// Nearest point: (co, index, dist), or (None, None, None) when the tree is empty.
    /// `filter(index) -> bool` skips points when it returns False.
    #[pyo3(signature = (co, filter=None))]
    fn find(&self, py: Python<'_>, co: &Bound<'_, PyAny>, filter: Option<Py<PyAny>>) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        if !self.tree.is_balanced() {
            return Err(PyRuntimeError::new_err("KDTree must be balanced before calling find()"));
        }
        let c = parse3(co, "KDTree.find(co)")?;
        let r = match filter {
            None => self.tree.find(c),
            Some(f) => {
                let err = std::cell::RefCell::new(None);
                let r = self.tree.find_filtered(c, |i| {
                    if err.borrow().is_some() {
                        return false;
                    }
                    match f.bind(py).call1((i as i64,)).and_then(|v| v.is_truthy()) {
                        Ok(b) => b,
                        Err(e) => {
                            *err.borrow_mut() = Some(e);
                            false
                        }
                    }
                });
                if let Some(e) = err.into_inner() {
                    return Err(e);
                }
                r
            }
        };
        match r {
            Some(n) => {
                let (a, b, c) = nearest_tuple(py, &n)?;
                Ok((a, b.into_pyobject(py)?.into_any().unbind(), c.into_pyobject(py)?.into_any().unbind()))
            }
            None => Ok((py.None(), py.None(), py.None())),
        }
    }
    /// The n nearest points, nearest first: list of (co, index, dist).
    fn find_n(&self, py: Python<'_>, co: &Bound<'_, PyAny>, n: usize) -> PyResult<Py<PyList>> {
        if !self.tree.is_balanced() {
            return Err(PyRuntimeError::new_err("KDTree must be balanced before calling find_n()"));
        }
        let c = parse3(co, "KDTree.find_n(co)")?;
        let out = PyList::empty(py);
        for r in self.tree.find_n(c, n) {
            out.append(nearest_tuple(py, &r)?)?;
        }
        Ok(out.unbind())
    }
    /// All points within `radius`, nearest first: list of (co, index, dist).
    fn find_range(&self, py: Python<'_>, co: &Bound<'_, PyAny>, radius: f64) -> PyResult<Py<PyList>> {
        if !self.tree.is_balanced() {
            return Err(PyRuntimeError::new_err("KDTree must be balanced before calling find_range()"));
        }
        let c = parse3(co, "KDTree.find_range(co)")?;
        if (radius as f32) < 0.0 {
            return Err(PyRuntimeError::new_err("negative radius given"));
        }
        let out = PyList::empty(py);
        for r in self.tree.range(c, radius as f32) {
            out.append(nearest_tuple(py, &r)?)?;
        }
        Ok(out.unbind())
    }
}

/// mathutils.bvhtree.BVHTree: triangles and polygons for nearest-point and ray queries.
/// All queries use the port of Blender `BLI_kdopbvh` (tree type 4, axis 6, float32) and the
/// mathutils callbacks, so ties and the result order are the same as in Blender.
#[pyclass(name = "BVHTree", module = "hcsmith.math.bvhtree", unsendable)]
pub struct BVHTree {
    /// Blender k-DOP tree of the triangles.
    kdop: KdopBvh,
    /// Float32 coordinates and the triangles (vertex indices).
    coords: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    /// Polygon of each triangle (None with all_triangles=True: the triangle is the polygon).
    orig_index: Option<Vec<i32>>,
    /// Normal of each polygon (None: normal_tri_v3 of the triangle).
    orig_normal: Option<Vec<[f32; 3]>>,
    epsilon: f32,
}

/// `mathutils_array_parse(co, 2, 3 | MU_ARRAY_ZERO, ...)`: 2 or 3 values, z = 0 for 2.
fn parse_co(obj: &Bound<'_, PyAny>, prefix: &str) -> PyResult<[f32; 3]> {
    let v = parse_floats(obj)?;
    match v.len() {
        2 => Ok([v[0], v[1], 0.0]),
        3 => Ok([v[0], v[1], v[2]]),
        n => Err(PyValueError::new_err(format!("{prefix}: sequence size is {n}, expected [2 - 3]"))),
    }
}

impl BVHTree {
    /// `BLI_bvhtree_new(tris_len, epsilon, 4, 6)`, insert each triangle, balance.
    pub fn from_tris(coords: Vec<[f32; 3]>, tris: Vec<[u32; 3]>, orig_index: Option<Vec<i32>>, orig_normal: Option<Vec<[f32; 3]>>, epsilon: f32) -> BVHTree {
        let mut kdop = KdopBvh::new(tris.len(), epsilon, 4, 6);
        for (i, t) in tris.iter().enumerate() {
            kdop.insert(i as i32, &[coords[t[0] as usize], coords[t[1] as usize], coords[t[2] as usize]]);
        }
        kdop.balance();
        BVHTree { kdop, coords, tris, orig_index, orig_normal, epsilon }
    }

    pub fn build(verts: &[[f32; 3]], polys: &[Vec<u32>], epsilon: f64) -> PyResult<BVHTree> {
        BVHTree::build_ex(verts, polys, false, epsilon)
    }

    /// Blender `C_BVHTree_FromPolygons`. With `all_triangles`, each polygon is one triangle and
    /// there is no orig_index and no orig_normal. N-gons use the Newell normal and polyfill.
    pub fn build_ex(verts: &[[f32; 3]], polys: &[Vec<u32>], all_triangles: bool, epsilon: f64) -> PyResult<BVHTree> {
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut orig_index: Vec<i32> = Vec::new();
        let mut orig_normal: Vec<[f32; 3]> = Vec::new();
        for (pi, p) in polys.iter().enumerate() {
            if all_triangles && p.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "BVHTree.FromPolygons: non-triangle found at index {pi} with length of {}",
                    p.len()
                )));
            }
            if let Some(&bad) = p.iter().find(|&&i| i as usize >= verts.len()) {
                return Err(PyValueError::new_err(format!("BVHTree.FromPolygons: index {bad} out of range ({})", verts.len())));
            }
        }
        for (pi, p) in polys.iter().enumerate() {
            if all_triangles {
                tris.push([p[0], p[1], p[2]]);
                continue;
            }
            if p.len() == 3 {
                tris.push([p[0], p[1], p[2]]);
                orig_index.push(pi as i32);
                orig_normal.push(normal_tri_v3(&verts[p[0] as usize], &verts[p[1] as usize], &verts[p[2] as usize]));
            } else if p.len() > 3 {
                let mut n = [0.0f32; 3];
                let mut prev = verts[p[p.len() - 1] as usize];
                for &i in p {
                    let c = verts[i as usize];
                    n[0] += (prev[1] - c[1]) * (prev[2] + c[2]);
                    n[1] += (prev[2] - c[2]) * (prev[0] + c[0]);
                    n[2] += (prev[0] - c[0]) * (prev[1] + c[1]);
                    prev = c;
                }
                let n = normalize_v3(n).0;
                orig_normal.push(n);
                let pts: Vec<[f32; 3]> = p.iter().map(|&i| verts[i as usize]).collect();
                for t in polyfill_calc_poly_v3(&pts, n) {
                    tris.push([p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]]);
                    orig_index.push(pi as i32);
                }
            } else {
                orig_normal.push([0.0; 3]);
            }
        }
        let (oi, on) = if all_triangles { (None, None) } else { (Some(orig_index), Some(orig_normal)) };
        Ok(BVHTree::from_tris(verts.to_vec(), tris, oi, on, epsilon as f32))
    }

    fn tri_co(&self, i: i32) -> [[f32; 3]; 3] {
        let t = self.tris[i as usize];
        [self.coords[t[0] as usize], self.coords[t[1] as usize], self.coords[t[2] as usize]]
    }

    /// The `index` and `no` of a hit on triangle `i` (orig_index and orig_normal of mathutils).
    fn index_normal(&self, i: i32) -> (i32, [f32; 3]) {
        let index = match &self.orig_index {
            Some(o) => o[i as usize],
            None => i,
        };
        let no = match &self.orig_normal {
            Some(n) => n[index as usize],
            None => {
                let c = self.tri_co(i);
                normal_tri_v3(&c[0], &c[1], &c[2])
            }
        };
        (index, no)
    }

    fn tuple4(py: Python<'_>, co: [f32; 3], no: [f32; 3], index: i32, dist: f64) -> PyResult<Py<PyTuple>> {
        let t = PyTuple::new(
            py,
            [
                vec_obj(py, co.to_vec())?.into_any(),
                vec_obj(py, no.to_vec())?.into_any(),
                (index as i64).into_pyobject(py)?.into_any().unbind(),
                dist.into_pyobject(py)?.into_any().unbind(),
            ],
        )?;
        Ok(t.unbind())
    }

    fn none4(py: Python<'_>) -> PyResult<Py<PyTuple>> {
        Ok(PyTuple::new(py, [py.None(), py.None(), py.None(), py.None()])?.unbind())
    }

    /// `py_bvhtree_nearest_point_cb`.
    fn nearest_cb(&self, index: i32, co: &[f32; 3], nearest: &mut Nearest) {
        let c = self.tri_co(index);
        let q = closest_on_tri_to_point_v3(co, &c[0], &c[1], &c[2]);
        let d = len_squared_v3v3(co, &q);
        if d < nearest.dist_sq {
            let (oi, no) = self.index_normal(index);
            nearest.index = oi;
            nearest.dist_sq = d;
            nearest.co = q;
            nearest.no = no;
        }
    }

    /// The triangles of a `hcsmith.mesh.Edit` (`BM_mesh_calc_tessellation`: n-gons use the face
    /// normal of the BMesh).
    fn bmesh_tris(coords: &[[f32; 3]], faces: &[(Vec<u32>, [f32; 3])]) -> (Vec<[u32; 3]>, Vec<i32>) {
        BVHTree::tessellate(coords, faces, false)
    }

    /// The triangles of a mesh (`corner_tris_calc`: n-gons use the Newell normal of the
    /// positions, (0, 0, 1) when it is zero).
    fn mesh_tris(coords: &[[f32; 3]], faces: &[(Vec<u32>, [f32; 3])]) -> (Vec<[u32; 3]>, Vec<i32>) {
        BVHTree::tessellate(coords, faces, true)
    }

    fn tessellate(coords: &[[f32; 3]], faces: &[(Vec<u32>, [f32; 3])], newell: bool) -> (Vec<[u32; 3]>, Vec<i32>) {
        let mut tris = Vec::new();
        let mut orig = Vec::new();
        for (fi, (f, no)) in faces.iter().enumerate() {
            match f.len() {
                0..=2 => {}
                3 => {
                    tris.push([f[0], f[1], f[2]]);
                    orig.push(fi as i32);
                }
                4 => {
                    let mut a = [f[0], f[1], f[2]];
                    let mut b = [f[0], f[2], f[3]];
                    let (v1, v2, v3, v4) = (coords[f[0] as usize], coords[f[1] as usize], coords[f[2] as usize], coords[f[3] as usize]);
                    if is_quad_flip_v3_first_third_fast(&v1, &v2, &v3, &v4) {
                        a[2] = b[2];
                        b[0] = a[1];
                    }
                    tris.push(a);
                    tris.push(b);
                    orig.push(fi as i32);
                    orig.push(fi as i32);
                }
                _ => {
                    let pts: Vec<[f32; 3]> = f.iter().map(|&i| coords[i as usize]).collect();
                    let no = if newell {
                        let mut n = [0.0f32; 3];
                        let mut prev = pts[pts.len() - 1];
                        for &c in &pts {
                            n[0] += (prev[1] - c[1]) * (prev[2] + c[2]);
                            n[1] += (prev[2] - c[2]) * (prev[0] + c[0]);
                            n[2] += (prev[0] - c[0]) * (prev[1] + c[1]);
                            prev = c;
                        }
                        let (mut n, len) = normalize_v3(n);
                        if len == 0.0 {
                            n[2] = 1.0;
                        }
                        n
                    } else {
                        *no
                    };
                    for t in polyfill_calc_poly_v3(&pts, no) {
                        tris.push([f[t[0] as usize], f[t[1] as usize], f[t[2] as usize]]);
                        orig.push(fi as i32);
                    }
                }
            }
        }
        (tris, orig)
    }
}

/// Blender `is_quad_flip_v3_first_third_fast`.
fn is_quad_flip_v3_first_third_fast(v1: &[f32; 3], v2: &[f32; 3], v3: &[f32; 3], v4: &[f32; 3]) -> bool {
    let sub = |a: &[f32; 3], b: &[f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let (d12, d13, d14) = (sub(v2, v1), sub(v3, v1), sub(v4, v1));
    let ca = cross(d12, d13);
    let cb = cross(d14, d13);
    ca[0] * cb[0] + ca[1] * cb[1] + ca[2] * cb[2] > 0.0
}

fn floats3(obj: &Bound<'_, PyAny>) -> PyResult<[f32; 3]> {
    let v = parse_floats(obj)?;
    if v.len() < 3 {
        return Err(PyValueError::new_err("expected 3 values"));
    }
    Ok([v[0], v[1], v[2]])
}

#[pymethods]
impl BVHTree {
    /// BVHTree.FromPolygons(vertices, polygons, all_triangles=False, epsilon=0.0).
    #[staticmethod]
    #[pyo3(name = "FromPolygons", signature = (vertices, polygons, all_triangles=false, epsilon=0.0))]
    fn from_polygons(vertices: &Bound<'_, PyAny>, polygons: &Bound<'_, PyAny>, all_triangles: bool, epsilon: f64) -> PyResult<BVHTree> {
        let mut verts = Vec::new();
        for v in vertices.try_iter()? {
            let v = parse_floats(&v?)?;
            if v.len() != 3 {
                return Err(PyValueError::new_err(format!("BVHTree vertex: : sequence size is {}, expected 3", v.len())));
            }
            verts.push([v[0], v[1], v[2]]);
        }
        let mut polys = Vec::new();
        for p in polygons.try_iter()? {
            let mut idx = Vec::new();
            for i in p?.try_iter()? {
                idx.push(i?.extract::<u32>()?);
            }
            polys.push(idx);
        }
        BVHTree::build_ex(&verts, &polys, all_triangles, epsilon)
    }

    /// BVHTree.FromBMesh(bmesh, epsilon=0.0): `bmesh` is a `hcsmith.mesh.Edit` (verts, faces with
    /// `verts` and `normal`). The triangles follow `BM_mesh_calc_tessellation`.
    #[staticmethod]
    #[pyo3(name = "FromBMesh", signature = (bmesh, epsilon=0.0))]
    fn from_bmesh(bmesh: &Bound<'_, PyAny>, epsilon: f64) -> PyResult<BVHTree> {
        let mut coords = Vec::new();
        for v in bmesh.getattr("verts")?.try_iter()? {
            coords.push(floats3(&v?.getattr("co")?)?);
        }
        let mut faces = Vec::new();
        for f in bmesh.getattr("faces")?.try_iter()? {
            let f = f?;
            let mut idx = Vec::new();
            for v in f.getattr("verts")?.try_iter()? {
                idx.push(v?.getattr("index")?.extract::<u32>()?);
            }
            faces.push((idx, floats3(&f.getattr("normal")?)?));
        }
        let (tris, orig) = BVHTree::bmesh_tris(&coords, &faces);
        let normals = faces.iter().map(|f| f.1).collect();
        Ok(BVHTree::from_tris(coords, tris, Some(orig), Some(normals), epsilon as f32))
    }

    /// BVHTree.FromObject(object, depsgraph, deform=True, cage=False, epsilon=0.0): the triangles
    /// of the evaluated mesh (`corner_tris` order, object space, like Blender). The normal of a
    /// hit is the triangle normal (Blender in background mode: the face normals are dirty).
    #[staticmethod]
    #[pyo3(name = "FromObject", signature = (object, depsgraph, deform=true, cage=false, epsilon=0.0))]
    fn from_object(py: Python<'_>, object: &Bound<'_, PyAny>, depsgraph: &Bound<'_, PyAny>, deform: bool, cage: bool, epsilon: f64) -> PyResult<BVHTree> {
        if cage && !deform {
            return Err(PyValueError::new_err("BVHTree(): cage arg is unsupported when deform=False"));
        }
        let ob = if deform && !depsgraph.is_none() { object.call_method1("evaluated_get", (depsgraph,))? } else { object.clone() };
        let me = ob.getattr("data")?;
        if me.is_none() || !me.hasattr("loop_triangles")? {
            return Err(PyValueError::new_err(format!("BVHTree(): Object '{}' has no mesh data to be used", object.getattr("name")?)));
        }
        let mut coords = Vec::new();
        for v in me.getattr("vertices")?.try_iter()? {
            coords.push(floats3(&v?.getattr("co")?)?);
        }
        // `mesh->corner_tris()` (mesh_calc_tessellation_for_face_impl) and `mesh->face_normals()`.
        let mut faces = Vec::new();
        for f in me.getattr("polygons")?.try_iter()? {
            let idx: Vec<u32> = f?.getattr("vertices")?.extract()?;
            if let Some(&bad) = idx.iter().find(|&&i| i as usize >= coords.len()) {
                return Err(PyValueError::new_err(format!("BVHTree(): vertex index {bad} out of range")));
            }
            faces.push((idx, [0.0f32; 3]));
        }
        let (tris, orig) = BVHTree::mesh_tris(&coords, &faces);
        let _ = py;
        // Blender copies `face_normals()` only when they are not dirty. The evaluated mesh of a
        // headless session (no draw) has dirty face normals, so the normal is `normal_tri_v3`
        // of the hit triangle.
        Ok(BVHTree::from_tris(coords, tris, Some(orig), None, epsilon as f32))
    }

    /// Nearest point on the surface: (location, normal, index, distance) or 4 x None.
    #[pyo3(signature = (origin, distance=1.844_674_352_395_373e19))]
    fn find_nearest(&self, py: Python<'_>, origin: &Bound<'_, PyAny>, distance: f64) -> PyResult<Py<PyTuple>> {
        let co = parse_co(origin, "find_nearest")?;
        let max_dist = distance as f32;
        let mut nearest = Nearest { index: -1, co: [0.0; 3], no: [0.0; 3], dist_sq: max_dist * max_dist };
        if self.kdop.find_nearest(co, &mut nearest, |i, co, n| self.nearest_cb(i, co, n)) != -1 {
            return BVHTree::tuple4(py, nearest.co, nearest.no, nearest.index, nearest.dist_sq.sqrt() as f64);
        }
        BVHTree::none4(py)
    }

    /// First hit of a ray: (location, normal, index, distance) or 4 x None.
    #[pyo3(signature = (origin, direction, distance=f32::MAX as f64))]
    fn ray_cast(&self, py: Python<'_>, origin: &Bound<'_, PyAny>, direction: &Bound<'_, PyAny>, distance: f64) -> PyResult<Py<PyTuple>> {
        let co = parse_co(origin, "ray_cast")?;
        let dir = normalize_v3(parse_co(direction, "ray_cast")?).0;
        let mut hit = RayHit { index: -1, co: [0.0; 3], no: [0.0; 3], dist: distance as f32 };
        let eps = self.epsilon;
        let r = self.kdop.ray_cast(co, dir, 0.0, &mut hit, |i, ray, hit| {
            let c = self.tri_co(i);
            let dist = if eps == 0.0 {
                bvhtree_ray_tri_intersection(ray, &c[0], &c[1], &c[2])
            } else {
                bvhtree_sphereray_tri_intersection(ray, eps, hit.dist, &c[0], &c[1], &c[2])
            };
            if dist >= 0.0 && dist < hit.dist {
                let (oi, no) = self.index_normal(i);
                hit.index = oi;
                hit.dist = dist;
                let (o, d) = (ray.origin, ray.direction);
                hit.co = [o[0] + d[0] * dist, o[1] + d[1] * dist, o[2] + d[2] * dist];
                hit.no = no;
            }
        });
        if r != -1 {
            return BVHTree::tuple4(py, hit.co, hit.no, hit.index, hit.dist as f64);
        }
        BVHTree::none4(py)
    }

    /// All triangles within `distance`, in the tree order of Blender: list of
    /// (location, normal, index, distance).
    #[pyo3(signature = (origin, distance=1.844_674_352_395_373e19))]
    fn find_nearest_range(&self, py: Python<'_>, origin: &Bound<'_, PyAny>, distance: f64) -> PyResult<Py<PyList>> {
        let co = parse_co(origin, "find_nearest_range")?;
        let max_dist = distance as f32;
        let dist_sq_max = max_dist * max_dist;
        let mut found: Vec<Nearest> = Vec::new();
        self.kdop.range_query(co, max_dist, |i, co, _| {
            let c = self.tri_co(i);
            let q = closest_on_tri_to_point_v3(co, &c[0], &c[1], &c[2]);
            let d = len_squared_v3v3(co, &q);
            if d < dist_sq_max {
                let (oi, no) = self.index_normal(i);
                found.push(Nearest { index: oi, co: q, no, dist_sq: d });
            }
        });
        let out = PyList::empty(py);
        for n in found {
            out.append(BVHTree::tuple4(py, n.co, n.no, n.index, n.dist_sq.sqrt() as f64)?)?;
        }
        Ok(out.unbind())
    }

    /// Pairs (index_a, index_b) of polygons of this tree and `other` that intersect
    /// (`BLI_bvhtree_overlap` with the mathutils triangle test, Blender order).
    fn overlap(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Vec<(i64, i64)>> {
        let other = other.cast::<BVHTree>().map_err(|_| PyValueError::new_err("Expected a BVHTree argument"))?;
        let same = slf.as_ptr() == other.as_ptr();
        let a = slf.borrow();
        let b = other.borrow();
        let epsilon = max_std(a.epsilon, b.epsilon);
        let pairs = KdopBvh::overlap(&a.kdop, &b.kdop, same, |ia, ib| {
            let ta = a.tris[ia as usize];
            let tb = b.tris[ib as usize];
            let mut verts_shared = 0;
            if same {
                if ia == ib {
                    return false;
                }
                verts_shared = ta.iter().filter(|v| tb.contains(v)).count();
                if verts_shared >= 2 {
                    return false;
                }
            }
            match isect_tri_tri_v3(&a.tri_co(ia), &b.tri_co(ib)) {
                Some((i1, i2)) => verts_shared == 0 || len_squared_v3v3(&i1, &i2) > epsilon,
                None => false,
            }
        });
        let mut out = Vec::new();
        if let Some(pairs) = pairs {
            let use_unique = a.orig_index.is_some() || b.orig_index.is_some();
            let mut seen = std::collections::HashSet::new();
            for (mut ia, mut ib) in pairs {
                if use_unique {
                    if let Some(o) = &a.orig_index {
                        ia = o[ia as usize];
                    }
                    if let Some(o) = &b.orig_index {
                        ib = o[ib as usize];
                    }
                    if !seen.insert((ia, ib)) {
                        continue;
                    }
                }
                out.push((ia as i64, ib as i64));
            }
        }
        Ok(out)
    }
}

/// `max_ff(a, b)`: `(a > b) ? a : b`.
fn max_std(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

pub fn register(py: Python<'_>, math: &Bound<'_, PyModule>) -> PyResult<()> {
    let kd = PyModule::new(py, "kdtree")?;
    kd.add_class::<KDTree>()?;
    let bvh = PyModule::new(py, "bvhtree")?;
    bvh.add_class::<BVHTree>()?;
    math.add_submodule(&kd)?;
    math.add_submodule(&bvh)?;
    let modules = py.import("sys")?.getattr("modules")?;
    modules.set_item("hcsmith.math.kdtree", &kd)?;
    modules.set_item("hcsmith.math.bvhtree", &bvh)?;
    Ok(())
}
