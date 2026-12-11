//! Native side of `hcsmith.mesh` (bmesh). Lane M2-A owns this file.
//!
//! `BMeshData` wraps `hcsmith_core::bm::BMesh` (the BMesh model with the mempool slot order,
//! rule R-BMESH-POOL). Python element handles (`_bmesh.py`) hold the slot id of the element; the
//! methods here take and return slot ids. `kind` is one of "verts", "edges", "loops", "faces".

use crate::native_mesh::MeshData;
use hcsmith_core::bm::mesh::{BMesh, Kind, Role, NIL, SEAM, SELECT, HIDDEN, SMOOTH};
use hcsmith_core::bm::ops_a;
use pyo3::exceptions::{PyIndexError, PyReferenceError, PyValueError};
use pyo3::prelude::*;
use std::cell::RefCell;

#[pyclass(name = "BMeshData", module = "hcsmith._native", unsendable)]
pub struct BMeshData {
    pub bm: RefCell<BMesh>,
}

fn kind_of(k: &str) -> PyResult<Kind> {
    Ok(match k {
        "verts" | "v" => Kind::Vert,
        "edges" | "e" => Kind::Edge,
        "loops" | "l" => Kind::Loop,
        "faces" | "f" => Kind::Face,
        _ => return Err(PyValueError::new_err(format!("bmesh: element kind '{k}' not in ('verts', 'edges', 'loops', 'faces')"))),
    })
}

/// The "has been removed" error of Blender for an element of kind `k`.
pub(crate) fn dead(k: Kind) -> PyErr {
    let what = match k {
        Kind::Vert => "BMVert",
        Kind::Edge => "BMEdge",
        Kind::Loop => "BMLoop",
        Kind::Face => "BMFace",
    };
    PyReferenceError::new_err(format!("BMesh data of type {what} has been removed"))
}

impl BMeshData {
    fn chk(&self, k: Kind, s: u32) -> PyResult<()> {
        if self.bm.borrow().is_used(k, s) {
            Ok(())
        } else {
            Err(dead(k))
        }
    }
    fn layer_index(bm: &BMesh, kind: Kind, role: &Role) -> Option<usize> {
        let cd = match kind {
            Kind::Vert => &bm.vdata,
            Kind::Edge => &bm.edata,
            Kind::Loop => &bm.ldata,
            Kind::Face => &bm.pdata,
        };
        cd.find(role)
    }
}

fn opt(s: u32) -> Option<u32> {
    if s == NIL {
        None
    } else {
        Some(s)
    }
}

impl BMeshData {
    fn run_op(&self, name: &str, args_json: &str, packed: Vec<(String, String, Vec<u32>)>) -> PyResult<serde_json::Value> {
        let mut args: serde_json::Value = serde_json::from_str(args_json).map_err(|e| PyValueError::new_err(format!("bmesh_op({name}): {e}")))?;
        if !hcsmith_core::bm::names().contains(&name) {
            return Err(PyValueError::new_err(format!("bmesh.ops has no op '{name}'")));
        }
        if !packed.is_empty() {
            let map = args.as_object_mut().ok_or_else(|| PyValueError::new_err(format!("bmesh_op({name}): the arguments are not a JSON object")))?;
            for (key, kind, slots) in packed {
                map.insert(key, hcsmith_core::bm::out_elems(&kind, &slots));
            }
        }
        hcsmith_core::bm::run(&mut self.bm.borrow_mut(), name, &args).map_err(|e| PyValueError::new_err(format!("bmesh.ops.{name}(): {e}")))
    }
}

#[pymethods]
impl BMeshData {
    #[new]
    #[pyo3(signature = (use_operators=true))]
    fn py_new(use_operators: bool) -> BMeshData {
        BMeshData { bm: RefCell::new(BMesh::new(use_operators)) }
    }
    fn copy(&self) -> BMeshData {
        BMeshData { bm: RefCell::new(self.bm.borrow().clone()) }
    }
    /// An empty mesh in place of this one (`Edit.free()`, a second `Edit.__init__`): `BMesh::replace`,
    /// so the old element handles stay removed.
    #[pyo3(signature = (use_operators=true))]
    fn reset(&self, use_operators: bool) {
        self.bm.borrow_mut().replace(BMesh::new(use_operators));
    }
    fn clear(&self) {
        self.bm.borrow_mut().clear();
    }
    /// (verts, edges, faces, loops).
    fn counts(&self) -> (usize, usize, usize, usize) {
        let bm = self.bm.borrow();
        (bm.totvert(), bm.totedge(), bm.totface(), bm.totloop())
    }
    /// Live slots of one kind in iteration order.
    fn slots(&self, kind: &str) -> PyResult<Vec<u32>> {
        Ok(self.bm.borrow().slots(kind_of(kind)?))
    }
    /// The stored element index (`BMElem.index`; -1 for a new element until an index update).
    pub(crate) fn index_of(&self, kind: &str, s: u32) -> PyResult<i32> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let bm = self.bm.borrow();
        Ok(match k {
            Kind::Vert => bm.v[s].index,
            Kind::Edge => bm.e[s].index,
            Kind::Loop => bm.l[s].index,
            Kind::Face => bm.f[s].index,
        })
    }
    pub(crate) fn set_index(&self, kind: &str, s: u32, i: i32) -> PyResult<()> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let mut bm = self.bm.borrow_mut();
        match k {
            Kind::Vert => bm.v[s].index = i,
            Kind::Edge => bm.e[s].index = i,
            Kind::Loop => bm.l[s].index = i,
            Kind::Face => bm.f[s].index = i,
        }
        Ok(())
    }
    fn index_update(&self, kind: &str) -> PyResult<()> {
        let k = kind_of(kind)?;
        self.bm.borrow_mut().index_update(k);
        Ok(())
    }
    /// The free list of a pool, top first (for tests).
    fn free_list(&self, kind: &str) -> PyResult<Vec<u32>> {
        let bm = self.bm.borrow();
        Ok(match kind_of(kind)? {
            Kind::Vert => bm.v.free_list(),
            Kind::Edge => bm.e.free_list(),
            Kind::Face => bm.f.free_list(),
            Kind::Loop => bm.l.free_list(),
        })
    }

    // ---- Mesh <-> BMesh
    /// `BMesh.from_mesh(mesh)` (appends when the BMesh has data).
    fn from_mesh(&self, mesh: PyRef<'_, MeshData>) {
        self.bm.borrow_mut().from_topo(&mesh.slot.borrow().mesh);
    }
    /// `BMesh.to_mesh(mesh)`: the geometry in slot order replaces the data of `mesh`; the name and
    /// the material slots of `mesh` stay (an empty mesh with them, then the geometry appended).
    fn to_mesh_into(&self, mesh: PyRef<'_, MeshData>) -> PyResult<()> {
        let t = self.bm.borrow_mut().to_topo();
        mesh.replace_keep_slots(&t).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    // ---- vertices
    pub(crate) fn vert_co(&self, s: u32) -> PyResult<[f32; 3]> {
        self.chk(Kind::Vert, s)?;
        Ok(self.bm.borrow().v[s].co)
    }
    pub(crate) fn set_vert_co(&self, s: u32, co: [f32; 3]) -> PyResult<()> {
        self.chk(Kind::Vert, s)?;
        self.bm.borrow_mut().v[s].co = co;
        Ok(())
    }
    pub(crate) fn vert_no(&self, s: u32) -> PyResult<[f32; 3]> {
        self.chk(Kind::Vert, s)?;
        Ok(self.bm.borrow().v[s].no)
    }
    pub(crate) fn set_vert_no(&self, s: u32, no: [f32; 3]) -> PyResult<()> {
        self.chk(Kind::Vert, s)?;
        self.bm.borrow_mut().v[s].no = no;
        Ok(())
    }
    pub(crate) fn vert_edges(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Vert, s)?;
        Ok(self.bm.borrow().vert_edges(s))
    }
    pub(crate) fn vert_faces(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Vert, s)?;
        Ok(self.bm.borrow().vert_faces(s))
    }
    pub(crate) fn vert_loops(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Vert, s)?;
        Ok(self.bm.borrow().vert_loops(s))
    }
    /// (is_wire, is_manifold, is_boundary).
    pub(crate) fn vert_state(&self, s: u32) -> PyResult<(bool, bool, bool)> {
        self.chk(Kind::Vert, s)?;
        let bm = self.bm.borrow();
        Ok((bm.vert_is_wire(s), bm.vert_is_manifold(s), bm.vert_is_boundary(s)))
    }
    /// `bm.verts.new(co, example)`.
    #[pyo3(signature = (co, example=None))]
    fn vert_new(&self, co: [f32; 3], example: Option<u32>) -> PyResult<u32> {
        if let Some(x) = example {
            self.chk(Kind::Vert, x)?;
        }
        Ok(self.bm.borrow_mut().vert_create(co, example, false))
    }

    // ---- edges
    pub(crate) fn edge_verts(&self, s: u32) -> PyResult<(u32, u32)> {
        self.chk(Kind::Edge, s)?;
        Ok(self.bm.borrow().edge_verts(s))
    }
    pub(crate) fn edge_faces(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Edge, s)?;
        Ok(self.bm.borrow().edge_faces(s))
    }
    pub(crate) fn edge_loops(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Edge, s)?;
        Ok(self.bm.borrow().edge_loops(s))
    }
    /// (is_wire, is_manifold, is_boundary).
    pub(crate) fn edge_state(&self, s: u32) -> PyResult<(bool, bool, bool)> {
        self.chk(Kind::Edge, s)?;
        let bm = self.bm.borrow();
        Ok((bm.edge_is_wire(s), bm.edge_is_manifold(s), bm.edge_is_boundary(s)))
    }
    pub(crate) fn edge_calc_length(&self, s: u32) -> PyResult<f32> {
        self.chk(Kind::Edge, s)?;
        Ok(self.bm.borrow().edge_calc_length(s))
    }
    /// `bm.edges.new((v1, v2), example)`; an error when the edge exists (like Blender).
    #[pyo3(signature = (v1, v2, example=None))]
    fn edge_new(&self, v1: u32, v2: u32, example: Option<u32>) -> PyResult<u32> {
        self.chk(Kind::Vert, v1)?;
        self.chk(Kind::Vert, v2)?;
        if v1 == v2 {
            return Err(PyValueError::new_err("edges.new(): cannot make an edge with the same vertex twice"));
        }
        if self.bm.borrow().edge_exists(v1, v2) != NIL {
            return Err(PyValueError::new_err("edges.new(): this edge exists"));
        }
        Ok(self.bm.borrow_mut().edge_create(v1, v2, example, false))
    }
    /// `bmesh.utils.edge_split(edge, vert, fac)`: `(e_new, v_new)`.
    fn edge_split(&self, e: u32, v: u32, fac: f32) -> PyResult<(u32, u32)> {
        self.chk(Kind::Edge, e)?;
        self.chk(Kind::Vert, v)?;
        ops_a::utils_edge_split(&mut self.bm.borrow_mut(), e, v, fac).map_err(PyValueError::new_err)
    }

    // ---- faces
    pub(crate) fn face_verts(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().face_verts(s))
    }
    pub(crate) fn face_edges(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().face_edges(s))
    }
    pub(crate) fn face_loops(&self, s: u32) -> PyResult<Vec<u32>> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().face_loops(s))
    }
    pub(crate) fn face_no(&self, s: u32) -> PyResult<[f32; 3]> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().f[s].no)
    }
    pub(crate) fn set_face_no(&self, s: u32, no: [f32; 3]) -> PyResult<()> {
        self.chk(Kind::Face, s)?;
        self.bm.borrow_mut().f[s].no = no;
        Ok(())
    }
    pub(crate) fn face_normal_update(&self, s: u32) -> PyResult<()> {
        self.chk(Kind::Face, s)?;
        self.bm.borrow_mut().face_normal_update(s);
        Ok(())
    }
    pub(crate) fn face_normal_flip(&self, s: u32) -> PyResult<()> {
        self.chk(Kind::Face, s)?;
        self.bm.borrow_mut().face_normal_flip(s);
        Ok(())
    }
    pub(crate) fn face_mat(&self, s: u32) -> PyResult<i32> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().f[s].mat_nr as i32)
    }
    pub(crate) fn set_face_mat(&self, s: u32, m: i32) -> PyResult<()> {
        self.chk(Kind::Face, s)?;
        self.bm.borrow_mut().f[s].mat_nr = m as i16;
        Ok(())
    }
    pub(crate) fn face_calc_area(&self, s: u32) -> PyResult<f32> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().face_calc_area(s))
    }
    pub(crate) fn face_calc_center_median(&self, s: u32) -> PyResult<[f32; 3]> {
        self.chk(Kind::Face, s)?;
        Ok(self.bm.borrow().face_calc_center_median(s))
    }
    /// `bm.faces.new(verts, example)`: `BM_face_create_verts` with new edges; an error when the
    /// face exists.
    #[pyo3(signature = (verts, example=None))]
    fn face_new(&self, verts: Vec<u32>, example: Option<u32>) -> PyResult<u32> {
        for &v in &verts {
            self.chk(Kind::Vert, v)?;
        }
        if verts.len() < 3 {
            return Err(PyValueError::new_err("faces.new(): at least 3 vertices are necessary"));
        }
        let mut seen = std::collections::HashSet::new();
        if !verts.iter().all(|v| seen.insert(*v)) {
            return Err(PyValueError::new_err("faces.new(): found the same vertex used multiple times"));
        }
        if self.bm.borrow().face_exists(&verts) != NIL {
            return Err(PyValueError::new_err("faces.new(): face already exists"));
        }
        let mut bm = self.bm.borrow_mut();
        // bpy_bmfaceseq_new: BM_face_create_verts(.., BM_CREATE_NOP, true). Without an example the
        // normal stays zero (BM_face_create), like Blender.
        Ok(bm.face_create_verts(&verts, example, false, true))
    }

    // ---- loops
    /// (vert, edge, face, next, prev, radial_next, radial_prev).
    pub(crate) fn loop_links(&self, s: u32) -> PyResult<(u32, u32, u32, u32, u32, u32, u32)> {
        self.chk(Kind::Loop, s)?;
        let bm = self.bm.borrow();
        let l = &bm.l[s];
        Ok((l.v, l.e, l.f, l.next, l.prev, l.radial_next, l.radial_prev))
    }

    // ---- header flags: "select", "hide", "smooth", "seam", "tag"
    pub(crate) fn hflag(&self, kind: &str, s: u32, name: &str) -> PyResult<bool> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let bit = flag_bit(name)?;
        let bm = self.bm.borrow();
        let h = match k {
            Kind::Vert => bm.v[s].hflag,
            Kind::Edge => bm.e[s].hflag,
            Kind::Loop => bm.l[s].hflag,
            Kind::Face => bm.f[s].hflag,
        };
        Ok(h & bit != 0)
    }
    pub(crate) fn set_hflag(&self, kind: &str, s: u32, name: &str, on: bool) -> PyResult<()> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let bit = flag_bit(name)?;
        let mut bm = self.bm.borrow_mut();
        let h = match k {
            Kind::Vert => &mut bm.v[s].hflag,
            Kind::Edge => &mut bm.e[s].hflag,
            Kind::Loop => &mut bm.l[s].hflag,
            Kind::Face => &mut bm.f[s].hflag,
        };
        if on {
            *h |= bit;
        } else {
            *h &= !bit;
        }
        Ok(())
    }

    // ---- remove (`bm.verts.remove(v)`: BM_vert_kill, ...)
    fn remove(&self, kind: &str, s: u32) -> PyResult<()> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let mut bm = self.bm.borrow_mut();
        match k {
            Kind::Vert => bm.vert_kill(s),
            Kind::Edge => bm.edge_kill(s),
            Kind::Face => bm.face_kill(s),
            Kind::Loop => return Err(PyValueError::new_err("loops cannot be removed")),
        }
        Ok(())
    }

    // ---- layers
    /// Layer names of one kind and type ("uv", "color", "float", "int", ...).
    pub(crate) fn layer_names(&self, kind: &str, what: &str) -> PyResult<Vec<String>> {
        let k = kind_of(kind)?;
        let bm = self.bm.borrow();
        let cd = match k {
            Kind::Vert => &bm.vdata,
            Kind::Edge => &bm.edata,
            Kind::Loop => &bm.ldata,
            Kind::Face => &bm.pdata,
        };
        Ok(cd
            .layers
            .iter()
            .filter_map(|l| match (&l.role, what) {
                (Role::Uv(n), "uv") => Some(n.clone()),
                (Role::Color(n), "color") => Some(n.clone()),
                (Role::Attr(n, t), w) if t.name().eq_ignore_ascii_case(w) || (w == "float" && t.name() == "FLOAT") || (w == "int" && t.name() == "INT") => Some(n.clone()),
                (Role::ShapeKey(n), "shape") => Some(n.clone()),
                _ => None,
            })
            .collect())
    }
    /// One item of a layer: f32 values (int layers as floats).
    fn layer_get(&self, kind: &str, what: &str, name: &str, s: u32) -> PyResult<Vec<f64>> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let bm = self.bm.borrow();
        let (li, fl) = find_layer(&bm, k, what, name)?;
        let cd = cd_of(&bm, k);
        let it = cd.layers[li].get(s);
        Ok(it.iter().map(|&b| if fl { f32::from_bits(b) as f64 } else { b as i32 as f64 }).collect())
    }
    fn layer_set(&self, kind: &str, what: &str, name: &str, s: u32, v: Vec<f64>) -> PyResult<()> {
        let k = kind_of(kind)?;
        self.chk(k, s)?;
        let mut bm = self.bm.borrow_mut();
        let (li, fl) = find_layer(&bm, k, what, name)?;
        let cd = match k {
            Kind::Vert => &mut bm.vdata,
            Kind::Edge => &mut bm.edata,
            Kind::Loop => &mut bm.ldata,
            Kind::Face => &mut bm.pdata,
        };
        let c = cd.layers[li].comps;
        if v.len() != c {
            return Err(PyValueError::new_err(format!("layer '{name}': {} values, expected {c}", v.len())));
        }
        let bits: Vec<u32> = v.iter().map(|&x| if fl { (x as f32).to_bits() } else { (x as i64) as i32 as u32 }).collect();
        cd.layers[li].set(s, &bits);
        Ok(())
    }
    /// Remove a layer (`layers.uv.remove(layer)`).
    fn layer_remove(&self, kind: &str, what: &str, name: &str) -> PyResult<()> {
        let k = kind_of(kind)?;
        let mut bm = self.bm.borrow_mut();
        let (li, _) = find_layer(&bm, k, what, name)?;
        let cd = match k {
            Kind::Vert => &mut bm.vdata,
            Kind::Edge => &mut bm.edata,
            Kind::Loop => &mut bm.ldata,
            Kind::Face => &mut bm.pdata,
        };
        cd.layers.remove(li);
        if what == "color" {
            bm.meta.color_order.retain(|x| x.0 != name);
        }
        Ok(())
    }

    /// `BMesh.transform(matrix, filter)`: `m` is column-major (m[col][row]) like `Mesh.transform`.
    #[pyo3(signature = (m, verts=None))]
    fn transform(&self, m: Vec<f32>, verts: Option<Vec<u32>>) -> PyResult<()> {
        if m.len() != 16 {
            return Err(PyValueError::new_err("transform: 16 values expected"));
        }
        let mm = [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]], [m[12], m[13], m[14], m[15]]];
        let mut bm = self.bm.borrow_mut();
        let vs = match verts {
            Some(v) => v.into_iter().filter(|&s| bm.v.is_used(s)).collect(),
            None => bm.verts(),
        };
        for s in vs {
            let p = bm.v[s].co;
            let mut r = [0f32; 3];
            for i in 0..3 {
                r[i] = p[0] * mm[0][i] + p[1] * mm[1][i] + p[2] * mm[2][i] + mm[3][i];
            }
            bm.v[s].co = r;
        }
        Ok(())
    }
    /// `BMesh.normal_update()`.
    fn normal_update(&self) {
        ops_a::normals_update(&mut self.bm.borrow_mut());
    }

    // ---- ops
    /// Run an op of the native op table (`hcsmith_core::bm`). An argument element is
    /// `{"v"|"e"|"l"|"f": slot}`, an argument list of one kind can also be packed
    /// (`{"__slots__": kind, "s": [...]}`); element lists and maps of the result are packed
    /// (`{"__slots__": kind, "s": [...]}`, `{"__slotmap__": [key kind, value kind], "s": [...]}`).
    fn bmesh_op(&self, name: &str, args_json: &str) -> PyResult<String> {
        Ok(self.run_op(name, args_json, Vec::new())?.to_string())
    }
    /// `bmesh_op` with packed lists in and out (no JSON object for each element).
    /// `packed`: more arguments `(name, kind, slots)`, each a list of elements of one kind; they go
    /// into the arguments as packed lists (`hcsmith_core::bm::elems`).
    /// Returns the JSON result and the packed results `(name, value)` as handles of `bm`: a list for
    /// `out_elems`, a dict for `out_map`. A packed result stays in the JSON result as `null`, to keep
    /// the key order.
    fn bmesh_op_packed(&self, py: Python<'_>, name: &str, args_json: &str, packed: Vec<(String, String, Vec<u32>)>, bm: Py<PyAny>) -> PyResult<(String, Vec<(String, Py<PyAny>)>)> {
        let mut r = self.run_op(name, args_json, packed)?;
        let mut outs = Vec::new();
        if let Some(map) = r.as_object_mut() {
            for (key, v) in map.iter_mut() {
                if let Some((kinds, slots)) = hcsmith_core::bm::unpack_out(v) {
                    outs.push((key.clone(), crate::native_bmelem::packed_handles(py, &bm, &kinds, &slots)?));
                    *v = serde_json::Value::Null;
                }
            }
        }
        Ok((r.to_string(), outs))
    }
    #[staticmethod]
    fn bmesh_op_names() -> Vec<&'static str> {
        hcsmith_core::bm::names()
    }
    // ---- compat with the lane C probe (positions in iteration order, not slots)
    /// `bmesh.ops.remove_doubles(bm, verts=[bm.verts[i] for i in verts], dist)`.
    fn remove_doubles_in(&self, verts: Vec<u32>, dist: f32) -> PyResult<usize> {
        let mut bm = self.bm.borrow_mut();
        let table = bm.verts();
        let mut vs = Vec::with_capacity(verts.len());
        for i in verts {
            vs.push(*table.get(i as usize).ok_or_else(|| PyIndexError::new_err("remove_doubles(): vertex index out of range"))?);
        }
        Ok(ops_a::remove_doubles(&mut bm, &vs, dist, false))
    }
    /// `bmesh.ops.triangulate(bm, faces=[faces where mask], quad_method, ngon_method)`.
    #[pyo3(signature = (mask=None, quad_method="BEAUTY", ngon_method="BEAUTY"))]
    fn triangulate(&self, mask: Option<Vec<bool>>, quad_method: &str, ngon_method: &str) -> PyResult<()> {
        let q = ops_a::QuadMethod::from_name(quad_method).ok_or_else(|| PyValueError::new_err(format!("triangulate(): quad_method '{quad_method}' not in ('BEAUTY', 'FIXED', 'ALTERNATE', 'SHORT_EDGE', 'LONG_EDGE')")))?;
        let nb = match ngon_method {
            "BEAUTY" => true,
            "EAR_CLIP" => false,
            _ => return Err(PyValueError::new_err(format!("triangulate(): ngon_method '{ngon_method}' not in ('BEAUTY', 'EAR_CLIP')"))),
        };
        let mut bm = self.bm.borrow_mut();
        let table = bm.faces();
        let faces: Vec<u32> = match mask {
            Some(m) => table.iter().zip(m).filter(|(_, k)| *k).map(|(f, _)| *f).collect(),
            None => table,
        };
        ops_a::triangulate(&mut bm, &faces, q, nb);
        Ok(())
    }
}

fn flag_bit(name: &str) -> PyResult<u8> {
    Ok(match name {
        "select" => SELECT,
        "hide" => HIDDEN,
        "smooth" => SMOOTH,
        "seam" => SEAM,
        "tag" => hcsmith_core::bm::mesh::TAG,
        _ => return Err(PyValueError::new_err(format!("bmesh: flag '{name}' not in ('select', 'hide', 'smooth', 'seam', 'tag')"))),
    })
}

fn cd_of(bm: &BMesh, k: Kind) -> &hcsmith_core::bm::mesh::CustomData {
    match k {
        Kind::Vert => &bm.vdata,
        Kind::Edge => &bm.edata,
        Kind::Loop => &bm.ldata,
        Kind::Face => &bm.pdata,
    }
}

/// (layer index, float data).
fn find_layer(bm: &BMesh, k: Kind, what: &str, name: &str) -> PyResult<(usize, bool)> {
    let cd = cd_of(bm, k);
    for (i, l) in cd.layers.iter().enumerate() {
        let hit = match (&l.role, what) {
            (Role::Uv(n), "uv") => n == name,
            (Role::Color(n), "color") => n == name,
            (Role::ShapeKey(n), "shape") => n == name,
            (Role::Attr(n, _), _) => n == name && what != "uv" && what != "color" && what != "shape",
            _ => false,
        };
        if hit {
            return Ok((i, l.is_float()));
        }
    }
    let _ = BMeshData::layer_index;
    let _ = opt;
    Err(PyValueError::new_err(format!("bmesh: no {what} layer '{name}'")))
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BMeshData>()?;
    Ok(())
}
