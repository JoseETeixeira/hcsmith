//! Native element handles of `hcsmith.mesh` (`_bmesh.py`): `EditVert`, `EditEdge`, `EditFace` and
//! `EditLoop`. A handle holds the Python `Edit`, the pool slot of the element and a key: the slot
//! stamp of the element (`hcsmith_core::bm::mempool`) and its kind. Each access reads `Edit._d`
//! again and compares the stamp: when the element was removed, also when the slot holds a new
//! element now, the access raises the "has been removed" `ReferenceError` of Blender. The key keeps
//! the low 30 bits of the stamp, so a stale handle can match again only after 2^29 new elements in
//! its slot. The element iterator skips the slots that are free when it advances. `EditVert(bm, s)`
//! (and the other constructors) makes a handle of the element in slot `s` at that time; a handle of
//! a free slot is never live.
//!
//! GC: a handle of a plain `Edit` is not tracked by the cyclic GC, like the BMesh element types of
//! Blender. Then a list of millions of handles gives the GC no work (a young collection of a long
//! new list of tracked objects costs more than the list). This is safe because `Edit` has
//! `__slots__` and refers to no Python object that can refer to a handle: a reference cycle cannot
//! go through such a handle. A handle of another `bm` object (an `Edit` subclass) stays tracked, and
//! `__traverse__` gives the GC its `bm` reference.

use crate::math::{Owner, Vector};
use crate::native_bmesh::{dead, BMeshData};
use hcsmith_core::bm::mesh::Kind;
use hcsmith_core::bm::BMesh;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyReferenceError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PySlice, PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit};

/// Element kind: `_k` of the handle and the kind name of `BMeshData`. The value is the low 2 bits of
/// the key of a handle.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum K {
    V = 0,
    E = 1,
    F = 2,
    L = 3,
}

impl K {
    fn name(self) -> &'static str {
        match self {
            K::V => "verts",
            K::E => "edges",
            K::F => "faces",
            K::L => "loops",
        }
    }
    fn code(self) -> &'static str {
        match self {
            K::V => "v",
            K::E => "e",
            K::F => "f",
            K::L => "l",
        }
    }
    fn from_code(k: &str) -> PyResult<K> {
        Ok(match k {
            "v" | "verts" => K::V,
            "e" | "edges" => K::E,
            "f" | "faces" => K::F,
            "l" | "loops" => K::L,
            _ => return Err(PyValueError::new_err(format!("bmesh: element kind '{k}' not in ('verts', 'edges', 'loops', 'faces')"))),
        })
    }
    /// The kind in the low 2 bits of a key.
    fn of_key(key: u32) -> K {
        match key & 3 {
            0 => K::V,
            1 => K::E,
            2 => K::F,
            _ => K::L,
        }
    }
    fn kind(self) -> Kind {
        match self {
            K::V => Kind::Vert,
            K::E => Kind::Edge,
            K::F => Kind::Face,
            K::L => Kind::Loop,
        }
    }
    /// The key of slot `s`: `stamp << 2 | kind` (the low 30 bits of the stamp).
    fn key(self, m: &BMesh, s: u32) -> u32 {
        m.stamp(self.kind(), s) << 2 | self as u32
    }
}

/// `true` when the slot of key `key` was used (the stamp was odd) when the key was made.
fn used(key: u32) -> bool {
    hcsmith_core::bm::mempool::stamp_used(key >> 2)
}

/// `bm._d`.
fn data_of<'py>(py: Python<'py>, bm: &Py<PyAny>) -> PyResult<Bound<'py, BMeshData>> {
    Ok(bm.bind(py).getattr(intern!(py, "_d"))?.cast_into::<BMeshData>()?)
}

/// The keys of the slots of kind `k` (in a list, so that no borrow of the mesh stays while Python
/// objects are made).
fn keys(d: &BMeshData, slots: &[u32], k: K) -> Vec<u32> {
    let m = d.bm.borrow();
    slots.iter().map(|&s| k.key(&m, s)).collect()
}

/// `hcsmith._bmesh.Edit`.
static EDIT: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// `hcsmith._bmesh._layer_name` and `hcsmith._bmesh._LoopUV`.
static LOOP_UV: PyOnceLock<(Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();

/// `true` when `bm` is a plain `Edit`: then its handles need no GC tracking (see the module doc).
fn plain_edit(py: Python<'_>, bm: &Py<PyAny>) -> bool {
    EDIT.import(py, "hcsmith._bmesh", "Edit").is_ok_and(|t| bm.bind(py).get_type().is(t))
}

/// A new handle of slot `s` with the key `key` (the kind is in the key); `untrack`: the value of
/// `plain_edit(bm)`.
fn new_handle(py: Python<'_>, bm: &Py<PyAny>, s: u32, key: u32, untrack: bool) -> PyResult<Py<PyAny>> {
    let base = PyClassInitializer::from(EditElem { bm: bm.clone_ref(py), s, key });
    let h = match K::of_key(key) {
        K::V => Py::new(py, base.add_subclass(EditVert))?.into_any(),
        K::E => Py::new(py, base.add_subclass(EditEdge))?.into_any(),
        K::F => Py::new(py, base.add_subclass(EditFace))?.into_any(),
        K::L => Py::new(py, base.add_subclass(EditLoop))?.into_any(),
    };
    if untrack {
        // SAFETY: `h` is a live object of a GC type, and the thread is attached. `tp_dealloc`
        // untracks only a tracked object.
        unsafe { pyo3::ffi::PyObject_GC_UnTrack(h.as_ptr().cast()) };
    }
    Ok(h)
}

/// A new handle of kind `k` for slot `s` of `d` (`bm._d`).
fn handle(py: Python<'_>, bm: &Py<PyAny>, d: &BMeshData, s: u32, k: K) -> PyResult<Py<PyAny>> {
    let key = k.key(&d.bm.borrow(), s);
    new_handle(py, bm, s, key, plain_edit(py, bm))
}

/// A list of new handles of kind `k` for the slots of `d` (`bm._d`).
fn handles<'py>(py: Python<'py>, bm: &Py<PyAny>, d: &BMeshData, slots: &[u32], k: K) -> PyResult<Bound<'py, PyList>> {
    let untrack = plain_edit(py, bm);
    let keys = keys(d, slots, k);
    let items = slots.iter().zip(keys).map(|(&s, t)| new_handle(py, bm, s, t, untrack)).collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

/// `[float(x) for x in list(v)[:3]]` as 3 values (the old `_hcs_set` of the Python classes).
fn floats3(v: &Bound<'_, PyAny>) -> PyResult<[f32; 3]> {
    let py = v.py();
    let head = py.get_type::<PyList>().call1((v,))?.get_item(PySlice::new(py, 0, 3, 1))?;
    let float = py.get_type::<PyFloat>();
    let vals = head.try_iter()?.map(|x| float.call1((x?,))?.extract::<f32>()).collect::<PyResult<Vec<_>>>()?;
    let n = vals.len();
    vals.try_into().map_err(|_| PyValueError::new_err(format!("expected a sequence of length 3 (got {n})")))
}

/// `int(v)` as an `i32`.
fn int32(v: &Bound<'_, PyAny>) -> PyResult<i32> {
    v.py().get_type::<PyInt>().call1((v,))?.extract()
}

/// A BMesh element: the BMesh, the pool slot and the key (`K::key`) of the element.
#[pyclass(name = "_EditElem", module = "hcsmith._bmesh", subclass, frozen)]
pub struct EditElem {
    bm: Py<PyAny>,
    s: u32,
    key: u32,
}

impl EditElem {
    fn k(&self) -> K {
        K::of_key(self.key)
    }
    /// `true` while the slot holds the element of the handle.
    fn live(&self, m: &BMesh) -> bool {
        used(self.key) && self.k().key(m, self.s) == self.key
    }
    /// The "has been removed" error when the element is not live in `d`.
    fn check(&self, d: &BMeshData) -> PyResult<()> {
        if self.live(&d.bm.borrow()) {
            Ok(())
        } else {
            Err(dead(self.k().kind()))
        }
    }
    /// `bm._d` (borrowed); the "has been removed" error when the element is not live.
    fn data<'py>(&self, py: Python<'py>) -> PyResult<PyRef<'py, BMeshData>> {
        let d = data_of(py, &self.bm)?.borrow();
        self.check(&d)?;
        Ok(d)
    }
    /// `Edit._layer_item(kind, layer, handle)` for the handle `h` of `self` (it reads `_s` after it
    /// gets the layer name, which can run code that changes the mesh). No liveness check here.
    fn layer_item(&self, h: &Bound<'_, PyAny>, layer: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = h.py();
        Ok(self.bm.bind(py).call_method1(intern!(py, "_layer_item"), (self.k().name(), layer, h))?.unbind())
    }
    /// A handle of `bm` made from Python: the element that is in the slot now (a handle that is
    /// never live when the slot is free).
    fn from_py(py: Python<'_>, bm: Py<PyAny>, s: u32, k: K) -> PyResult<EditElem> {
        let key = k.key(&data_of(py, &bm)?.borrow().bm.borrow(), s);
        Ok(EditElem { bm, s, key })
    }
    /// `BMeshData.<f>(self._s)`, then a list of handles of kind `k`.
    fn linked<'py>(&self, py: Python<'py>, k: K, f: fn(&BMeshData, u32) -> PyResult<Vec<u32>>) -> PyResult<Bound<'py, PyList>> {
        let d = self.data(py)?;
        let slots = f(&d, self.s)?;
        handles(py, &self.bm, &d, &slots, k)
    }
    fn flag(&self, py: Python<'_>, name: &str) -> PyResult<bool> {
        self.data(py)?.hflag(self.k().name(), self.s, name)
    }
    fn set_flag(&self, py: Python<'_>, name: &str, on: &Bound<'_, PyAny>) -> PyResult<()> {
        // The value first: its `__bool__` can change the mesh.
        let on = on.is_truthy()?;
        self.data(py)?.set_hflag(self.k().name(), self.s, name, on)
    }
    /// The `mathutils` vector of `key` that writes back through `_hcs_set` (`_new_wrapped_vector`).
    fn wrapped(owner: &Bound<'_, PyAny>, key: &str, values: [f32; 3]) -> PyResult<Py<Vector>> {
        Py::new(owner.py(), Vector::wrapped(values.to_vec(), Owner::new(owner.clone().unbind(), key)))
    }
}

#[pymethods]
impl EditElem {
    #[classattr]
    fn _k() -> &'static str {
        ""
    }
    #[getter]
    fn _bm(&self, py: Python<'_>) -> Py<PyAny> {
        self.bm.clone_ref(py)
    }
    /// The slot; the "has been removed" error when the element is not live.
    #[getter]
    fn _s(&self, py: Python<'_>) -> PyResult<u32> {
        self.data(py)?;
        Ok(self.s)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.bm)
    }
    /// `==`: the same type, the same BMesh object, the same slot and the same key (slot stamp).
    fn __richcmp__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let same = || {
            other.get_type().is(slf.get_type())
                && other.cast::<EditElem>().is_ok_and(|o| {
                    let (a, b) = (o.get(), slf.get());
                    a.bm.is(&b.bm) && a.s == b.s && a.key == b.key
                })
        };
        Ok(match op {
            CompareOp::Eq => same().into_pyobject(py)?.to_owned().into_any().unbind(),
            CompareOp::Ne => (!same()).into_pyobject(py)?.to_owned().into_any().unbind(),
            _ => py.NotImplemented(),
        })
    }
    /// A hash of the kind, the BMesh object and the slot (equal handles give equal hashes).
    fn __hash__(&self) -> isize {
        let h = (self.bm.as_ptr() as usize as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((self.s as u64) << 2 | self.k() as u64);
        // A shift right gives a value >= 0 (-1 is the error value of `tp_hash`).
        (h >> 1) as isize
    }
    /// A handle is immutable: `copy.copy` gives the same handle.
    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }
    /// `<EditVert(slot=4, index=4)>`, or `<EditVert(slot=4, dead)>` when the element was removed
    /// (Blender: `<BMVert dead at 0x...>`).
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let e = slf.get();
        let name = slf.get_type().name()?;
        let d = data_of(slf.py(), &e.bm)?.borrow();
        if !e.live(&d.bm.borrow()) {
            return Ok(format!("<{}(slot={}, dead)>", name, e.s));
        }
        Ok(format!("<{}(slot={}, index={})>", name, e.s, d.index_of(e.k().name(), e.s)?))
    }
    #[getter]
    fn index(&self, py: Python<'_>) -> PyResult<i32> {
        self.data(py)?.index_of(self.k().name(), self.s)
    }
    #[setter]
    fn set_index(&self, py: Python<'_>, i: &Bound<'_, PyAny>) -> PyResult<()> {
        let i = int32(i)?;
        self.data(py)?.set_index(self.k().name(), self.s, i)
    }
    #[getter]
    fn is_valid(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self.live(&data_of(py, &self.bm)?.borrow().bm.borrow()))
    }
    #[getter]
    fn select(&self, py: Python<'_>) -> PyResult<bool> {
        self.flag(py, "select")
    }
    #[setter]
    fn set_select(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_flag(py, "select", v)
    }
    #[getter]
    fn hide(&self, py: Python<'_>) -> PyResult<bool> {
        self.flag(py, "hide")
    }
    #[setter]
    fn set_hide(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_flag(py, "hide", v)
    }
    #[getter]
    fn tag(&self, py: Python<'_>) -> PyResult<bool> {
        self.flag(py, "tag")
    }
    #[setter]
    fn set_tag(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_flag(py, "tag", v)
    }
    fn select_set(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_flag(py, "select", v)
    }
    fn hide_set(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_flag(py, "hide", v)
    }
    /// `elem[layer]`: the value of a custom data layer (`Edit._layer_item`).
    fn __getitem__(slf: &Bound<'_, Self>, layer: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        // The "has been removed" error first, as in Blender.
        slf.get().data(slf.py())?;
        slf.get().layer_item(slf.as_any(), layer)
    }
    /// `elem[layer] = value` (`Edit._layer_item_set` reads `_s` again after it converts the value).
    fn __setitem__(slf: &Bound<'_, Self>, layer: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let (py, e) = (slf.py(), slf.get());
        e.data(py)?;
        e.bm.bind(py).call_method1(intern!(py, "_layer_item_set"), (e.k().name(), layer, slf, value))?;
        Ok(())
    }
}

/// A BMesh element: the BMesh and the pool slot of the element.
#[pyclass(name = "EditVert", module = "hcsmith._bmesh", extends = EditElem, subclass, frozen)]
pub struct EditVert;

impl EditVert {
    fn state(slf: &Bound<'_, Self>) -> PyResult<(bool, bool, bool)> {
        let e = slf.as_super().get();
        e.data(slf.py())?.vert_state(e.s)
    }
}

#[pymethods]
impl EditVert {
    #[new]
    #[pyo3(text_signature = "(bm, s)")]
    fn py_new(py: Python<'_>, bm: Py<PyAny>, s: u32) -> PyResult<PyClassInitializer<Self>> {
        Ok(PyClassInitializer::from(EditElem::from_py(py, bm, s, K::V)?).add_subclass(EditVert))
    }
    #[classattr]
    fn _k() -> &'static str {
        K::V.code()
    }
    fn _hcs_get(slf: &Bound<'_, Self>, key: &str) -> PyResult<[f32; 3]> {
        let e = slf.as_super().get();
        let d = e.data(slf.py())?;
        if key == "normal" {
            d.vert_no(e.s)
        } else {
            d.vert_co(e.s)
        }
    }
    fn _hcs_set(slf: &Bound<'_, Self>, key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let e = slf.as_super().get();
        let vals = floats3(v)?;
        let d = e.data(slf.py())?;
        if key == "normal" {
            d.set_vert_no(e.s, vals)
        } else {
            d.set_vert_co(e.s, vals)
        }
    }
    #[getter]
    fn co(slf: &Bound<'_, Self>) -> PyResult<Py<Vector>> {
        EditElem::wrapped(slf.as_any(), "co", Self::_hcs_get(slf, "co")?)
    }
    #[setter]
    fn set_co(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::_hcs_set(slf, "co", v)
    }
    #[getter]
    fn normal(slf: &Bound<'_, Self>) -> PyResult<Py<Vector>> {
        EditElem::wrapped(slf.as_any(), "normal", Self::_hcs_get(slf, "normal")?)
    }
    #[setter]
    fn set_normal(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::_hcs_set(slf, "normal", v)
    }
    #[getter]
    fn link_edges<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::E, BMeshData::vert_edges)
    }
    #[getter]
    fn link_faces<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::F, BMeshData::vert_faces)
    }
    #[getter]
    fn link_loops<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::L, BMeshData::vert_loops)
    }
    #[getter]
    fn is_wire(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(Self::state(slf)?.0)
    }
    #[getter]
    fn is_manifold(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(Self::state(slf)?.1)
    }
    #[getter]
    fn is_boundary(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(Self::state(slf)?.2)
    }
}

/// A BMesh element: the BMesh and the pool slot of the element.
#[pyclass(name = "EditEdge", module = "hcsmith._bmesh", extends = EditElem, subclass, frozen)]
pub struct EditEdge;

impl EditEdge {
    fn state(slf: &Bound<'_, Self>) -> PyResult<(bool, bool, bool)> {
        let e = slf.as_super().get();
        e.data(slf.py())?.edge_state(e.s)
    }
}

#[pymethods]
impl EditEdge {
    #[new]
    #[pyo3(text_signature = "(bm, s)")]
    fn py_new(py: Python<'_>, bm: Py<PyAny>, s: u32) -> PyResult<PyClassInitializer<Self>> {
        Ok(PyClassInitializer::from(EditElem::from_py(py, bm, s, K::E)?).add_subclass(EditEdge))
    }
    #[classattr]
    fn _k() -> &'static str {
        K::E.code()
    }
    #[getter]
    fn verts<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let e = slf.as_super().get();
        let d = e.data(py)?;
        let (a, b) = d.edge_verts(e.s)?;
        PyTuple::new(py, handles(py, &e.bm, &d, &[a, b], K::V)?)
    }
    #[getter]
    fn link_faces<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::F, BMeshData::edge_faces)
    }
    #[getter]
    fn link_loops<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::L, BMeshData::edge_loops)
    }
    #[getter]
    fn is_wire(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(Self::state(slf)?.0)
    }
    #[getter]
    fn is_manifold(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(Self::state(slf)?.1)
    }
    #[getter]
    fn is_boundary(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(Self::state(slf)?.2)
    }
    #[getter]
    fn smooth(slf: &Bound<'_, Self>) -> PyResult<bool> {
        slf.as_super().get().flag(slf.py(), "smooth")
    }
    #[setter]
    fn set_smooth(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.as_super().get().set_flag(slf.py(), "smooth", v)
    }
    #[getter]
    fn seam(slf: &Bound<'_, Self>) -> PyResult<bool> {
        slf.as_super().get().flag(slf.py(), "seam")
    }
    #[setter]
    fn set_seam(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.as_super().get().set_flag(slf.py(), "seam", v)
    }
    /// The other vertex of the edge, or None when `v` is not a vertex of the edge.
    fn other_vert(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        let e = slf.as_super().get();
        // The slot of `v` first: `_s` of an object that is not a handle can run Python code.
        let s: u32 = match v.cast::<EditElem>() {
            Ok(x) => {
                x.get().data(py)?;
                x.get().s
            }
            Err(_) => v.getattr(intern!(py, "_s"))?.extract()?,
        };
        let d = e.data(py)?;
        let (a, b) = d.edge_verts(e.s)?;
        Ok(if s == a {
            Some(handle(py, &e.bm, &d, b, K::V)?)
        } else if s == b {
            Some(handle(py, &e.bm, &d, a, K::V)?)
        } else {
            None
        })
    }
    fn calc_length(slf: &Bound<'_, Self>) -> PyResult<f32> {
        let e = slf.as_super().get();
        e.data(slf.py())?.edge_calc_length(e.s)
    }
}

/// A BMesh element: the BMesh and the pool slot of the element.
#[pyclass(name = "EditFace", module = "hcsmith._bmesh", extends = EditElem, subclass, frozen)]
pub struct EditFace;

#[pymethods]
impl EditFace {
    #[new]
    #[pyo3(text_signature = "(bm, s)")]
    fn py_new(py: Python<'_>, bm: Py<PyAny>, s: u32) -> PyResult<PyClassInitializer<Self>> {
        Ok(PyClassInitializer::from(EditElem::from_py(py, bm, s, K::F)?).add_subclass(EditFace))
    }
    #[classattr]
    fn _k() -> &'static str {
        K::F.code()
    }
    /// `normal` (the only key).
    fn _hcs_get(slf: &Bound<'_, Self>, _key: &str) -> PyResult<[f32; 3]> {
        let e = slf.as_super().get();
        e.data(slf.py())?.face_no(e.s)
    }
    fn _hcs_set(slf: &Bound<'_, Self>, _key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let e = slf.as_super().get();
        let vals = floats3(v)?;
        e.data(slf.py())?.set_face_no(e.s, vals)
    }
    #[getter]
    fn verts<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::V, BMeshData::face_verts)
    }
    #[getter]
    fn edges<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::E, BMeshData::face_edges)
    }
    #[getter]
    fn loops<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        slf.as_super().get().linked(slf.py(), K::L, BMeshData::face_loops)
    }
    #[getter]
    fn normal(slf: &Bound<'_, Self>) -> PyResult<Py<Vector>> {
        EditElem::wrapped(slf.as_any(), "normal", Self::_hcs_get(slf, "normal")?)
    }
    #[setter]
    fn set_normal(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::_hcs_set(slf, "normal", v)
    }
    #[getter]
    fn material_index(slf: &Bound<'_, Self>) -> PyResult<i32> {
        let e = slf.as_super().get();
        e.data(slf.py())?.face_mat(e.s)
    }
    #[setter]
    fn set_material_index(slf: &Bound<'_, Self>, m: &Bound<'_, PyAny>) -> PyResult<()> {
        let e = slf.as_super().get();
        let m = int32(m)?;
        e.data(slf.py())?.set_face_mat(e.s, m)
    }
    #[getter]
    fn smooth(slf: &Bound<'_, Self>) -> PyResult<bool> {
        slf.as_super().get().flag(slf.py(), "smooth")
    }
    #[setter]
    fn set_smooth(slf: &Bound<'_, Self>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.as_super().get().set_flag(slf.py(), "smooth", v)
    }
    fn calc_area(slf: &Bound<'_, Self>) -> PyResult<f32> {
        let e = slf.as_super().get();
        e.data(slf.py())?.face_calc_area(e.s)
    }
    fn calc_center_median(slf: &Bound<'_, Self>) -> PyResult<Py<Vector>> {
        let e = slf.as_super().get();
        let c = e.data(slf.py())?.face_calc_center_median(e.s)?;
        Py::new(slf.py(), Vector::new_plain(c.to_vec()))
    }
    fn normal_update(slf: &Bound<'_, Self>) -> PyResult<()> {
        let e = slf.as_super().get();
        e.data(slf.py())?.face_normal_update(e.s)
    }
    fn normal_flip(slf: &Bound<'_, Self>) -> PyResult<()> {
        let e = slf.as_super().get();
        e.data(slf.py())?.face_normal_flip(e.s)
    }
}

/// A BMesh element: the BMesh and the pool slot of the element.
#[pyclass(name = "EditLoop", module = "hcsmith._bmesh", extends = EditElem, subclass, frozen)]
pub struct EditLoop;

impl EditLoop {
    /// Link `i` of `loop_links` (vert, edge, face, next, prev, radial_next, radial_prev).
    fn link(slf: &Bound<'_, Self>, i: usize) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let e = slf.as_super().get();
        let d = e.data(py)?;
        let l = d.loop_links(e.s)?;
        let (s, k) = [(l.0, K::V), (l.1, K::E), (l.2, K::F), (l.3, K::L), (l.4, K::L), (l.5, K::L), (l.6, K::L)][i];
        handle(py, &e.bm, &d, s, k)
    }
}

#[pymethods]
impl EditLoop {
    #[new]
    #[pyo3(text_signature = "(bm, s)")]
    fn py_new(py: Python<'_>, bm: Py<PyAny>, s: u32) -> PyResult<PyClassInitializer<Self>> {
        Ok(PyClassInitializer::from(EditElem::from_py(py, bm, s, K::L)?).add_subclass(EditLoop))
    }
    #[classattr]
    fn _k() -> &'static str {
        K::L.code()
    }
    #[getter]
    fn vert(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 0)
    }
    #[getter]
    fn edge(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 1)
    }
    #[getter]
    fn face(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 2)
    }
    #[getter]
    fn link_loop_next(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 3)
    }
    #[getter]
    fn link_loop_prev(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 4)
    }
    #[getter]
    fn link_loop_radial_next(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 5)
    }
    #[getter]
    fn link_loop_radial_prev(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        Self::link(slf, 6)
    }
    /// `loop[uv_layer]` is a `_LoopUV` (`BMLoopUV`); other layers give their value.
    fn __getitem__(slf: &Bound<'_, Self>, layer: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let e = slf.as_super().get();
        let (layer_name, loop_uv) = LOOP_UV.get_or_try_init(py, || -> PyResult<_> {
            let m = py.import(intern!(py, "hcsmith._bmesh"))?;
            Ok((m.getattr("_layer_name")?.unbind(), m.getattr("_LoopUV")?.unbind()))
        })?;
        // The "has been removed" error first, as in Blender (`EditElem.__getitem__`).
        e.data(py)?;
        let name: String = layer_name.bind(py).call1((layer,))?.extract()?;
        if e.data(py)?.layer_names("loops", "uv")?.contains(&name) {
            return Ok(loop_uv.bind(py).call1((slf, name))?.unbind());
        }
        e.layer_item(slf.as_any(), layer)
    }
}

/// Iterator over new handles of the elements of one kind (`_EditSeq.__iter__`). At the first advance
/// it copies the slot list of the kind (the old Python generator did the same), and it visits only
/// these slots. Each advance skips the slots that are free then; a new element in a slot of the list
/// is visited. When the mesh is replaced (`BMesh::epoch`) before the end, the next advance raises
/// ReferenceError.
#[pyclass(name = "_EditIter", module = "hcsmith._bmesh")]
pub struct EditIter {
    bm: Py<PyAny>,
    /// `bm._d` (`Edit.__setattr__` lets it be set only one time; `free()` and `clear()` change it in
    /// place).
    d: Py<BMeshData>,
    /// The slot copy and `BMesh::epoch` at the first advance.
    slots: Option<(Vec<u32>, u32)>,
    next: usize,
    k: K,
    untrack: bool,
}

#[pymethods]
impl EditIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        let it = &mut *slf;
        if it.next == usize::MAX {
            // Finished: StopIteration again, also after the mesh is replaced.
            return Ok(None);
        }
        let found = {
            let d = it.d.bind(py).borrow();
            let m = d.bm.borrow();
            let (slots, epoch) = it.slots.get_or_insert_with(|| (m.slots(it.k.kind()), m.epoch));
            if *epoch != m.epoch {
                // The mesh was replaced (free, clear, a modifier op): its elements are new.
                return Err(PyReferenceError::new_err("BMesh data of type BMesh has been removed"));
            }
            loop {
                let Some(&s) = slots.get(it.next) else {
                    it.next = usize::MAX;
                    break None;
                };
                it.next += 1;
                let key = it.k.key(&m, s);
                if used(key) {
                    break Some((s, key));
                }
            }
        };
        found.map(|(s, key)| new_handle(py, &it.bm, s, key, it.untrack)).transpose()
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.bm)?;
        visit.call(&self.d)
    }
}

/// The handles of a packed result (`hcsmith_core::bm::unpack_out`): a list for `kinds = [k]`, a dict
/// `{EditX(bm, a): EditY(bm, b) for a, b in pairs(slots)}` for `kinds = [kx, ky]`.
pub(crate) fn packed_handles(py: Python<'_>, bm: &Py<PyAny>, kinds: &[String], slots: &[u32]) -> PyResult<Py<PyAny>> {
    match kinds {
        [k] => Ok(handles(py, bm, &data_of(py, bm)?.borrow(), slots, K::from_code(k)?)?.into_any().unbind()),
        [kx, ky] => {
            let (kx, ky) = (K::from_code(kx)?, K::from_code(ky)?);
            let untrack = plain_edit(py, bm);
            let t: Vec<u32> = {
                let d = data_of(py, bm)?.borrow();
                let m = d.bm.borrow();
                slots.chunks_exact(2).flat_map(|p| [kx.key(&m, p[0]), ky.key(&m, p[1])]).collect()
            };
            let d = PyDict::new(py);
            for (p, t) in slots.chunks_exact(2).zip(t.chunks_exact(2)) {
                d.set_item(new_handle(py, bm, p[0], t[0], untrack)?, new_handle(py, bm, p[1], t[1], untrack)?)?;
            }
            Ok(d.into_any().unbind())
        }
        _ => Err(PyValueError::new_err(format!("bmesh: packed result kinds {kinds:?}"))),
    }
}

/// `packed_handles` for Python (`_bmesh._decode`).
#[pyfunction]
fn elem_packed(py: Python<'_>, kinds: Vec<String>, bm: Py<PyAny>, slots: Vec<u32>) -> PyResult<Py<PyAny>> {
    packed_handles(py, &bm, &kinds, &slots)
}

/// `EditX(bm, s)` for the kind `kind`.
#[pyfunction]
fn elem(py: Python<'_>, kind: &str, bm: Py<PyAny>, s: u32) -> PyResult<Py<PyAny>> {
    handle(py, &bm, &data_of(py, &bm)?.borrow(), s, K::from_code(kind)?)
}

/// An iterator of `EditX(bm, s)` for each live slot of `bm._slots(kind)` (see `EditIter`).
#[pyfunction]
fn elem_iter(py: Python<'_>, kind: &str, bm: Py<PyAny>) -> PyResult<EditIter> {
    let untrack = plain_edit(py, &bm);
    let d = data_of(py, &bm)?.unbind();
    Ok(EditIter { bm, d, slots: None, next: 0, k: K::from_code(kind)?, untrack })
}

/// `true` when a slot is two or more times in `slots`. Memory is O(len): a table of the slots
/// when they are dense, else a sorted copy.
fn has_double(slots: &[u32]) -> bool {
    let max = slots.iter().copied().max().unwrap_or(0) as usize;
    if max <= 4 * slots.len() + 1024 {
        let mut seen = vec![false; max + 1];
        return slots.iter().any(|&s| std::mem::replace(&mut seen[s as usize], true));
    }
    let mut sorted = slots.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

/// `(kind, slots, double)` when all items of `items` are handles of one kind: `_k`, the slots in
/// list order and `true` when a slot is two or more times in the list. Else None. A handle of an
/// element that was removed gives the "has been removed" error.
#[pyfunction]
fn pack_elems(items: &Bound<'_, PyAny>) -> PyResult<Option<(&'static str, Vec<u32>, bool)>> {
    let py = items.py();
    let mut kind = None;
    let mut slots = Vec::with_capacity(items.len().unwrap_or(0));
    // The last `bm` and its data (the items of a list are usually of one `bm`).
    let mut last: Option<(Py<PyAny>, PyRef<'_, BMeshData>)> = None;
    for x in items.try_iter()? {
        let x = x?;
        let Ok(e) = x.cast::<EditElem>() else { return Ok(None) };
        let e = e.get();
        if e.k() != *kind.get_or_insert(e.k()) {
            return Ok(None);
        }
        let d = match &last {
            Some((b, d)) if b.is(&e.bm) => d,
            _ => &last.insert((e.bm.clone_ref(py), data_of(py, &e.bm)?.borrow())).1,
        };
        e.check(d)?;
        slots.push(e.s);
    }
    let double = has_double(&slots);
    Ok(kind.map(|k| (k.code(), slots, double)))
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EditElem>()?;
    m.add_class::<EditVert>()?;
    m.add_class::<EditEdge>()?;
    m.add_class::<EditFace>()?;
    m.add_class::<EditLoop>()?;
    m.add_class::<EditIter>()?;
    m.add_function(wrap_pyfunction!(elem_packed, m)?)?;
    m.add_function(wrap_pyfunction!(elem, m)?)?;
    m.add_function(wrap_pyfunction!(elem_iter, m)?)?;
    m.add_function(wrap_pyfunction!(pack_elems, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::has_double;

    #[test]
    fn has_double_dense_and_sparse() {
        assert!(!has_double(&[]));
        assert!(!has_double(&[0, 1, 2]));
        assert!(has_double(&[3, 1, 3]));
        // A far slot takes the sorted-copy branch (no table of 4e9 entries).
        assert!(!has_double(&[4_000_000_000, 7]));
        assert!(has_double(&[4_000_000_000, 7, 4_000_000_000]));
    }
}
