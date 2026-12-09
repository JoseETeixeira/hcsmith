"""``hcsmith.mesh``: ``Edit`` (a bmesh subset) and ``ops`` (bmesh.ops subset).

Lane M2-A owns this file (BMesh model, mempool slot order, the ops that free elements). The model
is native (``_hcsmith_native.BMeshData``, ``crates/hcsmith-core/src/bm``): elements live in pool
slots like Blender's BLI_mempool, so iteration, ``.index`` and ``to_mesh`` give the Blender order
also after ops that free and make elements (rule R-BMESH-POOL).

Ops that are not defined in ``_BmeshOps`` go to the native op table (``BMeshData.bmesh_op``)
through ``_OpsDispatch.__getattr__``; lane M2-B adds Python glue for its ops in
``_bmesh_ops_b.py`` only.
"""

import json as _json
import sys as _sys

import _hcsmith_native as _n
from _hcsmith_native import math

from . import Mesh, context, _new_wrapped_vector  # noqa: F401  (defined before this import)

_KIND = {"v": "verts", "e": "edges", "l": "loops", "f": "faces"}


class _EditElem:
    """A BMesh element: the BMesh and the pool slot of the element."""

    __slots__ = ("_bm", "_s")
    _k = ""

    def __init__(self, bm, s):
        self._bm = bm
        self._s = s

    def __eq__(self, other):
        return type(other) is type(self) and other._bm is self._bm and other._s == self._s

    def __hash__(self):
        return hash((self._k, id(self._bm), self._s))

    def __repr__(self):
        return "<%s(slot=%d, index=%d)>" % (type(self).__name__, self._s, self.index)

    @property
    def index(self):
        return self._bm._d.index_of(_KIND[self._k], self._s)

    @index.setter
    def index(self, i):
        self._bm._d.set_index(_KIND[self._k], self._s, int(i))

    @property
    def is_valid(self):
        return self._bm._d.is_valid(_KIND[self._k], self._s)

    def _flag(self, name):
        return self._bm._d.hflag(_KIND[self._k], self._s, name)

    def _set_flag(self, name, on):
        self._bm._d.set_hflag(_KIND[self._k], self._s, name, bool(on))

    select = property(lambda self: self._flag("select"), lambda self, v: self._set_flag("select", v))
    hide = property(lambda self: self._flag("hide"), lambda self, v: self._set_flag("hide", v))
    tag = property(lambda self: self._flag("tag"), lambda self, v: self._set_flag("tag", v))

    def select_set(self, v):
        self._set_flag("select", v)

    def hide_set(self, v):
        self._set_flag("hide", v)


class EditVert(_EditElem):
    __slots__ = ()
    _k = "v"

    def _hcs_get(self, key):
        if key == "normal":
            return list(self._bm._d.vert_no(self._s))
        return list(self._bm._d.vert_co(self._s))

    def _hcs_set(self, key, v):
        vals = [float(x) for x in v[:3]]
        if key == "normal":
            self._bm._d.set_vert_no(self._s, vals)
        else:
            self._bm._d.set_vert_co(self._s, vals)

    @property
    def co(self):
        return _new_wrapped_vector(self, "co")

    @co.setter
    def co(self, v):
        self._hcs_set("co", list(v))

    @property
    def normal(self):
        return _new_wrapped_vector(self, "normal")

    @normal.setter
    def normal(self, v):
        self._hcs_set("normal", list(v))

    @property
    def link_edges(self):
        return [EditEdge(self._bm, e) for e in self._bm._d.vert_edges(self._s)]

    @property
    def link_faces(self):
        return [EditFace(self._bm, f) for f in self._bm._d.vert_faces(self._s)]

    @property
    def link_loops(self):
        return [EditLoop(self._bm, l) for l in self._bm._d.vert_loops(self._s)]

    @property
    def is_wire(self):
        return self._bm._d.vert_state(self._s)[0]

    @property
    def is_manifold(self):
        return self._bm._d.vert_state(self._s)[1]

    @property
    def is_boundary(self):
        return self._bm._d.vert_state(self._s)[2]

    def __getitem__(self, layer):
        return self._bm._layer_item("verts", layer, self._s)

    def __setitem__(self, layer, value):
        self._bm._layer_item_set("verts", layer, self._s, value)


class EditEdge(_EditElem):
    __slots__ = ()
    _k = "e"

    @property
    def verts(self):
        a, b = self._bm._d.edge_verts(self._s)
        return (EditVert(self._bm, a), EditVert(self._bm, b))

    @property
    def link_faces(self):
        return [EditFace(self._bm, f) for f in self._bm._d.edge_faces(self._s)]

    @property
    def link_loops(self):
        return [EditLoop(self._bm, l) for l in self._bm._d.edge_loops(self._s)]

    @property
    def is_wire(self):
        return self._bm._d.edge_state(self._s)[0]

    @property
    def is_manifold(self):
        return self._bm._d.edge_state(self._s)[1]

    @property
    def is_boundary(self):
        return self._bm._d.edge_state(self._s)[2]

    smooth = property(lambda self: self._flag("smooth"), lambda self, v: self._set_flag("smooth", v))
    seam = property(lambda self: self._flag("seam"), lambda self, v: self._set_flag("seam", v))

    def other_vert(self, v):
        a, b = self._bm._d.edge_verts(self._s)
        if v._s == a:
            return EditVert(self._bm, b)
        if v._s == b:
            return EditVert(self._bm, a)
        return None

    def calc_length(self):
        return self._bm._d.edge_calc_length(self._s)

    def __getitem__(self, layer):
        return self._bm._layer_item("edges", layer, self._s)

    def __setitem__(self, layer, value):
        self._bm._layer_item_set("edges", layer, self._s, value)


class EditFace(_EditElem):
    __slots__ = ()
    _k = "f"

    def _hcs_get(self, key):
        return list(self._bm._d.face_no(self._s))

    def _hcs_set(self, key, v):
        self._bm._d.set_face_no(self._s, [float(x) for x in v[:3]])

    @property
    def verts(self):
        return [EditVert(self._bm, v) for v in self._bm._d.face_verts(self._s)]

    @property
    def edges(self):
        return [EditEdge(self._bm, e) for e in self._bm._d.face_edges(self._s)]

    @property
    def loops(self):
        return [EditLoop(self._bm, l) for l in self._bm._d.face_loops(self._s)]

    @property
    def normal(self):
        return _new_wrapped_vector(self, "normal")

    @normal.setter
    def normal(self, v):
        self._hcs_set("normal", list(v))

    @property
    def material_index(self):
        return self._bm._d.face_mat(self._s)

    @material_index.setter
    def material_index(self, m):
        self._bm._d.set_face_mat(self._s, int(m))

    smooth = property(lambda self: self._flag("smooth"), lambda self, v: self._set_flag("smooth", v))

    def calc_area(self):
        return self._bm._d.face_calc_area(self._s)

    def calc_center_median(self):
        return math.Vector(self._bm._d.face_calc_center_median(self._s))

    def normal_update(self):
        self._bm._d.face_normal_update(self._s)

    def normal_flip(self):
        self._bm._d.face_normal_flip(self._s)

    def __getitem__(self, layer):
        return self._bm._layer_item("faces", layer, self._s)

    def __setitem__(self, layer, value):
        self._bm._layer_item_set("faces", layer, self._s, value)


class _LoopUV:
    """``loop[uv_layer]`` (BMLoopUV): ``uv``."""

    __slots__ = ("_bm", "_s", "_name")

    def __init__(self, bm, s, name):
        self._bm = bm
        self._s = s
        self._name = name

    def _hcs_get(self, key):
        return self._bm._d.layer_get("loops", "uv", self._name, self._s)

    def _hcs_set(self, key, v):
        self._bm._d.layer_set("loops", "uv", self._name, self._s, [float(x) for x in v[:2]])

    @property
    def uv(self):
        return _new_wrapped_vector(self, "uv")

    @uv.setter
    def uv(self, v):
        self._hcs_set("uv", list(v))


class EditLoop(_EditElem):
    __slots__ = ()
    _k = "l"

    def _links(self):
        return self._bm._d.loop_links(self._s)

    @property
    def vert(self):
        return EditVert(self._bm, self._links()[0])

    @property
    def edge(self):
        return EditEdge(self._bm, self._links()[1])

    @property
    def face(self):
        return EditFace(self._bm, self._links()[2])

    @property
    def link_loop_next(self):
        return EditLoop(self._bm, self._links()[3])

    @property
    def link_loop_prev(self):
        return EditLoop(self._bm, self._links()[4])

    @property
    def link_loop_radial_next(self):
        return EditLoop(self._bm, self._links()[5])

    @property
    def link_loop_radial_prev(self):
        return EditLoop(self._bm, self._links()[6])

    def __getitem__(self, layer):
        name = _layer_name(layer)
        if name in self._bm._d.layer_names("loops", "uv"):
            return _LoopUV(self._bm, self._s, name)
        return self._bm._layer_item("loops", layer, self._s)

    def __setitem__(self, layer, value):
        self._bm._layer_item_set("loops", layer, self._s, value)


_ELEM = {"verts": EditVert, "edges": EditEdge, "faces": EditFace, "loops": EditLoop}


def _layer_name(layer):
    return layer if isinstance(layer, str) else getattr(layer, "name", str(layer))


class _EditSeq:
    """BMVertSeq, BMEdgeSeq, BMFaceSeq, BMLoopSeq: elements in pool slot order."""

    __slots__ = ("_bm", "_kind")

    def __init__(self, bm, kind):
        self._bm = bm
        self._kind = kind

    def _slots(self):
        return self._bm._slots(self._kind)

    def _make(self, s):
        return _ELEM[self._kind](self._bm, s)

    def __len__(self):
        c = self._bm._d.counts()
        return {"verts": c[0], "edges": c[1], "faces": c[2], "loops": c[3]}[self._kind]

    def __iter__(self):
        for s in list(self._slots()):
            yield self._make(s)

    def __getitem__(self, i):
        t = self._slots()
        if isinstance(i, slice):
            return [self._make(s) for s in t[i]]
        n = len(t)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("BMElemSeq[index]: index %d out of range" % i)
        return self._make(t[i])

    def ensure_lookup_table(self):
        pass

    def index_update(self):
        self._bm._d.index_update(self._kind)

    def new(self, *args):
        d = self._bm._d
        if self._kind == "verts":
            co = args[0] if args else (0.0, 0.0, 0.0)
            ex = args[1]._s if len(args) > 1 and args[1] is not None else None
            s = d.vert_new([float(x) for x in co[:3]], ex)
        elif self._kind == "edges":
            a, b = args[0]
            ex = args[1]._s if len(args) > 1 and args[1] is not None else None
            s = d.edge_new(a._s, b._s, ex)
        elif self._kind == "faces":
            ex = args[1]._s if len(args) > 1 and args[1] is not None else None
            s = d.face_new([v._s for v in args[0]], ex)
        else:
            raise TypeError("loops cannot be created with new()")
        self._bm._touch()
        return self._make(s)

    def remove(self, elem):
        self._bm._d.remove(self._kind, elem._s)
        self._bm._touch()

    @property
    def layers(self):
        return _EditLayers(self._bm, self._kind)


class _EditLayerKind:
    __slots__ = ("_bm", "_kind", "_what")

    def __init__(self, bm, kind, what):
        self._bm = bm
        self._kind = kind
        self._what = what

    def _names(self):
        return self._bm._d.layer_names(self._kind, self._what)

    def __iter__(self):
        return iter(list(self._names()))

    def __len__(self):
        return len(self._names())

    def __contains__(self, name):
        return _layer_name(name) in self._names()

    def __getitem__(self, key):
        names = self._names()
        if isinstance(key, int):
            return names[key]
        if key not in names:
            raise KeyError(key)
        return key

    def get(self, key, default=None):
        return key if key in self._names() else default

    def keys(self):
        return list(self._names())

    @property
    def active(self):
        names = self._names()
        return names[0] if names else None

    def remove(self, name):
        self._bm._d.layer_remove(self._kind, self._what, _layer_name(name))


class _EditLayers:
    __slots__ = ("_bm", "_kind")

    def __init__(self, bm, kind):
        self._bm = bm
        self._kind = kind

    def __getattr__(self, what):
        if what.startswith("_"):
            raise AttributeError(what)
        return _EditLayerKind(self._bm, self._kind, {"float_color": "color"}.get(what, what))


class Edit:
    """bmesh.types.BMesh subset: ``Edit()`` or ``Edit.from_mesh(me)``.

    Element order follows Blender: elements live in pool slots (BLI_mempool). A freed slot goes on
    a LIFO free list and a new element takes it first; iteration, ``.index`` after an index update
    and ``to_mesh`` go in slot order. Layers are layer names (strings).
    """

    def __init__(self, use_operators=True):
        self._d = _n.BMeshData(bool(use_operators))
        self._cache = {}

    @classmethod
    def new(cls, use_operators=True):
        return cls(use_operators)

    def _touch(self):
        self._cache = {}

    def _slots(self, kind):
        t = self._cache.get(kind)
        if t is None:
            t = self._cache[kind] = self._d.slots(kind)
        return t

    @property
    def verts(self):
        return _EditSeq(self, "verts")

    @property
    def edges(self):
        return _EditSeq(self, "edges")

    @property
    def faces(self):
        return _EditSeq(self, "faces")

    @property
    def loops(self):
        return _EditSeq(self, "loops")

    @property
    def is_valid(self):
        return self._d is not None

    def _layer_item(self, kind, layer, s):
        name = _layer_name(layer)
        for what in ("uv", "color", "shape"):
            if name in self._d.layer_names(kind, what):
                v = self._d.layer_get(kind, what, name, s)
                return math.Vector(v)
        v = self._d.layer_get(kind, "attr", name, s)
        return v[0] if len(v) == 1 else math.Vector(v)

    def _layer_item_set(self, kind, layer, s, value):
        name = _layer_name(layer)
        vals = [float(x) for x in value] if hasattr(value, "__len__") else [float(value)]
        for what in ("uv", "color", "shape"):
            if name in self._d.layer_names(kind, what):
                self._d.layer_set(kind, what, name, s, vals)
                return
        self._d.layer_set(kind, "attr", name, s, vals)

    def from_mesh(self, mesh, face_normals=True, vertex_normals=True, use_shape_key=False, shape_key_index=0):
        """Append the mesh (BMesh.from_mesh on a BMesh with data appends, like bmesh)."""
        self._d.from_mesh(mesh._d)
        self._touch()

    def to_mesh(self, mesh):
        """Write the geometry into ``mesh`` (it keeps its name and material slots)."""
        name = mesh._d.name
        mats = mesh._d.materials()
        c = self._d.to_mesh_data()
        mesh._d.from_pydata([], [], [])
        mesh._d.append(c)
        mesh._d.name = name
        mesh._d.set_materials(mats)
        mesh._lt = None

    def copy(self):
        e = Edit()
        e._d = self._d.copy()
        return e

    def clear(self):
        self._d.clear()
        self._touch()

    def free(self):
        self._d = _n.BMeshData(True)
        self._touch()

    def normal_update(self):
        self._d.normal_update()

    def transform(self, matrix, filter=None, verts=None):
        m = matrix if isinstance(matrix, math.Matrix) else math.Matrix(matrix)
        m4 = m.to_4x4()
        flat = [m4[r][c] for c in range(4) for r in range(4)]
        sel = None
        if verts is not None:
            sel = [v._s for v in verts]
        self._d.transform(flat, sel)
        self._touch()


def _slots(seq):
    return [e._s for e in seq]


def _encode(v):
    """Python value -> JSON for the native op table: elements become {"v"|"e"|"l"|"f": slot},
    dicts with element keys become {"__map__": [[key, value], ...]}."""
    if isinstance(v, _EditElem):
        return {v._k: v._s}
    if isinstance(v, (math.Vector, math.Quaternion, math.Euler)):
        return [float(x) for x in v]
    if isinstance(v, math.Matrix):
        return [list(r) for r in v]
    if isinstance(v, (list, tuple, set, frozenset, _EditSeq)):
        return [_encode(x) for x in v]
    if isinstance(v, dict):
        if any(isinstance(k, _EditElem) for k in v):
            return {"__map__": [[_encode(k), _encode(x)] for k, x in v.items()]}
        return {str(k): _encode(x) for k, x in v.items()}
    return v


def _decode(bm, v):
    if isinstance(v, dict):
        if len(v) == 1:
            k, i = next(iter(v.items()))
            if k in _KIND and isinstance(i, int):
                return _ELEM[_KIND[k]](bm, i)
            if k == "__map__":
                return {_decode(bm, a): _decode(bm, b) for a, b in i}
        return {k: _decode(bm, x) for k, x in v.items()}
    if isinstance(v, list):
        return [_decode(bm, x) for x in v]
    return v


def _slot_htype(slot):
    """The element types of an element buffer slot, as ``BPy_BMElem_StringFromHType`` prints them
    (bmesh opdefines: ``*verts`` BM_VERT, ``*edges`` BM_EDGE, ``*faces`` BM_FACE, ``geom`` and ``input``
    BM_VERT | BM_EDGE | BM_FACE)."""
    if slot.endswith("verts"):
        return "(BMVert)"
    if slot.endswith("edges"):
        return "(BMEdge)"
    if slot.endswith("faces"):
        return "(BMFace)"
    return "(BMVert/BMEdge/BMFace)"


def _check_unique(kw):
    """``BPy_BMElem_PySeq_As_Array`` with ``do_unique_check``: a list or tuple of elements in a slot must
    not hold the same element two times (an element sequence such as ``bm.verts`` is not checked)."""
    for slot, v in kw.items():
        if isinstance(v, (list, tuple)) and len(v) > 1 and isinstance(v[0], _EditElem):
            seen = set()
            for x in v:
                if isinstance(x, _EditElem):
                    key = (x._k, x._s)
                    if key in seen:
                        raise ValueError("%s: found the same %s used multiple times" % (slot, _slot_htype(slot)))
                    seen.add(key)


def _native_op(name):
    def run(bm, **kw):
        _check_unique(kw)
        out = bm._d.bmesh_op(name, _json.dumps({k: _encode(x) for k, x in kw.items()}))
        bm._touch()
        r = _json.loads(out)
        # bmesh.ops returns None for an op with no output slots.
        return None if r == {} else _decode(bm, r)

    run.__name__ = name
    return run


class _BmeshOps:
    """``hcsmith.mesh.ops``: bmesh.ops subset with the same names and arguments. Ops here need
    Python glue; all others go to the native op table."""

    @staticmethod
    def remove_doubles(bm, verts=None, dist=0.0, use_connected=False):
        """Merge vertices nearer than ``dist``: only ``verts`` take part (in list order).
        hcsmith: ``verts=None`` means all vertices (Blender: no vertices)."""
        if verts is None:
            verts = bm.verts
        return _native_op("remove_doubles")(bm, verts=list(verts), dist=float(dist), use_connected=bool(use_connected))

    @staticmethod
    def find_doubles(bm, verts=None, keep_verts=(), dist=0.0, use_connected=False):
        """hcsmith: ``verts=None`` means all vertices (Blender: no vertices)."""
        if verts is None:
            verts = bm.verts
        return _native_op("find_doubles")(bm, verts=list(verts), keep_verts=list(keep_verts or ()), dist=float(dist), use_connected=bool(use_connected))

    @staticmethod
    def triangulate(bm, faces=None, quad_method="BEAUTY", ngon_method="BEAUTY"):
        """``bmesh.ops.triangulate`` (BM_face_triangulate port). hcsmith: ``faces=None`` means all
        faces."""
        if faces is None:
            faces = bm.faces
        return _native_op("triangulate")(bm, faces=list(faces), quad_method=str(quad_method), ngon_method=str(ngon_method))

    @staticmethod
    def reverse_faces(bm, faces=None, flip_multires=False):
        if faces is None:
            faces = bm.faces
        return _native_op("reverse_faces")(bm, faces=list(faces), flip_multires=bool(flip_multires))


class _OpsDispatch:
    """``hcsmith.mesh.ops`` (bmesh.ops): the ops of ``_BmeshOps`` (this file), then the Python
    glue of ``_bmesh_ops_b.OPS``, then the native op table (``crates/hcsmith-core/src/bm``)."""

    def _native_names(self):
        return list(_n.BMeshData.bmesh_op_names())

    def __dir__(self):
        from . import _bmesh_ops_b
        own = [k for k in vars(_BmeshOps) if not k.startswith("_")]
        native = [k for k in self._native_names() if not k.startswith("_")]
        return sorted(set(own) | set(_bmesh_ops_b.OPS) | set(native))

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        f = vars(_BmeshOps).get(name)
        if f is not None:
            return getattr(_BmeshOps, name)
        from . import _bmesh_ops_b
        if name in _bmesh_ops_b.OPS:
            return _bmesh_ops_b.OPS[name]
        if name in self._native_names():
            return _native_op(name)
        raise AttributeError("hcsmith.mesh.ops has no op %r (bmesh.ops subset)" % name)


class _Utils:
    """``hcsmith.mesh.utils`` (bmesh.utils subset): the functions of this class (lane M2-A), then the
    functions of ``_bmesh_ops_b.UTILS`` (lane M2-B)."""

    def __dir__(self):
        from . import _bmesh_ops_b
        own = [k for k in vars(_Utils) if not k.startswith("_")]
        return sorted(set(own) | set(_bmesh_ops_b.UTILS))

    def __getattr__(self, name):
        from . import _bmesh_ops_b
        if not name.startswith("_") and name in _bmesh_ops_b.UTILS:
            return _bmesh_ops_b.UTILS[name]
        raise AttributeError("hcsmith.mesh.utils has no function %r (bmesh.utils subset)" % name)

    @staticmethod
    def edge_split(edge, vert, fac):
        """``bmesh.utils.edge_split(edge, vert, fac)``: ``BM_edge_split``; returns
        ``(new_edge, new_vert)``."""
        if not isinstance(edge, EditEdge):
            raise TypeError("edge_split() argument 1 must be BMEdge, not %s" % type(edge).__name__)
        if not isinstance(vert, EditVert):
            raise TypeError("edge_split() argument 2 must be BMVert, not %s" % type(vert).__name__)
        if edge._bm is not vert._bm:
            raise ValueError("edge_split(edge, vert): the vertex is not found in the edge")
        e, v = edge._bm._d.edge_split(edge._s, vert._s, float(fac))
        edge._bm._touch()
        return (EditEdge(edge._bm, e), EditVert(edge._bm, v))


class _MeshModule:
    """``hcsmith.mesh``: ``Edit`` (BMesh), ``ops`` (bmesh.ops) and ``utils`` (bmesh.utils)."""

    Edit = Edit
    ops = _OpsDispatch()
    utils = _Utils()

    @staticmethod
    def new(use_operators=True):
        return Edit(use_operators)


mesh = _MeshModule()
_sys.modules["hcsmith.mesh"] = mesh
