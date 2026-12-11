"""``hcsmith.mesh``: ``Edit`` (a bmesh subset) and ``ops`` (bmesh.ops subset).

Lane M2-A owns this file (BMesh model, mempool slot order, the ops that free elements). The model
is native (``_hcsmith_native.BMeshData``, ``crates/hcsmith-core/src/bm``): elements live in pool
slots like Blender's BLI_mempool, so iteration, ``.index`` and ``to_mesh`` give the Blender order
also after ops that free and make elements (rule R-BMESH-POOL).

Ops that are not defined in ``_BmeshOps`` go to the native op table (``BMeshData.bmesh_op_packed``)
through ``_OpsDispatch.__getattr__``; lane M2-B adds Python glue for its ops in
``_bmesh_ops_b.py`` only.
"""

import json as _json
import sys as _sys

import _hcsmith_native as _n
from _hcsmith_native import math

from . import Mesh, context, _new_wrapped_vector  # noqa: F401  (defined before this import)

_KIND = {"v": "verts", "e": "edges", "l": "loops", "f": "faces"}


# The element handles are native (``native_bmelem.rs``). A handle of an ``Edit`` is not tracked by
# the cyclic GC, so a list of millions of handles makes no GC work (each instance of a Python class
# is tracked by the GC).
_EditElem = _n._EditElem
EditVert = _n.EditVert
EditEdge = _n.EditEdge
EditFace = _n.EditFace
EditLoop = _n.EditLoop


class _LoopUV:
    """``loop[uv_layer]`` (BMLoopUV): ``uv``. It keeps the loop handle, so it raises the "has been
    removed" error after a removal of the loop."""

    __slots__ = ("_loop", "_name")

    def __init__(self, loop, name):
        self._loop = loop
        self._name = name

    def _hcs_get(self, key):
        lp = self._loop
        return lp._bm._d.layer_get("loops", "uv", self._name, lp._s)

    def _hcs_set(self, key, v):
        vals = [float(x) for x in v[:2]]
        lp = self._loop
        lp._bm._d.layer_set("loops", "uv", self._name, lp._s, vals)

    @property
    def uv(self):
        return _new_wrapped_vector(self, "uv")

    @uv.setter
    def uv(self, v):
        self._hcs_set("uv", list(v))


_CODE = {kind: code for code, kind in _KIND.items()}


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
        return _n.elem(self._kind, self._bm, s)

    def __len__(self):
        c = self._bm._d.counts()
        return {"verts": c[0], "edges": c[1], "faces": c[2], "loops": c[3]}[self._kind]

    def __iter__(self):
        # ``elem_iter`` copies the slots at the first advance and skips each slot that is free then.
        return _n.elem_iter(self._kind, self._bm)

    def __getitem__(self, i):
        t = self._slots()
        if isinstance(i, slice):
            return _n.elem_packed([self._kind], self._bm, t[i])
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
        # The slots are read after the conversions, which can run code that changes the mesh.
        ex = args[1] if len(args) > 1 else None
        if self._kind == "verts":
            co = [float(x) for x in (args[0] if args else (0.0, 0.0, 0.0))[:3]]
            s = d.vert_new(co, ex._s if ex is not None else None)
        elif self._kind == "edges":
            a, b = args[0]
            s = d.edge_new(a._s, b._s, ex._s if ex is not None else None)
        elif self._kind == "faces":
            vs = list(args[0])
            s = d.face_new([v._s for v in vs], ex._s if ex is not None else None)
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


_SELECT_MODES = frozenset(("VERT", "EDGE", "FACE"))
_SELECT_VERT = frozenset(("VERT",))


def _has_d(e):
    # The slot itself, not hasattr: a subclass can define __getattr__.
    try:
        Edit._d.__get__(e)
    except AttributeError:
        return False
    return True


class Edit:
    """bmesh.types.BMesh subset: ``Edit()`` or ``Edit.from_mesh(me)``.

    Element order follows Blender: elements live in pool slots (BLI_mempool). A freed slot goes on
    a LIFO free list and a new element takes it first; iteration, ``.index`` after an index update
    and ``to_mesh`` go in slot order. Layers are layer names (strings). Like ``bmesh.types.BMesh``,
    an ``Edit`` takes no attributes of its own (use a subclass for them).
    """

    # No ``__dict__``, like ``bmesh.types.BMesh``: an ``Edit`` cannot refer to an element handle, so
    # the handles of an ``Edit`` need no GC tracking (``native_bmelem.rs``). Each slot holds only
    # values that cannot refer to a handle: ``_cache`` lists of slots (ints), ``_select_mode`` a
    # frozenset of the literal mode strings (not the caller's objects, which can be str subclasses
    # with attributes). An element handle in them would make a cycle that the GC cannot collect.
    __slots__ = ("_d", "_cache", "_select_mode", "__weakref__")

    def __setattr__(self, name, value):
        # ``_d`` is set once: element handles and iterators keep the slot stamps of this mesh
        # (``native_bmelem.rs``), and ``free()`` and ``clear()`` change the mesh in place.
        if name == "_d" and _has_d(self):
            raise AttributeError("Edit._d cannot be set again (use free() or clear())")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if name == "_d":
            raise AttributeError("Edit._d cannot be deleted (use free() or clear())")
        object.__delattr__(self, name)

    def __reduce_ex__(self, protocol):
        # No copy.copy or pickle: two Edits with one ``_d`` share the mesh, and free() empties both.
        raise TypeError(f"cannot pickle '{type(self).__name__}' object (use copy())")

    def __init__(self, use_operators=True):
        if _has_d(self):
            # A second __init__ (for example of a subclass): an empty mesh in place.
            self._d.reset(bool(use_operators))
        else:
            self._d = _n.BMeshData(bool(use_operators))
        self._cache = {}
        self._select_mode = _SELECT_VERT

    @property
    def select_mode(self):
        """``BMesh.select_mode``: a set of 'VERT', 'EDGE' and 'FACE' (stored; the selection flush
        does not use it)."""
        return set(self._select_mode)

    @select_mode.setter
    def select_mode(self, value):
        mode = set(value)
        if not mode or not mode <= _SELECT_MODES:
            raise ValueError("bm.select_mode: expected a non-empty subset of {'VERT', 'EDGE', 'FACE'}, not %r" % (value,))
        self._select_mode = frozenset(m for m in _SELECT_MODES if m in mode)

    @classmethod
    def new(cls, use_operators=True):
        return cls(use_operators)

    def _touch(self):
        self._cache.clear()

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

    def _layer_item(self, kind, layer, elem):
        name = _layer_name(layer)
        s = elem._s  # after the layer name, which can run code that changes the mesh
        for what in ("uv", "color", "shape"):
            if name in self._d.layer_names(kind, what):
                v = self._d.layer_get(kind, what, name, s)
                return math.Vector(v)
        v = self._d.layer_get(kind, "attr", name, s)
        return v[0] if len(v) == 1 else math.Vector(v)

    def _layer_item_set(self, kind, layer, elem, value):
        name = _layer_name(layer)
        vals = [float(x) for x in value] if hasattr(value, "__len__") else [float(value)]
        s = elem._s  # after the conversion, which can run code that changes the mesh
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
        self._d.to_mesh_into(mesh._d)
        mesh._lt = None

    def copy(self):
        e = Edit.__new__(Edit)
        e._d = self._d.copy()
        e._cache = {}
        e._select_mode = self._select_mode
        return e

    def clear(self):
        self._d.clear()
        self._touch()

    def free(self):
        # In place: the element handles and iterators of this Edit keep the same ``_d``.
        self._d.reset()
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
        if len(v) == 2 and "s" in v:
            # Packed forms of ``hcsmith_core::bm::out_elems`` and ``out_map``.
            if "__slots__" in v:
                return _n.elem_packed([v["__slots__"]], bm, v["s"])
            if "__slotmap__" in v:
                return _n.elem_packed(v["__slotmap__"], bm, v["s"])
        if len(v) == 1:
            k, i = next(iter(v.items()))
            if k in _KIND and isinstance(i, int):
                return _n.elem(k, bm, i)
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


def _pack(v):
    """A list, tuple or element sequence of elements of one kind as ``(kind, slots, double)`` (the
    packed form of ``hcsmith_core::bm::elems``: no JSON object for each element; ``double``: a slot
    is two or more times in a list or tuple), else None."""
    if isinstance(v, _EditSeq):
        return _CODE[v._kind], v._slots(), False
    if isinstance(v, (list, tuple)):
        return _n.pack_elems(v)
    return None


def _check_unique(kw, packed):
    """``BPy_BMElem_PySeq_As_Array`` with ``do_unique_check``: a list or tuple of elements in a slot must
    not hold the same element two times (an element sequence such as ``bm.verts`` is not checked).
    ``packed``: the ``_pack`` result of each packed slot."""
    for slot, v in kw.items():
        if not (isinstance(v, (list, tuple)) and len(v) > 1):
            continue
        if slot in packed:
            double = packed[slot][2]
        elif isinstance(v[0], _EditElem):
            seen = set()
            double = False
            for x in v:
                if isinstance(x, _EditElem):
                    key = (x._k, x._s)
                    if key in seen:
                        double = True
                        break
                    seen.add(key)
        else:
            continue
        if double:
            raise ValueError("%s: found the same %s used multiple times" % (slot, _slot_htype(slot)))


def _native_op(name):
    def run(bm, **kw):
        packed = {}
        for k, x in kw.items():
            p = _pack(x)
            if p is not None:
                packed[k] = p
        _check_unique(kw, packed)
        plain = {k: _encode(x) for k, x in kw.items() if k not in packed}
        try:
            out, outs = bm._d.bmesh_op_packed(name, _json.dumps(plain), [(k, kind, slots) for k, (kind, slots, _) in packed.items()], bm)
        finally:
            # Also when the op or the result handles fail after a change of the mesh.
            bm._touch()
        r = _json.loads(out)
        # bmesh.ops returns None for an op with no output slots (a result {} or null).
        if not r:
            return None
        r = _decode(bm, r)
        r.update(outs)
        return r

    run.__name__ = name
    return run


def _seq_or_list(v):
    """An element sequence as it is (``_pack`` reads its slots, no handles), else ``list(v)``."""
    return v if isinstance(v, _EditSeq) else list(v)


class _BmeshOps:
    """``hcsmith.mesh.ops``: bmesh.ops subset with the same names and arguments. Ops here need
    Python glue; all others go to the native op table."""

    @staticmethod
    def remove_doubles(bm, verts=None, dist=0.0, use_connected=False):
        """Merge vertices nearer than ``dist``: only ``verts`` take part (in list order).
        hcsmith: ``verts=None`` means all vertices (Blender: no vertices)."""
        if verts is None:
            verts = bm.verts
        return _native_op("remove_doubles")(bm, verts=_seq_or_list(verts), dist=float(dist), use_connected=bool(use_connected))

    @staticmethod
    def find_doubles(bm, verts=None, keep_verts=(), dist=0.0, use_connected=False):
        """hcsmith: ``verts=None`` means all vertices (Blender: no vertices)."""
        if verts is None:
            verts = bm.verts
        return _native_op("find_doubles")(bm, verts=_seq_or_list(verts), keep_verts=list(keep_verts or ()), dist=float(dist), use_connected=bool(use_connected))

    @staticmethod
    def triangulate(bm, faces=None, quad_method="BEAUTY", ngon_method="BEAUTY"):
        """``bmesh.ops.triangulate`` (BM_face_triangulate port). hcsmith: ``faces=None`` means all
        faces."""
        if faces is None:
            faces = bm.faces
        return _native_op("triangulate")(bm, faces=_seq_or_list(faces), quad_method=str(quad_method), ngon_method=str(ngon_method))

    @staticmethod
    def reverse_faces(bm, faces=None, flip_multires=False):
        if faces is None:
            faces = bm.faces
        return _native_op("reverse_faces")(bm, faces=_seq_or_list(faces), flip_multires=bool(flip_multires))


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
        fac = float(fac)  # before the slots: __float__ can change the mesh
        e, v = edge._bm._d.edge_split(edge._s, vert._s, fac)
        edge._bm._touch()
        return (_n.elem("e", edge._bm, e), _n.elem("v", edge._bm, v))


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
