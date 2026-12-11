"""hcsmith: headless 3D for scripts, with a bpy-like API on glTF scenes.

The API follows the names and the behaviour of Blender's Python API (bpy, bmesh, mathutils), but
it is a subset. Z is up and units are metres, like Blender. A .glb file loads with the vertex,
edge, face and corner order of the Blender glTF importer (v5.2.0).

Modules:

- ``hcsmith``: scenes, objects, meshes, materials (bpy.data and bpy.types subset).
- ``hcsmith.math``: ``Vector``, ``Matrix``, ``Quaternion``, ``Euler``, ``Color``, ``geometry``,
  ``kdtree.KDTree``, ``bvhtree.BVHTree`` (mathutils). Float32 like Blender.
- ``hcsmith.mesh``: ``Edit`` (a bmesh subset) and ``ops`` (bmesh.ops subset).
- ``hcsmith.ops``: the hcsmith ops (``hcsmith spec``) as Python functions.

Start::

    import hcsmith
    scene = hcsmith.load("in.glb")
    for ob in scene.objects:
        if ob.type == "MESH":
            print(ob.name, len(ob.data.vertices))
    scene.save("out.glb")

Script arguments: ``hcsmith.argv`` is the list after ``--`` on the ``hcsmith py`` command line.
``sys.argv`` keeps the arguments as typed (``--`` included), like Blender.
"""

import json as _json
import sys as _sys

import _hcsmith_native as _n
from _hcsmith_native import math  # noqa: F401  (hcsmith.math)

__all__ = [
    "argv", "load", "new_scene", "Scene", "Object", "Mesh", "Material", "math", "mesh", "ops",
    "data", "context", "spec", "id_sorted", "image", "formats", "register_format", "sidecar",
]

VERSION = _n.VERSION
argv = list(_sys.argv[_sys.argv.index("--") + 1:]) if "--" in _sys.argv else list(_sys.argv[1:])

Vector = math.Vector
Matrix = math.Matrix
Quaternion = math.Quaternion
Euler = math.Euler

_EULER_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


def _id_key(name):
    return name.encode("utf-8").lower()


def id_sorted(items):
    """Sort objects, meshes or materials in the order of ``bpy.data`` lists. Blender keeps ID
    lists sorted with ``BLI_strcasecmp``: ASCII case is ignored, there is no natural number order
    ("a10" comes before "a9"), and items with equal names keep their creation order."""
    return sorted(items, key=lambda it: _id_key(it.name))


def _flat_rows(m, rows):
    """Column-major flat list (16) to a list of rows."""
    return [[m[c * rows + r] for c in range(rows)] for r in range(rows)]


def _assign(seq, values, what):
    """foreach_get: write values into a list, array.array or numpy array of the same size."""
    try:
        n = len(seq)
    except TypeError:
        raise TypeError("%s: expected a sequence with a length" % what)
    if n != len(values):
        raise RuntimeError("%s: array length mismatch (got %d, expected %d)" % (what, n, len(values)))
    seq[:] = values


def _values(seq, n, what):
    vals = [float(x) for x in (seq.ravel() if hasattr(seq, "ravel") else seq)]
    if len(vals) != n:
        raise RuntimeError("%s: array length mismatch (got %d, expected %d)" % (what, len(vals), n))
    return vals


from ._material import Material  # noqa: E402,F401  (lane M4-A file)


# ------------------------------------------------------------------------------------------------
# Lane extension points (M5 step 0). Lane files add attributes and set hooks here, so that they do
# not edit this file: _shapekeys.py (M5-A), _armature.py (M5-B), _action.py (M5-C).
# ------------------------------------------------------------------------------------------------

_EXT = {}

# Hooks: None means the core behaviour.
_hooks = {
    "object_type": None,  # f(ob, native_type) -> type name or None (M5-B: "ARMATURE")
    "object_data": None,  # f(ob) -> datablock or None (M5-B: the Armature datablock)
    "objects_new": None,  # f(scene, name, data) -> Object, for data that is not a Mesh (M5-B)
    "to_mesh": None,  # f(ob, mesh) -> deformed Mesh or None (M5-B: the armature deform of the shape key mix)
    "modifier_stack": None,  # f(ob, mesh) -> Mesh: the modifier stack (MODSTACK); when set, "to_mesh" is not called
}

# Called by Scene.frame_set(frame, subframe) after the frame changes, in list order:
# f(scene, frame_float). M5-C appends the action evaluation, M5-A the shape key values, M5-B the pose.
_frame_handlers = []

# Called by Object.to_mesh after the shape key mix and the armature deform, in list order: f(ob, mesh) -> mesh.
_mesh_eval_handlers = []


def extend(cls, name, getter, setter=None):
    """Add the attribute ``name`` to ``cls`` (Object, Mesh or Scene). A class attribute wins.

    The class gets ``__getattr__`` (and ``__setattr__`` for a setter) only at the first call, so
    classes without extensions keep the plain attribute speed."""
    _EXT[(cls.__name__, name)] = (getter, setter)
    if cls.__dict__.get("__getattr__") is not _ext_getattr:
        cls.__getattr__ = _ext_getattr
    if setter is not None and cls.__dict__.get("__setattr__") is not _ext_setattr:
        cls.__setattr__ = _ext_setattr


def _ext_getattr(self, name):
    f = _EXT.get((type(self).__name__, name))
    if f is None:
        raise AttributeError("%r object has no attribute %r" % (type(self).__name__, name))
    return f[0](self)


def _ext_setattr(self, name, v):
    f = None if hasattr(type(self), name) else _EXT.get((type(self).__name__, name))
    if f is None:
        object.__setattr__(self, name, v)
    elif f[1] is None:
        raise AttributeError("%s.%s is read-only" % (type(self).__name__, name))
    else:
        f[1](self, v)


# ------------------------------------------------------------------------------------------------
# Mesh
# ------------------------------------------------------------------------------------------------


class _Seq:
    """Base of the bpy collection shapes: len, index, iterate, foreach_get."""

    __slots__ = ("_me",)

    def __init__(self, me):
        self._me = me

    def __len__(self):
        return self._len()

    def __getitem__(self, i):
        n = self._len()
        if isinstance(i, slice):
            return [self._item(k) for k in range(*i.indices(n))]
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("index %d out of range (size %d)" % (i, n))
        return self._item(i)

    def __iter__(self):
        for i in range(self._len()):
            yield self._item(i)

    def __bool__(self):
        return self._len() > 0

    # Native collection name for MeshData.foreach_get/foreach_set (None: Python path only).
    _target = None

    def _target_name(self):
        return self._target

    def foreach_get(self, attr, seq):
        """Like bpy: a numpy array (or other buffer) of the right size gets the values without a
        Python list; a list gets them item by item."""
        what = "%s.foreach_get('%s')" % (type(self).__name__, attr)
        if self._target is not None:
            try:
                r = self._me._d.foreach_get(self._target_name(), attr, seq)
            except AttributeError:
                r = self._flat(attr)
            if r is not None:
                _assign(seq, r, what)
            return
        _assign(seq, self._flat(attr), what)

    def foreach_set(self, attr, seq):
        if self._target is None:
            raise AttributeError("foreach_set: '%s' is not supported on %s" % (attr, type(self).__name__))
        self._me._d.foreach_set(self._target_name(), attr, seq)
        self._me._lt = None

    def _flat(self, attr):
        raise AttributeError("foreach_get: '%s' is not supported on %s" % (attr, type(self).__name__))


class MeshVertex:
    __slots__ = ("_me", "index")

    def __init__(self, me, i):
        self._me = me
        self.index = i

    def _hcs_get(self, key):
        return list(self._me._d.get_co(self.index))

    def _hcs_set(self, key, v):
        self._me._d.set_co(self.index, [float(x) for x in v[:3]])

    @property
    def co(self):
        return _new_wrapped_vector(self, "co")

    @co.setter
    def co(self, v):
        self._me._d.set_co(self.index, [float(x) for x in v])

    @property
    def normal(self):
        n = self._me._d.vertex_normals()
        i = self.index * 3
        return math.Vector(n[i:i + 3])

    @property
    def groups(self):
        """``MeshVertex.groups``: the vertex group weights of the vertex (storage order)."""
        return [VertexGroupElement(g, w) for g, w in self._me._d.vertex_weights(self.index)]

    def __repr__(self):
        return "<MeshVertex %d>" % self.index


class VertexGroupElement:
    __slots__ = ("group", "weight")

    def __init__(self, group, weight):
        self.group = group
        self.weight = weight

    def __repr__(self):
        return "<VertexGroupElement group=%d weight=%g>" % (self.group, self.weight)


class MeshVertices(_Seq):
    __slots__ = ()
    _target = "vertices"

    def _len(self):
        return self._me._d.counts()[0]

    def _item(self, i):
        return MeshVertex(self._me, i)

    def _flat(self, attr):
        if attr == "co":
            return self._me._d.positions()
        if attr == "normal":
            return self._me._d.vertex_normals()
        if attr == "index":
            return list(range(self._len()))
        return _Seq._flat(self, attr)

    def add(self, count):
        self._me._d.add_vertices(int(count))


class MeshEdge:
    __slots__ = ("_me", "index")

    def __init__(self, me, i):
        self._me = me
        self.index = i

    @property
    def vertices(self):
        return tuple(self._me._d.edge(self.index))

    @property
    def key(self):
        a, b = self.vertices
        return (a, b) if a < b else (b, a)

    @property
    def use_edge_sharp(self):
        return self._me._d.sharp_edge_at(self.index)

    @use_edge_sharp.setter
    def use_edge_sharp(self, v):
        self._me._d.set_sharp_edge(self.index, bool(v))

    def __repr__(self):
        return "<MeshEdge %d %r>" % (self.index, self.vertices)


class MeshEdges(_Seq):
    __slots__ = ()
    _target = "edges"

    def _len(self):
        return self._me._d.counts()[1]

    def _item(self, i):
        return MeshEdge(self._me, i)

    def _flat(self, attr):
        if attr == "vertices":
            return self._me._d.edges()
        if attr == "index":
            return list(range(self._len()))
        return _Seq._flat(self, attr)


class MeshPolygon:
    __slots__ = ("_me", "index")

    def __init__(self, me, i):
        self._me = me
        self.index = i

    @property
    def loop_start(self):
        return self._me._d.face_range(self.index)[0]

    @property
    def loop_total(self):
        return self._me._d.face_range(self.index)[1]

    @property
    def loop_indices(self):
        a, n = self._me._d.face_range(self.index)
        return range(a, a + n)

    @property
    def vertices(self):
        return self._me._d.face_verts(self.index)

    @property
    def edge_keys(self):
        vs = self.vertices
        n = len(vs)
        return [tuple(sorted((vs[k], vs[(k + 1) % n]))) for k in range(n)]

    @property
    def normal(self):
        return math.Vector(self._me._d.face_normal(self.index))

    @property
    def center(self):
        return math.Vector(self._me._d.face_center(self.index))

    @property
    def area(self):
        return self._me._d.face_area(self.index)

    @property
    def material_index(self):
        return self._me._d.material_index_at(self.index)

    @material_index.setter
    def material_index(self, v):
        self._me._d.set_material_index(self.index, int(v))

    @property
    def use_smooth(self):
        return not self._me._d.sharp_face_at(self.index)

    @use_smooth.setter
    def use_smooth(self, v):
        self._me._d.set_sharp_face(self.index, not v)

    def __repr__(self):
        return "<MeshPolygon %d>" % self.index


class MeshPolygons(_Seq):
    __slots__ = ()
    _target = "polygons"

    def _len(self):
        return self._me._d.counts()[2]

    def _item(self, i):
        return MeshPolygon(self._me, i)

    def _flat(self, attr):
        d = self._me._d
        if attr == "vertices":
            return d.corner_verts()
        if attr == "loop_start":
            return d.face_offsets()[:-1]
        if attr == "loop_total":
            o = d.face_offsets()
            return [o[k + 1] - o[k] for k in range(len(o) - 1)]
        if attr == "normal":
            return d.face_normals()
        if attr == "area":
            return d.face_areas()
        if attr == "material_index":
            return d.material_index()
        if attr == "use_smooth":
            return [not s for s in d.sharp_face()]
        if attr == "center":
            out = []
            for k in range(self._len()):
                out.extend(d.face_center(k))
            return out
        if attr == "index":
            return list(range(self._len()))
        return _Seq._flat(self, attr)


class MeshLoop:
    __slots__ = ("_me", "index")

    def __init__(self, me, i):
        self._me = me
        self.index = i

    @property
    def vertex_index(self):
        return self._me._d.corner_vert(self.index)

    @property
    def edge_index(self):
        return self._me._d.corner_edge(self.index)

    @property
    def normal(self):
        n = self._me._d.corner_normals()
        return math.Vector(n[self.index * 3:self.index * 3 + 3])


class MeshLoops(_Seq):
    __slots__ = ()
    _target = "loops"

    def _len(self):
        return self._me._d.counts()[3]

    def _item(self, i):
        return MeshLoop(self._me, i)

    def _flat(self, attr):
        if attr == "vertex_index":
            return self._me._d.corner_verts()
        if attr == "edge_index":
            return self._me._d.corner_edges()
        if attr == "normal":
            return self._me._d.corner_normals()
        if attr == "index":
            return list(range(self._len()))
        return _Seq._flat(self, attr)


class MeshLoopTriangle:
    __slots__ = ("_me", "index", "loops", "polygon_index")

    def __init__(self, me, i, loops, poly):
        self._me = me
        self.index = i
        self.loops = loops
        self.polygon_index = poly

    @property
    def vertices(self):
        d = self._me._d
        return tuple(d.corner_vert(c) for c in self.loops)

    @property
    def normal(self):
        from_ = [math.Vector(self._me._d.get_co(v)) for v in self.vertices]
        return math.geometry.normal(*from_)

    @property
    def area(self):
        p = [self._me._d.get_co(v) for v in self.vertices]
        return math.geometry.area_tri(*p)

    @property
    def center(self):
        p = [math.Vector(self._me._d.get_co(v)) for v in self.vertices]
        return (p[0] + p[1] + p[2]) / 3.0


class MeshLoopTriangles(_Seq):
    __slots__ = ()
    _target = "loop_triangles"

    def _tris(self):
        # Blender 4+ computes loop triangles on access (calc_loop_triangles is optional).
        if self._me._lt is None:
            self._me._lt = self._me._d.loop_triangles()
        return self._me._lt

    def _len(self):
        return len(self._tris()[1])

    def _item(self, i):
        t, f = self._tris()
        return MeshLoopTriangle(self._me, i, (t[i * 3], t[i * 3 + 1], t[i * 3 + 2]), f[i])

    def _flat(self, attr):
        t, f = self._tris()
        if attr == "loops":
            return list(t)
        if attr == "vertices":
            cv = self._me._d.corner_verts()
            return [cv[c] for c in t]
        if attr == "polygon_index":
            return list(f)
        if attr == "index":
            return list(range(len(f)))
        return _Seq._flat(self, attr)


class MeshUVLoop:
    __slots__ = ("_layer", "index")

    def __init__(self, layer, i):
        self._layer = layer
        self.index = i

    def _hcs_get(self, key):
        d = self._layer._me._d.uv_data(self._layer._idx())
        return d[self.index * 2:self.index * 2 + 2]

    def _hcs_set(self, key, v):
        self._layer._me._d.set_uv(self._layer._idx(), self.index, [float(v[0]), float(v[1])])

    @property
    def uv(self):
        return _new_wrapped_vector(self, "uv")

    @uv.setter
    def uv(self, v):
        self._hcs_set("uv", list(v))


class _UVData(_Seq):
    __slots__ = ("_layer",)
    _target = "uv"

    def _target_name(self):
        return "uv:" + self._layer.name

    def __init__(self, layer):
        _Seq.__init__(self, layer._me)
        self._layer = layer

    def _len(self):
        return self._me._d.counts()[3]

    def _item(self, i):
        return MeshUVLoop(self._layer, i)

    def _flat(self, attr):
        if attr == "uv":
            return self._me._d.uv_data(self._layer._idx())
        return _Seq._flat(self, attr)



class MeshUVLoopLayer:
    __slots__ = ("_me", "name")

    def __init__(self, me, name):
        self._me = me
        self.name = name

    def _idx(self):
        names = self._me._d.uv_names()
        if self.name not in names:
            raise ReferenceError("UV layer %r was removed" % self.name)
        return names.index(self.name)

    @property
    def data(self):
        return _UVData(self)

    @property
    def uv(self):
        return _UVData(self)

    @property
    def active(self):
        return self._me._d.uv_active_index() == self._idx()

    @active.setter
    def active(self, v):
        if v:
            self._me._d.set_uv_active(self._idx())

    @property
    def active_render(self):
        return self._me._d.uv_default_index() == self._idx()

    @active_render.setter
    def active_render(self, v):
        if v:
            self._me._d.set_uv_default(self._idx())

    def __eq__(self, other):
        return isinstance(other, MeshUVLoopLayer) and other._me == self._me and other.name == self.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return "<MeshUVLoopLayer %r>" % self.name


class UVLoopLayers(_Seq):
    __slots__ = ()

    def _len(self):
        return len(self._me._d.uv_names())

    def _item(self, i):
        return MeshUVLoopLayer(self._me, self._me._d.uv_names()[i])

    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in self._me._d.uv_names():
                raise KeyError(k)
            return MeshUVLoopLayer(self._me, k)
        return _Seq.__getitem__(self, k)

    def get(self, name, default=None):
        return MeshUVLoopLayer(self._me, name) if name in self._me._d.uv_names() else default

    def keys(self):
        return list(self._me._d.uv_names())

    def new(self, name="UVMap", do_init=True):
        names = self._me._d.uv_names()
        base, k = name, 0
        while name in names:
            k += 1
            name = "%s.%03d" % (base, k)
        self._me._d.uv_new(name, bool(do_init))
        return MeshUVLoopLayer(self._me, name)

    def remove(self, layer):
        self._me._d.uv_remove(layer._idx())

    @property
    def active(self):
        i = self._me._d.uv_active_index()
        return MeshUVLoopLayer(self._me, self._me._d.uv_names()[i]) if i >= 0 else None

    @active.setter
    def active(self, layer):
        """Blender 5.2 keeps the active map by name; None gives no active map."""
        if layer is None:
            self._me._d.set_uv_active(-1)
            return
        if not isinstance(layer, MeshUVLoopLayer) or layer._me != self._me:
            raise TypeError("bpy_struct: item.attr = val: MeshUVLoopLayers.active expected a MeshUVLoopLayer of this mesh")
        self._me._d.set_uv_active(layer._idx())

    @property
    def active_index(self):
        return self._me._d.uv_active_index()

    @active_index.setter
    def active_index(self, i):
        # Blender ignores an index out of range.
        i = int(i)
        if 0 <= i < self._len():
            self._me._d.set_uv_active(i)


class _ColorAttribute:
    __slots__ = ("_me", "name")

    def __init__(self, me, name):
        self._me = me
        self.name = name

    @property
    def domain(self):
        for n, corner in self._me._d.color_names():
            if n == self.name:
                return "CORNER" if corner else "POINT"
        raise ReferenceError("color attribute %r was removed" % self.name)

    @property
    def data_type(self):
        return self._me.attributes[self.name].data_type

    @property
    def data(self):
        return self._me.attributes[self.name].data

    def __repr__(self):
        return "<ColorAttribute %r>" % self.name


class ColorAttributes(_Seq):
    __slots__ = ()

    def _len(self):
        return len(self._me._d.color_names())

    def _item(self, i):
        return _ColorAttribute(self._me, self._me._d.color_names()[i][0])

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in [n for n, _ in self._me._d.color_names()]:
                raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % key)
            return _ColorAttribute(self._me, key)
        return _Seq.__getitem__(self, key)

    def get(self, key, default=None):
        return self[key] if key in [n for n, _ in self._me._d.color_names()] else default

    def new(self, name, type="BYTE_COLOR", domain="CORNER"):
        if type not in ("FLOAT_COLOR", "BYTE_COLOR"):
            raise TypeError("ColorAttributes.new(): type %r not found in ('FLOAT_COLOR', 'BYTE_COLOR')" % (type,))
        if domain not in ("POINT", "CORNER"):
            raise TypeError("ColorAttributes.new(): domain %r not found in ('POINT', 'CORNER')" % (domain,))
        self._me._d.color_new(name, domain == "CORNER", type == "BYTE_COLOR")
        return _ColorAttribute(self._me, name)

    def remove(self, attr):
        names = [n for n, _ in self._me._d.color_names()]
        self._me._d.color_remove(names.index(attr.name))


_ATTR_COMPS = {"FLOAT": 1, "INT": 1, "FLOAT_VECTOR": 3, "FLOAT_COLOR": 4, "BYTE_COLOR": 4, "BOOLEAN": 1,
               "FLOAT2": 2, "INT8": 1, "INT32_2D": 2, "QUATERNION": 4, "FLOAT4X4": 16, "INT16_2D": 2}
_ATTR_PROP = {"FLOAT_VECTOR": "vector", "FLOAT2": "vector", "FLOAT_COLOR": "color", "BYTE_COLOR": "color"}
_DOMAIN_INDEX = {"POINT": 0, "EDGE": 1, "FACE": 2, "CORNER": 3}
_BUILTIN_ATTRS = {"position", ".edge_verts", ".corner_vert", ".corner_edge", "sharp_face", "material_index",
                  "sharp_edge", "custom_normal"}


class _AttributeValue:
    """One item of ``Attribute.data`` (``value``, ``vector``, ``color``). Each access reads the whole
    attribute: use ``foreach_get``/``foreach_set`` for many items."""

    __slots__ = ("_attr", "index")

    def __init__(self, attr, i):
        self._attr = attr
        self.index = i

    def _row(self, prop):
        a = self._attr
        n = _ATTR_COMPS[a.data_type]
        buf = [0] * (len(a.data) * n)
        a.data.foreach_get(prop, buf)
        return buf[self.index * n:(self.index + 1) * n]

    def _put(self, prop, v):
        a = self._attr
        n = _ATTR_COMPS[a.data_type]
        if a._kind == "color":
            # One item only (a write of all items would convert the other items again).
            a._me._d.color_item_set(a.name, self.index, prop, [float(x) for x in v])
            return
        buf = [0] * (len(a.data) * n)
        a.data.foreach_get(prop, buf)
        v = list(v) if n > 1 else [v]
        if len(v) != n:
            raise ValueError("attribute %r: expected %d values" % (a.name, n))
        buf[self.index * n:(self.index + 1) * n] = v
        a.data.foreach_set(prop, buf)

    @property
    def value(self):
        t = self._attr.data_type
        r = self._row("value")
        if t == "BOOLEAN":
            return bool(r[0])
        if t in ("INT", "INT8"):
            return int(r[0])
        if t == "FLOAT":
            return float(r[0])
        if t == "QUATERNION":
            return math.Quaternion(r)
        if t == "FLOAT4X4":
            # Column-major storage (float4x4 columns), like bpy.
            return math.Matrix([[r[c * 4 + k] for c in range(4)] for k in range(4)])
        return tuple(int(x) for x in r)

    @value.setter
    def value(self, v):
        t = self._attr.data_type
        if t == "FLOAT4X4":
            m = v if isinstance(v, math.Matrix) else math.Matrix(v)
            v = [m[k][c] for c in range(4) for k in range(4)]
        self._put("value", v)

    @property
    def vector(self):
        return math.Vector(self._row("vector"))

    @vector.setter
    def vector(self, v):
        self._put("vector", v)

    @property
    def color(self):
        return list(self._row("color"))

    @color.setter
    def color(self, v):
        self._put("color", v)

    @property
    def color_srgb(self):
        return list(self._row("color_srgb"))

    @color_srgb.setter
    def color_srgb(self, v):
        self._put("color_srgb", v)


class _AttributeData(_Seq):
    __slots__ = ("_attr",)
    _target = "attr"

    def __init__(self, attr):
        _Seq.__init__(self, attr._me)
        self._attr = attr

    def _len(self):
        return self._me._d.counts()[_DOMAIN_INDEX[self._attr.domain]]

    def _item(self, i):
        return _AttributeValue(self._attr, i)

    def _route(self, prop):
        a = self._attr
        if a._kind == "generic":
            return "attr:" + a.name, prop
        if a._kind == "uv":
            return "uv:" + a.name, "uv" if prop == "vector" else prop
        if a.name == "position":
            return "vertices", "co" if prop == "vector" else prop
        if a.name == "material_index":
            return "polygons", "material_index" if prop == "value" else prop
        if a._kind == "color":
            # Color layers (color_attributes, glTF COLOR_n): FLOAT_COLOR / BYTE_COLOR RNA values.
            return "color:" + a.name, prop
        raise NotImplementedError("attribute %r: data access is not supported yet" % a.name)

    def foreach_get(self, attr, seq):
        t, p = self._route(attr)
        r = self._me._d.foreach_get(t, p, seq)
        if r is not None:
            _assign(seq, r, "Attribute.data.foreach_get('%s')" % attr)

    def foreach_set(self, attr, seq):
        t, p = self._route(attr)
        self._me._d.foreach_set(t, p, seq)


class _Attribute:
    __slots__ = ("_me", "name", "domain", "data_type", "_kind")

    def __init__(self, me, name, domain, data_type, kind="generic"):
        self._me = me
        self.name = name
        self.domain = domain
        self.data_type = data_type
        self._kind = kind

    @property
    def data(self):
        return _AttributeData(self)

    @property
    def is_internal(self):
        return self.name.startswith(".")

    def __repr__(self):
        return "<Attribute %r %s %s>" % (self.name, self.domain, self.data_type)


class AttributeGroup:
    """``Mesh.attributes``: built-in attributes, UV maps, color layers and generic attributes
    (domain and type like Blender). The list order is not the Blender CustomData order."""

    __slots__ = ("_me",)

    def __init__(self, me):
        self._me = me

    def _list(self):
        d = self._me._d
        uvs = set(d.uv_names())
        cols = {n for n, _ in d.color_names()}
        out = []
        for name, dom, typ in d.attribute_list():
            if name in _BUILTIN_ATTRS:
                kind = "builtin"
            elif name in uvs and typ == "FLOAT2" and dom == "CORNER":
                kind = "uv"
            elif name in cols:
                kind = "color"
            else:
                kind = "generic"
            out.append(_Attribute(self._me, name, dom, typ, kind))
        return out

    def __iter__(self):
        return iter(self._list())

    def __len__(self):
        return len(self._list())

    def __contains__(self, name):
        return any(a.name == name for a in self._list())

    def __getitem__(self, name):
        if isinstance(name, int):
            return self._list()[name]
        for a in self._list():
            if a.name == name:
                return a
        raise KeyError(name)

    def get(self, name, default=None):
        for a in self._list():
            if a.name == name:
                return a
        return default

    def keys(self):
        return [a.name for a in self._list()]

    def new(self, name, type, domain):
        """``attributes.new(name, type, domain)``: a used name gets the ``.001`` suffix; FLOAT2 on
        CORNER makes a UV map."""
        got = self._me._d.attribute_new(str(name), str(type), str(domain))
        self._me._lt = None
        return self[got]

    def remove(self, attr):
        d = self._me._d
        name = attr.name if isinstance(attr, _Attribute) else str(attr)
        if d.attribute_remove(name):
            return
        if name == "sharp_face":
            for f in range(d.counts()[2]):
                d.set_sharp_face(f, False)
        elif name == "material_index":
            for f in range(d.counts()[2]):
                d.set_material_index(f, 0)
        elif name in d.uv_names():
            d.uv_remove(d.uv_names().index(name))
        elif name in [n for n, _ in d.color_names()]:
            d.color_remove([n for n, _ in d.color_names()].index(name))
        else:
            raise RuntimeError("attribute %r cannot be removed" % name)


class MeshMaterials:
    """``Mesh.materials``: material slots (Material or None)."""

    __slots__ = ("_me",)

    def __init__(self, me):
        self._me = me

    def _scene(self):
        return self._me._scene

    def __len__(self):
        return len(self._me._d.materials())

    def __getitem__(self, i):
        m = self._me._d.materials()[i]
        if m is None or self._scene() is None:
            return None
        return Material(self._scene(), m)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def append(self, mat):
        v = self._me._d.materials()
        v.append(None if mat is None else mat._i)
        self._me._d.set_materials(v)
        if mat is not None and self._me._scene is None:
            self._me._scene = mat._s

    def pop(self, index=-1):
        v = self._me._d.materials()
        r = v.pop(index)
        self._me._d.set_materials(v)
        return None if r is None or self._scene() is None else Material(self._scene(), r)

    def clear(self):
        self._me._d.set_materials([])


class Mesh:
    """bpy.types.Mesh (subset) on a native topology mesh.

    Vertex, edge, face (polygon) and corner (loop) order is the Blender order. Coordinates are in
    object space, Z-up, float32.
    """

    __slots__ = ("_d", "_scene", "_lt")
    def __init__(self, native, scene=None):
        self._d = native
        self._scene = scene
        self._lt = None

    def __eq__(self, other):
        return isinstance(other, Mesh) and self._d.same(other._d)

    def __hash__(self):
        return hash(self._d.uid) if self._d.uid else id(self._d)

    def __repr__(self):
        return "<Mesh %r v=%d e=%d f=%d>" % ((self.name,) + tuple(self._d.counts()[:3]))

    @property
    def name(self):
        return self._d.name

    @name.setter
    def name(self, v):
        self._d.name = str(v)

    @property
    def has_custom_normals(self):
        """Blender ``Mesh.has_custom_normals`` (read only): the mesh has the ``custom_normal`` attribute."""
        return any(a[0] == "custom_normal" for a in self._d.attribute_list())

    @property
    def vertices(self):
        return MeshVertices(self)

    @property
    def edges(self):
        return MeshEdges(self)

    @property
    def polygons(self):
        return MeshPolygons(self)

    @property
    def loops(self):
        return MeshLoops(self)

    @property
    def loop_triangles(self):
        """Loop triangles (computed on access, like Blender 4 and newer)."""
        return MeshLoopTriangles(self)

    @property
    def uv_layers(self):
        return UVLoopLayers(self)

    @property
    def color_attributes(self):
        return ColorAttributes(self)

    vertex_colors = color_attributes

    @property
    def attributes(self):
        return AttributeGroup(self)

    @property
    def materials(self):
        return MeshMaterials(self)

    @property
    def shape_keys(self):
        return _shapekeys.mesh_shape_keys(self)

    @property
    def users(self):
        return 1

    def calc_loop_triangles(self):
        self._lt = self._d.loop_triangles()

    def from_pydata(self, vertices, edges, faces, shade_flat=True):
        """Mesh.from_pydata: edges come from ``mesh_calc_edges`` in the Blender order."""
        self._d.from_pydata([[float(c) for c in v] for v in vertices], [[int(a), int(b)] for a, b in edges],
                            [[int(i) for i in f] for f in faces])
        if not shade_flat:
            for f in range(self._d.counts()[2]):
                self._d.set_sharp_face(f, False)
        self._lt = None

    def transform(self, matrix, shape_keys=False):
        """Mesh.transform: with ``shape_keys=False`` (Blender default) the shape key blocks do not move.
        The reference key is the mesh positions here, so it moves (Blender keeps its block data)."""
        m = matrix if isinstance(matrix, math.Matrix) else math.Matrix(matrix)
        m4 = m.to_4x4()
        flat = []
        for c in range(4):
            for r in range(4):
                flat.append(m4[r][c])
        self._d.transform(flat, bool(shape_keys))
        self._lt = None

    def flip_normals(self):
        self._d.flip_normals()
        self._lt = None

    def update(self, calc_edges=False, calc_edges_loose=False):
        if calc_edges:
            self._d.calc_edges()
        self._d.mark_dirty()
        self._lt = None

    def validate(self, verbose=False, clean_customdata=True):
        """Mesh.validate: True when the mesh changed."""
        f, e = self._d.validate()
        if verbose and (f or e):
            print("validate: removed %d faces and %d edges" % (f, e))
        self._lt = None
        return bool(f or e)

    def copy(self):
        return Mesh(self._d.copy(), self._scene)

    def clear_geometry(self):
        self._d.from_pydata([], [], [])
        self._lt = None

    def shade_smooth(self):
        for f in range(self._d.counts()[2]):
            self._d.set_sharp_face(f, False)

    def shade_flat(self):
        for f in range(self._d.counts()[2]):
            self._d.set_sharp_face(f, True)

    def calc_normals(self):
        pass

    def calc_normals_split(self):
        pass


# ------------------------------------------------------------------------------------------------
# Objects
# ------------------------------------------------------------------------------------------------


class _MaterialSlot:
    __slots__ = ("_ob", "index")

    def __init__(self, ob, i):
        self._ob = ob
        self.index = i

    @property
    def material(self):
        return self._ob.data.materials[self.index] if self._ob.data is not None else None

    @property
    def name(self):
        m = self.material
        return m.name if m is not None else ""


class Object:
    """bpy.types.Object (subset). One glTF node.

    ``location``, ``rotation_quaternion``, ``rotation_euler``, ``scale`` and the matrices are
    wrapped math values: ``ob.location.x += 1`` changes the object. A loaded node has
    ``rotation_mode == 'QUATERNION'`` (like the Blender glTF importer).
    """

    __slots__ = ("_s", "_uid")
    def __init__(self, scene, uid):
        self._s = scene
        self._uid = uid

    def __eq__(self, other):
        return isinstance(other, Object) and other._s is self._s and other._uid == self._uid

    def __hash__(self):
        return hash((id(self._s), self._uid))

    def __repr__(self):
        return "<Object %r>" % (self.name if self._s._d.node_exists(self._uid) else "(removed)")

    # Owner protocol for wrapped math values.
    def _hcs_get(self, key):
        st = self._s._rot(self._uid)
        if key == "rotation_euler":
            return list(st["euler"])
        if key == "rotation_axis_angle":
            return list(st["axis_angle"])
        if key in ("matrix_world", "matrix_local", "matrix_basis"):
            m = self._euler_matrix(key)
            if m is not None:
                return m
        return self._s._d.node_get(self._uid, key)

    def _euler_local(self):
        """The basis matrix of the Blender depsgraph (BKE_object_to_mat4, Euler path) when the object
        has an Euler rotation mode and the native quaternion is still the one of that Euler. Else None."""
        st = self._s._rot(self._uid)
        if st["mode"] not in _EULER_ORDERS:
            return None
        d = self._s._d
        if st.get("q") != d.node_get(self._uid, "rotation_quaternion"):
            return None
        return _n.math._object_to_mat4(d.node_get(self._uid, "location"), st["euler"],
                                       d.node_get(self._uid, "scale"), st["mode"])

    def _euler_matrix(self, key):
        local = self._euler_local()
        if key != "matrix_world":
            return local
        p = self.parent
        pw = None if p is None else p._euler_matrix("matrix_world")
        if pw is None:
            return local if p is None else (None if local is None else self._parent_mul(p, local))
        if local is None:
            local = self._s._d.node_get(self._uid, "matrix_local")
        return _n.math._mul_m4_m4m4(pw, local)

    def _parent_mul(self, p, local):
        # solve_parenting: parent world @ parentinv (identity in hcsmith) @ basis, SSE2 sum order
        return _n.math._mul_m4_m4m4(self._s._d.node_get(p._uid, "matrix_world"), local)

    def _keep_euler_quat(self, st):
        """Record the native quaternion that belongs to st["euler"] (see _euler_local)."""
        st["q"] = self._s._d.node_get(self._uid, "rotation_quaternion")

    def _hcs_set(self, key, v):
        v = [float(x) for x in v]
        st = self._s._rot(self._uid)
        if key == "rotation_euler":
            st["euler"] = v[:3]
            if st["mode"] in _EULER_ORDERS:
                q = math.Euler(v[:3], st["mode"]).to_quaternion()
                self._s._d.node_set(self._uid, "rotation_quaternion", list(q))
                self._keep_euler_quat(st)
            return
        if key == "rotation_axis_angle":
            st["axis_angle"] = v[:4]
            if st["mode"] == "AXIS_ANGLE":
                q = math.Quaternion(v[1:4], v[0])
                self._s._d.node_set(self._uid, "rotation_quaternion", list(q))
            return
        if key in ("matrix_world", "matrix_local", "matrix_basis"):
            self._set_matrix(key, v)
            return
        self._s._d.node_set(self._uid, key, v)

    def _set_matrix(self, key, flat):
        m = math.Matrix(_flat_rows(flat, 4))
        if key == "matrix_world" and self.parent is not None:
            m = self.parent.matrix_world.inverted_safe() @ m
        st = self._s._rot(self._uid)
        if st["mode"] in _EULER_ORDERS:
            # BKE_object_apply_mat4: location, Euler (through a quaternion, as Blender) and scale
            loc, eul, sca = _n.math._object_apply_mat4(_matrix_flat(m), st["mode"])
            d = self._s._d
            d.node_set(self._uid, "location", loc)
            d.node_set(self._uid, "rotation_quaternion", list(math.Euler(eul, st["mode"]).to_quaternion()))
            d.node_set(self._uid, "scale", sca)
            st["euler"] = list(eul)
            self._keep_euler_quat(st)
            return
        loc, rot, sca = m.decompose()
        self._s._d.node_set(self._uid, "location", list(loc))
        self._s._d.node_set(self._uid, "rotation_quaternion", list(rot))
        self._s._d.node_set(self._uid, "scale", list(sca))

    @property
    def name(self):
        return self._s._d.node_name(self._uid)

    @name.setter
    def name(self, v):
        self._s._d.set_node_name(self._uid, str(v))

    @property
    def type(self):
        t = self._s._d.node_type(self._uid)
        h = _hooks["object_type"]
        return (h(self, t) or t) if h else t

    @property
    def data(self):
        md = self._s._d.node_mesh(self._uid)
        if md is None:
            h = _hooks["object_data"]
            return h(self) if h else None
        return Mesh(md, self._s)

    @data.setter
    def data(self, me):
        self._s._d.set_node_mesh(self._uid, None if me is None else me._d)
        if me is not None:
            _forget_new_mesh(self._s, me)  # a scene mesh now
        if me is not None:
            me._scene = self._s

    @property
    def parent(self):
        p = self._s._d.node_parent(self._uid)
        return None if p is None else Object(self._s, p)

    @parent.setter
    def parent(self, p):
        self._s._d.set_node_parent(self._uid, None if p is None else p._uid)

    @property
    def children(self):
        return tuple(Object(self._s, u) for u in self._s._d.node_children(self._uid))

    @property
    def location(self):
        return _new_wrapped_vector(self, "location")

    @location.setter
    def location(self, v):
        self._hcs_set("location", list(v))

    @property
    def scale(self):
        return _new_wrapped_vector(self, "scale")

    @scale.setter
    def scale(self, v):
        self._hcs_set("scale", list(v))

    @property
    def rotation_quaternion(self):
        return _new_wrapped_quaternion(self, "rotation_quaternion")

    @rotation_quaternion.setter
    def rotation_quaternion(self, v):
        self._hcs_set("rotation_quaternion", list(v))

    @property
    def rotation_euler(self):
        st = self._s._rot(self._uid)
        order = st["mode"] if st["mode"] in _EULER_ORDERS else "XYZ"
        return _new_wrapped_euler(self, "rotation_euler", order)

    @rotation_euler.setter
    def rotation_euler(self, v):
        self._hcs_set("rotation_euler", list(v))

    @property
    def rotation_axis_angle(self):
        return list(self._s._rot(self._uid)["axis_angle"])

    @rotation_axis_angle.setter
    def rotation_axis_angle(self, v):
        self._hcs_set("rotation_axis_angle", list(v))

    @property
    def rotation_mode(self):
        return self._s._rot(self._uid)["mode"]

    @rotation_mode.setter
    def rotation_mode(self, mode):
        if mode not in _EULER_ORDERS + ("QUATERNION", "AXIS_ANGLE"):
            raise TypeError("bpy_struct: item.attr = val: enum %r not found" % mode)
        st = self._s._rot(self._uid)
        q = math.Quaternion(self._s._d.node_get(self._uid, "rotation_quaternion"))
        # BKE_rotMode_change_values: the new mode gets the current rotation.
        if mode in _EULER_ORDERS:
            if st["mode"] in _EULER_ORDERS:
                # BKE_rotMode_change_values: Euler to Euler keeps the values (the new order reads them)
                self._s._d.node_set(self._uid, "rotation_quaternion", list(math.Euler(st["euler"], mode).to_quaternion()))
            else:
                st["euler"] = list(q.to_euler(mode))
            self._keep_euler_quat(st)
        elif mode == "AXIS_ANGLE":
            axis, angle = q.to_axis_angle()
            st["axis_angle"] = [angle] + list(axis)
        st["mode"] = mode

    def _matrix(self, key):
        return _new_wrapped_matrix(self, key)

    @property
    def matrix_world(self):
        return self._matrix("matrix_world")

    @matrix_world.setter
    def matrix_world(self, m):
        self._set_matrix("matrix_world", _matrix_flat(m))

    @property
    def matrix_local(self):
        return self._matrix("matrix_local")

    @matrix_local.setter
    def matrix_local(self, m):
        self._set_matrix("matrix_local", _matrix_flat(m))

    @property
    def matrix_basis(self):
        return self._matrix("matrix_basis")

    @matrix_basis.setter
    def matrix_basis(self, m):
        self._set_matrix("matrix_basis", _matrix_flat(m))

    @property
    def matrix_parent_inverse(self):
        return math.Matrix.Identity(4)

    @property
    def material_slots(self):
        me = self.data
        return tuple(_MaterialSlot(self, i) for i in range(len(me.materials))) if me is not None else ()

    @property
    def active_material(self):
        me = self.data
        return me.materials[0] if me is not None and len(me.materials) else None

    @property
    def bound_box(self):
        me = self.data
        if me is None or len(me.vertices) == 0:
            return [[0.0, 0.0, 0.0]] * 8
        co = me._d.positions()
        lo = [min(co[k::3]) for k in range(3)]
        hi = [max(co[k::3]) for k in range(3)]
        x, y, z = (lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])
        # Blender BoundBox corner order.
        return [[x[0], y[0], z[0]], [x[0], y[0], z[1]], [x[0], y[1], z[1]], [x[0], y[1], z[0]],
                [x[1], y[0], z[0]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[1], y[1], z[0]]]

    @property
    def dimensions(self):
        bb = self.bound_box
        s = self._s._d.node_get(self._uid, "scale")
        return math.Vector([abs((bb[6][k] - bb[0][k]) * s[k]) for k in range(3)])

    @property
    def users_collection(self):
        return _collection.users_collection(self)

    @property
    def modifiers(self):
        return ()

    @property
    def vertex_groups(self):
        return _armature.object_vertex_groups(self)

    @property
    def extras(self):
        """glTF node extras (custom properties of the Blender importer)."""
        e = _json.loads(self._s._d.node_extras(self._uid))
        e.pop("hcsmith_import_root", None)  # the marker of the importer armature (native_scene.rs)
        return e

    @extras.setter
    def extras(self, v):
        self._s._d.set_node_extras(self._uid, _json.dumps(v))

    def __getitem__(self, key):
        return self.extras[key]

    def __setitem__(self, key, value):
        e = self.extras
        e[key] = value
        self.extras = e

    def get(self, key, default=None):
        return self.extras.get(key, default)

    def keys(self):
        return list(self.extras.keys())

    def select_get(self):
        return self._uid in self._s._selected

    def select_set(self, state):
        if state:
            self._s._selected.add(self._uid)
        else:
            self._s._selected.discard(self._uid)

    def hide_get(self):
        return self._uid in self._s._hidden

    def hide_set(self, state):
        if state:
            self._s._hidden.add(self._uid)
        else:
            self._s._hidden.discard(self._uid)

    def visible_get(self):
        return not self.hide_get()

    def evaluated_get(self, depsgraph=None):
        return self

    def to_mesh(self, preserve_all_data_layers=False, depsgraph=None):
        """The evaluated mesh in the Blender order: a copy with the shape key mix (lane M5-A), then the
        modifier stack (``_hooks["modifier_stack"]``, MODSTACK; its ARMATURE row is the M5-B deform), then
        the ``_mesh_eval_handlers``."""
        me = self.data
        if me is None or type(me).__name__ != "Mesh":
            return None if me is None else me.copy()
        out = _shapekeys.evaluate_mesh(self, me)
        stack = _hooks["modifier_stack"]
        h = _hooks["to_mesh"]
        if stack is not None:
            out = stack(self, out)
        elif h is not None:
            ev = h(self, out)
            if ev is not None:
                out = ev
        for f in _mesh_eval_handlers:
            out = f(self, out)
        return out

    def to_mesh_clear(self):
        pass

    def copy(self):
        me = self.data
        uid = self._s._d.new_object(self.name, None if me is None else me._d)
        # A Blender copy is in no collection until a link (users_collection is empty).
        self._s._unlinked.add(uid)
        ob = Object(self._s, uid)
        st = self._s._rot(self._uid)
        self._s._rotstate[uid] = {k: (list(v) if isinstance(v, list) else v) for k, v in st.items()}
        ob.matrix_basis = self.matrix_basis
        return ob


def _matrix_flat(m):
    m = m if isinstance(m, math.Matrix) else math.Matrix(m)
    m4 = m.to_4x4()
    return [m4[r][c] for c in range(4) for r in range(4)]


# Wrapped math values: native classes with an owner. The native constructors make plain values;
# `_wrap` (in Python) sets the owner through a private native helper.
def _new_wrapped_vector(owner, key):
    return _n.math._wrapped("Vector", owner, key, owner._hcs_get(key), None)


def _new_wrapped_quaternion(owner, key):
    return _n.math._wrapped("Quaternion", owner, key, owner._hcs_get(key), None)


def _new_wrapped_euler(owner, key, order):
    return _n.math._wrapped("Euler", owner, key, owner._hcs_get(key), order)


def _new_wrapped_matrix(owner, key):
    return _n.math._wrapped("Matrix", owner, key, owner._hcs_get(key), None)


# ------------------------------------------------------------------------------------------------
# Scene and data
# ------------------------------------------------------------------------------------------------


class ObjectList:
    """``scene.objects``: objects in the order of the Blender importer (depth-first from the scene
    roots), by index or name. Note: ``bpy.data.objects`` in Blender is sorted by name; use
    ``hcsmith.id_sorted(...)`` for that order."""

    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    def _all(self):
        sc = self._s
        out = [u for u in sc._d.object_order() if u not in sc._unlinked]
        if sc._root_children:
            # objects of the collections under the scene collection (bpy.data.collections)
            have = set(out)
            out += [u for u in _collection.scene_uids(sc) if u not in have]
        return [Object(sc, u) for u in out]

    def __len__(self):
        return len(self._all())

    def __iter__(self):
        return iter(self._all())

    def __getitem__(self, k):
        if isinstance(k, str):
            for ob in self._all():
                if ob.name == k:
                    return ob
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return self._all()[k]

    def __contains__(self, k):
        if isinstance(k, str):
            return any(ob.name == k for ob in self._all())
        return k in self._all()

    def get(self, name, default=None):
        for ob in self._all():
            if ob.name == name:
                return ob
        return default

    def keys(self):
        return [ob.name for ob in self._all()]

    def values(self):
        return self._all()

    def items(self):
        return [(ob.name, ob) for ob in self._all()]

    def new(self, name, object_data):
        """bpy.data.objects.new: a new object (not linked until ``collection.objects.link``)."""
        if object_data is not None and not isinstance(object_data, Mesh):
            h = _hooks["objects_new"]
            if h is None:
                raise TypeError("objects.new: data of type %s is not supported" % type(object_data).__name__)
            return h(self._s, name, object_data)
        uid = self._s._d.new_object(name, None if object_data is None else object_data._d)
        if object_data is not None:
            object_data._scene = self._s
            _forget_new_mesh(self._s, object_data)  # a scene mesh now: MeshList.new reads its name there
        self._s._unlinked.add(uid)
        # A new Blender object has rotation_mode 'XYZ' (a loaded glTF node has 'QUATERNION').
        self._s._rot(uid)["mode"] = "XYZ"
        return Object(self._s, uid)

    def remove(self, ob, do_unlink=True):
        self._s._d.remove_objects([ob._uid])
        self._s._unlinked.discard(ob._uid)
        _collection.forget_object(self._s, ob._uid)


def _forget_new_mesh(scene, me):
    """Take ``me`` out of the unlinked new meshes of ``scene`` (MeshList.new name rule)."""
    scene._new_meshes[:] = [m for m in scene._new_meshes if m != me]


class MeshList:
    """``bpy.data.meshes``: the meshes of the scene and new meshes."""

    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    def __len__(self):
        return self._s._d.mesh_count()

    def __iter__(self):
        for i in range(self._s._d.mesh_count()):
            yield Mesh(self._s._d.mesh_at(i), self._s)

    def __getitem__(self, k):
        if isinstance(k, str):
            for me in self:
                if me.name == k:
                    return me
            raise KeyError(k)
        return Mesh(self._s._d.mesh_at(k), self._s)

    def new(self, name):
        """A new mesh; a used name (of a scene mesh or of a new mesh that no object uses yet) gets ``.001``,
        ``.002`` ... (the Blender name rule; as in Blender, the name stays used until ``remove``)."""
        from ._armature import _unique
        used = {m.name for m in self} | {m.name for m in self._s._new_meshes}
        me = Mesh(_n.MeshData(_unique(used, name)), self._s)
        self._s._new_meshes.append(me)
        return me

    def remove(self, me, do_unlink=True):
        """Removes a mesh: its name is free again; objects that use it get no data (``do_unlink``)."""
        _forget_new_mesh(self._s, me)
        for ob in self._s.objects:
            if ob.type == "MESH" and ob.data == me:
                if do_unlink:
                    ob.data = None


class MaterialList:
    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    def __len__(self):
        return self._s._d.material_count()

    def __iter__(self):
        for i in range(len(self)):
            yield Material(self._s, i)

    def __getitem__(self, k):
        if isinstance(k, str):
            for m in self:
                if m.name == k:
                    return m
            raise KeyError(k)
        return Material(self._s, k)

    def get(self, name, default=None):
        for m in self:
            if m.name == name:
                return m
        return default

    def new(self, name):
        from . import _material
        i = self._s._d.add_material(name)
        _material.new_material_state(self._s, i)
        return Material(self._s, i)


class _Render:
    """``Scene.render``: the frame rate (``fps / fps_base`` frames each second). ``_render.py``
    (M6) replaces this class with RenderSettings."""

    __slots__ = ("fps", "fps_base")

    def __init__(self, scene=None):
        self.fps = 24
        self.fps_base = 1.0


class Scene:
    """A glTF scene in the bpy shape: ``objects``, ``meshes``, ``materials``, ``collection``.

    ``hcsmith.load(path)`` and ``hcsmith.new_scene()`` make one; the last one is
    ``hcsmith.context.scene``.
    """

    def __init__(self, native=None):
        self._d = native if native is not None else _n.SceneData()
        self._rotstate = {}
        self._selected = set()
        self._hidden = set()
        self._unlinked = set()  # objects that are not in the scene collection
        self._new_meshes = []  # meshes of data.meshes.new that no object uses (MeshList.new name rule)
        self._cols = []  # bpy.data.collections (records, creation order)
        self._root_children = []  # collections linked to the scene collection
        self.active_object = None
        self._frame = [1, 1, 250, 0.0]  # frame_current, frame_start, frame_end, subframe
        self.render = _Render(self)

    def _rot(self, uid):
        st = self._rotstate.get(uid)
        if st is None:
            st = {"mode": "QUATERNION", "euler": [0.0, 0.0, 0.0], "axis_angle": [0.0, 0.0, 1.0, 0.0]}
            self._rotstate[uid] = st
        return st

    @property
    def frame_current(self):
        return self._frame[0]

    @frame_current.setter
    def frame_current(self, v):
        self._frame[0] = int(v)
        self._frame[3] = 0.0

    @property
    def frame_start(self):
        return self._frame[1]

    @frame_start.setter
    def frame_start(self, v):
        self._frame[1] = int(v)

    @property
    def frame_end(self):
        return self._frame[2]

    @frame_end.setter
    def frame_end(self, v):
        self._frame[2] = int(v)

    def frame_set(self, frame, subframe=0.0):
        """bpy Scene.frame_set: set the frame, then run ``hcsmith._frame_handlers`` (M5 lanes)."""
        self._frame[0] = int(frame)
        self._frame[3] = float(subframe)
        for h in list(_frame_handlers):
            h(self, self._frame[0] + self._frame[3])

    @property
    def objects(self):
        return ObjectList(self)

    @property
    def meshes(self):
        return MeshList(self)

    @property
    def materials(self):
        return MaterialList(self)

    @property
    def collection(self):
        return _collection.SceneCollection(self)

    @property
    def collections(self):
        """``bpy.data.collections`` of this scene (see ``hcsmith._collection``)."""
        return _collection.CollectionList(self)

    @property
    def source(self):
        """Path of the loaded file, or None."""
        return self._d.source

    @property
    def selected_objects(self):
        return [ob for ob in self.objects if ob._uid in self._selected]

    def import_file(self, path, **options):
        """Import a file into this scene (``bpy.ops.import_scene.*``). Returns the new objects.
        Imported objects are selected (like Blender). .glb/.gltf are built in; other extensions
        come from the format table (``hcsmith.formats()``)."""
        ext = _ext(path)
        if ext not in (".glb", ".gltf"):
            fmt = _FORMATS.get(ext, {}).get("import")
            if fmt is None:
                raise ValueError("import_file: no importer for %r (formats: %s)" % (ext, ", ".join(formats()["import"])))
            obs = list(fmt(self, str(path), **options))
            self._selected = {ob._uid for ob in obs}
            return obs
        if options:
            raise TypeError("import_file: glTF import has no options %s" % sorted(options))
        uids = self._d.import_file(str(path))
        self._selected = set(uids)
        return [Object(self, u) for u in uids]

    def save(self, path, normals=True, texcoords=True, colors=False, materials=True, objects=None, morph=True,
             morph_normal=True, export_apply=False, **options):
        """Write a file. .glb/.gltf: changed meshes are written with the Blender exporter rules;
        other meshes keep their primitives. ``objects``: only these objects. ``normals``,
        ``texcoords``, ``colors``, ``materials``, ``morph``, ``morph_normal``: like the export_scene.gltf
        options (``export_morph``, ``export_morph_normal``). ``export_apply``: the modifier stacks are
        applied (not the ARMATURE rows: the skins stay), like the glTF exporter option. Other
        extensions come from the format table (``hcsmith.formats()``) and take ``objects`` and
        their own ``options``."""
        ext = _ext(path)
        if ext not in (".glb", ".gltf"):
            fmt = _FORMATS.get(ext, {}).get("save")
            if fmt is None:
                raise ValueError("save: no writer for %r (formats: %s)" % (ext, ", ".join(formats()["save"])))
            return fmt(self, str(path), objects=objects, **options)
        if options:
            raise TypeError("save: glTF export has no options %s" % sorted(options))
        from . import _material
        _material.flush_scene(self)
        image.images.flush_scene(self)
        # Lane M5-C: changed actions become glTF animations. The guard keeps branches without
        # `_action.flush_scene` (before the M5-C merge) able to save.
        _flush_actions = getattr(_action, "flush_scene", None)
        if _flush_actions is not None:
            _flush_actions(self)
        uids = None if objects is None else [ob._uid for ob in objects]
        if uids is None and self._unlinked:
            inside = set(_collection.scene_uids(self))
            uids = [u for u in self._d.node_uids() if u not in self._unlinked or u in inside]
        with _modstack.applied(self, objects if export_apply else [], keep_armature=True):
            self._d.save(str(path), normals, texcoords, colors, materials, uids, bool(morph), bool(morph_normal))

    def remove(self, objects):
        self._d.remove_objects([ob._uid for ob in objects])

    def clear(self):
        """Remove all objects."""
        self._d.remove_objects(list(self._d.node_uids()))

    def op(self, name, **params):
        """Run an hcsmith op (see ``hcsmith spec``) on this scene. Returns the result dict.
        The op sees the current materials (node trees), images, actions and meshes (with all colour
        layers): the same flush as ``save``."""
        params = {k: _op_value(v) for k, v in params.items()}
        params["op"] = name
        from . import _material
        _material.flush_scene(self)
        image.images.flush_scene(self)
        _flush_actions = getattr(_action, "flush_scene", None)
        if _flush_actions is not None:
            _flush_actions(self)
        return _json.loads(self._d.run_op(_json.dumps(params)))


# File formats other than glTF: ``register_format`` fills this table. The format files
# (_formats.py: lane M4-C, _fbx.py: lane M4-B, image.py: lane M4-A) register at import.
_FORMATS = {}


def _ext(path):
    import os
    return os.path.splitext(str(path))[1].lower()


def register_format(ext, importer=None, saver=None, doc=""):
    """Add a file format. ``importer(scene, path, **options) -> [Object]``;
    ``saver(scene, path, objects=None, **options)``. ``ext`` is like ``".fbx"``."""
    ext = ext.lower() if ext.startswith(".") else "." + ext.lower()
    entry = _FORMATS.setdefault(ext, {})
    if importer is not None:
        entry["import"] = importer
    if saver is not None:
        entry["save"] = saver
    if doc:
        entry["doc"] = doc


def formats():
    """The file formats: ``{"import": [ext...], "save": [ext...]}`` (glTF included)."""
    imp = [".glb", ".gltf"] + sorted(e for e, f in _FORMATS.items() if "import" in f)
    sav = [".glb", ".gltf"] + sorted(e for e, f in _FORMATS.items() if "save" in f)
    return {"import": imp, "save": sav}


def _op_value(v):
    if isinstance(v, (math.Vector, math.Euler, math.Quaternion)):
        return [float(x) for x in v]
    if isinstance(v, Object):
        return v.name
    if isinstance(v, (list, tuple)):
        return [_op_value(x) for x in v]
    return v


_current = [None]


def new_scene():
    """A new empty scene (it becomes ``context.scene``)."""
    s = Scene()
    _current[0] = s
    return s


def load(path, **options):
    """Load a file as a new scene (it becomes ``context.scene``). .glb/.gltf keep all source data
    for save; other formats import into an empty scene (``hcsmith.formats()``)."""
    if _ext(path) not in (".glb", ".gltf"):
        s = new_scene()
        s.import_file(path, **options)
        return s
    if options:
        raise TypeError("load: glTF load has no options %s" % sorted(options))
    s = Scene(_n.SceneData.load(str(path)))
    _current[0] = s
    image.images.sync_scene(s)
    return s


def sidecar(path, collection="", name=""):
    """Read the M3 sidecar (``.hcs.json`` + ``.hcs.bin``, format hcs-1) of a converted .blend. ``path`` is the
    .glb or its .hcs.json. It has the data that the GLB cannot carry (all ``bpy.data`` datablocks with their
    properties, n-gon meshes, hidden objects, collections, node groups, all actions). No ``collection``: names
    and counts of all data. ``collection`` only: datablock names. ``collection`` and ``name``: the datablock."""
    params = {"op": "sidecar", "path": str(path), "collection": collection, "name": name}
    return _json.loads(_n.SceneData().run_op(_json.dumps(params)))["result"]


class _Context:
    """``hcsmith.context``: ``scene`` is the last loaded or new scene."""

    @property
    def scene(self):
        if _current[0] is None:
            new_scene()
        return _current[0]

    @scene.setter
    def scene(self, scene):
        """Make ``scene`` the current scene (like ``bpy.context.window.scene = scene``)."""
        _current[0] = scene

    @property
    def selected_objects(self):
        return self.scene.selected_objects

    @property
    def active_object(self):
        return self.scene.active_object

    @property
    def object(self):
        return self.scene.active_object


class _Data:
    """``hcsmith.data``: bpy.data of ``context.scene``."""

    @property
    def objects(self):
        return context.scene.objects

    @property
    def meshes(self):
        return context.scene.meshes

    @property
    def materials(self):
        return context.scene.materials

    @property
    def collections(self):
        return context.scene.collections

    @property
    def images(self):
        return image.images

    @property
    def node_groups(self):
        from . import _material
        return _material.node_groups

    @property
    def armatures(self):
        return _armature.armatures(context.scene)

    @property
    def actions(self):
        return _action.actions(context.scene)


context = _Context()
data = _Data()
# ------------------------------------------------------------------------------------------------
# hcsmith.mesh: Edit (bmesh subset), in _bmesh.py (lane M2-A file)
# ------------------------------------------------------------------------------------------------

from ._bmesh import Edit, EditVert, EditEdge, EditFace, _BmeshOps, mesh  # noqa: E402,F401

# Shape keys, armatures and vertex groups, actions (M5 lanes). Each file uses `extend` and `_hooks`.
from . import _shapekeys  # noqa: E402  (lane M5-A)
from ._shapekeys import Key, ShapeKey  # noqa: E402,F401
from . import _armature  # noqa: E402  (lane M5-B)
from ._armature import VertexGroup, VertexGroups  # noqa: E402,F401
from . import _action  # noqa: E402  (lane M5-C)

# Format files: each one calls register_format at import (lanes M4-A, M4-B, M4-C).
from . import image  # noqa: E402,F401  (hcsmith.image, lane M4-A)
from . import _fbx  # noqa: E402,F401  (lane M4-B)
from . import _formats  # noqa: E402,F401  (lane M4-C)


# ------------------------------------------------------------------------------------------------
# hcsmith.ops: the hcsmith op registry as Python functions on context.scene
# ------------------------------------------------------------------------------------------------


class _OpsModule:
    """``hcsmith.ops.<name>(**params)``: run an hcsmith op on ``context.scene``.

    Op names and parameters are those of ``hcsmith spec``. ``scene=`` selects another scene.
    """

    def __init__(self):
        self._specs = {o["name"]: o for o in _json.loads(_n.SceneData.ops_json())}
        # Attributes of an op function, like bpy.ops.render.render: {op name: {attribute: value}}.
        self._attrs = {}
        # Operator namespaces that are not hcsmith ops, like bpy.ops.object: {name: object}.
        self._ns = {}

    def __dir__(self):
        return sorted(self._specs)

    def __getattr__(self, name):
        if name in self.__dict__.get("_ns", {}):
            return self._ns[name]
        if name.startswith("_") or name not in self._specs:
            raise AttributeError("hcsmith.ops has no op %r" % name)
        spec = self._specs[name]

        def run(scene=None, **params):
            return (scene or context.scene).op(name, **params)

        run.__name__ = name
        run.__doc__ = spec.get("doc", "")
        for k, v in self._attrs.get(name, {}).items():
            setattr(run, k, v)
        return run


ops = _OpsModule()
_sys.modules["hcsmith.ops"] = ops

# Render API (M6 step 0): cameras, lights, worlds, scene render values, render engines.
from . import _render  # noqa: E402  (lead file)
from . import _render_eevee  # noqa: E402,F401  (lane M6-B)
from ._render import Camera, Light, World, RenderSettings, register_engine, engines  # noqa: E402,F401
from . import _render_workbench  # noqa: E402,F401  (lane M6-A: Workbench engine, camera API)
from . import _render_anim  # noqa: E402,F401  (lane M6-C: animation render, frame_step, render.ffmpeg)
# Modifier stack (MODSTACK MS-0): Object.modifiers, to_mesh, hcsmith.ops.object.modifier_*.
from . import _collection  # noqa: E402  (lead file: bpy.data.collections)
from ._collection import Collection  # noqa: E402,F401
from . import _modstack  # noqa: E402  (lead file)
from ._modstack import Modifier, ObjectModifiers  # noqa: E402,F401
# Mesh primitive operators (M7.2): hcsmith.ops.mesh.primitive_*_add.
from . import _primitives  # noqa: E402  (registers hcsmith.ops.mesh)
from . import _units  # noqa: E402,F401  (M7.2: Scene.unit_settings)


def spec():
    """The API reference of this module as text (``hcsmith spec py``)."""
    import inspect

    out = ["# hcsmith Python API %s" % VERSION, "", inspect.cleandoc(__doc__ or ""), ""]

    def doc(o):
        d = inspect.getdoc(o)
        return d.split("\n\n")[0] if d else ""

    def members(cls):
        rows = []
        for name in sorted(dir(cls)):
            if name.startswith("_") and name not in ("__init__",):
                continue
            a = getattr(cls, name, None)
            kind = "property" if isinstance(inspect.getattr_static(cls, name, None), property) else "method"
            if not callable(a) and kind != "property":
                kind = "attribute"
            sig = ""
            if kind == "method":
                try:
                    sig = str(inspect.signature(a))
                except (TypeError, ValueError):
                    sig = "(...)"
            d = doc(a) if kind != "property" else doc(inspect.getattr_static(cls, name))
            rows.append("- `%s%s` (%s)%s" % (name, sig, kind, (": " + d) if d else ""))
        return rows

    def section(title, objs):
        out.append("## " + title)
        out.append("")
        for name, o in objs:
            out.append("### %s" % name)
            d = inspect.getdoc(o)
            if d:
                out.append(d)
            out.append("")
            out.extend(members(o))
            out.append("")

    out.append("## module hcsmith")
    out.append("")
    for name in ("load", "new_scene", "id_sorted", "formats", "register_format", "sidecar", "spec"):
        f = globals()[name]
        out.append("- `%s%s`: %s" % (name, inspect.signature(f), doc(f)))
    out.append("- `argv`: script arguments after `--`.")
    out.append("- `context`, `data`: bpy.context and bpy.data of the current scene.")
    out.append("")
    section("hcsmith (bpy.types)", [("Scene", Scene), ("Object", Object), ("Mesh", Mesh), ("MeshVertex", MeshVertex),
                                    ("MeshEdge", MeshEdge), ("MeshPolygon", MeshPolygon), ("MeshLoop", MeshLoop),
                                    ("MeshLoopTriangle", MeshLoopTriangle), ("MeshUVLoopLayer", MeshUVLoopLayer),
                                    ("Material", Material), ("ObjectList", ObjectList), ("MeshList", MeshList),
                                    ("MaterialList", MaterialList), ("AttributeGroup", AttributeGroup)])
    section("hcsmith.mesh (bmesh)", [("Edit", Edit), ("EditVert", EditVert), ("EditEdge", EditEdge),
                                     ("EditFace", EditFace), ("ops", _BmeshOps)])
    section("hcsmith.math (mathutils)", [("Vector", math.Vector), ("Matrix", math.Matrix),
                                         ("Quaternion", math.Quaternion), ("Euler", math.Euler),
                                         ("Color", math.Color), ("kdtree.KDTree", math.kdtree.KDTree),
                                         ("bvhtree.BVHTree", math.bvhtree.BVHTree)])
    out.append("Vector, Matrix, Quaternion, Euler and Color export a read-only float32 buffer "
               "(``numpy.asarray(v)`` gives float32, as in Blender; a Matrix is in column order, as Blender). "
               "The buffer is a copy at export time, and a writable request raises BufferError; Blender "
               "exports a view of the live values, writable on request when not frozen.")
    out.append("")
    out.append("## hcsmith.math.geometry")
    out.append("")
    for name in sorted(dir(math.geometry)):
        if name.startswith("_"):
            continue
        f = getattr(math.geometry, name)
        out.append("- `%s`: %s" % (name, doc(f)))
    out.append("")
    out.append("## Render API (bpy shape)")
    out.append("")
    out.append(doc(_render))
    out.append("")
    for kind, title in (("camera", "Camera (data.cameras.new(name))"), ("light", "Light (data.lights.new(name, type))"),
                        ("world", "World (data.worlds.new(name))"), ("render", "scene.render (RenderSettings)"),
                        ("view_settings", "scene.view_settings"), ("display_settings", "scene.display_settings"),
                        ("shading", "scene.display.shading")):
        out.append("- %s: %s" % (title, ", ".join("`%s`=%r" % kv for kv in _render.DEFAULTS[kind].items())))
    out.append("- `scene.camera`, `scene.world`; `hcsmith.engines()`, `hcsmith.register_engine(name, fn)`; "
               "`hcsmith.ops.render.render(write_still=False)`.")
    out.append("")
    out.append("## Modifier stack (bpy shape)")
    out.append("")
    out.append(inspect.cleandoc(_modstack.__doc__ or ""))
    out.append("")
    section("hcsmith (modifiers)", [("ObjectModifiers", _modstack.ObjectModifiers), ("Modifier", _modstack.Modifier)])
    for t in sorted(_modstack._TYPES):
        ported = "ported" if _modstack.TYPES_EVAL[t].__name__ != "f" else "not ported yet (lane %s)" % _modstack._LANE.get(t, "?")
        props = ", ".join("`%s`" % k for k in sorted(_modstack._TYPES[t]["props"]))
        out.append("- %s (%s): %s" % (t, ported, props))
    out.append("- `hcsmith.ops.object`: `modifier_add(type)`, `modifier_remove(modifier)`, `modifier_apply(modifier)`, "
               "`modifier_move_to_index(modifier, index)`; hcsmith: `object=` selects the object.")
    out.append("")
    out.append("## hcsmith.ops")
    out.append("")
    out.append("Each op of `hcsmith spec` is a function `hcsmith.ops.<name>(scene=None, **params)`.")
    out.append("- `hcsmith.ops.mesh`: `%s` (bpy shape: Blender vertex order, UVs and names; the new object is "
               "selected and active)." % "`, `".join(n for n in sorted(dir(_primitives._MeshOps)) if n.startswith("primitive_")))
    out.append("")
    for name in sorted(ops._specs):
        s = ops._specs[name]
        params = ", ".join(p.get("name", "?") for p in s.get("params", [])) if isinstance(s.get("params"), list) else ""
        out.append("- `%s(%s)`: %s" % (name, params, (s.get("doc") or "").split("\n")[0]))
    out.append("")
    return "\n".join(out)
