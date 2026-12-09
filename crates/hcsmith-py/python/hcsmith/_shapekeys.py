"""Shape keys (lane M5-A owns this file).

``Mesh.shape_keys`` calls `mesh_shape_keys`. The object API (``Object.shape_key_add``,
``shape_key_remove``, ``shape_key_clear``, ``active_shape_key_index``, ``active_shape_key``) is added
here with ``hcsmith.extend``. The native code is native_shapekeys.rs and hcsmith-core shapekeys.rs
(ports of blenkernel key.cc, object.cc ``insert_meshkey`` and makesrna rna_key.cc).

Key block 0 is the reference key ("Basis"): its positions are the mesh positions. The settings of a
loaded mesh come from the M3 sidecar of a converted .blend (``<name>.hcs.json`` next to the .glb), else
from the glTF importer rules (Basis value 1.0, keys 0.0, then the node or mesh weights).
"""

import json as _json
import os as _os
import struct as _struct

import _hcsmith_native as _n
from _hcsmith_native import math

from . import _Seq, Object, extend  # noqa: F401  (defined before this import)


# ------------------------------------------------------------------------------------------------
# Settings import (lazy, at the first access)
# ------------------------------------------------------------------------------------------------


def _scene_data(me):
    sc = me._scene
    return getattr(sc, "_d", None) if sc is not None else None


# Meshes whose settings import ran: {(id(scene data), mesh uid)}.
_checked = set()


def _ensure(me):
    """Import the settings of a loaded mesh one time: the M3 sidecar of a converted .blend (when the
    mesh did not change after the load), else the glTF importer weights."""
    d = me._d
    sd = _scene_data(me)
    if sd is not None and d.uid:
        k = (id(sd), d.uid)
        if k not in _checked:
            _checked.add(k)
            src = sd.source
            if src and _os.path.splitext(src)[1].lower() in (".glb", ".gltf") and \
                    _os.path.isfile(_os.path.splitext(src)[0] + ".hcs.json") and not d.dirty:
                if _n.sk_from_sidecar(sd, d, src) is not None:
                    return
            if not _n.sk_stored(d) and _n.sk_import_gltf(sd, d):
                return
    if not _n.sk_stored(d):
        _n.sk_store_default(d)


def _info(me):
    s = _n.sk_info(me._d)
    return None if s is None else _json.loads(s)


def _blocks(me):
    i = _info(me)
    return [] if i is None else i["blocks"]


def mesh_shape_keys(me):
    """``Mesh.shape_keys``: a Key, or None when the mesh has no shape keys."""
    _ensure(me)
    return Key(me) if _n.sk_info(me._d) is not None else None


def mix(me):
    """The mixed positions of the relative keys (flat xyz list), or None (no shape keys)."""
    _ensure(me)
    return _n.sk_mix(me._d)


def evaluate_mesh(ob, me):
    """Evaluated mesh (``Object.to_mesh``): a copy of ``me`` (``ob.data``) whose positions are the shape
    key mix; the copy has no shape keys."""
    co = mix(me)
    out = me.copy()
    if co is None:
        return out
    _n.sk_clear(out._d)
    out._d.set_positions(co)
    return out


# ------------------------------------------------------------------------------------------------
# Key, key blocks
# ------------------------------------------------------------------------------------------------


def _f32(x):
    return _struct.unpack("f", _struct.pack("f", x))[0]


class _ShapeKeyPoint:
    __slots__ = ("_kb", "index")

    def __init__(self, kb, i):
        self._kb = kb
        self.index = i

    @property
    def co(self):
        return math.Vector(_n.sk_point(self._kb._me._d, self._kb._idx(), self.index))

    @co.setter
    def co(self, v):
        _n.sk_set_point(self._kb._me._d, self._kb._idx(), self.index, [float(c) for c in v])
        self._kb._me._lt = None

    def __repr__(self):
        return "<ShapeKeyPoint %d of %r>" % (self.index, self._kb.name)


class _ShapeKeyData(_Seq):
    """``ShapeKey.data`` / ``ShapeKey.points``: ``[i].co``, ``foreach_get('co')``, ``foreach_set('co')``."""

    __slots__ = ("_kb",)
    _target = "shape_key"

    def __init__(self, kb):
        _Seq.__init__(self, kb._me)
        self._kb = kb

    def _target_name(self):
        i = self._kb._idx()
        return "vertices" if i == 0 else "shape_key:" + self._kb._name

    def _len(self):
        return self._me._d.counts()[0]

    def _item(self, i):
        return _ShapeKeyPoint(self._kb, i)

    def _flat(self, attr):
        if attr != "co":
            raise AttributeError("foreach_get: '%s' is not supported on ShapeKey.data" % attr)
        return _n.sk_co(self._me._d, self._kb._idx())


class ShapeKey:
    """``bpy.types.ShapeKey`` (a key block). The object follows its key block through renames."""

    __slots__ = ("_me", "_name")

    def __init__(self, me, name):
        self._me = me
        self._name = name

    def _idx(self):
        for i, b in enumerate(_blocks(self._me)):
            if b["name"] == self._name:
                return i
        raise ReferenceError("ShapeKey %r has been removed" % self._name)

    def _get(self, field):
        return _blocks(self._me)[self._idx()][field]

    def _set(self, field, v):
        return _json.loads(_n.sk_set(self._me._d, self._idx(), field, _json.dumps(v)))

    def __eq__(self, other):
        return isinstance(other, ShapeKey) and other._me._d.same(self._me._d) and other._name == self._name

    def __hash__(self):
        return hash(self._name)

    def __repr__(self):
        return "<ShapeKey %r>" % self._name

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, v):
        self._name = self._set("name", str(v))

    @property
    def value(self):
        return self._get("value")

    @value.setter
    def value(self, v):
        self._set("value", float(v))

    @property
    def slider_min(self):
        return self._get("slider_min")

    @slider_min.setter
    def slider_min(self, v):
        self._set("slider_min", float(v))

    @property
    def slider_max(self):
        return self._get("slider_max")

    @slider_max.setter
    def slider_max(self, v):
        self._set("slider_max", float(v))

    @property
    def mute(self):
        return self._get("mute")

    @mute.setter
    def mute(self, v):
        self._set("mute", bool(v))

    @property
    def lock_shape(self):
        return self._get("lock_shape")

    @lock_shape.setter
    def lock_shape(self, v):
        self._set("lock_shape", bool(v))

    @property
    def vertex_group(self):
        return self._get("vertex_group")

    @vertex_group.setter
    def vertex_group(self, v):
        self._set("vertex_group", str(v))

    @property
    def interpolation(self):
        return self._get("interpolation")

    @interpolation.setter
    def interpolation(self, v):
        self._set("interpolation", str(v))

    @property
    def relative_key(self):
        bs = _blocks(self._me)
        r = bs[self._idx()]["relative"]
        return ShapeKey(self._me, bs[r]["name"])

    @relative_key.setter
    def relative_key(self, kb):
        if not isinstance(kb, ShapeKey):
            raise TypeError("relative_key: a ShapeKey is necessary")
        if not kb._me._d.same(self._me._d):
            return  # rna_object_shapekey_index_set: a key of another Key keeps the old value
        self._set("relative", kb._idx())

    @property
    def frame(self):
        """Frame for absolute keys: ``pos * 100`` (``BKE_keyblock_add``: pos = last pos + 0.1)."""
        pos = _f32(-0.1)
        for _ in range(self._idx() + 1):
            pos = _f32(pos + _f32(0.1))
        return _f32(pos * _f32(100.0))

    @property
    def data(self):
        return _ShapeKeyData(self)

    points = data

    @property
    def id_data(self):
        return Key(self._me)

    def normals_split_get(self):
        """Corner normals with the key positions (flat list)."""
        return _n.sk_normals(self._me._d, self._idx(), "split")

    def normals_vertex_get(self):
        return _n.sk_normals(self._me._d, self._idx(), "vertex")

    def normals_polygon_get(self):
        return _n.sk_normals(self._me._d, self._idx(), "polygon")


class _KeyBlocks:
    """``Key.key_blocks``: index or name access, ``get``, ``find``, ``keys``, ``values``, ``items``."""

    __slots__ = ("_me",)

    def __init__(self, me):
        self._me = me

    def _names(self):
        return [b["name"] for b in _blocks(self._me)]

    def __len__(self):
        return len(self._names())

    def __iter__(self):
        return iter([ShapeKey(self._me, n) for n in self._names()])

    def __contains__(self, k):
        if isinstance(k, ShapeKey):
            return k._me._d.same(self._me._d) and k._name in self._names()
        return k in self._names()

    def __getitem__(self, k):
        names = self._names()
        if isinstance(k, slice):
            return [ShapeKey(self._me, n) for n in names[k]]
        if isinstance(k, int):
            if k < 0:
                k += len(names)
            if not 0 <= k < len(names):
                raise IndexError("bpy_prop_collection[index]: index %d out of range, size %d" % (k, len(names)))
            return ShapeKey(self._me, names[k])
        if k in names:
            return ShapeKey(self._me, k)
        raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % k)

    def get(self, k, default=None):
        return ShapeKey(self._me, k) if k in self._names() else default

    def find(self, k):
        names = self._names()
        return names.index(k) if k in names else -1

    def keys(self):
        return self._names()

    def values(self):
        return list(self)

    def items(self):
        return [(n, ShapeKey(self._me, n)) for n in self._names()]


class Key:
    """``bpy.types.Key`` (``Mesh.shape_keys``)."""

    __slots__ = ("_me",)

    def __init__(self, me):
        self._me = me

    def __eq__(self, other):
        return isinstance(other, Key) and other._me._d.same(self._me._d)

    def __hash__(self):
        return hash(("Key", self.name))

    def __repr__(self):
        return "<Key %r>" % self.name

    @property
    def name(self):
        return _info(self._me)["name"]

    @name.setter
    def name(self, v):
        _n.sk_set(self._me._d, 0, "key_name", _json.dumps(str(v)))

    name_full = name

    @property
    def key_blocks(self):
        return _KeyBlocks(self._me)

    @property
    def reference_key(self):
        return ShapeKey(self._me, _blocks(self._me)[0]["name"])

    @property
    def use_relative(self):
        return _info(self._me)["use_relative"]

    @use_relative.setter
    def use_relative(self, v):
        _n.sk_set(self._me._d, 0, "use_relative", _json.dumps(bool(v)))

    @property
    def eval_time(self):
        return _info(self._me)["eval_time"]

    @eval_time.setter
    def eval_time(self, v):
        _n.sk_set(self._me._d, 0, "eval_time", _json.dumps(float(v)))

    @property
    def user(self):
        return self._me

    @property
    def users(self):
        return 1

    @property
    def animation_data(self):
        return None


# ------------------------------------------------------------------------------------------------
# Object API (hcsmith.extend)
# ------------------------------------------------------------------------------------------------

# Object.shapenr of each object: {(id(scene), uid): shapenr}. Blender: 0 = no active key.
_shapenr = {}


def _ob_mesh(ob, what):
    me = ob.data
    if me is None or not hasattr(me, "_d") or type(me).__name__ != "Mesh":
        raise RuntimeError("Object '%s' does not support shapes" % ob.name if what == "add" else
                           "%s: object '%s' has no mesh" % (what, ob.name))
    return me


def _nr(ob):
    nr = _shapenr.get((id(ob._s), ob._uid))
    if nr is None:
        me = ob.data
        nr = 1 if (me is not None and type(me).__name__ == "Mesh" and mesh_shape_keys(me) is not None) else 0
    return nr


def _shape_key_add(ob, name="Key", from_mix=True):
    """``Object.shape_key_add(name="Key", from_mix=True)``: the new key block (value 1.0)."""
    me = _ob_mesh(ob, "add")
    _ensure(me)
    i = _n.sk_add(me._d, str(name), bool(from_mix))
    if _nr(ob) <= 0:
        _shapenr[(id(ob._s), ob._uid)] = 1
    me._lt = None
    return ShapeKey(me, _blocks(me)[i]["name"])


def _shape_key_remove(ob, key):
    """``Object.shape_key_remove(key)`` (``BKE_object_shapekey_remove``)."""
    me = _ob_mesh(ob, "shape_key_remove")
    _ensure(me)
    if not isinstance(key, ShapeKey) or not key._me._d.same(me._d):
        raise RuntimeError("Object '%s' does not have a shape key '%s'" % (ob.name, getattr(key, "name", key)))
    _n.sk_remove(me._d, key._idx())
    nr = _nr(ob)
    k = (id(ob._s), ob._uid)
    if _n.sk_info(me._d) is None:
        _shapenr[k] = 0
    elif nr > 1:
        _shapenr[k] = nr - 1
    me._lt = None


def _shape_key_clear(ob):
    me = _ob_mesh(ob, "shape_key_clear")
    _ensure(me)
    _n.sk_clear(me._d)
    _shapenr[(id(ob._s), ob._uid)] = 0
    me._lt = None


def _active_index_get(ob):
    return max(_nr(ob) - 1, 0)


def _active_index_set(ob, v):
    me = ob.data
    n = len(_blocks(me)) if (me is not None and type(me).__name__ == "Mesh" and mesh_shape_keys(me) is not None) else 0
    v = min(max(int(v), 0), max(n - 1, 0))
    _shapenr[(id(ob._s), ob._uid)] = v + 1


def _active_key_get(ob):
    me = ob.data
    if me is None or type(me).__name__ != "Mesh" or mesh_shape_keys(me) is None:
        return None
    bs = _blocks(me)
    i = _nr(ob) - 1
    return ShapeKey(me, bs[i]["name"]) if 0 <= i < len(bs) else None


_flags = {}


def _flag_get(name):
    return lambda ob: _flags.get((id(ob._s), ob._uid, name), False)


def _flag_set(name):
    def f(ob, v):
        _flags[(id(ob._s), ob._uid, name)] = bool(v)
    return f


extend(Object, "shape_key_add", lambda ob: lambda name="Key", from_mix=True: _shape_key_add(ob, name, from_mix))
extend(Object, "shape_key_remove", lambda ob: lambda key: _shape_key_remove(ob, key))
extend(Object, "shape_key_clear", lambda ob: lambda: _shape_key_clear(ob))
extend(Object, "active_shape_key_index", _active_index_get, _active_index_set)
extend(Object, "active_shape_key", _active_key_get)
extend(Object, "use_shape_key_edit_mode", _flag_get("use_shape_key_edit_mode"), _flag_set("use_shape_key_edit_mode"))
