"""Modifier stack in the bpy shape (MODSTACK step MS-0, lead file).

- ``Object.modifiers``: ``new(name, type)``, ``remove``, ``clear``, ``get``, ``find``, ``move``, ``active``,
  index and name access. Each modifier has the RNA properties and the defaults of Blender 5.2
  (``_modstack_defaults.TYPES``, made from a blender -b oracle).
- The stack is in the node extras ``hcsmith_modifiers``. A skinned mesh without that key has the
  modifier "Armature" (ARMATURE, object = its armature), as the Blender glTF importer makes it.
- ``Object.to_mesh`` evaluates the stack in order (Blender ``mesh_calc_modifiers``): the shape key mix,
  then each modifier with ``show_viewport``.
- ``hcsmith.ops.object.modifier_apply(modifier=name)`` (Blender ``modifier_apply_obdata``): only that
  modifier, on the base mesh; ``modifier_move_to_index``, ``modifier_remove``, ``modifier_add``.
- ``TYPES_EVAL``: type -> ``f(ob, mesh, mod) -> mesh``. Lanes MS-A..MS-D replace their stub rows.
"""

import json as _json

from . import Object, _hooks, context, ops
from . import _shapekeys
from . import _mod_msc
from ._modstack_defaults import TYPES as _TYPES

_KEY = "hcsmith_modifiers"
# Blender eModifierTypeType_OnlyDeform types of the census: they change positions only.
DEFORM = {"ARMATURE", "SMOOTH", "MESH_CACHE", "CLOTH", "COLLISION"}
_COMMON = {"name", "type", "show_viewport", "show_render", "show_in_editmode", "show_on_cage", "show_expanded",
           "use_pin_to_last", "is_active", "persistent_uid", "execution_time", "is_override_data",
           "use_apply_on_spline"}
_COMMON_DEFAULTS = {"show_viewport": True, "show_render": True, "show_in_editmode": False, "show_on_cage": False,
                    "show_expanded": True, "use_pin_to_last": False}
# Blender default modifier names (modifiers.new needs a name; modifier_add uses these).
_UI_NAMES = {"DECIMATE": "Decimate", "ARMATURE": "Armature", "TRIANGULATE": "Triangulate", "BOOLEAN": "Boolean",
             "BEVEL": "Bevel", "COLLISION": "Collision", "REMESH": "Remesh", "CLOTH": "Cloth", "SOLIDIFY": "Solidify",
             "SUBSURF": "Subdivision", "SMOOTH": "Smooth", "NODES": "GeometryNodes", "WELD": "Weld",
             "WEIGHTED_NORMAL": "WeightedNormal", "MESH_CACHE": "MeshCache", "WIREFRAME": "Wireframe",
             "DATA_TRANSFER": "DataTransfer"}
_LANE = {"DECIMATE": "MS-A", "BOOLEAN": "MS-B", "SOLIDIFY": "MS-C", "SMOOTH": "MS-C", "WEIGHTED_NORMAL": "MS-C",
         "WIREFRAME": "MS-C", "WELD": "MS-C", "REMESH": "MS-D", "SUBSURF": "MS-D", "DATA_TRANSFER": "MS-D",
         "CLOTH": "MS-D", "COLLISION": "MS-D", "BEVEL": "MS-0", "NODES": "none",
         "MESH_CACHE": "none"}


# ------------------------------------------------------------------------------------------------
# Storage
# ------------------------------------------------------------------------------------------------


def _extras(ob):
    return _json.loads(ob._s._d.node_extras(ob._uid))


def _records(ob):
    """The stack records of ``ob`` (a list of dicts). A skinned mesh without stored records has the
    importer modifier "Armature"."""
    e = _extras(ob)
    if _KEY in e:
        return e[_KEY]
    if ob.type == "MESH":
        from . import _armature
        arm = _armature.find_armature(ob)
        if arm is not None:
            return [{"type": "ARMATURE", "name": "Armature", "puid": 1, "props": {"object": arm.name}}]
    return []


def _store(ob, recs):
    e = _extras(ob)
    e[_KEY] = recs
    ob._s._d.set_node_extras(ob._uid, _json.dumps(e))


def _rec(ob, puid):
    for r in _records(ob):
        if r["puid"] == puid:
            return r
    raise ReferenceError("the modifier was removed")


def _unique(recs, name, skip=None):
    names = {r["name"] for r in recs if r["puid"] != skip}
    if name not in names:
        return name
    base = name
    if len(name) > 4 and name[-4] == "." and name[-3:].isdigit():
        base = name[:-4]
    i = 1
    while "%s.%03d" % (base, i) in names:
        i += 1
    return "%s.%03d" % (base, i)


# ------------------------------------------------------------------------------------------------
# Modifier
# ------------------------------------------------------------------------------------------------


# RNA properties that share one DNA field: (type, name) -> the stored name.
_ALIAS = {("BEVEL", "width_pct"): "width"}


def _coerce(t, prop, v, ob):
    p = _TYPES[t]["props"][prop]
    k = p["type"]
    if k == "POINTER":
        if v is None:
            return None
        if p.get("fixed_type") == "Object":
            if not isinstance(v, Object):
                raise TypeError("%s.%s: expected an Object or None, not %s" % (t, prop, type(v).__name__))
            return v.name
        if p.get("fixed_type") == "Collection":
            from ._collection import Collection
            if not isinstance(v, Collection):
                raise TypeError("bpy_struct: item.attr = val: %s.%s expected a Collection type, not %s"
                                % (_TYPES[t]["class"], prop, type(v).__name__))
            v._alive()
            return v.name
        raise NotImplementedError("%s.%s: %s pointers are not supported yet" % (t, prop, p.get("fixed_type")))
    if k == "ENUM":
        if p.get("flag"):
            v = sorted(set(v))
            bad = [x for x in v if x not in p["items"]]
        else:
            bad = [] if v in p["items"] else [v]
        if bad:
            raise TypeError("bpy_struct: item.attr = val: enum \"%s\" not found in %s" % (bad[0], tuple(p["items"])))
        return v
    if k == "BOOLEAN":
        return [bool(x) for x in v] if isinstance(p["default"], list) else bool(v)
    if k in ("INT", "FLOAT"):
        conv = int if k == "INT" else float
        vals = [conv(x) for x in v] if isinstance(p["default"], list) else [conv(v)]
        lo, hi = p.get("min"), p.get("max")
        # Blender clamps to the hard range without an error (min_vertices = 3 gives 4).
        vals = [max(lo, x) if lo is not None else x for x in vals]
        vals = [min(hi, x) if hi is not None else x for x in vals]
        return vals if isinstance(p["default"], list) else vals[0]
    return str(v)


class Modifier:
    """bpy.types.Modifier: ``name``, ``type``, ``show_viewport``, ``show_render`` and the RNA properties of
    its type (``hcsmith._modstack_defaults.TYPES``). Pointer properties (``object``) take an Object."""

    __slots__ = ("_ob", "_puid")

    def __init__(self, ob, puid):
        object.__setattr__(self, "_ob", ob)
        object.__setattr__(self, "_puid", puid)

    def __eq__(self, other):
        return isinstance(other, Modifier) and other._ob == self._ob and other._puid == self._puid

    def __hash__(self):
        return hash((self._ob, self._puid))

    def __repr__(self):
        r = _rec(self._ob, self._puid)
        return "<%sModifier %r>" % (r["type"].title().replace("_", ""), r["name"])

    @property
    def bl_rna_class(self):
        return _TYPES[_rec(self._ob, self._puid)["type"]]["class"]

    def __dir__(self):
        t = _rec(self._ob, self._puid)["type"]
        return sorted(_COMMON | set(_TYPES[t]["props"]) | {n for (ty, n) in STRUCTS if ty == t})

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        r = _rec(self._ob, self._puid)
        t = r["type"]
        if name in ("name", "type"):
            return r[name]
        if name == "persistent_uid":
            return r["puid"]
        if name in _COMMON_DEFAULTS:
            return r.get(name, _COMMON_DEFAULTS[name])
        if name == "is_active":
            return _active_puid(self._ob) == self._puid
        if name in ("execution_time",):
            return 0.0
        if name in ("is_override_data", "use_apply_on_spline"):
            return False
        f = STRUCTS.get((t, name))
        if f is not None:
            return f(self)
        p = _TYPES[t]["props"].get(name)
        if p is None:
            raise AttributeError("'%s' object has no attribute '%s'" % (_TYPES[t]["class"], name))
        v = r.get("props", {}).get(_ALIAS.get((t, name), name), p["default"])
        if p["type"] == "POINTER":
            if v is None:
                return None
            if p.get("fixed_type") == "Collection":
                return self._ob._s.collections.get(v)
            return self._ob._s.objects.get(v)
        if p["type"] == "ENUM" and p.get("flag"):
            return set(v)
        return list(v) if isinstance(v, list) else v

    def __setattr__(self, name, v):
        ob = self._ob
        recs = _records(ob)
        r = next((x for x in recs if x["puid"] == self._puid), None)
        if r is None:
            raise ReferenceError("the modifier was removed")
        t = r["type"]
        if name == "name":
            r["name"] = _unique(recs, str(v), skip=self._puid)
        elif name in _COMMON_DEFAULTS:
            r[name] = bool(v)
        elif name == "is_active":
            if v:
                _set_active(ob, self._puid)
            return
        elif name in _COMMON or (t, name) in STRUCTS:
            raise AttributeError("bpy_struct: attribute \"%s\" from \"%s\" is read-only" % (name, _TYPES[t]["class"]))
        elif name in _TYPES[t]["props"]:
            r.setdefault("props", {})[_ALIAS.get((t, name), name)] = _coerce(t, name, v, ob)
        else:
            raise AttributeError("'%s' object has no attribute '%s'" % (_TYPES[t]["class"], name))
        _store(ob, recs)


def _active_puid(ob):
    e = _extras(ob)
    a = e.get("hcsmith_modifier_active")
    recs = _records(ob)
    if a is None or not any(r["puid"] == a for r in recs):
        return recs[-1]["puid"] if recs else None
    return a


def _set_active(ob, puid):
    e = _extras(ob)
    if _KEY not in e:
        e[_KEY] = _records(ob)
    e["hcsmith_modifier_active"] = puid
    ob._s._d.set_node_extras(ob._uid, _json.dumps(e))


class ObjectModifiers:
    """bpy.types.ObjectModifiers: the modifier stack of an object, in evaluation order."""

    __slots__ = ("_ob",)

    def __init__(self, ob):
        self._ob = ob

    def _all(self):
        return [Modifier(self._ob, r["puid"]) for r in _records(self._ob)]

    def __len__(self):
        return len(_records(self._ob))

    def __iter__(self):
        return iter(self._all())

    def __bool__(self):
        return len(self) > 0

    def __getitem__(self, k):
        if isinstance(k, str):
            for r in _records(self._ob):
                if r["name"] == k:
                    return Modifier(self._ob, r["puid"])
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return self._all()[k]

    def __contains__(self, k):
        if isinstance(k, str):
            return any(r["name"] == k for r in _records(self._ob))
        return k in self._all()

    def get(self, name, default=None):
        for r in _records(self._ob):
            if r["name"] == name:
                return Modifier(self._ob, r["puid"])
        return default

    def find(self, name):
        for i, r in enumerate(_records(self._ob)):
            if r["name"] == name:
                return i
        return -1

    def keys(self):
        return [r["name"] for r in _records(self._ob)]

    def values(self):
        return self._all()

    def items(self):
        return [(m.name, m) for m in self._all()]

    @property
    def active(self):
        a = _active_puid(self._ob)
        return None if a is None else Modifier(self._ob, a)

    @active.setter
    def active(self, mod):
        _set_active(self._ob, mod._puid)

    def new(self, name, type):
        """Add a modifier at the end of the stack (before the modifiers pinned to the last place)."""
        if type not in _TYPES:
            raise TypeError("ObjectModifiers.new(): error with keyword argument \"type\" - enum %r not found in %s"
                            % (type, tuple(sorted(_TYPES))))
        if self._ob.type != "MESH":
            raise RuntimeError("ObjectModifiers.new(): modifiers on %s objects are not supported" % self._ob.type)
        recs = _records(self._ob)
        if type in SINGLE and any(r["type"] == type for r in recs):
            return None  # Blender: "Only one modifier of this type is allowed" (a warning; new() gives None)
        puid = max([r["puid"] for r in recs] + [0]) + 1
        r = {"type": type, "name": _unique(recs, str(name)), "puid": puid, "props": {}}
        if type in ON_NEW:
            ON_NEW[type](self._ob, r)
        i = len(recs)
        while i > 0 and recs[i - 1].get("use_pin_to_last"):
            i -= 1
        recs.insert(i, r)
        _store(self._ob, recs)
        _set_active(self._ob, puid)
        return Modifier(self._ob, puid)

    def remove(self, modifier):
        recs = _records(self._ob)
        keep = [r for r in recs if r["puid"] != modifier._puid]
        if len(keep) == len(recs):
            raise ReferenceError("ObjectModifiers.remove(): modifier %r not in the stack" % modifier.name)
        _store(self._ob, keep)

    def clear(self):
        _store(self._ob, [])

    def move(self, from_index, to_index):
        recs = _records(self._ob)
        n = len(recs)
        if not (0 <= from_index < n and 0 <= to_index < n):
            raise IndexError("ObjectModifiers.move(): index out of range")
        r = recs.pop(from_index)
        recs.insert(to_index, r)
        _store(self._ob, recs)


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------


def _stub(t):
    def f(ob, me, mod):
        raise NotImplementedError("modifier type %s: not ported yet (lane %s)" % (t, _LANE.get(t, "?")))
    return f


TYPES_EVAL = {t: _stub(t) for t in _TYPES}
# Pointer properties to structs (for example ClothModifier.settings): (type, name) -> f(mod) -> struct.
STRUCTS = {}
# Types with eModifierTypeFlag_Single (one modifier of the type per object).
SINGLE = {"CLOTH", "COLLISION"}
# Blender ModifierTypeInfo.init_data side effects: type -> f(ob, record), called by modifiers.new before the
# record is stored (for example COLLISION makes Object.collision).
ON_NEW = {}


def _eval_armature(ob, me, mod):
    from . import _armature
    arm = mod.object
    if arm is None or arm.type != "ARMATURE":
        return me  # Blender: an ARMATURE modifier without an armature object does nothing
    if mod.use_deform_preserve_volume or mod.use_bone_envelopes or mod.use_multi_modifier or not mod.use_vertex_groups:
        raise NotImplementedError("ARMATURE modifier: only the vertex group deform (the defaults) is ported")
    if mod.vertex_group or mod.invert_vertex_group:
        raise NotImplementedError("ARMATURE modifier: vertex_group is not ported yet")
    co = _armature._n.mesh_deform(ob._s._d, arm._uid, ob._uid, me._d, _json.dumps(_armature.pose_json(arm)),
                                  _armature.Armature(ob._s, arm._uid).pose_position == "REST")
    me.vertices.foreach_set("co", co)
    return me


_QUAD = {"BEAUTY": "BEAUTY", "FIXED": "FIXED", "FIXED_ALTERNATE": "ALTERNATE", "SHORTEST_DIAGONAL": "SHORT_EDGE",
         "LONGEST_DIAGONAL": "LONG_EDGE"}
_NGON = {"BEAUTY": "BEAUTY", "CLIP": "EAR_CLIP"}


def _eval_triangulate(ob, me, mod):
    """MOD_triangulate: BM_mesh_triangulate on the faces with ``min_vertices`` or more corners. Without an
    operator, BM_mesh_triangulate kills the triangles that are equal to a face that exists
    (``faces_double``); ``bmesh.ops.triangulate`` keeps them in ``face_map_double``."""
    from ._bmesh import Edit, mesh as _bmesh_mod
    if mod.keep_custom_normals:
        raise NotImplementedError("TRIANGULATE modifier: keep_custom_normals is not ported yet")
    bm = Edit()
    bm.from_mesh(me)
    n = mod.min_vertices
    faces = [f for f in bm.faces if len(f.verts) >= n]
    r = _bmesh_mod.ops.triangulate(bm, faces=faces, quad_method=_QUAD[mod.quad_method],
                                   ngon_method=_NGON[mod.ngon_method])
    doubles = list(r.get("face_map_double", {}) or [])
    if doubles:
        _bmesh_mod.ops.delete(bm, geom=doubles, context="FACES_ONLY")
    bm.to_mesh(me)
    return me


_BEVEL_ARGS = ("width", "offset_type", "segments", "profile", "affect", "limit_method", "angle_limit",
               "use_clamp_overlap", "loop_slide", "mark_seam", "mark_sharp", "harden_normals", "material",
               "face_strength_mode", "miter_outer", "miter_inner", "spread", "vmesh_method", "profile_type",
               "vertex_group", "invert_vertex_group", "vertex_weight", "edge_weight")


def _eval_bevel(ob, me, mod):
    """MOD_bevel: the edge and vertex selection of ``modify_mesh`` and BM_mesh_bevel (the op ``_mod_bevel``,
    a port of MOD_bevel.cc and bmesh_bevel.cc). ``width_pct`` and ``width`` are one value (DNA ``value``)."""
    from ._bmesh import Edit, _native_op
    if mod.profile_type == "CUSTOM":
        raise NotImplementedError("BEVEL modifier: profile_type CUSTOM is not ported (no CurveProfile)")
    bm = Edit()
    bm.from_mesh(me)
    _native_op("_mod_bevel")(bm, **{k: getattr(mod, k) for k in _BEVEL_ARGS})
    bm.to_mesh(me)
    return me


TYPES_EVAL["ARMATURE"] = _eval_armature
TYPES_EVAL["TRIANGULATE"] = _eval_triangulate
TYPES_EVAL["BEVEL"] = _eval_bevel
from ._mod_msa import eval_decimate as _eval_decimate  # noqa: E402  (lane MS-A)
TYPES_EVAL["DECIMATE"] = _eval_decimate
# Lane MS-C rows (SOLIDIFY, SMOOTH, WEIGHTED_NORMAL, WIREFRAME, WELD).
TYPES_EVAL.update(_mod_msc.EVAL)
# Lane MS-B row (BOOLEAN, _mod_msb.py).
from ._mod_msb import eval_boolean as _eval_boolean, is_disabled as _mod_msb_is_disabled  # noqa: E402
TYPES_EVAL["BOOLEAN"] = _eval_boolean


# Blender ``ModifierTypeInfo.is_disabled``: type -> f(mod) -> bool. Lanes add their row. A disabled modifier is
# skipped by the stack, and ``modifier_apply`` gives "Error: Modifier is disabled, skipping apply".
IS_DISABLED = dict(_mod_msc.IS_DISABLED)
# Lane MS-B: _mod_msb.is_disabled has the signature (ob, mod).
IS_DISABLED["BOOLEAN"] = lambda mod: _mod_msb_is_disabled(mod._ob, mod)


def _disabled(mod):
    f = IS_DISABLED.get(mod.type)
    return f is not None and bool(f(mod))


def _run_row(ob, me, r):
    """One stack row (Blender ``mesh_calc_modifiers``): a disabled modifier is skipped, and a modifier that
    gives no mesh (the eval returns None, Blender ``modify_mesh`` returns nullptr) keeps the input mesh."""
    mod = Modifier(ob, r["puid"])
    if _disabled(mod):
        return me
    out = TYPES_EVAL[r["type"]](ob, me, mod)
    return me if out is None else out


def evaluate(ob, me, mode="VIEWPORT"):
    """Run the stack of ``ob`` on ``me`` (an evaluated copy: the shape key mix). ``mode``: VIEWPORT
    (``show_viewport``) or RENDER (``show_render``)."""
    flag = "show_viewport" if mode == "VIEWPORT" else "show_render"
    for r in _records(ob):
        if not r.get(flag, True):
            continue
        me = _run_row(ob, me, r)
    return me


def _to_mesh_stack(ob, me):
    return evaluate(ob, me)


# Object.to_mesh calls this hook in place of _hooks["to_mesh"] (the ARMATURE row does the deform).
_hooks["modifier_stack"] = _to_mesh_stack

# Lane MS-D rows (REMESH, SUBSURF, DATA_TRANSFER, CLOTH, COLLISION).
from ._mod_msd import eval_data_transfer as _eval_data_transfer, eval_remesh as _eval_remesh, eval_subsurf as _eval_subsurf  # noqa: E402,E501  (lane MS-D)
TYPES_EVAL["DATA_TRANSFER"] = _eval_data_transfer
IS_DISABLED["DATA_TRANSFER"] = lambda m: m.object is None or m.object.type != "MESH"
TYPES_EVAL["REMESH"] = _eval_remesh
TYPES_EVAL["SUBSURF"] = _eval_subsurf
from ._mod_msd_cloth import register as _register_cloth  # noqa: E402  (lane MS-D: CLOTH, COLLISION)
_register_cloth()


def has_stack(ob):
    return bool(_records(ob))


# ------------------------------------------------------------------------------------------------
# bpy.ops.object modifier operators
# ------------------------------------------------------------------------------------------------


def _target(object=None):
    ob = object if object is not None else context.active_object
    if ob is None:
        raise RuntimeError("Operator bpy.ops.object.modifier_*.poll() failed, context is incorrect (no active object)")
    return ob


def modifier_add(type, object=None):
    """``bpy.ops.object.modifier_add(type=...)`` on the active object (hcsmith: or ``object=``)."""
    ob = _target(object)
    ob.modifiers.new(_UI_NAMES.get(type, type.title()), type)
    return {"FINISHED"}


def modifier_remove(modifier, object=None, report=False):
    ob = _target(object)
    m = ob.modifiers.get(modifier)
    if m is None:
        raise RuntimeError("Modifier %r not found" % modifier)
    ob.modifiers.remove(m)
    return {"FINISHED"}


def modifier_move_to_index(modifier, index, object=None):
    """``bpy.ops.object.modifier_move_to_index``: Blender clamps the index into the stack."""
    ob = _target(object)
    i = ob.modifiers.find(modifier)
    if i < 0:
        raise RuntimeError("Modifier %r not found" % modifier)
    n = len(ob.modifiers)
    ob.modifiers.move(i, max(0, min(int(index), n - 1)))
    return {"FINISHED"}


def modifier_apply(modifier, object=None, report=False, merge_customdata=True, single_user=False,
                   all_keyframes=False, use_selected_objects=False):
    """``bpy.ops.object.modifier_apply`` (Blender ``modifier_apply_obdata``): evaluate only this modifier on
    the base mesh, write the result into the object mesh and remove the modifier. A disabled modifier
    (``show_viewport`` False) is not applied: CANCELLED. A non-deform modifier on a mesh with shape keys
    is an error, as in Blender."""
    ob = _target(object)
    m = ob.modifiers.get(modifier)
    if m is None:
        raise RuntimeError("Modifier %r not found" % modifier)
    if not m.show_viewport:
        return {"CANCELLED"}
    if _disabled(m):
        # Blender modifier_apply_obdata: RPT_ERROR, then bpy.ops raises RuntimeError.
        raise RuntimeError("Error: Modifier is disabled, skipping apply\n")
    me = ob.data
    keys = getattr(me, "shape_keys", None)
    if keys is not None and len(keys.key_blocks):
        if m.type not in DEFORM:
            raise RuntimeError("Modifier cannot be applied to a mesh with shape keys")
        raise NotImplementedError("modifier_apply: a deform modifier on a mesh with shape keys is not ported yet")
    mtype = m.type
    out = TYPES_EVAL[mtype](ob, me.copy(), m)
    if out is None:
        # Blender: the modifier gave no mesh (modify_mesh returned nullptr). The mesh does not change, the
        # modifier stays on the object, and the operator still returns FINISHED.
        return {"FINISHED"}
    # BKE_mesh_nomain_to_mesh: all data of the result (attributes and material slots too), the name stays.
    me._d.assign(out._d)
    me._lt = None
    # BKE_mesh_nomain_to_mesh takes the UV map names of the result, then mesh_remove_invalid_attribute_strings
    # and mesh_ensure_active_uv_map (an empty active name: the default name, else the first UV map).
    active, default = out._d.uv_map_names()
    if active is None:
        names = me._d.uv_names()
        active = default if default is not None else (names[0] if names else None)
    me._d.uv_map_names_set(active, default)
    ob.modifiers.remove(m)
    # modifier_apply_exec_ex: "Merge UVs" for Constructive and Nonconstructive types (not OnlyDeform;
    # no NonGeometrical type has a ported row yet).
    if merge_customdata and mtype not in DEFORM:
        me._d.merge_customdata_for_apply_modifier()
    return {"FINISHED"}


class _ObjectOps:
    """``hcsmith.ops.object``: the modifier operators of bpy.ops.object."""

    modifier_add = staticmethod(modifier_add)
    modifier_remove = staticmethod(modifier_remove)
    modifier_apply = staticmethod(modifier_apply)
    modifier_move_to_index = staticmethod(modifier_move_to_index)


ops._ns["object"] = _ObjectOps()
Object.modifiers = property(lambda ob: ObjectModifiers(ob))


# ------------------------------------------------------------------------------------------------
# Export with the modifiers applied
# ------------------------------------------------------------------------------------------------


class applied:
    """``with applied(scene, objects, keep_armature):`` the mesh objects with a stack get their evaluated
    mesh (the shape key mix, then the stack) during an export; the meshes come back after it.
    ``keep_armature``: the ARMATURE rows are not applied (glTF ``export_apply`` and FBX
    ``use_mesh_modifiers`` export the skin, as the Blender exporters do). OBJ and PLY apply all rows."""

    def __init__(self, scene, objects=None, keep_armature=True, mode="VIEWPORT"):
        self._s = scene
        self._obs = list(scene.objects) if objects is None else list(objects)
        self._keep = keep_armature
        self._mode = mode
        self._swapped = []

    def __enter__(self):
        flag = "show_viewport" if self._mode == "VIEWPORT" else "show_render"
        for ob in self._obs:
            if ob.type != "MESH" or ob.data is None:
                continue
            rows = [r for r in _records(ob) if r.get(flag, True) and not (self._keep and r["type"] == "ARMATURE")]
            if not rows:
                continue
            me = ob.data
            keys = getattr(me, "shape_keys", None)
            if keys is not None and len(keys.key_blocks):
                raise NotImplementedError("export with modifiers applied: %r has shape keys (not ported yet)" % ob.name)
            out = _shapekeys.evaluate_mesh(ob, me)
            for r in rows:
                out = _run_row(ob, out, r)
            ex = self._s._d.node_extras(ob._uid)
            self._swapped.append((ob, me, ex))
            self._s._d.set_node_mesh(ob._uid, out._d)
            # The applied rows leave the node extras for the export (a later load must not apply them again).
            e = _json.loads(ex)
            kept = [r for r in _records(ob) if r not in rows]
            if kept:
                e[_KEY] = kept
            else:
                e.pop(_KEY, None)
            e.pop("hcsmith_modifier_active", None)
            self._s._d.set_node_extras(ob._uid, _json.dumps(e))
        return self

    def __exit__(self, *exc):
        for ob, me, ex in reversed(self._swapped):
            self._s._d.set_node_mesh(ob._uid, me._d)
            self._s._d.set_node_extras(ob._uid, ex)
        self._swapped = []
        return False
