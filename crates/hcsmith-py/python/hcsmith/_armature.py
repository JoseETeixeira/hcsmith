"""Armatures, bones, poses and vertex groups (lane M5-B owns this file).

``Object.vertex_groups`` calls `object_vertex_groups`. ``bpy.data.armatures`` calls `armatures`.
Lane M5-B sets ``hcsmith._hooks`` ("object_type", "object_data", "objects_new") and adds
attributes (``Object.pose``, ``Object.parent_bone`` ...) with ``hcsmith.extend``. The native code is in
native_armature.rs and hcsmith-core armature/. Do not edit ``__init__.py`` for armatures.

Armature model: an armature object is a glTF node (``extras.hcsmith_armature``, or the armature
of the glTF importer rule). Bones are joint nodes; the pose is the joint node TRS. Edit bones write
the hcsmith model (``extras.hcsmith_bone``). Blender order and math come from the native side.
"""

import json as _json

import _hcsmith_native as _n

from . import Object, Scene, Mesh, extend, _hooks, _frame_handlers, math, context

_EULER = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
_MODES = _EULER + ("QUATERNION", "AXIS_ANGLE")
_INHERIT = ("FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE", "NONE_LEGACY")


def object_vertex_groups(ob):
    """``Object.vertex_groups``: the groups of the mesh data, or () for an object without a mesh."""
    me = ob.data
    if me is None or not hasattr(me, "_d") or not hasattr(me._d, "vertex_group_names"):
        return ()
    return VertexGroups(me)


def armatures(scene):
    """``bpy.data.armatures``: the armature datablocks of the scene (and the new ones)."""
    return ArmatureList(scene)


class VertexGroup:
    """``Object.vertex_groups`` item (the names and weights live on the mesh data)."""

    __slots__ = ("_me", "index")

    def __init__(self, me, index):
        self._me = me
        self.index = index

    @property
    def name(self):
        return self._me._d.vertex_group_names()[self.index]

    @name.setter
    def name(self, v):
        self._me._d.vertex_group_rename(self.index, str(v))

    def add(self, index, weight, type):
        self._me._d.vertex_group_add(self.index, [int(i) for i in index], float(weight), str(type))

    def remove(self, index):
        self._me._d.vertex_group_remove_verts(self.index, [int(i) for i in index])

    def weight(self, index):
        return self._me._d.vertex_group_weight(self.index, int(index))

    def __repr__(self):
        return "<VertexGroup %r>" % self.name


class VertexGroups:
    __slots__ = ("_me",)

    def __init__(self, me):
        self._me = me

    def __len__(self):
        return len(self._me._d.vertex_group_names())

    def __iter__(self):
        return iter(VertexGroup(self._me, i) for i in range(len(self)))

    def __getitem__(self, k):
        names = self._me._d.vertex_group_names()
        if isinstance(k, int):
            if k < 0:
                k += len(names)
            if not 0 <= k < len(names):
                raise IndexError(k)
            return VertexGroup(self._me, k)
        if k in names:
            return VertexGroup(self._me, names.index(k))
        raise KeyError(k)

    def get(self, k, default=None):
        names = self._me._d.vertex_group_names()
        return VertexGroup(self._me, names.index(k)) if k in names else default

    def keys(self):
        return list(self._me._d.vertex_group_names())

    def find(self, name):
        names = self._me._d.vertex_group_names()
        return names.index(name) if name in names else -1

    def new(self, name="Group"):
        i, _ = self._me._d.vertex_group_new(str(name))
        _vg_active(self._me)[0] = i  # BKE_object_defgroup_add_name: the new group is active
        return VertexGroup(self._me, i)

    def remove(self, group):
        a = _vg_active(self._me)
        self._me._d.vertex_group_remove(group.index)
        # BKE_object_defgroup_remove: the active index goes down when it is above the group.
        if a[0] >= group.index and a[0] > 0:
            a[0] -= 1
        if len(self) == 0:
            a[0] = -1

    def clear(self):
        """``vertex_groups.clear()``: remove all groups."""
        for i in reversed(range(len(self))):
            self._me._d.vertex_group_remove(i)
        _vg_active(self._me)[0] = -1

    @property
    def active_index(self):
        a = _vg_active(self._me)
        n = len(self)
        if a[0] is None or a[0] >= n:
            a[0] = n - 1
        return a[0]

    @active_index.setter
    def active_index(self, i):
        _vg_active(self._me)[0] = max(-1, min(int(i), len(self) - 1))

    @property
    def active(self):
        i = self.active_index
        return None if i < 0 else VertexGroup(self._me, i)

    @active.setter
    def active(self, g):
        self.active_index = g.index


_VG_ACTIVE = {}


def _vg_active(me):
    """The active group index of mesh data (``Object.vertex_groups.active_index``). None: the last
    group (the importer and ``new`` make the last group active)."""
    return _VG_ACTIVE.setdefault(_n.mesh_slot_key(me._d), [None])


# ------------------------------------------------------------------------------------------------
# Scene state and helpers
# ------------------------------------------------------------------------------------------------


def _st(scene):
    st = scene.__dict__.get("_m5b")
    if st is None:
        st = {"list": (None, []), "rot": {}, "pose_position": {}, "data": {}}
        scene.__dict__["_m5b"] = st
    return st


def _arm_uids(scene):
    """The armature object uids of the scene (None = the importer dummy root armature)."""
    st = _st(scene)
    key = tuple(scene._d.node_uids())
    if st["list"][0] != key:
        st["list"] = (key, list(_n.armature_list(scene._d)))
    return st["list"][1]


def _changed(scene):
    _st(scene)["list"] = (None, [])


def _mat4(flat):
    return math.Matrix([[flat[c * 4 + r] for c in range(4)] for r in range(4)])


def _mat3(flat):
    return math.Matrix([[flat[c * 3 + r] for c in range(3)] for r in range(3)])


def _flat4(m):
    m = m if isinstance(m, math.Matrix) else math.Matrix(m)
    m = m.to_4x4()
    return [m[r][c] for c in range(4) for r in range(4)]


def _v3(v):
    v = [float(x) for x in v]
    if len(v) != 3:
        raise ValueError("a 3D vector is necessary")
    return v


def _unique(names, want):
    """Blender name rule: ``Bone``, ``Bone.001`` ..."""
    if want not in names:
        return want
    base = want
    if len(want) > 4 and want[-4] == "." and want[-3:].isdigit():
        base = want[:-4]
    i = 1
    while "%s.%03d" % (base, i) in names:
        i += 1
    return "%s.%03d" % (base, i)


# ------------------------------------------------------------------------------------------------
# Armature datablock
# ------------------------------------------------------------------------------------------------


class Armature:
    """bpy.types.Armature (subset): ``edit_bones``, ``bones``, ``pose_position``.

    A new armature (``bpy.data.armatures.new``) keeps its edit bones until
    ``bpy.data.objects.new(name, armature)`` makes its object. ``edit_bones`` can be changed at any
    time (no edit mode); each change writes the rest (``ED_armature_from_edit``) and keeps the pose
    channel values.
    """

    def __init__(self, scene=None, uid=None, name="Armature", root=False):
        self._s = scene
        self._uid = uid
        self._root = root
        self._name = name
        self._pending = []
        self._eid = [0]

    def __eq__(self, other):
        if not isinstance(other, Armature):
            return False
        if self._s is None or other._s is None:
            return self is other
        return other._s is self._s and other._uid == self._uid and other._root == self._root

    def __hash__(self):
        return hash((id(self._s), self._uid)) if self._s is not None else id(self)

    def __repr__(self):
        return "<Armature %r>" % self.name

    @property
    def _linked(self):
        return self._s is not None and (self._uid is not None or self._root)

    def _read(self):
        return _json.loads(_n.armature_read(self._s._d, self._uid))

    def _is_hcsmith(self):
        if self._uid is None:
            return False
        return "hcsmith_armature" in _json.loads(self._s._d.node_extras(self._uid))

    @property
    def name(self):
        if not self._linked:
            return self._name
        if self._uid is not None:
            e = _json.loads(self._s._d.node_extras(self._uid)).get("hcsmith_armature")
            if isinstance(e, dict) and e.get("name"):
                return e["name"]
        return _st(self._s)["data"].get(self._uid, {}).get("name") or self._read()["name"]

    @name.setter
    def name(self, v):
        if not self._linked:
            self._name = str(v)
        elif self._is_hcsmith():
            ex = _json.loads(self._s._d.node_extras(self._uid))
            ex["hcsmith_armature"]["name"] = str(v)
            self._s._d.set_node_extras(self._uid, _json.dumps(ex))
        else:
            _st(self._s)["data"].setdefault(self._uid, {})["name"] = str(v)

    @property
    def edit_bones(self):
        return EditBones(self)

    @property
    def bones(self):
        return Bones(self)

    @property
    def pose_position(self):
        if not self._linked:
            return "POSE"
        return _st(self._s)["pose_position"].get(self._uid, "POSE")

    @pose_position.setter
    def pose_position(self, v):
        if v not in ("POSE", "REST"):
            raise TypeError("pose_position: '%s' not in ('POSE', 'REST')" % v)
        if self._linked:
            _st(self._s)["pose_position"][self._uid] = v

    @property
    def users(self):
        return 1 if self._linked else 0

    # ---- edit bone list (dicts with "ref"; parent is a ref)
    def _edit_list(self):
        if not self._linked:
            return self._pending
        a = self._read()
        bones = a["bones"]
        out = []
        for b in bones:
            out.append({
                "ref": ("n", b["node"]), "name": b["name"], "node": b["node"],
                "parent": ("n", bones[b["parent"]]["node"]) if b["parent"] is not None else None,
                "head": list(b["head"]), "tail": list(b["tail"]), "roll": b["roll"],
                "use_connect": b["use_connect"], "use_deform": b["use_deform"],
                "use_inherit_rotation": b["use_inherit_rotation"], "use_local_location": b["use_local_location"],
                "inherit_scale": b["inherit_scale"], "rotation_mode": b["rotation_mode"],
            })
        return out

    def _edit_commit(self, lst):
        """Write the edit bones (``ED_armature_from_edit``) and keep the channel values."""
        if not self._linked:
            self._pending = lst
            return
        if self._uid is None:
            raise RuntimeError("edit_bones: the glTF importer armature without a node cannot change; parent the joints to a node first")
        sd = self._s._d
        if not self._is_hcsmith():
            # The glTF armature becomes an hcsmith armature on the same nodes.
            ex = _json.loads(sd.node_extras(self._uid))
            ex["hcsmith_armature"] = {"name": self.name}
            pose = self._pose_by_node()
            sd.set_node_extras(self._uid, _json.dumps(ex))
        else:
            pose = self._pose_by_node()
        refs = [e["ref"] for e in lst]
        js, chans = [], []
        for e in lst:
            d = {k: e[k] for k in ("name", "head", "tail", "roll", "use_connect", "use_deform", "use_inherit_rotation",
                                    "use_local_location", "inherit_scale", "rotation_mode")}
            d["parent"] = refs.index(e["parent"]) if e["parent"] is not None else None
            d["node"] = e.get("node")
            js.append(d)
            chans.append(pose.get(e.get("node")) or _rest_channel(e["rotation_mode"]))
        uids, stale = _n.armature_write_edit(sd, self._uid, _json.dumps(js), _json.dumps(chans) if js else "")
        for e, u in zip(lst, uids):
            if e["ref"][0] == "e":
                self._eid_map()[e["ref"][1]] = u
            e["node"] = u
            e["ref"] = ("n", u)
        if stale:
            sd.remove_objects(stale)
        _n.skin_rebind(sd, self._uid)
        _changed(self._s)

    def _eid_map(self):
        return _st(self._s)["data"].setdefault(("eid", id(self)), {}) if self._s is not None else {}

    def _pose_by_node(self):
        """Channel JSON of each bone node uid (the current pose)."""
        try:
            a = self._read()
        except Exception:  # noqa: BLE001
            return {}
        p = _json.loads(_n.pose_read(self._s._d, self._uid))
        return {b["node"]: c for b, c in zip(a["bones"], p)}


def _rest_channel(mode):
    if mode in _EULER:
        rot = [mode, 0.0, 0.0, 0.0]
    elif mode == "AXIS_ANGLE":
        rot = ["AXIS_ANGLE", 0.0, 0.0, 1.0, 0.0]
    else:
        rot = ["QUATERNION", 1.0, 0.0, 0.0, 0.0]
    return {"location": [0.0, 0.0, 0.0], "rotation": rot, "scale": [1.0, 1.0, 1.0]}


class ArmatureList:
    """``bpy.data.armatures``: armatures of the scene objects, then the new datablocks."""

    __slots__ = ("_s",)
    _new = {}

    def __init__(self, scene):
        self._s = scene

    def _all(self):
        out = [Armature(self._s, u, root=u is None) for u in _arm_uids(self._s)]
        out += [a for a in ArmatureList._new.get(id(self._s), []) if not a._linked]
        return out

    def __len__(self):
        return len(self._all())

    def __iter__(self):
        return iter(self._all())

    def __getitem__(self, k):
        a = self._all()
        if isinstance(k, int):
            return a[k]
        for x in a:
            if x.name == k:
                return x
        raise KeyError(k)

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def keys(self):
        return [a.name for a in self._all()]

    def new(self, name):
        names = self.keys()
        a = Armature(None, None, _unique(names, str(name)))
        a._scene_hint = self._s
        ArmatureList._new.setdefault(id(self._s), []).append(a)
        return a

    def remove(self, armature, do_unlink=True):
        lst = ArmatureList._new.get(id(self._s), [])
        if armature in lst:
            lst.remove(armature)
            return
        if armature._linked and armature._uid is not None:
            self._s._d.remove_objects([armature._uid])
            _changed(self._s)


# ------------------------------------------------------------------------------------------------
# Edit bones
# ------------------------------------------------------------------------------------------------


class EditBones:
    """``Armature.edit_bones``."""

    __slots__ = ("_a",)

    def __init__(self, arm):
        self._a = arm

    def _list(self):
        return self._a._edit_list()

    def __len__(self):
        return len(self._list())

    def __iter__(self):
        return iter([EditBone(self._a, e["ref"]) for e in self._list()])

    def __getitem__(self, k):
        lst = self._list()
        if isinstance(k, int):
            return EditBone(self._a, lst[k]["ref"])
        for e in lst:
            if e["name"] == k:
                return EditBone(self._a, e["ref"])
        raise KeyError(k)

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def keys(self):
        return [e["name"] for e in self._list()]

    def find(self, name):
        k = self.keys()
        return k.index(name) if name in k else -1

    def new(self, name):
        """``edit_bones.new(name)``: head (0, 0, 0), tail (0, 0, 0) like Blender (set them before
        the bone is used: a zero length bone gets the short bone fix)."""
        lst = self._list()
        self._a._eid[0] += 1
        e = {"ref": ("e", self._a._eid[0]), "name": _unique([x["name"] for x in lst], str(name)), "node": None, "parent": None,
             "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.0, 0.0], "roll": 0.0, "use_connect": False, "use_deform": True,
             "use_inherit_rotation": True, "use_local_location": True, "inherit_scale": "FULL", "rotation_mode": "QUATERNION"}
        lst.append(e)
        self._a._edit_commit(lst)
        return EditBone(self._a, lst[-1]["ref"])

    def remove(self, bone):
        """``edit_bones.remove``: the children get the parent of the bone (``ED_armature_ebone_remove``)."""
        lst = self._list()
        i = bone._index(lst)
        e = lst.pop(i)
        for c in lst:
            if c["parent"] == e["ref"]:
                c["parent"] = e["parent"]
                c["use_connect"] = False
        self._a._edit_commit(lst)

    @property
    def active(self):
        return None


class EditBone:
    """bpy.types.EditBone (subset)."""

    __slots__ = ("_a", "_ref")

    def __init__(self, arm, ref):
        self._a = arm
        self._ref = ref

    def __eq__(self, other):
        return isinstance(other, EditBone) and other._a == self._a and other._resolved() == self._resolved()

    def __hash__(self):
        return hash(self._resolved())

    def __repr__(self):
        return "<EditBone %r>" % self.name

    def _resolved(self):
        r = self._ref
        if r[0] == "e":
            u = self._a._eid_map().get(r[1])
            if u is not None:
                return ("n", u)
        return r

    def _index(self, lst):
        r = self._resolved()
        for i, e in enumerate(lst):
            if e["ref"] == r:
                return i
        raise ReferenceError("EditBone: the bone was removed")

    def _get(self, k):
        lst = self._a._edit_list()
        return lst[self._index(lst)][k]

    def _set(self, fn):
        lst = self._a._edit_list()
        i = self._index(lst)
        fn(lst, i)
        self._a._edit_commit(lst)

    # Owner protocol for wrapped vectors (``eb.head.x = 1``).
    def _hcs_get(self, key):
        return list(self._get(key))

    def _hcs_set(self, key, v):
        if key in ("head", "tail"):
            setattr(self, key, v)

    @property
    def name(self):
        return self._get("name")

    @name.setter
    def name(self, v):
        def f(lst, i):
            lst[i]["name"] = _unique([e["name"] for j, e in enumerate(lst) if j != i], str(v))
        self._set(f)

    @property
    def head(self):
        return _n.math._wrapped("Vector", self, "head", self._get("head"), None)

    @head.setter
    def head(self, v):
        v = _v3(v)

        def f(lst, i):
            lst[i]["head"] = v
            _transform_update(lst, i)
        self._set(f)

    @property
    def tail(self):
        return _n.math._wrapped("Vector", self, "tail", self._get("tail"), None)

    @tail.setter
    def tail(self, v):
        v = _v3(v)

        def f(lst, i):
            lst[i]["tail"] = v
            _transform_update(lst, i)
        self._set(f)

    @property
    def roll(self):
        return self._get("roll")

    @roll.setter
    def roll(self, v):
        def f(lst, i):
            lst[i]["roll"] = float(v)
        self._set(f)

    @property
    def length(self):
        h, t = self._get("head"), self._get("tail")
        return math.Vector([t[k] - h[k] for k in range(3)]).length

    @length.setter
    def length(self, v):
        # rna_EditBone_length_set: tail = head + normalized(tail - head) * length.
        def f(lst, i):
            h, t = lst[i]["head"], lst[i]["tail"]
            d = math.Vector([t[k] - h[k] for k in range(3)])
            if d.length == 0.0:
                raise RuntimeError("EditBone.length: the bone has no direction")
            d = d.normalized() * float(v)
            lst[i]["tail"] = [h[k] + d[k] for k in range(3)]
            _transform_update(lst, i)
        self._set(f)

    @property
    def parent(self):
        p = self._get("parent")
        return None if p is None else EditBone(self._a, p)

    @parent.setter
    def parent(self, pb):
        def f(lst, i):
            if pb is None:
                lst[i]["parent"] = None
                return
            j = pb._index(lst)
            # A bone cannot be its own ancestor.
            k = j
            while k is not None:
                if k == i:
                    raise ValueError("EditBone.parent: a bone cannot be its own ancestor")
                pr = lst[k]["parent"]
                k = next((n for n, e in enumerate(lst) if e["ref"] == pr), None) if pr is not None else None
            lst[i]["parent"] = lst[j]["ref"]
            _connected_check(lst, i)
        self._set(f)

    @property
    def children(self):
        lst = self._a._edit_list()
        r = lst[self._index(lst)]["ref"]
        return [EditBone(self._a, e["ref"]) for e in lst if e["parent"] == r]

    def _flag(name):  # noqa: N805
        def g(self):
            return self._get(name)

        def s(self, v):
            def f(lst, i):
                lst[i][name] = bool(v)
                if name == "use_connect":
                    _connected_check(lst, i)
            self._set(f)
        return property(g, s)

    use_connect = _flag("use_connect")
    use_deform = _flag("use_deform")
    use_inherit_rotation = _flag("use_inherit_rotation")
    use_local_location = _flag("use_local_location")
    del _flag

    @property
    def inherit_scale(self):
        return self._get("inherit_scale")

    @inherit_scale.setter
    def inherit_scale(self, v):
        if v not in _INHERIT:
            raise TypeError("inherit_scale: '%s' not in %s" % (v, _INHERIT))

        def f(lst, i):
            lst[i]["inherit_scale"] = v
        self._set(f)

    @property
    def matrix(self):
        e = self._get_all()
        return _mat4(_n.ebone_matrix(e["head"], e["tail"], e["roll"]))

    @matrix.setter
    def matrix(self, m):
        flat = _flat4(m)

        def f(lst, i):
            h, t, r = _n.ebone_from_matrix(lst[i]["head"], lst[i]["tail"], flat)
            lst[i]["head"], lst[i]["tail"], lst[i]["roll"] = list(h), list(t), r
            _transform_update(lst, i)
        self._set(f)

    def _get_all(self):
        lst = self._a._edit_list()
        return lst[self._index(lst)]

    def align_roll(self, vector):
        e = self._get_all()

        def f(lst, i):
            lst[i]["roll"] = _n.ebone_align_roll(e["head"], e["tail"], _v3(vector))
        self._set(f)


def _transform_update(lst, i):
    """``rna_Armature_editbone_transform_update``: a connected bone moves the parent tail, and
    connected children follow the tail."""
    e = lst[i]
    if e["parent"] is not None and e["use_connect"]:
        for p in lst:
            if p["ref"] == e["parent"]:
                p["tail"] = list(e["head"])
    for c in lst:
        if c["parent"] == e["ref"] and c["use_connect"]:
            c["head"] = list(e["tail"])


def _connected_check(lst, i):
    """``rna_EditBone_connected_check``: a connected bone goes to the parent tail."""
    e = lst[i]
    if e["parent"] is not None and e["use_connect"]:
        for p in lst:
            if p["ref"] == e["parent"]:
                e["head"] = list(p["tail"])


# ------------------------------------------------------------------------------------------------
# Bones (rest)
# ------------------------------------------------------------------------------------------------


class Bones:
    """``Armature.bones`` (Blender order: depth first)."""

    __slots__ = ("_a",)

    def __init__(self, arm):
        self._a = arm

    def _data(self):
        if not self._a._linked:
            return []
        return self._a._read()["bones"]

    def __len__(self):
        return len(self._data())

    def __iter__(self):
        d = self._data()
        return iter([Bone(self._a, d, i) for i in range(len(d))])

    def __getitem__(self, k):
        d = self._data()
        if isinstance(k, int):
            if k < 0:
                k += len(d)
            if not 0 <= k < len(d):
                raise IndexError(k)
            return Bone(self._a, d, k)
        for i, b in enumerate(d):
            if b["name"] == k:
                return Bone(self._a, d, i)
        raise KeyError(k)

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def keys(self):
        return [b["name"] for b in self._data()]

    def find(self, name):
        k = self.keys()
        return k.index(name) if name in k else -1


class Bone:
    """bpy.types.Bone (read only): the rest bone."""

    __slots__ = ("_a", "_d", "_i")

    def __init__(self, arm, data, i):
        self._a = arm
        self._d = data
        self._i = i

    def __eq__(self, other):
        return isinstance(other, Bone) and other._a == self._a and other.name == self.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return "<Bone %r>" % self.name

    @property
    def _b(self):
        return self._d[self._i]

    name = property(lambda self: self._b["name"])
    length = property(lambda self: self._b["length"])
    use_connect = property(lambda self: self._b["use_connect"])
    use_deform = property(lambda self: self._b["use_deform"])
    use_inherit_rotation = property(lambda self: self._b["use_inherit_rotation"])
    use_local_location = property(lambda self: self._b["use_local_location"])
    inherit_scale = property(lambda self: self._b["inherit_scale"])
    head_local = property(lambda self: math.Vector(self._b["head"]))
    tail_local = property(lambda self: math.Vector(self._b["tail"]))
    head = property(lambda self: math.Vector(self._b["head_rel"]))
    tail = property(lambda self: math.Vector(self._b["tail_rel"]))
    matrix_local = property(lambda self: _mat4(self._b["matrix_local"]))
    matrix = property(lambda self: _mat3(self._b["bone_mat"]))

    @property
    def parent(self):
        p = self._b["parent"]
        return None if p is None else Bone(self._a, self._d, p)

    @property
    def children(self):
        return [Bone(self._a, self._d, i) for i, b in enumerate(self._d) if b["parent"] == self._i]

    @property
    def children_recursive(self):
        out, todo = [], self.children
        while todo:
            b = todo.pop(0)
            out.append(b)
            todo = b.children + todo
        return out


# ------------------------------------------------------------------------------------------------
# Pose
# ------------------------------------------------------------------------------------------------


def _quat_of(rot):
    mode = rot[0]
    v = rot[1:]
    if mode == "QUATERNION":
        return math.Quaternion(v)
    if mode == "AXIS_ANGLE":
        return math.Quaternion(v[1:4], v[0])
    return math.Euler(v, mode).to_quaternion()


class Pose:
    """``Object.pose``: ``bones``."""

    __slots__ = ("_ob",)

    def __init__(self, ob):
        self._ob = ob

    @property
    def bones(self):
        return PoseBones(self._ob)


class PoseBones:
    __slots__ = ("_ob",)

    def __init__(self, ob):
        self._ob = ob

    def _names(self):
        return [b["name"] for b in _arm_json(self._ob)["bones"]]

    def __len__(self):
        return len(self._names())

    def __iter__(self):
        return iter([PoseBone(self._ob, i) for i in range(len(self))])

    def __getitem__(self, k):
        n = self._names()
        if isinstance(k, int):
            if k < 0:
                k += len(n)
            if not 0 <= k < len(n):
                raise IndexError(k)
            return PoseBone(self._ob, k)
        if k in n:
            return PoseBone(self._ob, n.index(k))
        raise KeyError(k)

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def keys(self):
        return self._names()


def _arm_json(ob):
    return _json.loads(_n.armature_read(ob._s._d, ob._uid))


def _rot_state(ob, name, default_mode):
    st = _st(ob._s)["rot"]
    k = (ob._uid, name)
    r = st.get(k)
    if r is None:
        r = {"mode": default_mode, "euler": None, "axis_angle": None}
        st[k] = r
    return r


def pose_json(ob):
    """The pose of armature object ``ob`` as channel JSON, with the rotation modes and the Euler or
    axis angle values of the Python state (the node TRS has only a quaternion)."""
    a = _arm_json(ob)
    p = _json.loads(_n.pose_read(ob._s._d, ob._uid))
    for b, c in zip(a["bones"], p):
        r = _rot_state(ob, b["name"], b["rotation_mode"])
        q = _quat_of(c["rotation"])
        c["rotation"] = _rotation_values(r, q)
    return p


def _rotation_values(r, q):
    mode = r["mode"]
    if mode == "QUATERNION":
        return ["QUATERNION"] + list(q)
    if mode == "AXIS_ANGLE":
        aa = r["axis_angle"]
        if aa is not None and _quat_of(["AXIS_ANGLE"] + aa).rotation_difference(q).angle < 1e-6:
            return ["AXIS_ANGLE"] + list(aa)
        axis, angle = q.to_axis_angle()
        return ["AXIS_ANGLE", angle] + list(axis)
    e = r["euler"]
    if e is not None and _quat_of([mode] + e).rotation_difference(q).angle < 1e-6:
        return [mode] + list(e)
    if e is not None:
        return [mode] + list(q.to_euler(mode, math.Euler(e, mode)))
    return [mode] + list(q.to_euler(mode))


class PoseBone:
    """bpy.types.PoseBone (subset): channel values, ``matrix_basis``, ``matrix``, head and tail."""

    __slots__ = ("_ob", "_i")

    def __init__(self, ob, i):
        self._ob = ob
        self._i = i

    def __eq__(self, other):
        return isinstance(other, PoseBone) and other._ob == self._ob and other._i == self._i

    def __hash__(self):
        return hash((self._ob._uid, self._i))

    def __repr__(self):
        return "<PoseBone %r>" % self.name

    def _bone(self):
        return _arm_json(self._ob)["bones"][self._i]

    def _state(self):
        b = self._bone()
        return _rot_state(self._ob, b["name"], b["rotation_mode"])

    def _channel(self):
        return pose_json(self._ob)[self._i]

    def _write(self, ch):
        _n.pose_set_bone(self._ob._s._d, self._ob._uid, self._i, _json.dumps(ch))

    @property
    def name(self):
        return self._bone()["name"]

    @property
    def bone(self):
        return Bones(Armature(self._ob._s, self._ob._uid))[self._i]

    @property
    def parent(self):
        p = self._bone()["parent"]
        return None if p is None else PoseBone(self._ob, p)

    @property
    def children(self):
        return [PoseBone(self._ob, i) for i, b in enumerate(_arm_json(self._ob)["bones"]) if b["parent"] == self._i]

    @property
    def length(self):
        return self._bone()["length"]

    # Owner protocol for wrapped values.
    def _hcs_get(self, key):
        c = self._channel()
        if key in ("location", "scale"):
            return list(c[key])
        if key == "matrix_basis":
            return _n.channel_matrix(_json.dumps(c), self._bone()["use_connect"])
        if key == "matrix":
            return self._matrix_flat()
        r = c["rotation"]
        q = _quat_of(r)
        st = self._state()
        if key == "rotation_quaternion":
            return list(q) if st["mode"] == "QUATERNION" else list(st.get("quat") or [1.0, 0.0, 0.0, 0.0])
        if key == "rotation_euler":
            if st["mode"] in _EULER:
                return list(r[1:4])
            return list(st["euler"] or [0.0, 0.0, 0.0])
        if key == "rotation_axis_angle":
            if st["mode"] == "AXIS_ANGLE":
                return list(r[1:5])
            return list(st["axis_angle"] or [0.0, 0.0, 1.0, 0.0])
        raise KeyError(key)

    def _hcs_set(self, key, v):
        v = [float(x) for x in v]
        if key == "matrix_basis":
            self.matrix_basis = _mat4(v)
            return
        if key == "matrix":
            self.matrix = _mat4(v)
            return
        c = self._channel()
        st = self._state()
        if key in ("location", "scale"):
            c[key] = v[:3]
        elif key == "rotation_quaternion":
            st["quat"] = v[:4]
            if st["mode"] != "QUATERNION":
                return
            c["rotation"] = ["QUATERNION"] + v[:4]
        elif key == "rotation_euler":
            st["euler"] = v[:3]
            if st["mode"] not in _EULER:
                return
            c["rotation"] = [st["mode"]] + v[:3]
        elif key == "rotation_axis_angle":
            st["axis_angle"] = v[:4]
            if st["mode"] != "AXIS_ANGLE":
                return
            c["rotation"] = ["AXIS_ANGLE"] + v[:4]
        self._write(c)

    location = property(lambda self: _n.math._wrapped("Vector", self, "location", self._hcs_get("location"), None),
                        lambda self, v: self._hcs_set("location", v))
    scale = property(lambda self: _n.math._wrapped("Vector", self, "scale", self._hcs_get("scale"), None),
                     lambda self, v: self._hcs_set("scale", v))
    rotation_quaternion = property(lambda self: _n.math._wrapped("Quaternion", self, "rotation_quaternion", self._hcs_get("rotation_quaternion"), None),
                                   lambda self, v: self._hcs_set("rotation_quaternion", v))
    rotation_axis_angle = property(lambda self: self._hcs_get("rotation_axis_angle"),
                                   lambda self, v: self._hcs_set("rotation_axis_angle", v))

    @property
    def rotation_euler(self):
        m = self._state()["mode"]
        return _n.math._wrapped("Euler", self, "rotation_euler", self._hcs_get("rotation_euler"), m if m in _EULER else "XYZ")

    @rotation_euler.setter
    def rotation_euler(self, v):
        self._hcs_set("rotation_euler", v)

    @property
    def rotation_mode(self):
        return self._state()["mode"]

    @rotation_mode.setter
    def rotation_mode(self, mode):
        """``BKE_rotMode_change_values``: the new mode gets the current rotation."""
        if mode not in _MODES:
            raise TypeError("rotation_mode: '%s' not in %s" % (mode, _MODES))
        c = self._channel()
        q = _quat_of(c["rotation"])
        st = self._state()
        if st["mode"] == "QUATERNION":
            st["quat"] = list(q)  # pchan->quat stays when the mode changes
        if mode in _EULER:
            st["euler"] = list(q.to_euler(mode))
        elif mode == "AXIS_ANGLE":
            axis, angle = q.to_axis_angle()
            st["axis_angle"] = [angle] + list(axis)
        st["mode"] = mode

    @property
    def matrix_basis(self):
        return _n.math._wrapped("Matrix", self, "matrix_basis", self._hcs_get("matrix_basis"), None)

    @matrix_basis.setter
    def matrix_basis(self, m):
        c = self._channel()
        ch = _json.loads(_n.channel_from_matrix(_json.dumps(c), _flat4(m)))
        self._apply_channel(ch)

    def _apply_channel(self, ch):
        st = self._state()
        r = ch["rotation"]
        if r[0] in _EULER:
            st["euler"] = list(r[1:4])
        elif r[0] == "AXIS_ANGLE":
            st["axis_angle"] = list(r[1:5])
        self._write(ch)

    def _matrix_flat(self):
        rest = Armature(self._ob._s, self._ob._uid).pose_position == "REST"
        return _n.pose_matrices(self._ob._s._d, self._ob._uid, _json.dumps(pose_json(self._ob)), rest)[self._i]

    @property
    def matrix(self):
        return _n.math._wrapped("Matrix", self, "matrix", self._matrix_flat(), None)

    @matrix.setter
    def matrix(self, m):
        ch = _json.loads(_n.pose_matrix_to_channel(self._ob._s._d, self._ob._uid, _json.dumps(pose_json(self._ob)), self._i, _flat4(m)))
        self._apply_channel(ch)

    @property
    def head(self):
        m = self._matrix_flat()
        return math.Vector(m[12:15])

    @property
    def tail(self):
        m = self._matrix_flat()
        n = self.length
        return math.Vector([m[12 + j] + m[4 + j] * n for j in range(3)])


# ------------------------------------------------------------------------------------------------
# Object hooks and attributes
# ------------------------------------------------------------------------------------------------


def _object_type(ob, native_type):
    if native_type != "MESH" and ob._uid in _arm_uids(ob._s):
        return "ARMATURE"
    return None


def _object_data(ob):
    if ob._uid in _arm_uids(ob._s):
        return Armature(ob._s, ob._uid)
    return None


def _objects_new(scene, name, data):
    if not isinstance(data, Armature):
        raise TypeError("objects.new: data of type %s is not supported" % type(data).__name__)
    if data._linked:
        raise RuntimeError("objects.new: the armature has an object (one object for each armature)")
    sd = scene._d
    uid = sd.new_object(str(name), None)
    scene._unlinked.add(uid)
    scene._rot(uid)["mode"] = "XYZ"
    sd.set_node_extras(uid, _json.dumps({"hcsmith_armature": {"name": data._name}}))
    pending = data._pending
    data._s, data._uid, data._pending = scene, uid, []
    if pending:
        data._edit_commit(pending)
    _changed(scene)
    return Object(scene, uid)


def _pose(ob):
    if ob.type != "ARMATURE":
        return None
    return Pose(ob)


def find_armature(ob):
    """``Object.find_armature()``: the armature that deforms the object (a glTF skin, or the
    parent armature object when the mesh has vertex groups), or None."""
    if ob.type != "MESH":
        return None
    sd = ob._s._d
    try:
        a = _json.loads(_n.armature_read(sd, ob._uid))
        if a["node"] is not None:
            return Object(ob._s, a["node"])
        return None
    except Exception:  # noqa: BLE001
        pass
    p = ob.parent
    if p is not None and p.type == "ARMATURE" and len(object_vertex_groups(ob)) > 0:
        return p
    return None


def evaluated_mesh(ob, me=None):
    """The mesh of ``ob`` deformed by its armature in the current pose (``evaluated_get(dg).to_mesh()``),
    or None when no armature deforms it. ``me``: an evaluated copy to deform in place (Object.to_mesh
    gives the shape key mix, Blender order); without it, a copy of ``ob.data``."""
    arm = find_armature(ob)
    if arm is None:
        return None
    src = ob.data if me is None else me
    rest = Armature(ob._s, arm._uid).pose_position == "REST"
    co = _n.mesh_deform(ob._s._d, arm._uid, ob._uid, src._d, _json.dumps(pose_json(arm)), rest)
    out = src.copy() if me is None else me
    out.vertices.foreach_set("co", co)
    return out


extend(Object, "pose", _pose)
extend(Object, "find_armature", lambda ob: (lambda: find_armature(ob)))
_hooks["object_type"] = _object_type
_hooks["object_data"] = _object_data
_hooks["objects_new"] = _objects_new
if "to_mesh" in _hooks:
    _hooks["to_mesh"] = evaluated_mesh


# ------------------------------------------------------------------------------------------------
# Operators (bpy.ops.object.vertex_group_*, bpy.ops.pose.armature_apply)
# ------------------------------------------------------------------------------------------------


def _deform_subset(ob):
    """``BKE_object_defgroup_validmap_get``: groups with the name of a deform bone of the armature
    that deforms ``ob``."""
    names = object_vertex_groups(ob).keys() if len(object_vertex_groups(ob)) else []
    arm = find_armature(ob)
    if arm is None:
        return None
    deform = {b["name"] for b in _arm_json(arm)["bones"] if b["use_deform"]}
    return [n in deform for n in names]


def _subset(ob, mode):
    vg = object_vertex_groups(ob)
    n = len(vg)
    if mode == "ALL":
        return [True] * n
    if mode == "ACTIVE":
        a = vg.active_index
        return [i == a for i in range(n)]
    if mode in ("BONE_DEFORM", "OTHER_DEFORM"):
        v = _deform_subset(ob) or [False] * n
        return v if mode == "BONE_DEFORM" else [not x for x in v]
    raise TypeError("group_select_mode: '%s' not in ('ALL', 'ACTIVE', 'BONE_DEFORM', 'OTHER_DEFORM')" % mode)


class _OpsObject:
    @staticmethod
    def vertex_group_limit_total(ob=None, group_select_mode="ALL", limit=4):
        """``object.vertex_group_limit_total``: keep the ``limit`` largest weights of each vertex.
        Returns the number of removed weights."""
        ob = ob or context.active_object
        if not 1 <= int(limit) <= 32:
            raise ValueError("limit: 1 .. 32")
        return _n.vgroup_limit_total(ob.data._d, _subset(ob, group_select_mode), int(limit))

    @staticmethod
    def vertex_group_normalize_all(ob=None, group_select_mode="ALL", lock_active=True):
        """``object.vertex_group_normalize_all``. Like Blender, the operator uses BONE_DEFORM when an
        armature deforms the object and a group is a deform bone group, else ALL."""
        ob = ob or context.active_object
        vg = object_vertex_groups(ob)
        if len(vg) == 0:
            raise RuntimeError("No vertex groups to operate on")
        d = _deform_subset(ob)
        subset = d if d is not None and any(d) else [True] * len(vg)
        a = vg.active_index
        ok = _n.vgroup_normalize_all(ob.data._d, subset, bool(lock_active), a if a >= 0 else None)
        if not ok:
            raise RuntimeError("All groups are locked")
        return ok


class _OpsPose:
    @staticmethod
    def armature_apply(ob=None, selected=False):
        """``pose.armature_apply``: the current pose becomes the rest pose; the channels go to
        the identity. A glTF armature becomes an hcsmith armature, and its skins get new inverse
        bind matrices (like the export of Blender after the operator)."""
        ob = ob or context.active_object
        if ob is None or ob.type != "ARMATURE":
            raise RuntimeError("armature_apply: the object is not an armature")
        if selected:
            raise NotImplementedError("armature_apply: selected=True is not supported")
        a = Armature(ob._s, ob._uid)
        edit = _json.loads(_n.armature_apply_edit(ob._s._d, ob._uid, _json.dumps(pose_json(ob))))
        lst = []
        for e in edit:
            d = dict(e)
            d["ref"] = ("n", e["node"])
            d["parent"] = ("n", edit[e["parent"]]["node"]) if e["parent"] is not None else None
            lst.append(d)
        # Reset the channels, then write the new rest.
        for e in lst:
            st = _st(ob._s)["rot"].get((ob._uid, e["name"]))
            if st is not None:
                # applyarmature_transfer_properties: all rotation values go to the identity.
                st["euler"] = [0.0, 0.0, 0.0]
                st["axis_angle"] = [0.0, 0.0, 1.0, 0.0]
                st["quat"] = None
        for k in range(len(lst)):
            _n.pose_set_bone(ob._s._d, ob._uid, k, _json.dumps(_rest_channel("QUATERNION")))
        a._edit_commit(lst)


class _ArmatureOps:
    object = _OpsObject()
    pose = _OpsPose()


armature_ops = _ArmatureOps()


# ------------------------------------------------------------------------------------------------
# Frame handler: after the actions (lane M5-C) write the joint node TRS, the pose follows the node
# TRS. The handler only clears the caches that depend on the frame.
# ------------------------------------------------------------------------------------------------


def _frame_pose(scene, frame):
    st = scene.__dict__.get("_m5b")
    if st is None:
        return
    # The Euler and axis angle values of the Python state stay valid only while their quaternion
    # is the node quaternion (pose_json examines that); nothing else to do.


_frame_handlers.append(_frame_pose)


# Public names on the hcsmith package (set from here, so that __init__.py does not change).
import sys as _sys  # noqa: E402

_pkg = _sys.modules[__name__.rsplit(".", 1)[0]]
for _k, _v in (("armature_ops", armature_ops), ("Armature", Armature), ("EditBone", EditBone), ("Bone", Bone), ("PoseBone", PoseBone)):
    setattr(_pkg, _k, _v)
del _k, _v
