"""Actions, F-curves, animation data and the frame handler (lane M5-C owns this file).

The Blender 5.2 layered action API (``bpy.types.Action``, ``ActionSlot``, ``ActionLayer``,
``ActionKeyframeStrip``, ``ActionChannelbag``, ``FCurve``, ``Keyframe``, ``AnimData``) on the
native ``ActionData`` (native_action.rs, hcsmith-core action/). F-curve evaluation, key insert and
handle calculation are float32 ports of blenkernel ``fcurve.cc`` and animrig.

- ``hcsmith.data.actions``: ``new``, ``remove``, ``get``, ``[]``, ``len``, iteration.
- ``Object.animation_data``, ``Object.animation_data_create()``, ``animation_data_clear()``,
  ``Object.keyframe_insert(data_path, index=-1, frame=None, group="")``, ``keyframe_delete``.
- ``Scene.frame_set``: evaluates the action of each object (its slot) and writes the values, before
  the pose handler of lane M5-B (``hcsmith._frame_handlers``). A ``frame_set`` right after ``hcsmith.load``
  poses the armature with the first glTF animation, as after ``import_scene.gltf``.
- ``action_get_channelbag_for_slot(action, slot)`` and ``action_ensure_channelbag_for_slot`` like
  ``bpy_extras.anim_utils``.

Like Blender 5.2, ``Action.fcurves`` does not exist: use the channel bag of a slot.
"""

import functools as _functools

import _hcsmith_native as _n

from . import Object, extend, id_sorted, _frame_handlers

_IPO = ("CONSTANT", "LINEAR", "BEZIER", "BACK", "BOUNCE", "CIRC", "CUBIC", "ELASTIC", "EXPO", "QUAD", "QUART",
        "QUINT", "SINE")
_EASING = ("AUTO", "EASE_IN", "EASE_OUT", "EASE_IN_OUT")
_HANDLE = ("FREE", "AUTO", "VECTOR", "ALIGNED", "AUTO_CLAMPED")
_KEYTYPE = ("KEYFRAME", "EXTREME", "BREAKDOWN", "JITTER", "MOVING_HOLD", "GENERATED")
_ENUMS = {"interpolation": _IPO, "easing": _EASING, "handle_left_type": _HANDLE, "handle_right_type": _HANDLE,
          "type": _KEYTYPE}
_ID_PREFIX = {"OBJECT": "OB", "KEY": "KE", "ARMATURE": "AR", "MESH": "ME", "MATERIAL": "MA", "CAMERA": "CA",
              "LIGHT": "LA", "SCENE": "SC", "WORLD": "WO", "NODETREE": "NT", "UNSPECIFIED": "XX"}


def _enum_error(what, v, names):
    return TypeError("%s: enum \"%s\" not found in (%s)" % (what, v, ", ".join("'%s'" % n for n in names)))


# ------------------------------------------------------------------------------------------------
# bpy.data.actions
# ------------------------------------------------------------------------------------------------


def _registry(scene):
    reg = scene.__dict__.get("_hcs_actions")
    if reg is None:
        reg = []
        scene.__dict__["_hcs_actions"] = reg
    return reg


def _unique_name(reg, name):
    names = {a.name for a in reg}
    if name not in names:
        return name
    base = name
    k = 1
    while True:
        cand = "%s.%03d" % (base, k)
        if cand not in names:
            return cand
        k += 1


class BlendDataActions:
    """``bpy.data.actions`` of one scene."""

    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    def new(self, name):
        reg = _registry(self._s)
        a = Action(_n.ActionData(_unique_name(reg, str(name))), self._s)
        reg.append(a)
        return a

    def remove(self, action, do_unlink=True, do_id_user=True, do_ui_user=True):
        reg = _registry(self._s)
        for i, a in enumerate(reg):
            if a is action or a == action:
                del reg[i]
                if do_unlink:
                    for ad in _animdata_map(self._s).values():
                        if ad._action == a:
                            ad.action = None
                        for t in ad.nla_tracks:
                            t.strips[:] = [st for st in t.strips if st.action != a]
                return
        raise ReferenceError("action %r is not in bpy.data.actions" % getattr(action, "name", action))

    def get(self, key, default=None):
        for a in _registry(self._s):
            if a.name == key:
                return a
        return default

    def __getitem__(self, key):
        if isinstance(key, int):
            lst = self._sorted()
            return lst[key]
        a = self.get(key)
        if a is None:
            raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % key)
        return a

    def __contains__(self, key):
        if isinstance(key, Action):
            return any(a == key for a in _registry(self._s))
        return self.get(key) is not None

    def _sorted(self):
        return id_sorted(_registry(self._s))

    def __iter__(self):
        return iter(self._sorted())

    def __len__(self):
        return len(_registry(self._s))

    def keys(self):
        return [a.name for a in self._sorted()]

    def values(self):
        return self._sorted()

    def items(self):
        return [(a.name, a) for a in self._sorted()]

    def load_sidecar(self, path):
        """hcsmith: add all actions of an M3 sidecar (``.glb`` or ``.hcs.json``) and return them."""
        out = []
        reg = _registry(self._s)
        for d in _n.sidecar_actions(str(path)):
            d.name = _unique_name(reg, d.name)
            a = Action(d, self._s)
            reg.append(a)
            out.append(a)
        return out


def actions(scene):
    """``bpy.data.actions`` (called by ``hcsmith.data.actions``)."""
    _ensure_gltf(scene)
    return BlendDataActions(scene)


def _scene_fps(scene):
    r = getattr(scene, "render", None)
    # The importer and exporter use render.fps * render.fps_base.
    return float(r.fps) * float(r.fps_base) if r is not None else 24.0


def _ensure_gltf(scene, used=True):
    """The glTF animations of the load become actions, like ``import_scene.gltf``: one action for each
    animation (named by its track name), stashed on an NLA track of each animated object, the first
    animation active (``restore_first_anim``).

    The conversion occurs one time, at the first ``Scene.frame_set``, the first use of actions or
    animation data, or the animation render. Thus all these see the actions of the load. The importer
    uses the scene fps: in Blender a script sets ``render.fps`` before the import, in hcsmith after
    ``hcsmith.load``, and the conversion uses the fps of that time.

    ``used=False`` (the frame handler): the script did not get the actions, so a save keeps the glTF
    animations of the file as they are (``flush_scene``)."""
    if used:
        scene.__dict__["_hcs_gltf_used"] = True
    if scene.__dict__.get("_hcs_gltf_done"):
        return
    scene.__dict__["_hcs_gltf_done"] = True
    imps = _n.gltf_actions(scene._d, _scene_fps(scene))
    if not imps:
        return
    reg = _registry(scene)
    # The importer makes the animations in reverse order (the first one ends on top of the NLA).
    for d, track, slots in reversed(imps):
        d.name = _unique_name(reg, track)
        act = Action(d, scene)
        reg.append(act)
        for uid, _is_arm, h in slots:
            if uid is None:
                # The importer armature of a dummy root (the joints are scene roots): no glTF node.
                ad = scene.__dict__.get("_hcs_dummy_ad")
                if ad is None:
                    name = next((r[1][2:] for r in d.slots() if r[0] == h), "Armature")
                    ad = AnimData(_DummyArmature(scene, name))
                    scene.__dict__["_hcs_dummy_ad"] = ad
            else:
                ad = _animation_data_create(Object(scene, uid))
            ad.nla_tracks._stash(track, act, h)
    first = imps[0][1]
    for _uid, ad in _all_animdata(scene):
        for t in ad.nla_tracks:
            if t.name == first and t.strips:
                ad.action = t.strips[0].action
                ad.action_slot = ActionSlot(t.strips[0].action, t.strips[0].action_slot_handle)
                break
        else:
            if ad.action is not None:
                ad.action_slot = None
            ad.action = None


class _DummyArmature:
    """The armature object that ``import_scene.gltf`` makes from its dummy root. It has no glTF
    node (hcsmith keeps the joints as scene roots); its actions export to the joints."""

    def __init__(self, scene, name):
        self._s = scene
        self._uid = None
        self.name = name


def _all_animdata(scene):
    """(uid, AnimData) of the objects, then (None, AnimData) of the dummy root armature."""
    out = list(_animdata_map(scene).items())
    ad = scene.__dict__.get("_hcs_dummy_ad")
    if ad is not None:
        out.append((None, ad))
    return out


def flush_scene(scene):
    """Write the actions as glTF animations before a save (the glTF exporter, ACTIONS mode, factory
    settings). A scene whose actions were never used keeps its glTF animations as they are (a
    ``frame_set`` only evaluates them)."""
    d = scene.__dict__
    if not d.get("_hcs_gltf_used") and (d.get("_hcs_gltf_done") or not d.get("_hcs_actions")):
        return
    items = []
    for uid, ad in _all_animdata(scene):
        if uid is not None and not scene._d.node_exists(uid):
            continue
        seen = set()
        if ad._action is not None and ad._slot_handle:
            items.append((ad._action._d, ad._action.name, uid, ad._slot_handle, True))
            seen.add((ad._action._d.uid, ad._slot_handle))
        for t in ad.nla_tracks:
            for st in t.strips:
                if st.action is None or not st.action_slot_handle or st.mute:
                    continue
                key = (st.action._d.uid, st.action_slot_handle)
                if key in seen:
                    continue
                seen.add(key)
                items.append((st.action._d, st.action.name, uid, st.action_slot_handle, False))
    _n.gltf_export_actions(scene._d, items, _scene_fps(scene))


# ------------------------------------------------------------------------------------------------
# Action, slots, layers, strips, channel bags
# ------------------------------------------------------------------------------------------------


class Action:
    """``bpy.types.Action`` (layered, Blender 5)."""

    __slots__ = ("_d", "_s")
    id_type = "ACTION"

    def __init__(self, data, scene):
        self._d = data
        self._s = scene

    def __eq__(self, other):
        return isinstance(other, Action) and other._d.uid == self._d.uid

    def __hash__(self):
        return hash(("Action", self._d.uid))

    def __repr__(self):
        return "bpy.data.actions['%s']" % self.name

    @property
    def name(self):
        return self._d.name

    @name.setter
    def name(self, v):
        reg = _registry(self._s)
        v = str(v)
        if v != self._d.name:
            others = [a for a in reg if a != self]
            self._d.name = _unique_name(others, v)

    @property
    def name_full(self):
        return self.name

    @property
    def users(self):
        n = 1 if self.use_fake_user else 0
        for ad in _animdata_map(self._s).values():
            if ad._action == self:
                n += 1
        return n

    use_fake_user = property(lambda self: bool(self._d.get("use_fake_user")[0]),
                             lambda self, v: self._d.set("use_fake_user", [1.0 if v else 0.0]))
    use_frame_range = property(lambda self: bool(self._d.get("use_frame_range")[0]),
                               lambda self, v: self._d.set("use_frame_range", [1.0 if v else 0.0]))
    use_cyclic = property(lambda self: bool(self._d.get("use_cyclic")[0]),
                          lambda self, v: self._d.set("use_cyclic", [1.0 if v else 0.0]))
    frame_start = property(lambda self: self._d.get("frame_start")[0],
                           lambda self, v: self._d.set("frame_start", [float(v)]))
    frame_end = property(lambda self: self._d.get("frame_end")[0],
                         lambda self, v: self._d.set("frame_end", [float(v)]))

    @property
    def frame_range(self):
        from . import math
        return math.Vector(self._d.get("frame_range"))

    @frame_range.setter
    def frame_range(self, v):
        self._d.set("frame_range", [float(x) for x in v])

    @property
    def curve_frame_range(self):
        from . import math
        return math.Vector(self._d.get("curve_frame_range"))

    @property
    def is_empty(self):
        return bool(self._d.get("is_empty")[0])

    is_action_legacy = False

    @property
    def is_action_layered(self):
        return True

    @property
    def slots(self):
        return ActionSlots(self)

    @property
    def layers(self):
        return ActionLayers(self)

    @property
    def pose_markers(self):
        return []

    def copy(self):
        reg = _registry(self._s)
        d = self._d.copy()
        d.name = _unique_name(reg, self.name)
        a = Action(d, self._s)
        reg.append(a)
        return a

    def user_clear(self):
        pass

    def fcurve_ensure_for_datablock(self, datablock, data_path, index=0, group_name=""):
        """``Action.fcurve_ensure_for_datablock``: the F-curve for ``datablock`` (its slot is made and
        assigned when needed)."""
        ad = datablock.animation_data or datablock.animation_data_create()
        slot = _ensure_slot_for_keying(self, datablock)
        if ad.action != self:
            ad.action = self
        if ad.action_slot != slot:
            ad.action_slot = slot
        strip = _keystrip_ensure(self)
        bag = strip.channelbag(slot, ensure=True)
        return bag.fcurves.ensure(data_path, index=index, group_name=group_name)

    def edit(self, mode, factor=1.0, kind=None, frames=None, slot=None, data_path=None, index=None,
             overshoot=False, default=None, ref_frames=(0.0, 0.0), delta=None, frame=None, target=None,
             mask=None, interp="SINE", easing="EASE_IN_OUT"):
        """hcsmith ``action_edit``: the AnimAide key tools on the F-curves of this action.

        - ``mode``: ``ease`` (``kind`` ``C`` or ``S``), ``blend`` (``kind`` ``neighbor``, ``ease``,
          ``infinite``, ``frame``, ``offset``, ``default``), ``scale`` (``kind`` ``left``,
          ``right``, ``average``), ``tween``, ``push_pull``, ``offset`` (AnimOffset).
        - ``factor``: the AnimAide slider value, -1..1 (-2..2 with ``overshoot``).
        - ``frames``: (first, last): the keys in this frame range are the selected keys. ``None``:
          the keys with ``select_control_point``.
        - ``slot``, ``data_path`` (a glob), ``index``: the F-curves to change (``None``: all).
        - ``blend`` ``frame``: ``ref_frames`` = (left, right). ``blend`` ``default``: ``default``
          (``None``: the RNA default of the property).
        - ``offset``: ``delta``, or ``frame`` and ``target`` (a value, or a dict
          {(data_path, index): value}); ``mask`` = (left_blend, left_margin, right_margin,
          right_blend) with ``interp`` and ``easing``.

        Returns the number of changed F-curves."""
        import fnmatch
        tools = {("ease", "C"): "EASE", ("ease", "S"): "EASE_TO_EASE", ("blend", "neighbor"): "BLEND_NEIGHBOR",
                 ("blend", "ease"): "BLEND_EASE", ("blend", "infinite"): "BLEND_INFINITE",
                 ("blend", "frame"): "BLEND_FRAME", ("blend", "offset"): "BLEND_OFFSET",
                 ("blend", "default"): "BLEND_DEFAULT", ("scale", "left"): "SCALE_LEFT",
                 ("scale", "right"): "SCALE_RIGHT", ("scale", "average"): "SCALE_AVERAGE",
                 ("tween", None): "TWEEN", ("push_pull", None): "PUSH_PULL"}
        defaults = {"ease": "C", "blend": "neighbor", "scale": "average"}
        if mode != "offset":
            k = kind if kind is not None else defaults.get(mode)
            tool = tools.get((mode, k))
            if tool is None:
                raise ValueError("action_edit: mode %r kind %r is not known (modes: ease, blend, scale, tween, "
                                 "push_pull, offset)" % (mode, kind))
        elif delta is None and (frame is None or target is None):
            raise ValueError("action_edit offset: give delta, or frame and target")
        d = self._d
        n = 0
        for li in range(d.layer_count()):
            for si in range(d.strip_count(li)):
                for bi, h in enumerate(d.bags(li, si)):
                    if slot is not None and h != slot.handle:
                        continue
                    for fi, (path, idx) in enumerate(d.fcurves(li, si, bi)):
                        if data_path is not None and not fnmatch.fnmatchcase(path, data_path):
                            continue
                        if index is not None and idx != index:
                            continue
                        p = (li, si, bi, fi)
                        if mode == "offset":
                            if delta is not None:
                                dv = float(delta)
                            else:
                                t = target.get((path, idx)) if isinstance(target, dict) else target
                                if t is None:
                                    continue
                                # anim_offset get_delta: target - fcurve.evaluate(frame), Python floats.
                                dv = float(_f32(t)) - d.evaluate(p, float(frame))
                            d.anim_offset(p, dv, None if mask is None else tuple(float(x) for x in mask), interp, easing)
                            n += 1
                            continue
                        xs = d.keys_get(p, "co")[0::2]
                        if frames is not None:
                            keys = [i for i, x in enumerate(xs) if frames[0] <= x <= frames[1]]
                        else:
                            sel = d.keys_get(p, "select_control_point")
                            keys = [i for i, s in enumerate(sel) if s]
                        if not keys:
                            continue
                        dflt = _rna_default(path, idx) if default is None else float(default)
                        d.curve_tool(p, tool, keys, float(factor), bool(overshoot), dflt,
                                     float(ref_frames[0]), float(ref_frames[1]))
                        n += 1
        return n

    def deselect_keys(self):
        for li in range(self._d.layer_count()):
            for si in range(self._d.strip_count(li)):
                for bi in range(len(self._d.bags(li, si))):
                    for fi in range(len(self._d.fcurves(li, si, bi))):
                        p = (li, si, bi, fi)
                        n = self._d.fcurve_get(p, "len")
                        for attr in ("select_left_handle", "select_control_point", "select_right_handle"):
                            self._d.keys_set(p, attr, [0.0] * n)


def _f32(x):
    import struct
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _rna_default(path, index):
    """The RNA default of an animated property (AnimAide ``BLEND_DEFAULT``)."""
    name = path.rsplit(".", 1)[-1]
    if name == "scale":
        return 1.0
    if name == "rotation_quaternion":
        return 1.0 if index == 0 else 0.0
    if name == "rotation_axis_angle":
        return 1.0 if index == 2 else 0.0
    return 0.0


class ActionSlot:
    """``bpy.types.ActionSlot``."""

    __slots__ = ("_a", "handle")

    def __init__(self, action, handle):
        self._a = action
        self.handle = handle

    def __eq__(self, other):
        return isinstance(other, ActionSlot) and other._a == self._a and other.handle == self.handle

    def __hash__(self):
        return hash(("ActionSlot", self._a._d.uid, self.handle))

    def _row(self):
        for h, ident, t in self._a._d.slots():
            if h == self.handle:
                return ident, t
        raise ReferenceError("ActionSlot %d was removed" % self.handle)

    @property
    def identifier(self):
        return self._row()[0]

    @identifier.setter
    def identifier(self, v):
        self._a._d.slot_set_identifier(self.handle, str(v))

    @property
    def name_display(self):
        return self._row()[0][2:]

    @name_display.setter
    def name_display(self, v):
        ident = self._row()[0]
        self._a._d.slot_set_identifier(self.handle, ident[:2] + str(v))

    @property
    def target_id_type(self):
        return self._row()[1]

    def users(self):
        out = []
        for uid, ad in _animdata_map(self._a._s).items():
            if ad._action == self._a and ad._slot_handle == self.handle:
                out.append(Object(self._a._s, uid))
        return out

    def __repr__(self):
        return "bpy.data.actions['%s'].slots[\"%s\"]" % (self._a.name, self.identifier)


class ActionSlots:
    __slots__ = ("_a",)

    def __init__(self, action):
        self._a = action

    def _all(self):
        return [ActionSlot(self._a, h) for h, _i, _t in self._a._d.slots()]

    def new(self, id_type, name):
        if id_type not in _ID_PREFIX:
            raise _enum_error("ActionSlots.new(): id_type", id_type, list(_ID_PREFIX))
        return ActionSlot(self._a, self._a._d.slot_new(id_type, str(name)))

    def remove(self, action_slot):
        self._a._d.slot_remove(action_slot.handle)
        for ad in _animdata_map(self._a._s).values():
            if ad._action == self._a and ad._slot_handle == action_slot.handle:
                ad._slot_handle = 0

    @property
    def active(self):
        s = self._all()
        return s[0] if s else None

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._all()[key]
        for s in self._all():
            if s.identifier == key:
                return s
        raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % key)

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def __iter__(self):
        return iter(self._all())

    def __len__(self):
        return len(self._a._d.slots())

    def __contains__(self, key):
        return self.get(key) is not None

    def keys(self):
        return [s.identifier for s in self._all()]


class ActionLayer:
    __slots__ = ("_a", "_l")

    def __init__(self, action, li):
        self._a = action
        self._l = li

    def __eq__(self, other):
        return isinstance(other, ActionLayer) and other._a == self._a and other._l == self._l

    @property
    def name(self):
        return self._a._d.layer_get(self._l)[0]

    @name.setter
    def name(self, v):
        self._a._d.layer_set(self._l, "name", str(v))

    @property
    def influence(self):
        return self._a._d.layer_get(self._l)[1]

    @influence.setter
    def influence(self, v):
        self._a._d.layer_set(self._l, "influence", float(v))

    @property
    def mix_mode(self):
        return self._a._d.layer_get(self._l)[2]

    @mix_mode.setter
    def mix_mode(self, v):
        self._a._d.layer_set(self._l, "mix_mode", str(v))

    @property
    def strips(self):
        return ActionStrips(self._a, self._l)


class ActionLayers:
    __slots__ = ("_a",)

    def __init__(self, action):
        self._a = action

    def new(self, name):
        return ActionLayer(self._a, self._a._d.layer_new(str(name)))

    def remove(self, anim_layer):
        self._a._d.layer_remove(anim_layer._l)

    @property
    def active(self):
        return self[0] if len(self) else None

    def __getitem__(self, key):
        n = len(self)
        if isinstance(key, int):
            if key < 0:
                key += n
            if not 0 <= key < n:
                raise IndexError("bpy_prop_collection[index]: index %d out of range, size %d" % (key, n))
            return ActionLayer(self._a, key)
        for i in range(n):
            if self._a._d.layer_get(i)[0] == key:
                return ActionLayer(self._a, i)
        raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % key)

    def __iter__(self):
        return (ActionLayer(self._a, i) for i in range(len(self)))

    def __len__(self):
        return self._a._d.layer_count()


class ActionKeyframeStrip:
    """``bpy.types.ActionKeyframeStrip`` (the only strip type)."""

    __slots__ = ("_a", "_l", "_s")
    type = "KEYFRAME"

    def __init__(self, action, li, si):
        self._a = action
        self._l = li
        self._s = si

    def __eq__(self, other):
        return isinstance(other, ActionKeyframeStrip) and (other._a, other._l, other._s) == (self._a, self._l, self._s)

    @property
    def channelbags(self):
        return ActionChannelbags(self)

    def channelbag(self, slot, ensure=False):
        handles = self._a._d.bags(self._l, self._s)
        if slot.handle in handles:
            return ActionChannelbag(self, slot.handle)
        if ensure:
            self._a._d.bag_ensure(self._l, self._s, slot.handle)
            return ActionChannelbag(self, slot.handle)
        return None

    def key_insert(self, slot, data_path, array_index, value, time):
        """``ActionKeyframeStrip.key_insert``: insert a key with the factory key settings."""
        bag = self.channelbag(slot, ensure=True)
        fc = bag.fcurves.ensure(data_path, index=array_index)
        return fc._d().key_insert(fc._p(), float(time), float(value)) >= 0


class ActionStrips:
    __slots__ = ("_a", "_l")

    def __init__(self, action, li):
        self._a = action
        self._l = li

    def new(self, type="KEYFRAME"):
        if type != "KEYFRAME":
            raise _enum_error("ActionStrips.new(): type", type, ["KEYFRAME"])
        return ActionKeyframeStrip(self._a, self._l, self._a._d.strip_new(self._l))

    def remove(self, anim_strip):
        self._a._d.strip_remove(self._l, anim_strip._s)

    def __getitem__(self, i):
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("bpy_prop_collection[index]: index %d out of range, size %d" % (i, n))
        return ActionKeyframeStrip(self._a, self._l, i)

    def __iter__(self):
        return (ActionKeyframeStrip(self._a, self._l, i) for i in range(len(self)))

    def __len__(self):
        return self._a._d.strip_count(self._l)


class ActionChannelbag:
    """``bpy.types.ActionChannelbag`` (addressed by slot handle, so it stays valid when bags change)."""

    __slots__ = ("_strip", "slot_handle")

    def __init__(self, strip, handle):
        self._strip = strip
        self.slot_handle = handle

    def __eq__(self, other):
        return isinstance(other, ActionChannelbag) and other._strip == self._strip and other.slot_handle == self.slot_handle

    def _idx(self):
        st = self._strip
        handles = st._a._d.bags(st._l, st._s)
        try:
            return st._l, st._s, handles.index(self.slot_handle)
        except ValueError:
            raise ReferenceError("channel bag of slot %d was removed" % self.slot_handle) from None

    @property
    def slot(self):
        return ActionSlot(self._strip._a, self.slot_handle)

    @property
    def fcurves(self):
        return ChannelbagFCurves(self)

    @property
    def groups(self):
        return ActionGroups(self)


class ActionChannelbags:
    __slots__ = ("_strip",)

    def __init__(self, strip):
        self._strip = strip

    def _handles(self):
        st = self._strip
        return st._a._d.bags(st._l, st._s)

    def new(self, slot):
        st = self._strip
        st._a._d.bag_new(st._l, st._s, slot.handle)
        return ActionChannelbag(st, slot.handle)

    def remove(self, channelbag):
        st = self._strip
        st._a._d.bag_remove(*channelbag._idx())

    def __getitem__(self, i):
        h = self._handles()
        return ActionChannelbag(self._strip, h[i])

    def __iter__(self):
        return (ActionChannelbag(self._strip, h) for h in self._handles())

    def __len__(self):
        return len(self._handles())


class ActionGroup:
    __slots__ = ("_bag", "name")

    def __init__(self, bag, name):
        self._bag = bag
        self.name = name

    def __eq__(self, other):
        return isinstance(other, ActionGroup) and other._bag == self._bag and other.name == self.name

    @property
    def channels(self):
        return [f for f in self._bag.fcurves if f.group == self]


class ActionGroups:
    __slots__ = ("_bag",)

    def __init__(self, bag):
        self._bag = bag

    def _names(self):
        b = self._bag
        return b._strip._a._d.groups(*b._idx())

    def new(self, name):
        b = self._bag
        return ActionGroup(b, b._strip._a._d.group_new(*b._idx(), str(name)))

    def __getitem__(self, key):
        names = self._names()
        if isinstance(key, int):
            return ActionGroup(self._bag, names[key])
        if key in names:
            return ActionGroup(self._bag, key)
        raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % key)

    def get(self, key, default=None):
        return ActionGroup(self._bag, key) if key in self._names() else default

    def __contains__(self, key):
        return key in self._names()

    def __iter__(self):
        return (ActionGroup(self._bag, n) for n in self._names())

    def __len__(self):
        return len(self._names())


# ------------------------------------------------------------------------------------------------
# F-curves and keys
# ------------------------------------------------------------------------------------------------


class ChannelbagFCurves:
    __slots__ = ("_bag",)

    def __init__(self, bag):
        self._bag = bag

    def _d(self):
        return self._bag._strip._a._d

    def _list(self):
        return self._d().fcurves(*self._bag._idx())

    def new(self, data_path, index=0, group_name=""):
        self._d().fcurve_new(*self._bag._idx(), str(data_path), int(index), str(group_name))
        return FCurve(self._bag, str(data_path), int(index))

    def ensure(self, data_path, index=0, group_name=""):
        self._d().fcurve_ensure(*self._bag._idx(), str(data_path), int(index), str(group_name))
        return FCurve(self._bag, str(data_path), int(index))

    def find(self, data_path, index=0):
        if (data_path, index) in [tuple(x) for x in self._list()]:
            return FCurve(self._bag, data_path, index)
        return None

    def remove(self, fcurve):
        self._d().fcurve_remove(fcurve._p())

    def clear(self):
        self._d().fcurve_clear(*self._bag._idx())

    def __getitem__(self, i):
        lst = self._list()
        if isinstance(i, slice):
            return [FCurve(self._bag, p, x) for p, x in lst[i]]
        p, x = lst[i]
        return FCurve(self._bag, p, x)

    def __iter__(self):
        return (FCurve(self._bag, p, x) for p, x in self._list())

    def __len__(self):
        return len(self._list())


class FCurve:
    """``bpy.types.FCurve`` of a channel bag (addressed by data path and array index)."""

    __slots__ = ("_bag", "_path", "_index")

    def __init__(self, bag, path, index):
        self._bag = bag
        self._path = path
        self._index = index

    def __eq__(self, other):
        return isinstance(other, FCurve) and other._bag == self._bag and (other._path, other._index) == (self._path, self._index)

    def __hash__(self):
        return hash((self._path, self._index, self._bag.slot_handle))

    def __repr__(self):
        return "<FCurve %s[%d]>" % (self._path, self._index)

    def _d(self):
        return self._bag._strip._a._d

    def _p(self):
        l, s, b = self._bag._idx()
        lst = self._d().fcurves(l, s, b)
        for i, (p, x) in enumerate(lst):
            if p == self._path and x == self._index:
                return (l, s, b, i)
        raise ReferenceError("F-curve %s[%d] was removed" % (self._path, self._index))

    @property
    def data_path(self):
        return self._path

    @data_path.setter
    def data_path(self, v):
        p = self._p()
        self._d().fcurve_set(p, "data_path", str(v))
        self._path = str(v)

    @property
    def array_index(self):
        return self._index

    @array_index.setter
    def array_index(self, v):
        p = self._p()
        self._d().fcurve_set(p, "array_index", int(v))
        self._index = int(v)

    def _get(self, k):
        return self._d().fcurve_get(self._p(), k)

    def _set(self, k, v):
        self._d().fcurve_set(self._p(), k, v)

    extrapolation = property(lambda self: self._get("extrapolation"), lambda self, v: self._set_and_update("extrapolation", v))
    auto_smoothing = property(lambda self: self._get("auto_smoothing"), lambda self, v: self._set_and_update("auto_smoothing", v))
    mute = property(lambda self: self._get("mute"), lambda self, v: self._set("mute", bool(v)))
    color_mode = property(lambda self: self._get("color_mode"))
    is_empty = property(lambda self: self._get("is_empty"))
    is_valid = True
    driver = None
    lock = False
    hide = False
    select = True
    modifiers = ()

    def _set_and_update(self, k, v):
        # rna update `rna_FCurve_update_data`: sort, merge, handles.
        p = self._p()
        self._d().fcurve_set(p, k, v)
        self._d().fcurve_update(p)

    @property
    def group(self):
        g = self._get("group")
        return None if g is None else ActionGroup(self._bag, g)

    @group.setter
    def group(self, v):
        if v is None:
            self._set("group", None)
            return
        name = v.name if isinstance(v, ActionGroup) else str(v)
        if name not in self._bag.groups:
            self._bag.groups.new(name)
        self._set("group", name)

    @property
    def keyframe_points(self):
        return FCurveKeyframePoints(self)

    @property
    def sampled_points(self):
        return []

    def evaluate(self, frame):
        return self._d().evaluate(self._p(), float(frame))

    def update(self):
        self._d().fcurve_update(self._p())

    def range(self):
        from . import math
        return math.Vector(self._d().fcurve_range(self._p()))

    def update_autoflags(self, data):
        pass


class Keyframe:
    """``bpy.types.Keyframe``."""

    __slots__ = ("_fc", "_k")

    def __init__(self, fc, k):
        self._fc = fc
        self._k = k

    def __eq__(self, other):
        return isinstance(other, Keyframe) and other._fc == self._fc and other._k == self._k

    def _get(self, attr):
        return self._fc._d().key_get(self._fc._p(), self._k, attr)

    def _set(self, attr, v):
        self._fc._d().key_set(self._fc._p(), self._k, attr, v)

    def __repr__(self):
        return "<Keyframe %d of %r>" % (self._k, self._fc)

    @property
    def co(self):
        return _Vec2(self, "co")

    @co.setter
    def co(self, v):
        self._set("co", [float(v[0]), float(v[1])])

    @property
    def co_ui(self):
        return _Vec2(self, "co_ui")

    @co_ui.setter
    def co_ui(self, v):
        self._set("co_ui", [float(v[0]), float(v[1])])

    @property
    def handle_left(self):
        return _Vec2(self, "handle_left")

    @handle_left.setter
    def handle_left(self, v):
        self._set("handle_left", [float(v[0]), float(v[1])])

    @property
    def handle_right(self):
        return _Vec2(self, "handle_right")

    @handle_right.setter
    def handle_right(self, v):
        self._set("handle_right", [float(v[0]), float(v[1])])


def _enum_prop(attr):
    names = _ENUMS[attr]

    def get(self):
        return names[int(self._get(attr)[0])]

    def set(self, v):
        if v not in names:
            raise _enum_error("bpy_struct: item.attr = val: Keyframe." + attr, v, names)
        self._set(attr, [float(names.index(v))])
    return property(get, set)


def _float_prop(attr):
    return property(lambda self: self._get(attr)[0], lambda self, v: self._set(attr, [float(v)]))


def _bool_prop(attr):
    return property(lambda self: bool(self._get(attr)[0]), lambda self, v: self._set(attr, [1.0 if v else 0.0]))


for _a in _ENUMS:
    setattr(Keyframe, _a, _enum_prop(_a))
for _a in ("back", "amplitude", "period"):
    setattr(Keyframe, _a, _float_prop(_a))
for _a in ("select_left_handle", "select_control_point", "select_right_handle"):
    setattr(Keyframe, _a, _bool_prop(_a))


class _Vec2:
    """A 2D float array of a key (``co``, ``handle_left``, ``handle_right``) that writes back."""

    __slots__ = ("_kf", "_attr")

    def __init__(self, kf, attr):
        self._kf = kf
        self._attr = attr

    def _v(self):
        return self._kf._get(self._attr)

    def __getitem__(self, i):
        return self._v()[i]

    def __setitem__(self, i, x):
        v = self._v()
        v[i] = float(x)
        self._kf._set(self._attr, v)

    def __iter__(self):
        return iter(self._v())

    def __len__(self):
        return 2

    x = property(lambda self: self._v()[0], lambda self, x: self.__setitem__(0, x))
    y = property(lambda self: self._v()[1], lambda self, x: self.__setitem__(1, x))

    def to_tuple(self):
        return tuple(self._v())

    def __eq__(self, other):
        return list(self._v()) == list(other)

    def __repr__(self):
        return "Vector((%s, %s))" % tuple(self._v())


class FCurveKeyframePoints:
    """``FCurve.keyframe_points``."""

    __slots__ = ("_fc",)

    def __init__(self, fc):
        self._fc = fc

    def __len__(self):
        return self._fc._get("len")

    def __getitem__(self, i):
        n = len(self)
        if isinstance(i, slice):
            return [Keyframe(self._fc, k) for k in range(n)[i]]
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("bpy_prop_collection[index]: index %d out of range, size %d" % (i, n))
        return Keyframe(self._fc, i)

    def __iter__(self):
        return (Keyframe(self._fc, k) for k in range(len(self)))

    def insert(self, frame, value, options=set(), keyframe_type="KEYFRAME"):
        k = self._fc._d().key_insert(self._fc._p(), float(frame), float(value), sorted(options), keyframe_type)
        return None if k < 0 else Keyframe(self._fc, k)

    def add(self, count=1):
        self._fc._d().keys_add(self._fc._p(), int(count))

    def remove(self, keyframe, fast=False):
        self._fc._d().key_remove(self._fc._p(), keyframe._k, bool(fast))

    def clear(self):
        self._fc._d().keys_clear(self._fc._p())

    def sort(self):
        self._fc.update()

    def deduplicate(self):
        self._fc.update()

    def handles_recalc(self):
        self._fc._d().handles_recalc(self._fc._p())

    def foreach_get(self, attr, seq):
        vals = self._fc._d().keys_get(self._fc._p(), attr)
        if len(seq) != len(vals):
            raise RuntimeError("internal error setting the array")
        for i, v in enumerate(vals):
            seq[i] = v

    def foreach_set(self, attr, seq):
        vals = [float(x) for x in seq]
        self._fc._d().keys_set(self._fc._p(), attr, vals)


# ------------------------------------------------------------------------------------------------
# Channel bag helpers (bpy_extras.anim_utils)
# ------------------------------------------------------------------------------------------------


def action_get_channelbag_for_slot(action, slot):
    """``bpy_extras.anim_utils.action_get_channelbag_for_slot``."""
    if action is None or slot is None:
        return None
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(slot)
            if bag is not None:
                return bag
    return None


def action_ensure_channelbag_for_slot(action, slot):
    """``bpy_extras.anim_utils.action_ensure_channelbag_for_slot``."""
    return _keystrip_ensure(action).channelbag(slot, ensure=True)


def _keystrip_ensure(action):
    """``Action::layer_keystrip_ensure``: layer "Layer" and one keyframe strip."""
    if len(action.layers) == 0:
        action.layers.new("Layer")
    layer = action.layers[0]
    if len(layer.strips) == 0:
        layer.strips.new(type="KEYFRAME")
    return layer.strips[0]


# ------------------------------------------------------------------------------------------------
# AnimData
# ------------------------------------------------------------------------------------------------


def _animdata_map(scene):
    m = scene.__dict__.get("_hcs_animdata")
    if m is None:
        m = {}
        scene.__dict__["_hcs_animdata"] = m
    return m


def _id_name(ob):
    return "OB" + ob.name


def _slot_suitable(slot_row_type, id_type="OBJECT"):
    return slot_row_type in ("UNSPECIFIED", id_type)


def _slot_for_autoassign(action, ob, last_identifier):
    """``generic_slot_for_autoassign``."""
    rows = action._d.slots()
    by_ident = {r[1]: r for r in rows}
    if last_identifier:
        typed = last_identifier[:2] != "XX"
        if not typed:
            r = by_ident.get("OB" + last_identifier[2:])
            if r and _slot_suitable(r[2]):
                return r[0]
        r = by_ident.get(last_identifier)
        if r and _slot_suitable(r[2]):
            return r[0]
        if typed:
            r = by_ident.get("XX" + last_identifier[2:])
            if r and _slot_suitable(r[2]):
                return r[0]
    r = by_ident.get(_id_name(ob))
    if r and _slot_suitable(r[2]):
        return r[0]
    if len(rows) == 1 and rows[0][2] == "UNSPECIFIED":
        return rows[0][0]
    return 0


class AnimData:
    """``bpy.types.AnimData`` of an object."""

    def __init__(self, ob):
        self._ob = ob
        self._action = None
        self._slot_handle = 0
        self.last_slot_identifier = ""
        self.action_extrapolation = "HOLD"
        self.action_blend_type = "REPLACE"
        self.action_influence = 1.0
        self.use_nla = True
        self.use_tweak_mode = False
        self.use_pin = False
        self.nla_tracks = _NlaTracks()
        self.drivers = []

    @property
    def action(self):
        return self._action

    @action.setter
    def action(self, act):
        # generic_assign_action: un-assign the slot (keep its identifier), then auto-assign.
        if self._action is not None and self._slot_handle:
            for h, ident, _t in self._action._d.slots():
                if h == self._slot_handle:
                    self.last_slot_identifier = ident
        self._slot_handle = 0
        self._action = act
        if act is None:
            return
        h = _slot_for_autoassign(act, self._ob, self.last_slot_identifier)
        if h:
            self._assign_slot(h)

    def _assign_slot(self, h):
        act = self._action
        for sh, ident, t in act._d.slots():
            if sh == h:
                if t == "UNSPECIFIED":
                    # slot_setup_for_id: an untyped slot gets the ID type of its first user.
                    act._d.slot_set_identifier(h, "OB" + ident[2:])
                    ident = "OB" + ident[2:]
                self._slot_handle = h
                self.last_slot_identifier = ident
                return
        raise ValueError("slot %d is not in action %r" % (h, act.name))

    @property
    def action_slot(self):
        if self._action is None or not self._slot_handle:
            return None
        return ActionSlot(self._action, self._slot_handle)

    @action_slot.setter
    def action_slot(self, slot):
        if slot is None:
            self._slot_handle = 0
            return
        if self._action is None:
            raise RuntimeError("Cannot set slot without an assigned Action.")
        if slot._a != self._action:
            raise RuntimeError("This slot (%s) does not belong to the assigned Action" % slot.identifier)
        self._assign_slot(slot.handle)

    @property
    def action_slot_handle(self):
        return self._slot_handle

    @action_slot_handle.setter
    def action_slot_handle(self, h):
        if self._action is None:
            raise RuntimeError("Cannot set slot without an assigned Action.")
        self._assign_slot(int(h))

    @property
    def action_suitable_slots(self):
        if self._action is None:
            return []
        return [ActionSlot(self._action, h) for h, _i, t in self._action._d.slots() if _slot_suitable(t)]


class NlaStrip:
    """An NLA strip with one action (only the importer stash and the exporter read it)."""

    def __init__(self, name, action, handle):
        self.name = name
        self.action = action
        self.action_slot_handle = handle
        self.mute = False

    @property
    def action_slot(self):
        return ActionSlot(self.action, self.action_slot_handle) if self.action_slot_handle else None


class NlaTrack:
    def __init__(self, name):
        self.name = name
        self.strips = []
        self.mute = True
        self.lock = True
        self.is_solo = False


class _NlaTracks(list):
    """The NLA tracks of the glTF importer stash (``simulate_stash``). NLA evaluation is not ported
    (0 census uses): the tracks are muted and only the glTF exporter reads them."""

    def _stash(self, track_name, action, handle):
        t = NlaTrack(track_name)
        t.strips.append(NlaStrip(action.name, action, handle))
        self.append(t)
        return t

    def new(self, prev=None):
        raise NotImplementedError("hcsmith: NLA tracks are not ported (the census has no NLA use)")


def _animation_data(ob):
    _ensure_gltf(ob._s)
    return _animdata_map(ob._s).get(ob._uid)


def _animation_data_create(ob):
    m = _animdata_map(ob._s)
    ad = m.get(ob._uid)
    if ad is None:
        ad = AnimData(ob)
        m[ob._uid] = ad
    return ad


def _animation_data_clear(ob):
    _animdata_map(ob._s).pop(ob._uid, None)


extend(Object, "animation_data", _animation_data)
extend(Object, "animation_data_create", lambda ob: _functools.partial(_animation_data_create, ob))
extend(Object, "animation_data_clear", lambda ob: _functools.partial(_animation_data_clear, ob))


# ------------------------------------------------------------------------------------------------
# Data paths (animsys write), keyframe_insert
# ------------------------------------------------------------------------------------------------


def _split_path(path):
    """``pose.bones["A"].location`` -> [("attr", "pose"), ("attr", "bones"), ("key", "A"), ("attr", "location")]."""
    out = []
    i = 0
    n = len(path)
    while i < n:
        c = path[i]
        if c == ".":
            i += 1
            continue
        if c == "[":
            if path[i + 1] == '"':
                j = i + 2
                s = []
                while path[j] != '"':
                    if path[j] == "\\":
                        j += 1
                    s.append(path[j])
                    j += 1
                out.append(("key", "".join(s)))
                i = j + 2
            else:
                j = path.index("]", i)
                out.append(("key", int(path[i + 1:j])))
                i = j + 1
            continue
        j = i
        while j < n and path[j] not in ".[":
            j += 1
        out.append(("attr", path[i:j]))
        i = j
    return out


def _resolve(owner, path):
    """(struct, last token) of a data path on ``owner``."""
    toks = _split_path(path)
    obj = owner
    for kind, v in toks[:-1]:
        obj = getattr(obj, v) if kind == "attr" else obj[v]
    return obj, toks[-1]


def _read(owner, path):
    obj, (kind, v) = _resolve(owner, path)
    return getattr(obj, v) if kind == "attr" else obj[v]


def _write_channels(owner, channels):
    """Write (data_path, index, value) channels, like ``BKE_animsys_write_to_rna_path``. The
    components of one property are written together."""
    groups = {}
    order = []
    for path, idx, val in channels:
        if path not in groups:
            groups[path] = []
            order.append(path)
        groups[path].append((idx, val))
    for path in order:
        try:
            obj, (kind, name) = _resolve(owner, path)
            cur = getattr(obj, name) if kind == "attr" else obj[name]
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            continue  # unresolvable paths are skipped (BKE_animsys_rna_path_resolve)
        try:
            vals = list(cur)
            for idx, val in groups[path]:
                if 0 <= idx < len(vals):
                    vals[idx] = type(vals[idx])(val) if isinstance(vals[idx], (bool, int)) else val
            new = vals
        except TypeError:
            new = groups[path][-1][1]
            if isinstance(cur, bool):
                new = bool(new)
            elif isinstance(cur, int):
                new = int(new)
        if kind == "attr":
            setattr(obj, name, new)
        else:
            obj[name] = new


def _ensure_slot_for_keying(action, ob):
    """``assign_action_ensure_slot_for_keying``."""
    ad = _animation_data(ob)
    if ad is not None and ad._action == action:
        h = ad._slot_handle
    else:
        h = _slot_for_autoassign(action, ob, ad.last_slot_identifier if ad else "")
    rows = action._d.slots()
    if not h and len(rows) == 1 and rows[0][2] == "UNSPECIFIED":
        h = rows[0][0]
    if not h or not any(r[0] == h and _slot_suitable(r[2]) for r in rows):
        h = action._d.slot_new("OBJECT", ob.name)
    return ActionSlot(action, h)


def _group_for_path(path, group):
    if group:
        return group
    if path.startswith("pose.bones[\""):
        return _split_path(path)[2][1]
    if "location" in path or "rotation" in path or "scale" in path:
        return "Object Transforms"
    return ""


def insert_key(ob, data_path, index=-1, frame=None, group="", keytype="KEYFRAME", options=()):
    """``bpy_struct.keyframe_insert`` on object ``ob``: ``data_path`` is relative to the object (a pose
    bone key uses ``pose.bones["Name"].location``). Returns True when a key was set."""
    scene = ob._s
    if frame is None:
        frame = scene.frame_current + scene._frame[3]
    ad = _animation_data_create(ob)
    act = ad.action
    if act is None:
        reg = _registry(scene)
        act = Action(_n.ActionData(_unique_name(reg, ob.name + "Action")), scene)
        reg.append(act)
        ad.action = act
    slot = _ensure_slot_for_keying(act, ob)
    if ad.action_slot != slot:
        ad.action_slot = slot
    strip = _keystrip_ensure(act)
    bag = strip.channelbag(slot, ensure=True)
    value = _read(ob, data_path)
    try:
        values = [float(x) for x in value]
    except TypeError:
        values = [float(value)]
    idxs = range(len(values)) if index < 0 else [index]
    grp = _group_for_path(data_path, group)
    flags = sorted(o for o in options if o in ("INSERTKEY_NEEDED",))
    ok = False
    for i in idxs:
        fc = bag.fcurves.ensure(data_path, index=i, group_name=grp)
        k = act._d.key_insert(fc._p(), float(frame), values[i], ["NEEDED"] if flags else [], keytype)
        ok = ok or k >= 0
    return ok


def delete_key(ob, data_path, index=-1, frame=None):
    """``bpy_struct.keyframe_delete`` on object ``ob``."""
    ad = _animation_data(ob)
    if ad is None or ad.action is None or ad.action_slot is None:
        return False
    scene = ob._s
    if frame is None:
        frame = scene.frame_current + scene._frame[3]
    bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    if bag is None:
        return False
    done = False
    for fc in list(bag.fcurves):
        if fc.data_path != data_path or (index >= 0 and fc.array_index != index):
            continue
        kp = fc.keyframe_points
        for k in range(len(kp)):
            if abs(kp[k].co[0] - frame) <= 0.01:
                kp.remove(kp[k])
                done = True
                break
        if len(fc.keyframe_points) == 0:
            bag.fcurves.remove(fc)
    return done


def _keyframe_insert(ob, data_path, index=-1, frame=None, group="", options=set(), keytype="KEYFRAME"):
    return insert_key(ob, data_path, index, frame, group, keytype, options)


def _keyframe_delete(ob, data_path, index=-1, frame=None, group=""):
    return delete_key(ob, data_path, index, frame)


extend(Object, "keyframe_insert", lambda ob: _functools.partial(_keyframe_insert, ob))
extend(Object, "keyframe_delete", lambda ob: _functools.partial(_keyframe_delete, ob))


# ------------------------------------------------------------------------------------------------
# Frame handler: evaluate the actions, then the other lanes (pose) run
# ------------------------------------------------------------------------------------------------


def evaluate_object(ob, frame):
    """Evaluate the assigned action and slot of ``ob`` at ``frame`` and write the values."""
    _ensure_gltf(ob._s, used=False)
    ad = _animdata_map(ob._s).get(ob._uid)
    if ad is None or ad.action is None or not ad._slot_handle:
        return
    ch = ad.action._d.evaluate_slot(ad._slot_handle, float(frame))
    if ch:
        _write_channels(ob, ch)


def _frame_handler(scene, frame):
    # The glTF animations of the load are actions before the first evaluation (Blender: at the import).
    _ensure_gltf(scene, used=False)
    m = scene.__dict__.get("_hcs_animdata")
    if not m:
        return
    for uid in list(m):
        if not scene._d.node_exists(uid):
            continue
        evaluate_object(Object(scene, uid), frame)


if _frame_handler not in _frame_handlers:
    _frame_handlers.insert(0, _frame_handler)
