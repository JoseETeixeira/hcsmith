"""Workbench engine and camera API in the bpy shape (lane M6-A).

- ``Camera.view_frame(scene=None)``, ``Camera.angle`` (read and write), ``angle_x``, ``angle_y``.
- ``Object.calc_matrix_camera(depsgraph, x=1, y=1, scale_x=1.0, scale_y=1.0)``.
- ``hcsmith.bpy_extras.object_utils.world_to_camera_view(scene, obj, coord)``.
- ``context.view_layer.update()`` and ``context.evaluated_depsgraph_get()`` (the scene is always up to date).

The camera rules are those of Blender 5.2 ``BKE_camera_*`` (``hcsmith_core::render::camera``).
"""

import json as _json
import math as _pymath
import sys as _sys
import types as _types

import _hcsmith_native as _n

from . import Object, _Context, _matrix_flat, context, math as _math
from . import _render

_Camera = _render.Camera


def _cam_values(cam):
    return _render._blender_values(cam._values(), "camera")


def _scene_aspect(scene):
    r = scene.render
    return (float(r.resolution_x) * float(r.pixel_aspect_x), float(r.resolution_y) * float(r.pixel_aspect_y))


# ------------------------------------------------------------------------------------------------
# Camera data
# ------------------------------------------------------------------------------------------------


def _view_frame(self, scene=None):
    """bpy ``Camera.view_frame(scene=None)``: the 4 frame corners in camera space (top right, bottom right,
    bottom left, top left), with the aspect of ``scene.render`` when ``scene`` is given."""
    f = _n.camera_view_frame(_json.dumps(_cam_values(self)), None if scene is None else _scene_aspect(scene))
    return tuple(_math.Vector(f[i * 3:i * 3 + 3]) for i in range(4))


def _sensor(v):
    return v["sensor_height"] if v["sensor_fit"] == "VERTICAL" else v["sensor_width"]


def _get_angle(self):
    """The field of view of the sensor fit (radians), like bpy ``Camera.angle``."""
    v = self._values()
    return 2.0 * _pymath.atan(_sensor(v) / (2.0 * v["lens"]))


def _set_angle(self, a):
    """bpy ``Camera.angle = a``: ``lens = sensor / 2 / tan(a / 2)`` (``fov_to_focallength``)."""
    v = self._values()
    self.lens = (_sensor(v) / 2.0) / _pymath.tan(float(a) * 0.5)


def _get_angle_x(self):
    v = self._values()
    return 2.0 * _pymath.atan(v["sensor_width"] / (2.0 * v["lens"]))


def _set_angle_x(self, a):
    self.lens = (self._values()["sensor_width"] / 2.0) / _pymath.tan(float(a) * 0.5)


def _get_angle_y(self):
    v = self._values()
    return 2.0 * _pymath.atan(v["sensor_height"] / (2.0 * v["lens"]))


def _set_angle_y(self, a):
    self.lens = (self._values()["sensor_height"] / 2.0) / _pymath.tan(float(a) * 0.5)


_Camera.view_frame = _view_frame
_Camera.angle = property(_get_angle, _set_angle)
_Camera.angle_x = property(_get_angle_x, _set_angle_x)
_Camera.angle_y = property(_get_angle_y, _set_angle_y)


# ------------------------------------------------------------------------------------------------
# Object camera functions
# ------------------------------------------------------------------------------------------------


def _camera_data(ob, what):
    d = ob.data
    if not isinstance(d, _Camera):
        raise TypeError("%s: object %r is not a camera" % (what, ob.name))
    return d


def _calc_matrix_camera(self, depsgraph=None, x=1, y=1, scale_x=1.0, scale_y=1.0):
    """bpy ``Object.calc_matrix_camera``: the projection matrix of the camera for a ``x`` x ``y`` frame."""
    cam = _camera_data(self, "calc_matrix_camera")
    m = _n.camera_winmat(_json.dumps(_cam_values(cam)), int(x), int(y), float(scale_x), float(scale_y))
    return _math.Matrix([[m[c * 4 + r] for c in range(4)] for r in range(4)])


Object.calc_matrix_camera = _calc_matrix_camera


def world_to_camera_view(scene, obj, coord):
    """``bpy_extras.object_utils.world_to_camera_view``: (x, y) in 0..1 from the lower left corner of the
    camera frame and z = the depth in front of the camera."""
    cam = _camera_data(obj, "world_to_camera_view")
    p = list(coord)
    if len(p) != 3:
        raise ValueError("world_to_camera_view: coord needs 3 values")
    v = _n.camera_world_to_view(_json.dumps(_cam_values(cam)), _matrix_flat(obj.matrix_world), _scene_aspect(scene),
                                [float(a) for a in p])
    return _math.Vector(v)


def world_to_camera_view_many(scene, obj, coords):
    """``world_to_camera_view`` for many points (a list of (x, y, z)) in one call: a list of (x, y, z) tuples."""
    cam = _camera_data(obj, "world_to_camera_view")
    flat = [float(a) for p in coords for a in p]
    v = _n.camera_world_to_view(_json.dumps(_cam_values(cam)), _matrix_flat(obj.matrix_world), _scene_aspect(scene), flat)
    return [tuple(v[i:i + 3]) for i in range(0, len(v), 3)]


bpy_extras = _types.ModuleType("hcsmith.bpy_extras", "bpy_extras (subset): object_utils.world_to_camera_view.")
object_utils = _types.ModuleType("hcsmith.bpy_extras.object_utils", "bpy_extras.object_utils (subset).")
object_utils.world_to_camera_view = world_to_camera_view
bpy_extras.object_utils = object_utils
_sys.modules["hcsmith.bpy_extras"] = bpy_extras
_sys.modules["hcsmith.bpy_extras.object_utils"] = object_utils
_sys.modules["hcsmith"].bpy_extras = bpy_extras


# ------------------------------------------------------------------------------------------------
# context.view_layer and the depsgraph (the hcsmith scene is always evaluated)
# ------------------------------------------------------------------------------------------------


class _ViewLayer:
    """``context.view_layer``: ``update()`` (no change: the hcsmith scene is always up to date), ``objects``."""

    def update(self):
        return None

    @property
    def objects(self):
        return context.scene.objects


class _Depsgraph:
    """The value of ``context.evaluated_depsgraph_get()``: ``scene``, ``update()``."""

    @property
    def scene(self):
        return context.scene

    def update(self):
        return None


if not hasattr(_Context, "view_layer"):
    _Context.view_layer = property(lambda self: _ViewLayer())
if not hasattr(_Context, "evaluated_depsgraph_get"):
    _Context.evaluated_depsgraph_get = lambda self: _Depsgraph()


# ------------------------------------------------------------------------------------------------
# Workbench settings: scene.display.shading values, scene.display.render_aa, Object.hide_render,
# Object.color, and the values that the native engine reads (``extra["workbench"]``)
# ------------------------------------------------------------------------------------------------

# More scene.display.shading values (Blender 5.2 factory defaults, blender -b).
_render.DEFAULTS["shading"].update({
    "studio_light": "Default", "show_specular_highlight": True, "use_world_space_lighting": False,
    "studiolight_rotate_z": 0.0, "show_backface_culling": False, "cavity_type": "WORLD",
    "cavity_ridge_factor": 1.0, "cavity_valley_factor": 1.0, "curvature_ridge_factor": 0.0,
    "curvature_valley_factor": 0.0, "show_object_outline": False, "show_xray": False,
    "background_color": [0.0, 0.0, 0.0], "use_dof": False,
})
# More scene.render values that the census scripts set (values only; the CPU engine does not use them).
_render.DEFAULTS["render"].setdefault("dither_intensity", 1.0)
_render.DEFAULTS["render"].setdefault("threads_mode", "AUTO")
_render.DEFAULTS["render"].setdefault("threads", 1)

_RENDER_AA = ("OFF", "FXAA", "5", "8", "11", "16", "32")


def _get_render_aa(self):
    """``scene.display.render_aa``: the Workbench render samples (OFF, FXAA, 5, 8, 11, 16, 32)."""
    v = _render._extras_get(self._s, "hcsmith_render_aa")
    return "8" if v is None else v


def _set_render_aa(self, v):
    v = str(v)
    if v not in _RENDER_AA:
        raise TypeError("bpy_struct: item.attr = val: enum \"%s\" not found in (%s)" % (v, ", ".join("'%s'" % a for a in _RENDER_AA)))
    _render._extras_set(self._s, "hcsmith_render_aa", None if v == "8" else v)


_render._Display.render_aa = property(_get_render_aa, _set_render_aa)


def _display_value(key, default, kind):
    """A ``scene.display`` value in the scene extras (the cavity SSAO values)."""
    def get(self):
        v = _render._extras_get(self._s, key)
        return default if v is None else kind(v)

    def set_(self, v):
        v = kind(v)
        _render._extras_set(self._s, key, None if v == default else v)
    return property(get, set_)


_render._Display.matcap_ssao_distance = _display_value("hcsmith_ssao_distance", 0.2, float)
_render._Display.matcap_ssao_attenuation = _display_value("hcsmith_ssao_attenuation", 1.0, float)
_render._Display.matcap_ssao_samples = _display_value("hcsmith_ssao_samples", 16, int)

# Object.hide_render and Object.color: Python values of the session (not saved in the glTF file).
_hide_render = {}  # id(scene) -> set of object uids
_object_color = {}  # (id(scene), uid) -> [r, g, b, a]


def _get_hide_render(self):
    return self._uid in _hide_render.get(id(self._s), ())


def _set_hide_render(self, v):
    s = _hide_render.setdefault(id(self._s), set())
    if v:
        s.add(self._uid)
    else:
        s.discard(self._uid)


def _get_object_color(self):
    return list(_object_color.get((id(self._s), self._uid), [1.0, 1.0, 1.0, 1.0]))


def _set_object_color(self, v):
    v = [float(x) for x in v]
    if len(v) != 4:
        raise ValueError("Object.color needs 4 values")
    _object_color[(id(self._s), self._uid)] = v


if not hasattr(Object, "hide_render"):
    Object.hide_render = property(_get_hide_render, _set_hide_render)
if not hasattr(Object, "color"):
    Object.color = property(_get_object_color, _set_object_color)


def _workbench_values(scene):
    hidden = [ob.name for ob in scene.objects if getattr(ob, "hide_render", False)]
    mats = {}
    for m in scene.materials:
        try:
            c = list(m.diffuse_color)
            mats[str(m._i)] = [float(c[0]), float(c[1]), float(c[2]), float(c[3]), float(m.roughness), float(m.metallic)]
        except (AttributeError, NotImplementedError):
            continue
    colors = {}
    for ob in scene.objects:
        k = (id(scene), ob._uid)
        if k in _object_color:
            colors[ob.name] = _object_color[k]
    d = scene.display
    return {"render_aa": d.render_aa, "hidden": hidden, "materials": mats, "object_colors": colors,
            "ssao_distance": d.matcap_ssao_distance, "ssao_attenuation": d.matcap_ssao_attenuation,
            "ssao_samples": d.matcap_ssao_samples}


_prev_settings = _render._settings


def _settings_with_workbench(scene):
    d = _prev_settings(scene)
    if d.get("engine") == "BLENDER_WORKBENCH":
        d["extra"]["workbench"] = _workbench_values(scene)
    return d


_render._settings = _settings_with_workbench
