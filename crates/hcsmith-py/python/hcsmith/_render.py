"""Render API in the bpy shape (M6 step 0, lead file).

- ``data.cameras``, ``data.lights``, ``data.worlds``: Camera, Light and World datablocks.
  A camera is a glTF camera, a light is a ``KHR_lights_punctual`` light. The Blender values are
  in the glTF ``extras`` (``hcsmith_camera``, ``hcsmith_light``); the glTF values follow them.
  One object for each camera or light datablock (like an armature).
- ``scene.camera``, ``scene.world``, ``scene.render``, ``scene.view_settings``,
  ``scene.display_settings``, ``scene.display.shading``: values in the extras of the glTF scene.
- ``register_engine(name, fn)``: a Python render engine. ``engines()`` lists the Python and the
  native engines. ``hcsmith.ops.render.render(write_still=True)`` renders ``scene.camera`` with
  ``scene.render.engine`` into the image "Render Result".

The default values are those of Blender 5.2 (``DEFAULTS``); ``testdata/render/render_defaults_oracle.py`` (blender -b)
compares them with ``blender -b --factory-startup``.
"""

import json as _json
import math as _pymath

import _hcsmith_native as _n

import sys as _sys

from . import Object, Scene, _Data, _hooks, _matrix_flat, context, ops
from . import image as _image

# Blender 5.2 defaults: ``bpy.data.<kind>.new`` values, and the factory startup scene values.
DEFAULTS = {
    "camera": {"type": "PERSP", "lens": 50.0, "sensor_width": 36.0, "sensor_height": 24.0, "sensor_fit": "AUTO",
               "ortho_scale": 6.0, "shift_x": 0.0, "shift_y": 0.0, "clip_start": 0.1, "clip_end": 1000.0},
    "light": {"type": "POINT", "color": [1.0, 1.0, 1.0], "energy": 10.0, "shadow_soft_size": 0.0,
              "spot_size": _pymath.radians(45.0), "spot_blend": 0.15, "size": 0.25, "angle": _pymath.radians(0.526)},
    "world": {"color": [0.05, 0.05, 0.05]},
    "render": {"engine": "BLENDER_EEVEE", "resolution_x": 1920, "resolution_y": 1080, "resolution_percentage": 100,
               "pixel_aspect_x": 1.0, "pixel_aspect_y": 1.0, "film_transparent": False, "filepath": "/tmp/",
               "use_file_extension": True,
               "image_settings": {"file_format": "PNG", "color_mode": "RGBA", "color_depth": "8", "compression": 15}},
    "view_settings": {"view_transform": "AgX", "look": "None", "exposure": 0.0, "gamma": 1.0},
    "display_settings": {"display_device": "sRGB"},
    "shading": {"type": "SOLID", "light": "STUDIO", "color_type": "MATERIAL", "single_color": [0.8, 0.8, 0.8],
                "background_type": "THEME", "show_shadows": False, "show_cavity": False},
}

_LIGHT_TYPES = {"POINT": "point", "SUN": "directional", "SPOT": "spot", "AREA": None}
# Blender 5.2 glTF exporter (lighting mode "SPEC", measured by the oracle): point and spot
# intensity (cd) = energy (W) / (4 pi) * 683; sun intensity (lux) = energy (W/m2) * 683.
_W_TO_LM = 683.0


def _num(v):
    return float(v)


# ------------------------------------------------------------------------------------------------
# Values in the glTF scene extras
# ------------------------------------------------------------------------------------------------


def _extras_get(scene, key):
    js = _n.scene_extras_get(scene._d, key)
    return None if js is None else _json.loads(js)


def _extras_set(scene, key, value):
    _n.scene_extras_set(scene._d, key, _json.dumps(value))


class _Struct:
    """A bpy struct whose values are in one key of the glTF scene extras (``path`` for a nested struct).
    Values that are not set read as the defaults and are not written."""

    def __init__(self, scene, key, defaults, path=()):
        object.__setattr__(self, "_s", scene)
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_defaults", defaults)
        object.__setattr__(self, "_path", tuple(path))

    def _stored(self):
        d = _extras_get(self._s, self._key) or {}
        for p in self._path:
            d = d.get(p) or {}
        return d

    def __getattr__(self, name):
        if name.startswith("_") or name not in self._defaults:
            raise AttributeError("%r object has no attribute %r" % (type(self).__name__, name))
        dv = self._defaults[name]
        if isinstance(dv, dict):
            return _Struct(self._s, self._key, dv, self._path + (name,))
        v = self._stored().get(name, dv)
        return list(v) if isinstance(v, list) else v

    def __setattr__(self, name, v):
        if name.startswith("_") or name not in self._defaults or isinstance(self._defaults[name], dict):
            raise AttributeError("%s has no writable attribute %r" % (type(self).__name__, name))
        dv = self._defaults[name]
        if isinstance(dv, bool):
            v = bool(v)
        elif isinstance(dv, int):
            v = int(v)
        elif isinstance(dv, float):
            v = float(v)
        elif isinstance(dv, list):
            v = [float(x) for x in v]
            if len(v) != len(dv):
                raise ValueError("%s needs %d values" % (name, len(dv)))
        else:
            v = str(v)
        root = _extras_get(self._s, self._key) or {}
        d = root
        for p in self._path:
            d = d.setdefault(p, {})
        d[name] = v
        _extras_set(self._s, self._key, root)

    def __dir__(self):
        return sorted(self._defaults)

    def to_dict(self):
        """All values (defaults included) as a dict."""
        return {k: (getattr(self, k).to_dict() if isinstance(dv, dict) else getattr(self, k))
                for k, dv in self._defaults.items()}


class RenderSettings(_Struct):
    """``scene.render``. ``fps`` and ``fps_base`` stay in Python (as in M5); the other values are in the
    glTF scene extras ``hcsmith_render``."""

    def __init__(self, scene=None):
        _Struct.__init__(self, scene, "hcsmith_render", DEFAULTS["render"])
        object.__setattr__(self, "fps", 24)
        object.__setattr__(self, "fps_base", 1.0)

    def __setattr__(self, name, v):
        if name in ("fps", "fps_base"):
            object.__setattr__(self, name, int(v) if name == "fps" else float(v))
        else:
            _Struct.__setattr__(self, name, v)

    @property
    def resolution(self):
        """The output size in pixels: resolution times the percentage."""
        p = self.resolution_percentage / 100.0
        return (max(1, int(self.resolution_x * p)), max(1, int(self.resolution_y * p)))

    def _ext(self, p):
        if self.use_file_extension:
            ext = {"PNG": ".png", "JPEG": ".jpg", "OPEN_EXR": ".exr", "TARGA": ".tga", "BMP": ".bmp",
                   "TIFF": ".tif", "WEBP": ".webp", "HDR": ".hdr"}.get(self.image_settings.file_format, "")
            if ext and not p.lower().endswith(ext):
                p += ext
        return p

    def frame_path(self, frame=None):
        """bpy RenderSettings.frame_path (the animation file of a frame): the last '#' run becomes the
        frame number; without '#' the 4-digit frame number is added; then the file extension
        (Blender 5.2: "/tmp/x" -> "/tmp/x0001.png", "/tmp/x.png" -> "/tmp/x.png0001.png")."""
        f = self._s.frame_current if frame is None else int(frame)
        p = self.filepath
        i = p.rfind("#")
        if i >= 0:
            j = i
            while j > 0 and p[j - 1] == "#":
                j -= 1
            p = p[:j] + str(f).zfill(i + 1 - j) + p[i + 1:]
        else:
            p += str(f).zfill(4)
        return self._ext(p)

    def still_path(self):
        """The file of ``render.render(write_still=True)``: ``filepath`` plus the file extension; a '#'
        stays (Blender 5.2: "/tmp/y_##" -> "/tmp/y_##.png", "/tmp/z.png" -> "/tmp/z.png")."""
        return self._ext(self.filepath)


class _Display:
    """``scene.display``: ``shading`` (the Workbench values)."""

    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    @property
    def shading(self):
        return _Struct(self._s, "hcsmith_shading", DEFAULTS["shading"])


# ------------------------------------------------------------------------------------------------
# Camera and Light datablocks
# ------------------------------------------------------------------------------------------------


class _ObData:
    """A camera or light datablock. Linked: the values are in the node component. Free (before
    ``objects.new``): the values are in Python."""

    _kind = ""
    _extras_key = ""

    def __init__(self, name, values, scene=None, uid=None):
        object.__setattr__(self, "_s", scene)
        object.__setattr__(self, "_uid", uid)
        object.__setattr__(self, "_free", {"name": name, **values})

    @property
    def _linked(self):
        return self._uid is not None

    def _values(self):
        if not self._linked:
            return self._free
        js = _n.node_component(self._s._d, self._uid, self._kind)
        c = _json.loads(js) if js else {}
        v = dict(DEFAULTS[self._kind])
        v.update((c.get("extras") or {}).get(self._extras_key) or {})
        v["name"] = c.get("name", "")
        return v

    def _write(self, v):
        if not self._linked:
            object.__setattr__(self, "_free", v)
            return
        _n.set_node_component(self._s._d, self._uid, self._kind, _json.dumps(self._gltf(v)))

    def __getattr__(self, name):
        v = self._values()
        if name.startswith("_") or name not in v:
            raise AttributeError("%r object has no attribute %r" % (type(self).__name__, name))
        x = v[name]
        return list(x) if isinstance(x, list) else x

    def __setattr__(self, name, x):
        if hasattr(type(self), name):
            return object.__setattr__(self, name, x)
        v = self._values()
        if name not in v:
            raise AttributeError("%s has no attribute %r" % (type(self).__name__, name))
        dv = v[name]
        if isinstance(dv, list):
            x = [float(a) for a in x]
        elif isinstance(dv, float):
            x = float(x)
        else:
            x = str(x)
        self._check(name, x)
        v[name] = x
        self._write(v)

    def _check(self, name, x):
        pass

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        if self._linked:
            return other._s is self._s and other._uid == self._uid
        return other is self

    def __hash__(self):
        return hash((id(self._s), self._uid)) if self._linked else id(self)

    def __repr__(self):
        return "<%s %r>" % (type(self).__name__, self.name)

    @property
    def users(self):
        return 1 if self._linked else 0


def _blender_values(v, kind):
    return {k: v[k] for k in DEFAULTS[kind] if k in v}


class Camera(_ObData):
    """bpy.types.Camera (subset): type, lens, sensor_width, sensor_height, sensor_fit, ortho_scale,
    shift_x, shift_y, clip_start, clip_end."""

    _kind = "camera"
    _extras_key = "hcsmith_camera"

    def _check(self, name, x):
        if name == "type" and x not in ("PERSP", "ORTHO"):
            raise ValueError("Camera.type: %r is not supported (PERSP, ORTHO)" % x)
        if name == "sensor_fit" and x not in ("AUTO", "HORIZONTAL", "VERTICAL"):
            raise ValueError("Camera.sensor_fit: bad value %r" % x)

    @property
    def angle(self):
        """The field of view of the sensor fit (radians), like bpy Camera.angle."""
        v = self._values()
        sensor = v["sensor_height"] if v["sensor_fit"] == "VERTICAL" else v["sensor_width"]
        return 2.0 * _pymath.atan(sensor / (2.0 * v["lens"]))

    def _gltf(self, v):
        """The glTF camera of the Blender values (exporter rule; the aspect comes from the scene render
        settings). Measured with the Blender 5.2 exporter: PERSP (AUTO, VERTICAL) and ORTHO with a wide
        frame. NOT VERIFIED: ORTHO with a tall frame. The node axis correction (-90 degrees about X, as the
        Blender exporter) is in the native node transform (native_scene.rs node_trs_zup)."""
        r = self._s.render
        w = r.resolution_x * r.pixel_aspect_x
        h = r.resolution_y * r.pixel_aspect_y
        aspect = w / h
        c = {"name": v["name"], "extras": {self._extras_key: _blender_values(v, "camera")}}
        if v["type"] == "ORTHO":
            xmag = v["ortho_scale"] / 2.0 if w >= h else v["ortho_scale"] / 2.0 * aspect
            c["type"] = "orthographic"
            c["orthographic"] = {"xmag": xmag, "ymag": xmag / aspect, "znear": v["clip_start"], "zfar": v["clip_end"]}
        else:
            sensor = v["sensor_height"] if v["sensor_fit"] == "VERTICAL" else v["sensor_width"]
            angle = 2.0 * _pymath.atan(sensor / (2.0 * v["lens"]))
            horizontal = v["sensor_fit"] == "HORIZONTAL" or (v["sensor_fit"] == "AUTO" and w >= h)
            yfov = 2.0 * _pymath.atan(_pymath.tan(angle * 0.5) / aspect) if horizontal else angle
            c["type"] = "perspective"
            c["perspective"] = {"aspectRatio": aspect, "yfov": yfov, "znear": v["clip_start"], "zfar": v["clip_end"]}
        return c


class Light(_ObData):
    """bpy.types.Light (subset): type (POINT, SUN, SPOT, AREA), color, energy (W, or W/m2 for SUN),
    shadow_soft_size, spot_size, spot_blend, size, angle. glTF has no AREA light: the extras keep it."""

    _kind = "light"
    _extras_key = "hcsmith_light"

    def _check(self, name, x):
        if name == "type" and x not in _LIGHT_TYPES:
            raise ValueError("Light.type: bad value %r (POINT, SUN, SPOT, AREA)" % x)

    def _gltf(self, v):
        """The KHR_lights_punctual light of the Blender values (measured with the Blender 5.2 exporter).
        AREA has no glTF type: hcsmith writes a point light (the Blender exporter writes no light)."""
        t = _LIGHT_TYPES[v["type"]]
        l = {"name": v["name"], "type": t or "point", "color": list(v["color"]),
             "extras": {self._extras_key: _blender_values(v, "light")}}
        if v["type"] == "SUN":
            l["intensity"] = v["energy"] * _W_TO_LM
        else:
            l["intensity"] = v["energy"] / (4.0 * _pymath.pi) * _W_TO_LM
        if v["type"] == "SPOT":
            outer = v["spot_size"] * 0.5
            l["spot"] = {"outerConeAngle": outer, "innerConeAngle": outer - outer * v["spot_blend"]}
        return l


_CLASSES = {"camera": Camera, "light": Light}


class _DataList:
    """``data.cameras`` and ``data.lights``: the datablocks of the objects, then the free ones."""

    _free = {}  # (id(scene), kind) -> [free datablocks]

    def __init__(self, scene, kind):
        self._s = scene
        self._kind = kind

    def _all(self):
        cls = _CLASSES[self._kind]
        out = []
        for u in self._s._d.object_order():
            if _n.node_component(self._s._d, u, self._kind) is not None:
                out.append(cls(None, {}, self._s, u))
        free = _DataList._free.setdefault((id(self._s), self._kind), [])
        free[:] = [d for d in free if not d._linked]
        return out + free

    def __len__(self):
        return len(self._all())

    def __iter__(self):
        return iter(self._all())

    def __getitem__(self, k):
        if isinstance(k, str):
            for d in self._all():
                if d.name == k:
                    return d
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return self._all()[k]

    def get(self, name, default=None):
        for d in self._all():
            if d.name == name:
                return d
        return default

    def keys(self):
        return [d.name for d in self._all()]

    def new(self, name, type=None):
        """``data.cameras.new(name)`` or ``data.lights.new(name, type)``."""
        v = dict(DEFAULTS[self._kind])
        if self._kind == "light":
            if type is None:
                raise TypeError("lights.new: the type is necessary (POINT, SUN, SPOT, AREA)")
            if type not in _LIGHT_TYPES:
                raise ValueError("lights.new: bad type %r" % type)
            v["type"] = type
        d = _CLASSES[self._kind](str(name), v)
        _DataList._free.setdefault((id(self._s), self._kind), []).append(d)
        return d


# ------------------------------------------------------------------------------------------------
# Worlds
# ------------------------------------------------------------------------------------------------


class World:
    """bpy.types.World (subset): ``color``. The worlds are in the scene extras ``hcsmith_worlds``."""

    __slots__ = ("_s", "_name")

    def __init__(self, scene, name):
        self._s = scene
        self._name = name

    def _rec(self):
        for w in _extras_get(self._s, "hcsmith_worlds") or []:
            if w.get("name") == self._name:
                return w
        raise ReferenceError("World %r was removed" % self._name)

    def _put(self, **kw):
        ws = _extras_get(self._s, "hcsmith_worlds") or []
        for w in ws:
            if w.get("name") == self._name:
                w.update(kw)
        _extras_set(self._s, "hcsmith_worlds", ws)

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, v):
        v = str(v)
        cur = _extras_get(self._s, "hcsmith_world")
        self._put(name=v)
        if cur == self._name:
            _extras_set(self._s, "hcsmith_world", v)
        self._name = v

    @property
    def color(self):
        return list(self._rec().get("color", DEFAULTS["world"]["color"]))

    @color.setter
    def color(self, v):
        v = [float(x) for x in v]
        if len(v) != 3:
            raise ValueError("World.color needs 3 values")
        self._rec()
        self._put(color=v)

    def __eq__(self, other):
        return isinstance(other, World) and other._s is self._s and other._name == self._name

    def __hash__(self):
        return hash((id(self._s), self._name))

    def __repr__(self):
        return "<World %r>" % self._name


class _WorldList:
    def __init__(self, scene):
        self._s = scene

    def _all(self):
        return [World(self._s, w["name"]) for w in _extras_get(self._s, "hcsmith_worlds") or []]

    def __len__(self):
        return len(self._all())

    def __iter__(self):
        return iter(self._all())

    def __getitem__(self, k):
        if isinstance(k, str):
            for w in self._all():
                if w.name == k:
                    return w
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return self._all()[k]

    def get(self, name, default=None):
        for w in self._all():
            if w.name == name:
                return w
        return default

    def new(self, name):
        names = {w.name for w in self._all()}
        n, i = str(name), 1
        while n in names:
            n = "%s.%03d" % (name, i)
            i += 1
        ws = _extras_get(self._s, "hcsmith_worlds") or []
        ws.append({"name": n, "color": list(DEFAULTS["world"]["color"])})
        _extras_set(self._s, "hcsmith_worlds", ws)
        return World(self._s, n)

    def remove(self, world):
        ws = [w for w in _extras_get(self._s, "hcsmith_worlds") or [] if w.get("name") != world.name]
        _extras_set(self._s, "hcsmith_worlds", ws or None)
        if _extras_get(self._s, "hcsmith_world") == world.name:
            _extras_set(self._s, "hcsmith_world", None)


# ------------------------------------------------------------------------------------------------
# Scene attributes and object hooks
# ------------------------------------------------------------------------------------------------


def _scene_camera(scene):
    name = _extras_get(scene, "hcsmith_scene_camera")
    return None if name is None else scene.objects.get(name)


def _set_scene_camera(scene, ob):
    if ob is not None and not isinstance(ob, Object):
        raise TypeError("scene.camera must be an Object or None")
    _extras_set(scene, "hcsmith_scene_camera", None if ob is None else ob.name)


def _scene_world(scene):
    name = _extras_get(scene, "hcsmith_world")
    return None if name is None else World(scene, name)


def _set_scene_world(scene, w):
    if w is not None and not isinstance(w, World):
        raise TypeError("scene.world must be a World or None")
    _extras_set(scene, "hcsmith_world", None if w is None else w.name)


Scene.camera = property(_scene_camera, _set_scene_camera)
Scene.world = property(_scene_world, _set_scene_world)
Scene.view_settings = property(lambda s: _Struct(s, "hcsmith_view", DEFAULTS["view_settings"]))
Scene.display_settings = property(lambda s: _Struct(s, "hcsmith_display", DEFAULTS["display_settings"]))
Scene.display = property(lambda s: _Display(s))
_Data.cameras = property(lambda self: _DataList(context.scene, "camera"))
_Data.lights = property(lambda self: _DataList(context.scene, "light"))
_Data.worlds = property(lambda self: _WorldList(context.scene))
_sys.modules["hcsmith"]._Render = RenderSettings  # Scene.__init__ makes scene.render with it

# The native node type already gives CAMERA and LIGHT: no object_type hook.
_prev_data = _hooks["object_data"]
_prev_new = _hooks["objects_new"]


def _object_data(ob):
    for kind, cls in _CLASSES.items():
        if _n.node_component(ob._s._d, ob._uid, kind) is not None:
            return cls(None, {}, ob._s, ob._uid)
    return _prev_data(ob) if _prev_data is not None else None


def _objects_new(scene, name, data):
    if not isinstance(data, (Camera, Light)):
        if _prev_new is None:
            raise TypeError("objects.new: data of type %s is not supported" % type(data).__name__)
        return _prev_new(scene, name, data)
    if data._linked:
        raise RuntimeError("objects.new: the %s has an object (one object for each %s)" % (data._kind, data._kind))
    v = data._free
    uid = scene._d.new_object(str(name), None)
    scene._unlinked.add(uid)
    scene._rot(uid)["mode"] = "XYZ"
    object.__setattr__(data, "_s", scene)
    object.__setattr__(data, "_uid", uid)
    data._write(v)
    return Object(scene, uid)


_hooks["object_data"] = _object_data
_hooks["objects_new"] = _objects_new


# ------------------------------------------------------------------------------------------------
# Render engines and the render op
# ------------------------------------------------------------------------------------------------

_engines = {}  # name -> f(scene, camera_object, settings_dict) -> (width, height, flat RGBA floats, rows from the top)


def register_engine(name, fn):
    """Add a Python render engine. A Python engine wins over a native engine with the same name."""
    _engines[str(name)] = fn


def engines():
    """The names of all render engines (Python and native), sorted."""
    return sorted(set(_engines) | set(_n.render_engines()))


def _settings(scene):
    r = scene.render
    d = r.to_dict()
    w, h = r.resolution
    d["resolution_x"], d["resolution_y"], d["resolution_percentage"] = w, h, 100
    d["extra"] = {"view_settings": scene.view_settings.to_dict(), "shading": scene.display.shading.to_dict(),
                  "world": None if scene.world is None else {"color": scene.world.color}}
    return d


def render_still(write_still=False, animation=False, scene=None, **_ignored):
    """``hcsmith.ops.render.render``: render ``scene.camera`` with ``scene.render.engine`` into the image
    "Render Result". ``write_still`` also saves it to ``scene.render.still_path()``."""
    if animation:
        raise NotImplementedError("render.render(animation=True) is not supported yet")
    scene = scene or context.scene
    cam = scene.camera
    if cam is None:
        raise RuntimeError("render.render: the scene has no camera (scene.camera)")
    if cam.type != "CAMERA":
        raise RuntimeError("render.render: scene.camera %r is not a camera object" % cam.name)
    st = _settings(scene)
    name = st["engine"]
    if name in _engines:
        w, h, px = _engines[name](scene, cam, st)
    elif name in _n.render_engines():
        values = _blender_values(cam.data._values(), "camera")
        w, h, px = _n.render_frame(scene._d, _json.dumps(values), _matrix_flat(cam.matrix_world), _json.dumps(st))
    else:
        raise RuntimeError("render.render: no render engine %r (engines: %s)" % (name, ", ".join(engines()) or "none"))
    row = 4 * w
    flipped = []
    for y in range(h - 1, -1, -1):  # bpy image pixels start at the bottom row
        flipped.extend(px[y * row:(y + 1) * row])
    im = _image.images.get("Render Result")
    if im is None or tuple(im.size) != (w, h):
        if im is not None:
            _image.images.remove(im)
        im = _image.images.new("Render Result", w, h, alpha=True, float_buffer=True)
    im.pixels = flipped
    if write_still:
        im.save_render(scene.render.still_path(), scene=scene)
    return {"FINISHED"}


ops._attrs["render"] = {"render": render_still}
