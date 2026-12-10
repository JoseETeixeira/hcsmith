"""Animation render in the bpy shape (lane M6-C).

- ``hcsmith.ops.render.render(animation=True)``: ``RE_RenderAnim`` of Blender 5.2. For each frame
  ``frame_start, frame_start + frame_step, ... <= frame_end``: ``scene.frame_set(frame)`` (the M5 handlers:
  action, pose, shape keys), ``Object.to_mesh()`` of each mesh object with modifiers or shape keys, then the
  render engine of ``scene.render.engine``. Image formats write one file for each frame
  (``scene.render.frame_path(frame)``); FFMPEG writes one movie (``filepath`` + ``start-end`` + the container
  extension) with the ``ffmpeg`` program on PATH. After the render, the scene goes back to its frame.
- ``scene.frame_step`` (default 1) and ``scene.render.ffmpeg`` (``format``, ``codec``,
  ``constant_rate_factor``, ``ffmpeg_preset``; the Blender 5.2 defaults of a new scene).

hcsmith has no movie encoder (license and size): without ``ffmpeg`` on PATH an FFMPEG render writes PNG frames
(``frame_path`` + ``.png``) and raises RuntimeError. The frame rules are in ``hcsmith_core::render::frames``.
"""

import json as _json
import os as _os
import shutil as _shutil
import tempfile as _tempfile

import _hcsmith_native as _n

from . import Scene, _matrix_flat, context, ops
from . import _render
from . import image as _image

# Blender 5.2 defaults of ``scene.render.ffmpeg`` (factory startup scene).
FFMPEG_DEFAULTS = {"format": "MPEG4", "codec": "H264", "constant_rate_factor": "MEDIUM", "ffmpeg_preset": "GOOD",
                   "gopsize": 18, "audio_codec": "NONE"}


def _frame_step_get(self):
    return self.__dict__.get("_frame_step", 1)


def _frame_step_set(self, v):
    v = int(v)
    if v < 1:
        raise ValueError("frame_step must be 1 or more")
    self.__dict__["_frame_step"] = v


Scene.frame_step = property(_frame_step_get, _frame_step_set)
_render.RenderSettings.ffmpeg = property(lambda r: _render._Struct(r._s, "hcsmith_ffmpeg", FFMPEG_DEFAULTS))


def _needs_eval(ob):
    """True when the evaluated mesh of ``ob`` can differ from its mesh: modifiers (Armature too), shape keys."""
    if ob.type != "MESH" or ob.data is None:
        return False
    try:
        if len(ob.modifiers) > 0:
            return True
    except AttributeError:
        pass
    return getattr(ob.data, "shape_keys", None) is not None


def _visible_mesh_objects(scene):
    out = []
    for ob in scene.objects:
        try:
            if ob.hide_render or ob.hide_get():
                continue
        except AttributeError:
            pass
        out.append(ob)
    return out


def _render_frame(scene, cam, st):
    """One frame with the evaluated meshes: (width, height, flat linear RGBA floats, rows from the top)."""
    name = st["engine"]
    if name in _render._engines:
        return _render._engines[name](scene, cam, st)
    if name not in _n.render_engines():
        raise RuntimeError("render.render: no render engine %r (engines: %s)" % (name, ", ".join(_render.engines()) or "none"))
    evaluated = []
    for ob in _visible_mesh_objects(scene):
        if _needs_eval(ob):
            me = ob.to_mesh()
            if me is not None:
                evaluated.append((ob._uid, me._d, _matrix_flat(ob.matrix_world)))
    values = _render._blender_values(cam.data._values(), "camera")
    return _n.render_frame_eval(scene._d, _json.dumps(values), _matrix_flat(cam.matrix_world), _json.dumps(st), evaluated)


def _to_image(w, h, px):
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
    return im


def _save(im, path, scene):
    """``save_render`` after the parent folders are made (Blender makes them, ``BLI_file_ensure_parent_dir_exists``)."""
    d = _os.path.dirname(_image._abspath(path))
    if d:
        _os.makedirs(d, exist_ok=True)
    im.save_render(path, scene=scene)


def render_animation(scene=None):
    """``bpy.ops.render.render(animation=True)``."""
    scene = scene or context.scene
    cam = scene.camera
    if cam is None:
        raise RuntimeError("render.render: the scene has no camera (scene.camera)")
    if cam.type != "CAMERA":
        raise RuntimeError("render.render: scene.camera %r is not a camera object" % cam.name)
    r = scene.render
    fmt = r.image_settings.file_format
    start, end, step = scene.frame_start, scene.frame_end, scene.frame_step
    frames = list(range(start, end + 1, step))
    movie = fmt == "FFMPEG"
    tmp = None
    if movie:
        ff = r.ffmpeg
        ext = _n.movie_extension(ff.format)
        movie_file = _n.movie_path(_os.path.abspath(r.filepath), start, end, ext, bool(r.use_file_extension))
        have_ffmpeg = _n.ffmpeg_available()
        if have_ffmpeg:
            tmp = _tempfile.mkdtemp(prefix="hcsmith_frames_")
    elif fmt != "PNG":
        raise NotImplementedError("render.render(animation=True): file_format %r is not supported (PNG, FFMPEG)" % fmt)
    # Make the mesh data of each mesh object before the first frame_set. The mesh data of a glTF skinned mesh is
    # made at its first use from the current joint nodes; after a frame_set these hold a pose, and the rest mesh is
    # then wrong (the import makes the meshes at the rest pose, as Blender does).
    for ob in scene.objects:
        if ob.type == "MESH" and ob.data is not None:
            getattr(ob.data, "_d", None)
    # The glTF animations become actions at their first use (M5-C, like import_scene.gltf); frame_set needs them.
    from . import _action
    _action._ensure_gltf(scene)
    old = scene.frame_current
    pngs = []
    try:
        st = _render._settings(scene)
        isf = r.image_settings
        depth8 = str(getattr(isf, "color_depth", "8")) == "8"
        rgba = getattr(isf, "color_mode", "RGBA") != "RGB"
        if getattr(isf, "color_mode", "RGBA") not in ("RGB", "RGBA"):
            raise NotImplementedError("render.render(animation=True): color_mode %r is not supported (RGB, RGBA)" % isf.color_mode)
        last = None
        for f in frames:
            scene.frame_set(f)
            w, h, px = _render_frame(scene, scene.camera, st)
            last = (w, h, px)
            if movie:
                if tmp is not None:
                    p = _os.path.join(tmp, "%08d.png" % len(pngs))
                else:
                    p = _os.path.abspath(r.frame_path(f)) + ".png"
                _n.save_png8(p, w, h, px, True)
                pngs.append(p)
            elif depth8:
                # Blender PNG of a render: 8 bit (color_depth "8"), straight alpha, Standard view transform.
                _n.save_png8(_image._abspath(r.frame_path(f)), w, h, px, rgba)
            else:
                _save(_to_image(w, h, px), r.frame_path(f), scene)
        if last is not None:
            _to_image(*last)  # "Render Result" holds the last frame, as in Blender
        if movie:
            if tmp is None:
                raise RuntimeError("render.render: file_format FFMPEG needs the ffmpeg program on PATH (hcsmith has no "
                                   "movie encoder); the PNG frames are in %s" % (_os.path.dirname(pngs[0]) if pngs else "-"))
            if pngs:
                fps = float(r.fps) / float(r.fps_base)
                _n.encode_movie(pngs, movie_file, ff.format, ff.codec, ff.constant_rate_factor, ff.ffmpeg_preset, fps)
    finally:
        if tmp is not None:
            _shutil.rmtree(tmp, ignore_errors=True)
        scene.frame_set(old)
    return {"FINISHED"}


_still = _render.render_still


def render(write_still=False, animation=False, scene=None, **kw):
    """``hcsmith.ops.render.render``: a still (``_render.render_still``) or, with ``animation=True``, the
    frames of ``scene.frame_start`` to ``scene.frame_end`` (see ``render_animation``)."""
    if animation:
        return render_animation(scene)
    return _still(write_still=write_still, scene=scene, **kw)


ops._attrs["render"]["render"] = render
