"""``hcsmith.image``: images (bpy.types.Image subset): load, save, pixels.

Lane M4-A owns this file, ``_material.py``, ``crates/hcsmith-image`` and
``crates/hcsmith-py/src/native_image.rs``.

The rules are those of Blender 5.2:

- ``pixels`` is RGBA float, rows bottom-up. A byte image (8-bit file, or ``new`` without
  ``float_buffer``) keeps the file bytes: ``pixels`` is ``byte * (1/255)`` and a set rounds with
  ``unit_float_to_uchar_clamp``. A float image (16-bit PNG, or ``float_buffer=True``) is scene
  linear (premultiplied alpha unless ``alpha_mode`` is ``CHANNEL_PACKED``).
- The pixels of a file are read at the first access (size, pixels, ...). A change of
  ``colorspace_settings.name`` or ``alpha_mode`` frees the buffer: a file image reads its file again
  and a generated image is blank again.
- ``scale`` is IMB_scale (box filter). ``save`` writes PNG (8/16-bit) or JPEG; ``pack`` of a changed
  byte image stores a PNG.

``Images`` is ``hcsmith.data.images`` (``bpy.data.images``): one list for the session. The images of
a loaded glTF scene come in like the Blender glTF importer makes them (names, ``CHANNEL_PACKED``,
``Non-Color`` for data textures) when the scene is connected with ``Images.sync_scene``.
"""

import json as _json
import os as _os

import _hcsmith_native as _n

_ImageBuf = _n.ImageBuf

_FORMAT_EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "OPEN_EXR": ".exr", "TARGA": ".tga", "TARGA_RAW": ".tga"}
_MIME_FORMAT = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_SNIFF_FORMAT = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP", "exr": "OPEN_EXR"}
_COLORSPACES = ("sRGB", "Linear Rec.709", "Non-Color")
_ALPHA_MODES = ("STRAIGHT", "PREMUL", "CHANNEL_PACKED", "NONE")


def _canon_space(name):
    name = str(name)
    low = name.lower()
    if low in ("srgb",):
        return "sRGB"
    if low in ("linear rec.709", "linear", "linear srgb", "linear rec.709 (srgb)"):
        return "Linear Rec.709"
    if low in ("non-color", "raw", "data"):
        return "Non-Color"
    raise TypeError("bpy_struct: item.attr = val: enum \"%s\" not found in (%s)" % (name, ", ".join("'%s'" % c for c in _COLORSPACES)))


class ColorManagedInputColorspaceSettings:
    """``Image.colorspace_settings``: ``name`` and ``is_data``. A change frees the image buffer."""

    __slots__ = ("_im",)

    def __init__(self, im):
        self._im = im

    @property
    def name(self):
        return self._im._colorspace

    @name.setter
    def name(self, v):
        self._im._set_colorspace(_canon_space(v))

    @property
    def is_data(self):
        return self._im._colorspace == "Non-Color"

    @is_data.setter
    def is_data(self, v):
        if bool(v):
            self._im._set_colorspace("Non-Color")
        elif self._im._colorspace == "Non-Color":
            self._im._set_colorspace("Linear Rec.709" if self._im._float_default() else "sRGB")

    def __repr__(self):
        return "<ColorManagedInputColorspaceSettings %r>" % self.name


class PackedFile:
    """``Image.packed_file``: the packed bytes."""

    __slots__ = ("data",)

    def __init__(self, data):
        self.data = bytes(data)

    @property
    def size(self):
        return len(self.data)

    def __repr__(self):
        return "<PackedFile %d bytes>" % len(self.data)


def _assign_floats(seq, values):
    """Write float values into a list, array or numpy array of the same length (foreach_get)."""
    try:
        n = len(seq)
    except TypeError:
        raise TypeError("foreach_get: expected a sequence with a length")
    if n != len(values):
        raise RuntimeError("internal error setting the array")
    seq[:] = values


class ImagePixels:
    """``Image.pixels``: a float sequence (RGBA, rows bottom-up) with ``foreach_get`` and
    ``foreach_set``. Item and slice assignment write the whole buffer again (like RNA)."""

    __slots__ = ("_im",)

    def __init__(self, im):
        self._im = im

    def __len__(self):
        b = self._im._buf_or_none()
        return 0 if b is None else b.pixels_len()

    def _all(self):
        b = self._im._buf_or_none()
        return [] if b is None else b.pixels()

    def __iter__(self):
        return iter(self._all())

    def __getitem__(self, k):
        if isinstance(k, slice):
            return tuple(self._all()[k])
        n = len(self)
        if k < 0:
            k += n
        if not 0 <= k < n:
            raise IndexError("bpy_prop_array[index]: index %d out of range" % k)
        return self._all()[k]

    def __setitem__(self, k, v):
        vals = self._all()
        if isinstance(k, slice):
            v = [float(x) for x in v]
            idx = range(*k.indices(len(vals)))
            if len(idx) != len(v):
                raise ValueError("bpy_prop_array[slice] = value: re-sizing bpy_struct element arrays isn't supported")
            for i, x in zip(idx, v):
                vals[i] = x
        else:
            n = len(vals)
            if k < 0:
                k += n
            if not 0 <= k < n:
                raise IndexError("bpy_prop_array[index] = value: index %d out of range" % k)
            vals[k] = float(v)
        self._im._set_pixels(vals)

    def foreach_get(self, seq):
        b = self._im._buf_or_none()
        if b is None:
            if len(seq):
                raise RuntimeError("internal error setting the array")
            return
        if not b.pixels_into(seq):
            _assign_floats(seq, b.pixels())

    def foreach_set(self, seq):
        self._im._set_pixels(seq)

    def __repr__(self):
        return "bpy.data.images[%r].pixels" % self._im.name


class Image:
    """A ``bpy.types.Image`` (subset). Make one with ``hcsmith.data.images.new`` or ``.load``."""

    def __init__(self, name, source):
        self._name = name
        self._source = source  # "FILE" | "GENERATED"
        self._type = "IMAGE" if source == "FILE" else "UV_TEST"
        self._filepath = ""
        self._filepath_raw = ""
        self._colorspace = "sRGB"
        self._alpha_mode = "STRAIGHT"
        self._buf = None
        self._load_failed = False
        self._file_format = None  # set by the file_format setter before the buffer exists
        self._packed = None  # bytes
        self._dirty = False
        self._gen = None  # (w, h, alpha, float, color)
        self._scene = None  # (scene, glTF image index) for images of a loaded glTF scene
        self._scene_packed = False  # packed with the bytes of the glTF image (read when used)
        self.use_fake_user = False
        self.use_view_as_render = False
        self.use_half_precision = True
        self.use_generated_float = False

    # ---- identity
    def __repr__(self):
        return "bpy.data.images[%r]" % self._name

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, v):
        v = str(v)
        if v == self._name:
            return
        self._name = _registry._unique(v, self)

    @property
    def name_full(self):
        return self._name

    @property
    def type(self):
        return self._type

    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, v):
        if v not in ("FILE", "SEQUENCE", "MOVIE", "GENERATED", "VIEWER", "TILED"):
            raise TypeError("bpy_struct: item.attr = val: enum \"%s\" not found" % v)
        if v != self._source:
            self._source = v
            self._buf = None
            self._load_failed = False
            if v == "FILE":
                self._type = "IMAGE"

    @property
    def users(self):
        return _registry._users(self)

    # ---- file paths
    @property
    def filepath(self):
        return self._filepath

    @filepath.setter
    def filepath(self, v):
        self._filepath = str(v)
        self._filepath_raw = str(v)
        if self._source == "FILE" and self._packed is None:
            self._buf = None  # IMA_SIGNAL_RELOAD
            self._load_failed = False

    @property
    def filepath_raw(self):
        return self._filepath_raw

    @filepath_raw.setter
    def filepath_raw(self, v):
        self._filepath_raw = str(v)
        self._filepath = str(v)

    def filepath_from_user(self, image_user=None):
        return self._filepath

    # ---- colour
    @property
    def colorspace_settings(self):
        return ColorManagedInputColorspaceSettings(self)

    def _float_default(self):
        return bool(self._gen and self._gen[3])

    def _set_colorspace(self, name):
        if name == self._colorspace:
            return
        self._colorspace = name
        self._free_buffers()

    @property
    def alpha_mode(self):
        return self._alpha_mode

    @alpha_mode.setter
    def alpha_mode(self, v):
        if v not in _ALPHA_MODES:
            raise TypeError("bpy_struct: item.attr = val: enum \"%s\" not found in %s" % (v, _ALPHA_MODES))
        if v == self._alpha_mode:
            return
        self._alpha_mode = v
        if self._source != "GENERATED":
            self._free_buffers()

    def _free_buffers(self):
        """BKE_image_free_buffers: the pixels are read again (file, packed data or generator)."""
        self._buf = None
        self._load_failed = False
        self._dirty = False

    # ---- buffer
    def _file_bytes(self):
        if self._packed is not None:
            return self._packed
        if self._scene is not None:
            sc, idx = self._scene
            data = sc._d.image_data(idx)
            if data:
                return bytes(data)
        path = _abspath(self._filepath)
        with open(path, "rb") as f:
            return f.read()

    def _buf_or_none(self):
        if self._buf is not None:
            return self._buf
        if self._load_failed:
            return None
        if self._source == "GENERATED" or (self._gen is not None and self._source == "FILE" and not self._filepath and self._packed is None and self._scene is None):
            w, h, alpha, flt, color = self._gen
            self._buf = _ImageBuf.generated(w, h, alpha, flt, color, self._colorspace)
            return self._buf
        try:
            data = self._file_bytes()
            self._buf = _ImageBuf.decode(data, self._colorspace, self._alpha_mode)
        except (OSError, RuntimeError, ValueError):
            self._load_failed = True
            return None
        if self._file_format is not None:
            self._buf.file_format = self._file_format
        return self._buf

    def _need_buf(self, what):
        b = self._buf_or_none()
        if b is None:
            raise RuntimeError("Error: Image '%s' does not have any image data" % self._name)
        return b

    def _set_pixels(self, seq):
        b = self._buf_or_none()
        if b is None:
            raise RuntimeError("internal error setting the array")
        b.set_pixels(seq if not isinstance(seq, ImagePixels) else list(seq))
        self._dirty = True

    @property
    def has_data(self):
        return self._buf is not None

    @property
    def is_dirty(self):
        return self._dirty

    @property
    def size(self):
        b = self._buf_or_none()
        return (0, 0) if b is None else tuple(b.size)

    @property
    def generated_width(self):
        return self._gen[0] if self._gen else 1024

    @property
    def generated_height(self):
        return self._gen[1] if self._gen else 1024

    @property
    def generated_color(self):
        return tuple(self._gen[4]) if self._gen else (0.0, 0.0, 0.0, 1.0)

    @generated_color.setter
    def generated_color(self, v):
        if self._gen is None:
            return
        w, h, alpha, flt, _ = self._gen
        self._gen = (w, h, alpha, flt, tuple(float(x) for x in v))
        if self._source == "GENERATED":
            self._buf = None

    @property
    def channels(self):
        b = self._buf_or_none()
        return 0 if b is None else b.channels

    @property
    def depth(self):
        b = self._buf_or_none()
        return 0 if b is None else b.depth

    @property
    def is_float(self):
        b = self._buf_or_none()
        return False if b is None else b.is_float

    @property
    def pixels(self):
        return ImagePixels(self)

    @pixels.setter
    def pixels(self, v):
        self._set_pixels(v)

    @property
    def file_format(self):
        b = self._buf_or_none()
        if b is None:
            return self._file_format or "TARGA"
        return b.file_format

    @file_format.setter
    def file_format(self, v):
        if v not in _FORMAT_EXT:
            raise TypeError("bpy_struct: item.attr = val: enum \"%s\" not found in %s" % (v, tuple(_FORMAT_EXT)))
        self._file_format = v
        if self._buf is not None:
            # BKE_image_file_format_set: ftype + default ImbFormatOptions (no 16-bit flag, quality 0).
            self._buf.file_format = v
            self._buf.png16 = False
            self._buf.quality = 0

    def _packed_bytes(self):
        if self._packed is not None:
            return self._packed
        if self._scene_packed:
            return self._file_bytes()
        return None

    @property
    def packed_file(self):
        b = self._packed_bytes()
        return None if b is None else PackedFile(b)

    @property
    def packed_files(self):
        b = self._packed_bytes()
        return [] if b is None else [PackedFile(b)]

    # ---- operations
    def scale(self, width, height, frame=0, tile_index=0):
        """IMB_scale with the box filter (Blender ``Image.scale``)."""
        b = self._buf_or_none()
        if b is None:
            raise RuntimeError("Error: Image '%s' failed to load image buffer" % self._name)
        if b.scale(int(width), int(height)):
            self._dirty = True

    def update(self):
        if self._buf_or_none() is None:
            raise RuntimeError("Error: Image '%s' does not have any image data" % self._name)

    def reload(self):
        self._free_buffers()

    def buffers_free(self):
        if not self._dirty:
            self._buf = None
            self._load_failed = False

    def gl_load(self, frame=0, layer_index=0, pass_index=0):
        return 0

    def gl_touch(self, frame=0, layer_index=0, pass_index=0):
        return 0

    def gl_free(self):
        pass

    def pack(self, data=None, data_len=0):
        """``BKE_image_packfile_ensure``: keep the given bytes, or the file bytes, or (for a changed
        image) a PNG of the buffer."""
        if (self._packed is not None or self._scene_packed) and not self._dirty and data is None:
            return
        if data is not None:
            raw = bytes(data)[: int(data_len)] if data_len else bytes(data)
            self._packed = raw
            self._buf = None
            self._load_failed = False
            self._dirty = False
            return
        if self._dirty:
            b = self._need_buf("pack")
            raw, fmt = b.memorypack()
            self._packed = bytes(raw)
            b.file_format = fmt
            self._file_format = fmt
            self._dirty = False
            if self._source == "GENERATED":
                pass
            return
        if self._scene is not None:
            self._packed = self._file_bytes()
            return
        path = _abspath(self._filepath)
        if not _os.path.isfile(path):
            raise RuntimeError("Error: Image '%s' not found" % self._filepath)
        with open(path, "rb") as f:
            self._packed = f.read()

    def unpack(self, method="USE_LOCAL"):
        data = self._packed_bytes()
        if data is None:
            raise RuntimeError("Error: Image not packed")
        path = _abspath(self._filepath)
        if method in ("WRITE_LOCAL", "WRITE_ORIGINAL", "USE_LOCAL", "USE_ORIGINAL") and not _os.path.exists(path):
            d = _os.path.dirname(path)
            if d:
                _os.makedirs(d, exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        self._packed = None
        self._scene_packed = False
        self._scene = None

    def _encode(self, path, quality=0, file_format=None, generated=None):
        b = self._need_buf("save")
        gen = (self._source == "GENERATED") if generated is None else generated
        fmt = file_format or b.file_format
        if fmt not in ("PNG", "JPEG"):
            raise RuntimeError("Error: Image '%s' could not be saved to '%s' (file format %s is not supported: PNG, JPEG)" % (self._name, path, fmt))
        return b.encode(self._colorspace, gen, fmt, None, None, int(quality) or None)

    def save(self, filepath="", quality=0, save_copy=False):
        """Write the image file (``filepath`` or ``filepath_raw``). PNG and JPEG."""
        path = str(filepath) if filepath else self._filepath_raw
        if not path:
            raise RuntimeError("Error: Image '%s' does not have a file path" % self._name)
        data = self._encode(path, quality)
        p = _abspath(path)
        with open(p, "wb") as f:
            f.write(data)
        if not save_copy:
            if self._packed is not None:
                self._packed = data
            if self._source == "GENERATED":
                self._source = "FILE"
                self._type = "IMAGE"
            self._filepath = path
            self._filepath_raw = path
            self._dirty = False

    def save_render(self, filepath, scene=None, quality=0):
        """Save with the render settings of the scene (``scene.render.image_settings``: file_format, color_depth,
        color_mode, quality; Blender ``image_save_options_init`` with ``save_as_render``), for each image: a PNG
        with color_depth "8" is an 8-bit PNG also for a float image. ``scene`` None: ``context.scene``. Colour: a
        float image gets ``scene.view_settings`` (AgX, Filmic, Standard, looks, exposure, gamma; LUTs: env
        HCSMITH_OCIO_DIR, else the copy in the build). The image "Render Result" gets the dither noise of
        ``scene.render.dither_intensity`` in an 8-bit file, as in Blender; other images get no dither."""
        if scene is None:
            from . import context
            scene = context.scene
        isf = scene.render.image_settings
        fmt = str(getattr(isf, "file_format", "PNG"))
        if fmt not in ("PNG", "JPEG"):
            raise RuntimeError("Error: Image '%s' could not be saved to '%s' (file format %s is not supported: PNG, JPEG)"
                               % (self._name, filepath, fmt))
        depth = int(str(getattr(isf, "color_depth", "8")) or 8) if fmt == "PNG" else 8
        mode = str(getattr(isf, "color_mode", "RGBA"))
        if fmt == "JPEG" and mode == "RGBA":
            mode = "RGB"  # JPEG has no alpha (the Blender enum gives RGB)
        q = int(quality) or int(getattr(isf, "quality", 0) or 0) or None
        b = self._need_buf("save")
        vs = getattr(scene, "view_settings", None)
        view = _json.dumps(vs.to_dict()) if vs is not None else None
        dither = float(getattr(scene.render, "dither_intensity", 0.0)) if self._name == "Render Result" else 0.0
        data = b.encode(self._colorspace, self._source == "GENERATED", fmt, depth, mode, q, as_render=True,
                        view_settings=view, dither=dither)
        with open(_abspath(str(filepath)), "wb") as f:
            f.write(data)

    def copy(self):
        im = Image(self._name, self._source)
        for k in ("_type", "_filepath", "_filepath_raw", "_colorspace", "_alpha_mode", "_load_failed", "_file_format",
                  "_packed", "_dirty", "_gen", "_scene", "_scene_packed"):
            setattr(im, k, getattr(self, k))
        im._buf = self._buf.copy() if self._buf is not None else None
        im._name = _registry._unique(self._name, im)
        _registry._add(im)
        return im


def _abspath(p):
    p = str(p)
    if p.startswith("//"):
        p = p[2:]
    return _os.path.abspath(p)


class Images:
    """``hcsmith.data.images`` (``bpy.data.images``): all images of the session, in the order of
    ``bpy.data`` (names sorted with ASCII case ignored)."""

    def __init__(self):
        self._items = []
        self._scenes = {}

    # -- internal
    def _add(self, im):
        self._items.append(im)
        return im

    def _unique(self, name, owner):
        name = name.encode("utf-8")[:255].decode("utf-8", "ignore")
        taken = {im._name for im in self._items if im is not owner}
        if name not in taken:
            return name
        base = name
        if len(base) > 4 and base[-4] == "." and base[-3:].isdigit():
            base = base[:-4]
        i = 1
        while True:
            cand = "%s.%03d" % (base, i)
            if cand not in taken:
                return cand
            i += 1

    def _users(self, im):
        return 1 if im.use_fake_user else 0

    def _sorted(self):
        return sorted(self._items, key=lambda im: im._name.encode("utf-8").lower())

    # -- bpy.data.images API
    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._sorted())

    def __contains__(self, k):
        if isinstance(k, str):
            return any(im._name == k for im in self._items)
        return k in self._items

    def __getitem__(self, k):
        if isinstance(k, str):
            for im in self._items:
                if im._name == k:
                    return im
            raise KeyError("bpy_prop_collection[key]: key \"%s\" not found" % k)
        return self._sorted()[k]

    def get(self, name, default=None):
        for im in self._items:
            if im._name == name:
                return im
        return default

    def keys(self):
        return [im._name for im in self._sorted()]

    def values(self):
        return self._sorted()

    def items(self):
        return [(im._name, im) for im in self._sorted()]

    def new(self, name, width, height, alpha=False, float_buffer=False, stereo3d=False, is_data=False, tiled=False):
        """A blank generated image (black, alpha 1)."""
        width, height = int(width), int(height)
        if width < 1 or height < 1:
            raise ValueError("bpy_struct: width and height must be at least 1")
        im = Image(self._unique(str(name), None), "GENERATED")
        im._gen = (width, height, bool(alpha), bool(float_buffer), (0.0, 0.0, 0.0, 1.0))
        if is_data:
            im._colorspace = "Non-Color"
        elif float_buffer:
            im._colorspace = "Linear Rec.709"
        im.use_generated_float = bool(float_buffer)
        return self._add(im)

    def load(self, filepath, check_existing=False):
        """Load an image file (the pixels are read at the first access). Raises RuntimeError when
        the file cannot be read, like Blender."""
        path = str(filepath)
        ap = _abspath(path)
        if check_existing:
            for im in self._items:
                if im._source == "FILE" and im._filepath and _abspath(im._filepath) == ap:
                    return im
        try:
            with open(ap, "rb") as f:
                head = f.read(16)
        except OSError:
            raise RuntimeError("Error: Cannot read image file \"%s\": No such file or directory" % path)
        if _ImageBuf.sniff(head + b"\0" * 16) is None:
            raise RuntimeError("Error: Cannot read image file \"%s\": unknown format" % path)
        im = Image(self._unique(_os.path.basename(path), None), "FILE")
        im._filepath = path
        im._filepath_raw = path
        return self._add(im)

    def remove(self, image, do_unlink=True, do_id_user=True, do_ui_user=True):
        for i, im in enumerate(self._items):
            if im is image:
                del self._items[i]
                image._buf = None
                return
        raise ReferenceError("StructRNA of type Image has been removed")

    # -- glTF scenes
    def sync_scene(self, scene):
        """Add the images of a loaded glTF scene like the Blender glTF importer: the materials are
        made in the order of their first use, and each texture of a material adds its image
        (``_material.sync_scene``). Returns the new images."""
        from . import _material
        before = list(self._items)
        _material.sync_scene(scene)
        return [im for im in self._items if im not in before]

    def _gltf_image(self, scene, doc, src):
        """``BlenderImage.create`` (io_scene_gltf2/blender/imp/image.py) for glTF image ``src``:
        the name is the image name, or the file name (external file), or ``Image_<i>``; the image
        is packed (``import_pack_images``), ``alpha_mode`` is CHANNEL_PACKED. A missing file gives
        a 128 x 128 placeholder."""
        known = self._scenes.setdefault(id(scene), {})
        im = known.get(src)
        if im is not None and im in self._items:
            return im
        gi = (doc.get("images") or [])[src]
        uri = gi.get("uri") or _source_uris(scene).get(src)
        data = scene._d.image_data(src) if hasattr(scene._d, "image_data") else None
        if uri and not uri.startswith("data:"):
            from urllib.parse import unquote
            path = _os.path.abspath(_os.path.join(_os.path.dirname(scene.source or ""), unquote(uri)))
            name = gi.get("name") or _os.path.basename(path)
            ap = _abspath(path)
            for other in self._items:
                if other._source == "FILE" and other._filepath and _abspath(other._filepath) == ap:
                    other._alpha_mode = "CHANNEL_PACKED"
                    if other._packed is None and not other._scene_packed:
                        other.pack() if _os.path.isfile(ap) else None
                    known[src] = other
                    return other
            if data is None:
                im = Image(self._unique(name, None), "GENERATED")
                im._gen = (128, 128, False, False, (0.0, 0.0, 0.0, 1.0))
                im._filepath = im._filepath_raw = path
                im._source = "FILE"
                im._type = "IMAGE"
            else:
                im = Image(self._unique(name, None), "FILE")
                im._filepath = im._filepath_raw = path
                im._scene = (scene, src)
                im._scene_packed = True
        else:
            if data is None:
                return None
            name = gi.get("name") or "Image_%d" % src
            im = Image(self._unique(name, None), "FILE")
            im._scene = (scene, src)
            im._scene_packed = True
        im._alpha_mode = "CHANNEL_PACKED"
        known[src] = im
        self._add(im)
        return im

    def scene_image(self, scene, index):
        """The Image of glTF image ``index`` of ``scene`` (after ``sync_scene``), or None."""
        return self._scenes.get(id(scene), {}).get(index)

    def scene_index(self, scene, im):
        """The glTF image index of ``im`` in ``scene`` (the image of the file, or the image that a
        material flush added), or None."""
        if getattr(im, "_scene", None) is not None and im._scene[0] is scene:
            return im._scene[1]
        for idx, other in scene.__dict__.get("_hcs_added_images", {}).items():
            if other is im and im in self._items:
                return idx
        return None

    def add_scene_image(self, scene, index, im):
        """Record that glTF image ``index`` of ``scene`` holds ``im`` (a material flush added it):
        a later flush replaces its bytes when the pixels change. The record is on the scene object
        (an ``id`` of a removed scene can come again)."""
        scene.__dict__.setdefault("_hcs_added_images", {})[index] = im

    def flush_scene(self, scene):
        """Write the changed images of ``scene`` into its glTF images before a save (the Blender
        exporter writes the packed bytes, or a PNG/JPEG of a changed buffer)."""
        known = dict(self._scenes.get(id(scene), {}))
        known.update(scene.__dict__.get("_hcs_added_images", {}))
        for idx, im in known.items():
            if im not in self._items:
                continue
            data = None
            if im._dirty and im._buf is not None:
                fmt = im._buf.file_format if im._buf.file_format in ("PNG", "JPEG") else "PNG"
                data = bytes(im._encode("", 0, fmt, generated=False))
            elif im._packed is not None:
                data = im._packed
            if data is None:
                continue
            mime = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}.get(_ImageBuf.sniff(data), "image/png")
            scene._d.set_image_data(idx, mime, data)


def _source_uris(scene):
    """The ``uri`` of each image of the file that the scene was loaded from (the native loader
    keeps the bytes, not the uri)."""
    src = getattr(scene, "source", None)
    if not src:
        return {}
    try:
        with open(src, "rb") as f:
            head = f.read(20)
            if head[:4] == b"glTF":
                n = int.from_bytes(head[12:16], "little")
                doc = _json.loads(f.read(n))
            else:
                f.seek(0)
                doc = _json.loads(f.read())
    except (OSError, ValueError):
        return {}
    return {i: im["uri"] for i, im in enumerate(doc.get("images", [])) if isinstance(im, dict) and im.get("uri")}


_registry = Images()
images = _registry
