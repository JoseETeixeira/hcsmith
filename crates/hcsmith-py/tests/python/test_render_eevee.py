"""Tests of the EEVEE engine API (lane M6-B). Run: hcsmith py test_render_eevee.py -- TMPDIR

Only the standard library and hcsmith are used. The ``scene.eevee`` defaults are those of Blender 5.2
(``hcsmith._render_eevee.EEVEE_DEFAULTS``).
"""
import math
import os
import struct
import sys
import tempfile
import zlib

import hcsmith
from hcsmith import _render_eevee

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def tmpdir():
    return sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else tempfile.mkdtemp(prefix="hcs_eevee_")


def png_info(path):
    """(width, height, colour type, raw rows without filter bytes) of an 8-bit PNG."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat, w = 8, b"", None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert depth == 8, depth
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    return w, h, ctype, zlib.decompress(idat)


def lit_cube_scene(engine="BLENDER_EEVEE"):
    s = hcsmith.new_scene()
    me = s.meshes.new("cube")
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    ob = s.objects.new("cube", me)
    s.collection.objects.link(ob)
    cam = s.objects.new("Cam", hcsmith.data.cameras.new("Cam"))
    s.collection.objects.link(cam)
    cam.location = (6.0, -6.0, 4.5)
    cam.rotation_euler = (math.radians(65.0), 0.0, math.radians(45.0))
    s.camera = cam
    sun = s.objects.new("Sun", hcsmith.data.lights.new("Sun", "SUN"))
    s.collection.objects.link(sun)
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(40.0), math.radians(20.0), 0.0)
    s.render.engine = engine
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 32, 24, 100
    s.eevee.taa_render_samples = 2
    return s


@test
def eevee_defaults_and_storage():
    s = hcsmith.new_scene()
    e = s.eevee
    assert e.to_dict() == _render_eevee.EEVEE_DEFAULTS, e.to_dict()
    assert e.taa_render_samples == 64 and e.use_shadows is True and e.light_threshold == 0.01
    e.taa_render_samples = 8
    e.use_shadows = 0
    assert s.eevee.taa_render_samples == 8 and s.eevee.use_shadows is False
    try:
        e.no_such_value = 1
        raise AssertionError("unknown eevee value was accepted")
    except AttributeError:
        pass
    assert s.render.filter_size == 1.5
    s.render.filter_size = 0.5
    assert s.render.filter_size == 0.5


@test
def eevee_engines_are_registered():
    names = hcsmith.engines()
    assert "BLENDER_EEVEE" in names and "BLENDER_EEVEE_NEXT" in names, names


@test
def eevee_values_go_to_the_engine():
    s = hcsmith.new_scene()
    s.eevee.light_threshold = 0.5
    s.render.filter_size = 2.0
    st = hcsmith._render._settings(s)
    assert st["extra"]["eevee"]["light_threshold"] == 0.5, st["extra"]
    assert st["extra"]["filter_size"] == 2.0 and "view_settings" in st["extra"], st["extra"]


@test
def eevee_render_and_save_render_view_transform():
    s = lit_cube_scene()
    assert hcsmith.ops.render.render() == {"FINISHED"}
    im = hcsmith.data.images["Render Result"]
    assert tuple(im.size) == (32, 24) and im.is_float and im.channels == 4
    px = list(im.pixels)
    assert max(px[0::4]) > 0.0 and max(px[3::4]) == 1.0
    d = tmpdir()
    std, agx, rgb = (os.path.join(d, n) for n in ("std.png", "agx.png", "rgb.png"))
    s.view_settings.view_transform = "Standard"
    im.save_render(std, scene=s)
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "Punchy"
    im.save_render(agx, scene=s)
    s.render.image_settings.color_mode = "RGB"
    im.save_render(rgb, scene=s)
    w, h, ctype, raw_std = png_info(std)
    assert (w, h, ctype) == (32, 24, 6), (w, h, ctype)
    w, h, ctype, raw_agx = png_info(agx)
    assert (w, h, ctype) == (32, 24, 6), (w, h, ctype)
    assert raw_std != raw_agx
    w, h, ctype, _ = png_info(rgb)
    assert (w, h, ctype) == (32, 24, 2), (w, h, ctype)


@test
def eevee_view_transform_bad_look_is_an_error():
    s = lit_cube_scene()
    hcsmith.ops.render.render()
    s.view_settings.look = "No Such Look"
    try:
        hcsmith.data.images["Render Result"].save_render(os.path.join(tmpdir(), "bad.png"), scene=s)
        raise AssertionError("unknown look was accepted")
    except (ValueError, RuntimeError) as e:
        assert "look" in str(e).lower(), e


@test
def render_result_gets_the_scene_dither():
    s = lit_cube_scene()
    s.view_settings.view_transform = "Standard"
    assert s.render.dither_intensity == 1.0
    hcsmith.ops.render.render()
    rr = hcsmith.data.images["Render Result"]
    other = hcsmith.data.images.new("Other", 32, 24, alpha=True, float_buffer=True)
    other.pixels = list(rr.pixels)
    d = tmpdir()
    out = {}
    for k, dither in (("d1", 1.0), ("d0", 0.0)):
        s.render.dither_intensity = dither
        for name, im in (("rr", rr), ("other", other)):
            p = os.path.join(d, "%s_%s.png" % (name, k))
            im.save_render(p, scene=s)
            out[name, k] = png_info(p)[3]
    assert out["rr", "d1"] != out["rr", "d0"], "the render result has no dither"
    assert out["other", "d1"] == out["other", "d0"] == out["rr", "d0"], "an image that is not the render result got dither"


def main():
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", fn.__name__, type(e).__name__, e)
    print("PY_TESTS %d passed %d failed" % (len(TESTS) - failed, failed))
    if failed:
        raise SystemExit(1)


main()
