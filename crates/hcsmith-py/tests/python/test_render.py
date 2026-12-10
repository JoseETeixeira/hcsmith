"""Tests of the hcsmith render API (M6 step 0). Run: hcsmith py test_render.py -- TMPDIR

Only the standard library and hcsmith are used. The camera, light and render defaults are those of
Blender 5.2 (``hcsmith._render.DEFAULTS``); the glTF values follow the rules in ``_render.py``.
"""
import json
import math
import os
import sys
import tempfile

import hcsmith

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def tmpdir():
    d = sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else tempfile.mkdtemp(prefix="hcs_render_")
    return d


def gltf_of(scene, name):
    p = os.path.join(tmpdir(), name)
    scene.save(p)
    with open(p) as f:
        return p, json.load(f)


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps * max(1.0, abs(a), abs(b))


@test
def render_settings_defaults_and_storage():
    s = hcsmith.new_scene()
    r = s.render
    assert r.engine == "BLENDER_EEVEE" and r.resolution_x == 1920 and r.resolution_y == 1080, r.to_dict()
    assert r.resolution_percentage == 100 and r.film_transparent is False and r.fps == 24, r.to_dict()
    assert r.image_settings.file_format == "PNG", r.image_settings.to_dict()
    r.resolution_x = 640
    r.resolution_percentage = 50
    r.image_settings.color_mode = "RGB"
    r.fps = 30
    assert r.resolution == (320, 540), r.resolution
    assert s.render.resolution_x == 640 and s.render.image_settings.color_mode == "RGB"
    s.view_settings.view_transform = "Standard"
    s.display.shading.light = "FLAT"
    p, doc = gltf_of(s, "settings.gltf")
    ex = doc["scenes"][doc.get("scene", 0)]["extras"]
    assert ex["hcsmith_render"] == {"resolution_x": 640, "resolution_percentage": 50, "image_settings": {"color_mode": "RGB"}}, ex
    assert ex["hcsmith_view"] == {"view_transform": "Standard"} and ex["hcsmith_shading"] == {"light": "FLAT"}, ex
    s2 = hcsmith.load(p)
    assert s2.render.resolution_x == 640 and s2.render.resolution_y == 1080 and s2.view_settings.view_transform == "Standard"
    try:
        r.no_such_value = 1
        raise AssertionError("unknown render value was accepted")
    except AttributeError:
        pass


@test
def camera_datablock_object_and_gltf():
    s = hcsmith.new_scene()
    cam = hcsmith.data.cameras.new("Cam")
    assert cam.lens == 50.0 and cam.sensor_fit == "AUTO" and cam.users == 0
    cam.lens = 35.0
    ob = s.objects.new("CamOb", cam)
    s.collection.objects.link(ob)
    assert ob.type == "CAMERA", ob.type
    assert ob.data == cam and ob.data.lens == 35.0 and ob.data.name == "Cam", (ob.data, ob.data.lens)
    assert [c.name for c in hcsmith.data.cameras] == ["Cam"]
    ob.data.lens = 85.0
    ob.data.shift_x = 0.1
    s.camera = ob
    assert s.camera == ob
    s.render.resolution_x, s.render.resolution_y = 1000, 500
    ob.data.lens = 85.0  # write again: the glTF values use the render aspect at write time
    p, doc = gltf_of(s, "camera.gltf")
    c = doc["cameras"][0]
    assert c["type"] == "perspective" and c["extras"]["hcsmith_camera"]["lens"] == 85.0, c
    angle = 2 * math.atan(36.0 / (2 * 85.0))
    assert close(c["perspective"]["yfov"], 2 * math.atan(math.tan(angle / 2) / 2.0)), c
    assert close(c["perspective"]["aspectRatio"], 2.0) and c["perspective"]["znear"] == 0.1, c
    s2 = hcsmith.load(p)
    ob2 = s2.objects["CamOb"]
    assert ob2.type == "CAMERA" and ob2.data.lens == 85.0 and ob2.data.shift_x == 0.1
    assert s2.camera == ob2
    ob2.data.type = "ORTHO"
    ob2.data.ortho_scale = 4.0
    c = json.loads(hcsmith._n.node_component(s2._d, ob2._uid, "camera"))
    assert c["type"] == "orthographic" and close(c["orthographic"]["xmag"], 2.0) and close(c["orthographic"]["ymag"], 1.0), c
    try:
        ob2.data.type = "PANO"
        raise AssertionError("PANO was accepted")
    except ValueError:
        pass


@test
def light_datablock_and_khr_lights():
    s = hcsmith.new_scene()
    try:
        hcsmith.data.lights.new("NoType")
        raise AssertionError("lights.new without a type was accepted")
    except TypeError:
        pass
    li = hcsmith.data.lights.new("Spot", "SPOT")
    li.energy = 100.0
    li.color = (1.0, 0.5, 0.25)
    ob = s.objects.new("SpotOb", li)
    s.collection.objects.link(ob)
    assert ob.type == "LIGHT" and ob.data.type == "SPOT" and ob.data.energy == 100.0
    assert close(ob.data.spot_size, math.radians(45.0))
    p, doc = gltf_of(s, "light.gltf")
    assert "KHR_lights_punctual" in doc["extensionsUsed"], doc.get("extensionsUsed")
    l = doc["extensions"]["KHR_lights_punctual"]["lights"][0]
    assert l["type"] == "spot" and l["color"] == [1.0, 0.5, 0.25], l
    outer = math.radians(45.0) / 2
    assert close(l["spot"]["outerConeAngle"], outer) and close(l["spot"]["innerConeAngle"], outer * (1 - 0.15)), l
    s2 = hcsmith.load(p)
    assert s2.objects["SpotOb"].data.energy == 100.0 and [x.name for x in hcsmith.data.lights] == ["Spot"]
    sun = hcsmith.data.lights.new("Sun", "SUN")
    ob3 = s2.objects.new("SunOb", sun)
    s2.collection.objects.link(ob3)
    sun.energy = 3.0
    l = json.loads(hcsmith._n.node_component(s2._d, ob3._uid, "light"))
    assert l["type"] == "directional" and close(l["intensity"], 2049.0), l
    pt = json.loads(hcsmith._n.node_component(s2._d, s2.objects["SpotOb"]._uid, "light"))
    assert close(pt["intensity"], 5435.141306588225), pt  # Blender 5.2 export of a 100 W spot


@test
def worlds_and_scene_world():
    s = hcsmith.new_scene()
    assert s.world is None and len(hcsmith.data.worlds) == 0
    w = hcsmith.data.worlds.new("World")
    w2 = hcsmith.data.worlds.new("World")
    assert w2.name == "World.001", w2.name
    w.color = (0.2, 0.3, 0.4)
    s.world = w
    w.name = "Sky"
    assert s.world == w and s.world.name == "Sky" and s.world.color == [0.2, 0.3, 0.4]
    hcsmith.data.worlds.remove(w2)
    assert [x.name for x in hcsmith.data.worlds] == ["Sky"]
    hcsmith.data.worlds.remove(w)
    assert s.world is None and len(hcsmith.data.worlds) == 0


@test
def python_engine_and_render_op():
    s = hcsmith.new_scene()
    cam = hcsmith.data.cameras.new("Cam")
    ob = s.objects.new("Cam", cam)
    s.collection.objects.link(ob)
    seen = {}

    def engine(scene, cam_ob, st):
        seen.update(st)
        w, h = st["resolution_x"], st["resolution_y"]
        px = []
        for y in range(h):
            px.extend(([1.0, 0.0, 0.0, 1.0] if y == 0 else [0.0, 0.0, 1.0, 1.0]) * w)
        return w, h, px

    hcsmith.register_engine("TEST_FLAT", engine)
    assert "TEST_FLAT" in hcsmith.engines()
    try:
        hcsmith.ops.render.render()
        raise AssertionError("render without scene.camera was accepted")
    except RuntimeError as e:
        assert "camera" in str(e), e
    s.camera = ob
    s.render.engine = "NO_ENGINE"
    try:
        hcsmith.ops.render.render()
        raise AssertionError("unknown engine was accepted")
    except RuntimeError as e:
        assert "TEST_FLAT" in str(e), e
    s.render.engine = "TEST_FLAT"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 8, 4, 50
    out = os.path.join(tmpdir(), "still_####")
    s.render.filepath = out
    assert s.render.frame_path() == out.replace("####", "0001") + ".png"
    assert s.render.still_path() == out + ".png"
    assert hcsmith.ops.render.render(write_still=True) == {"FINISHED"}
    assert seen["resolution_x"] == 4 and seen["resolution_y"] == 2 and seen["extra"]["world"] is None, seen
    im = hcsmith.data.images["Render Result"]
    assert tuple(im.size) == (4, 2), tuple(im.size)
    px = list(im.pixels)
    assert px[0:4] == [0.0, 0.0, 1.0, 1.0] and px[-4:] == [1.0, 0.0, 0.0, 1.0], (px[0:4], px[-4:])
    assert os.path.getsize(out + ".png") > 0
    s.render.filepath = "/tmp/x"
    assert s.render.frame_path(frame=1) == "/tmp/x0001.png" and s.render.still_path() == "/tmp/x.png"
    s.render.filepath = "/tmp/x.png"
    assert s.render.frame_path(frame=1) == "/tmp/x.png0001.png" and s.render.still_path() == "/tmp/x.png"
    # Lane M6-C: ops.render.render is the _render_anim wrapper; without animation=True it calls render_still.
    assert callable(hcsmith.ops.render) and hcsmith.ops.render.render is hcsmith._render_anim.render
    assert hcsmith._render_anim._still is hcsmith._render.render_still


HERE = os.path.dirname(os.path.abspath(__file__))
AXIS = os.path.join(HERE, "..", "..", "..", "..", "testdata", "render")


def mat_close(a, b, eps=1e-5):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)) <= eps


def rows(m):
    return [list(m[r]) for r in range(4)]


@test
def camera_and_light_axis_correction_matches_blender():
    # Blender 5.2 export of a camera and a spot light with children (testdata/render/camera_axis_oracle.py).
    want = json.load(open(os.path.join(AXIS, "camera_axis.json")))["after"]
    s = hcsmith.load(os.path.join(AXIS, "camera_axis.gltf"))
    for name, m in sorted(want.items()):
        got = rows(s.objects[name].matrix_world)
        assert mat_close(got, m), (name, got, m)
    # Save again: the glTF node values are those of the Blender exporter.
    src = json.load(open(os.path.join(AXIS, "camera_axis.gltf")))
    p = os.path.join(tmpdir(), "axis_again.gltf")
    s.save(p)
    out = json.load(open(p))
    by = {n["name"]: n for n in out["nodes"]}
    for n in src["nodes"]:
        o = by[n["name"]]
        for k, d in (("translation", [0, 0, 0]), ("rotation", [0, 0, 0, 1]), ("scale", [1, 1, 1])):
            a, b = n.get(k, d), o.get(k, d)
            if k == "rotation" and sum(x * y for x, y in zip(a, b)) < 0:
                b = [-x for x in b]
            assert all(abs(x - y) <= 1e-5 for x, y in zip(a, b)), (n["name"], k, a, b)
    # A new camera object keeps its Blender transform; its glTF node gets the exporter rotation.
    s2 = hcsmith.new_scene()
    ob = s2.objects.new("NewCam", hcsmith.data.cameras.new("NewCam"))
    s2.collection.objects.link(ob)
    assert mat_close(rows(ob.matrix_world), [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), rows(ob.matrix_world)
    p = os.path.join(tmpdir(), "newcam.gltf")
    s2.save(p)
    n = [x for x in json.load(open(p))["nodes"] if x["name"] == "NewCam"][0]
    r = n["rotation"]
    assert abs(abs(r[0]) - 0.70710678) < 1e-6 and abs(abs(r[3]) - 0.70710678) < 1e-6 and r[0] * r[3] < 0, r


@test
def spec_py_names_the_render_api():
    t = hcsmith.spec()
    assert "## Render API (bpy shape)" in t and "`lens`=50.0" in t and "register_engine" in t, t[-2000:]


def png_ihdr(path):
    import struct
    with open(path, "rb") as f:
        data = f.read(29)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR", path
    w, h, depth, ctype = struct.unpack(">IIBB", data[16:26])
    return w, h, depth, ctype


@test
def save_render_uses_scene_image_settings():
    """``Image.save_render`` writes with ``scene.render.image_settings`` (Blender 5.2): a float image with
    color_depth "8" gives an 8-bit PNG (M6-F fault B: hcsmith wrote 16 bit)."""
    s = hcsmith.new_scene()
    s.view_settings.view_transform = "Standard"
    im = hcsmith.data.images.new("SR", 5, 3, alpha=True, float_buffer=True)
    im.pixels = [0.25, 0.5, 1.2, 0.5] * 15
    isf = s.render.image_settings
    isf.file_format = "PNG"
    d = tmpdir()
    for k, (mode, depth, want) in enumerate((("RGBA", "8", (8, 6)), ("RGB", "8", (8, 2)), ("RGBA", "16", (16, 6)), ("BW", "8", (8, 0)))):
        isf.color_mode = mode
        isf.color_depth = depth
        p = os.path.join(d, "save_render_%d.png" % k)
        im.save_render(p, scene=s)
        assert png_ihdr(p) == (5, 3) + want, (mode, depth, png_ihdr(p))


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
