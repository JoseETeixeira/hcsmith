"""Tests of lane M6-C (animation render in the bpy shape). Run: hcsmith py test_render_anim.py [-- TMPDIR]

- ``render.render(animation=True)`` writes the Blender frame files (``frame_path``) of ``frame_start``,
  ``frame_end`` and ``frame_step`` for the small skinned glTF of ``testdata/render/frames``.
- The silhouettes (alpha >= 128) agree with the BLENDER_WORKBENCH frames of ``frames_oracle.py`` (IoU >= 0.95).
- FFMPEG: the movie name of Blender (``filepath`` + ``start-end`` + ``.mp4``) when ``ffmpeg`` is on PATH.
- The scene goes back to its frame; an unsupported file format is a NotImplementedError.
"""
import os
import shutil
import struct
import sys
import tempfile
import zlib

import hcsmith
import _hcsmith_native as _n

HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
TESTDATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "testdata", "render", "frames"))
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def png_alpha(path):
    """The alpha bytes of an 8-bit RGBA PNG (no filter tricks needed: the PNG filters are undone here)."""
    data = open(path, "rb").read()
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert depth == 8 and ctype == 6, (depth, ctype)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * 4
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - 4] if i >= 4 else 0
            b = prev[i]
            c = prev[i - 4] if i >= 4 else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(bytes(line[3::4]))
        prev = line
    return b"".join(rows)


def scene_with_camera():
    s = hcsmith.load(os.path.join(TESTDATA, "skin_anim.glb"))
    cd = hcsmith.data.cameras.new("Camera")
    cam = hcsmith.data.objects.new("Camera", cd)
    s.collection.objects.link(cam)
    cam.location = (0.0, -6.0, 1.0)
    cam.rotation_euler = (1.5707963267948966, 0.0, 0.0)
    s.camera = cam
    r = s.render
    r.resolution_x = r.resolution_y = 64
    r.film_transparent = True
    r.engine = "HCSMITH_SOLID"
    return s


@test
def animation_frames_names_and_silhouettes(tmp):
    s = scene_with_camera()
    s.frame_start, s.frame_end, s.frame_step = 1, 10, 3
    s.frame_current = 5
    s.render.filepath = os.path.join(tmp, "a", "frame_####")
    assert hcsmith.ops.render.render(animation=True) == {"FINISHED"}
    assert s.frame_current == 5
    got = sorted(os.listdir(os.path.join(tmp, "a")))
    want = sorted(os.listdir(os.path.join(TESTDATA, "blender")))
    assert got == want, (got, want)
    for n in want:
        a = png_alpha(os.path.join(TESTDATA, "blender", n))
        b = png_alpha(os.path.join(tmp, "a", n))
        inter = sum(1 for x, y in zip(a, b) if x >= 128 and y >= 128)
        union = sum(1 for x, y in zip(a, b) if x >= 128 or y >= 128)
        iou = inter / max(1, union)
        assert iou >= 0.95, (n, iou)


@test
def frame_names_rules(tmp):
    s = scene_with_camera()
    s.render.resolution_x = s.render.resolution_y = 8
    for start, end, step, fp, want in ((0, 5, 2, "g_##_x", ["g_00_x.png", "g_02_x.png", "g_04_x.png"]),
                                       (8, 9, 1, "nohash", ["nohash0008.png", "nohash0009.png"]),
                                       (3, 3, 1, "dot.png", ["dot.png0003.png"])):
        d = os.path.join(tmp, "n_%d" % start)
        s.frame_start, s.frame_end, s.frame_step = start, end, step
        s.render.filepath = os.path.join(d, fp)
        hcsmith.ops.render.render(animation=True)
        assert sorted(os.listdir(d)) == want, (sorted(os.listdir(d)), want)


@test
def movie_name_and_errors(tmp):
    s = scene_with_camera()
    s.render.resolution_x = s.render.resolution_y = 16
    s.frame_start, s.frame_end, s.frame_step = 1, 4, 1
    assert _n.movie_path("/t/vid_", 1, 6, ".mp4", True) == "/t/vid_0001-0006.mp4"
    s.render.filepath = os.path.join(tmp, "m", "vid_")
    s.render.image_settings.file_format = "FFMPEG"
    if _n.ffmpeg_available():
        hcsmith.ops.render.render(animation=True)
        assert os.listdir(os.path.join(tmp, "m")) == ["vid_0001-0004.mp4"]
    s.render.image_settings.file_format = "JPEG"
    try:
        hcsmith.ops.render.render(animation=True)
        raise AssertionError("JPEG must raise")
    except NotImplementedError:
        pass
    try:
        s.frame_step = 0
        raise AssertionError("frame_step 0 must raise")
    except ValueError:
        pass


@test
def frame_set_before_first_mesh_access_keeps_rest_mesh(d):
    """The mesh data of a skinned glTF mesh is the rest mesh of the import also when ``frame_set`` (a pose of the
    joint nodes) comes before the first access to the mesh data (Blender makes the mesh data at the import)."""
    def rest(frame):
        s = hcsmith.load(os.path.join(TESTDATA, "skin_anim.glb"))
        if frame is not None:
            assert all(ob.animation_data is not None for ob in s.objects if ob.type == "ARMATURE")
            s.frame_set(frame)
        return {ob.name: [tuple(v.co) for v in ob.data.vertices] for ob in s.objects if ob.type == "MESH"}
    ref = rest(None)
    assert ref and all(ref.values())
    for f in (5, 10):
        got = rest(f)
        assert got.keys() == ref.keys()
        for k in ref:
            diff = max(abs(x - y) for p, q in zip(ref[k], got[k]) for x, y in zip(p, q))
            assert len(ref[k]) == len(got[k]) and diff == 0.0, (f, k, diff)


@test
def frame_set_before_new_object_keeps_bone_rest(d):
    """A ``frame_set`` (a pose) before a new object (a structure change: the armature is read again) does not change
    the bone rest (``matrix_local``), the pose matrices at a later frame or the evaluated mesh (``to_mesh``)."""
    def state(early):
        s = hcsmith.load(os.path.join(TESTDATA, "skin_anim.glb"))
        arm = [ob for ob in s.objects if ob.type == "ARMATURE"][0]
        assert arm.animation_data is not None
        if early:
            s.frame_set(10)
        cam = hcsmith.data.objects.new("Camera", hcsmith.data.cameras.new("Camera"))
        s.collection.objects.link(cam)
        s.frame_set(5)
        rest = [v for b in arm.data.bones for row in b.matrix_local for v in row]
        pose = [v for pb in arm.pose.bones for row in pb.matrix for v in row]
        me = [v for ob in s.objects if ob.type == "MESH" for vert in ob.to_mesh().vertices for v in vert.co]
        return rest, pose, me
    ref = state(False)
    got = state(True)
    for name, x, y in zip(("rest", "pose", "mesh"), ref, got):
        assert len(x) == len(y) and x, name
        diff = max(abs(p - q) for p, q in zip(x, y))
        assert diff <= 1e-6, (name, diff)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    tmp = argv[0] if argv else tempfile.mkdtemp(prefix="hcsmith_anim_")
    fails = 0
    for t in TESTS:
        d = os.path.join(tmp, t.__name__)
        os.makedirs(d, exist_ok=True)
        try:
            t(d)
            print("ok  ", t.__name__)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", t.__name__, type(e).__name__, e)
    if not argv:
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d/%d passed" % (len(TESTS) - fails, len(TESTS)))
    sys.exit(1 if fails else 0)


main()
