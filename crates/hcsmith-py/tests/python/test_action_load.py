"""Tests of lane M6-I (the glTF animations are actions for a frame_set right after the load).
Run: hcsmith py test_action_load.py [-- TMPDIR]

- ``scene.frame_set(N)`` right after ``hcsmith.load`` poses the armature with the first glTF animation (the
  importer assigns it), with no access to ``animation_data`` or ``hcsmith.data.actions`` before.
- The pose is the same as when the script reads ``animation_data`` first.
- A save after only ``frame_set`` keeps the glTF animations of the file as they are.
- ``frame_set`` on a scene without glTF animations does nothing to the actions.
"""
import json
import os
import shutil
import struct
import sys
import tempfile

import hcsmith

HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
GLB = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "testdata", "render", "frames", "skin_anim.glb"))
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def pose(scene):
    out = []
    for ob in sorted((o for o in scene.objects if o.type == "ARMATURE"), key=lambda o: o.name):
        mw = ob.matrix_world
        for pb in ob.pose.bones:
            m = mw @ pb.matrix
            out.extend(m[r][c] for r in range(4) for c in range(4))
    return out


def glb_animations(path):
    with open(path, "rb") as f:
        head = f.read(20)
        n = struct.unpack("<I", head[12:16])[0]
        return json.loads(f.read(n)).get("animations", [])


@test
def frame_set_right_after_load_poses_armature(d):
    s = hcsmith.load(GLB)
    rest = pose(s)
    assert rest
    got = {}
    for f in (1, 5, 10):
        s.frame_set(f)
        got[f] = pose(s)
    assert "_hcs_animdata" in s.__dict__ and s.__dict__["_hcs_animdata"], "frame_set made no animation data"
    moved = max(abs(a - b) for a, b in zip(got[5], got[1]))
    assert moved > 1e-3, ("frame_set did not pose the armature", moved)
    # The reference: the script reads animation_data first (the actions exist before the frame_set).
    r = hcsmith.load(GLB)
    assert all(ob.animation_data is not None and ob.animation_data.action is not None
               for ob in r.objects if ob.type == "ARMATURE")
    for f in (1, 5, 10):
        r.frame_set(f)
        diff = max(abs(a - b) for a, b in zip(pose(r), got[f]))
        assert diff <= 1e-6, (f, diff)


@test
def actions_of_load_are_the_glTF_animations(d):
    s = hcsmith.load(GLB)
    s.frame_set(3)
    names = [a.name for a in hcsmith.data.actions]
    assert names == [a["name"] for a in glb_animations(GLB)], names
    arm = [ob for ob in s.objects if ob.type == "ARMATURE"][0]
    assert arm.animation_data.action.name == names[0]


@test
def save_after_frame_set_keeps_animations(d):
    a = os.path.join(d, "a.glb")
    b = os.path.join(d, "b.glb")
    hcsmith.load(GLB).save(a)
    s = hcsmith.load(GLB)
    s.frame_set(7)
    s.save(b)
    assert glb_animations(a) == glb_animations(b)
    assert glb_animations(b), "no animations"


@test
def frame_set_on_scene_without_animations(d):
    s = hcsmith.new_scene()
    s.frame_set(4)
    assert s.frame_current == 4
    assert len(hcsmith.data.actions) == 0


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    tmp = argv[0] if argv else tempfile.mkdtemp(prefix="hcsmith_actload_")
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
