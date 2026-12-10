"""Tests of lane M6-A (Workbench engine and camera API). Run: hcsmith py test_render_workbench.py [-- TMPDIR]

Gate 2 (camera), path B: cameras made with the hcsmith bpy API (data.cameras.new, objects.new, location,
rotation_euler, scale, scene.render) against Blender 5.2 world_to_camera_view and calc_matrix_camera
(testdata/render/workbench/camera_gate_oracle.json). Limits: 0.01 px in x and y, depth 1e-5 relative,
matrices 1e-5 relative.
"""
import json
import math
import os
import sys

import hcsmith
from hcsmith.bpy_extras.object_utils import world_to_camera_view
from hcsmith._render_workbench import world_to_camera_view_many

HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
TESTDATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "testdata", "render", "workbench"))
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def camera_scene(c):
    s = hcsmith.new_scene()
    hcsmith.context.scene = s
    cam = hcsmith.data.cameras.new("gate")
    for k in ("type", "sensor_fit", "lens", "sensor_width", "sensor_height", "ortho_scale", "clip_start", "clip_end", "shift_x", "shift_y"):
        setattr(cam, k, c[k])
    ob = hcsmith.data.objects.new("gate", cam)
    s.collection.objects.link(ob)
    s.camera = ob
    ob.location = c["location"]
    ob.rotation_euler = c["rotation_euler"]
    ob.scale = c["scale"]
    r = s.render
    r.resolution_x, r.resolution_y = c["res"]
    r.resolution_percentage = 100
    r.pixel_aspect_x, r.pixel_aspect_y = c["asp"]
    hcsmith.context.view_layer.update()
    return s, ob


@test
def gate2_camera_api_matches_blender():
    with open(os.path.join(TESTDATA, "camera_gate_oracle.json")) as f:
        o = json.load(f)
    worst = {"PERSP": 0.0, "ORTHO": 0.0}
    count = {"PERSP": 0, "ORTHO": 0}
    worst_mat = worst_mw = 0.0
    fails = []
    for ci, c in enumerate(o["cases"]):
        s, ob = camera_scene(c)
        (w, h), (ax, ay) = c["res"], c["asp"]
        mw = ob.matrix_world
        for r in range(4):
            for k in range(4):
                worst_mw = max(worst_mw, abs(mw[r][k] - c["matrix_world"][r][k]))
        m = ob.calc_matrix_camera(hcsmith.context.evaluated_depsgraph_get(), x=w, y=h, scale_x=ax, scale_y=ay)
        for r in range(4):
            for k in range(4):
                b = c["winmat"][r][k]
                worst_mat = max(worst_mat, abs(m[r][k] - b) / max(1.0, abs(b)))
        got = world_to_camera_view_many(s, ob, c["points"])
        one = world_to_camera_view(s, ob, c["points"][0])
        assert tuple(one) == tuple(hcsmith.math.Vector(got[0])), (one, got[0])
        for p, g, e in zip(c["points"], got, c["proj"]):
            dx = abs(g[0] - e[0]) * w
            dy = abs(g[1] - e[1]) * h
            dz = abs(g[2] - e[2])
            worst[c["type"]] = max(worst[c["type"]], dx, dy)
            count[c["type"]] += 1
            if dx > 0.01 or dy > 0.01 or dz > 1e-5 * max(1.0, abs(e[2])):
                fails.append("case %d %s: dx %.5f dy %.5f dz %.2e" % (ci, p, dx, dy, dz))
    print("GATE2 path B: PERSP %d points worst %.5f px; ORTHO %d points worst %.5f px; calc_matrix_camera worst %.2e;"
          " matrix_world worst abs diff %.2e" % (count["PERSP"], worst["PERSP"], count["ORTHO"], worst["ORTHO"], worst_mat, worst_mw))
    assert count == {"PERSP": 1000, "ORTHO": 1000}, count
    assert worst_mat <= 1e-5, worst_mat
    assert not fails, "%d points out of limits:\n%s" % (len(fails), "\n".join(fails[:20]))


@test
def camera_angle_and_view_frame():
    s = hcsmith.new_scene()
    hcsmith.context.scene = s
    cam = hcsmith.data.cameras.new("c")
    assert abs(cam.angle - 2 * math.atan(18.0 / 50.0)) < 1e-12
    cam.angle = math.radians(68.0)
    assert abs(cam.lens - 18.0 / math.tan(math.radians(34.0))) < 1e-9, cam.lens
    cam.sensor_fit = "VERTICAL"
    cam.angle = math.radians(40.0)
    assert abs(cam.lens - 12.0 / math.tan(math.radians(20.0))) < 1e-9, cam.lens
    f = cam.view_frame()
    assert len(f) == 4 and abs(f[0].x - 0.5) < 1e-6 and abs(f[2].y + 0.5) < 1e-6, f
    s.render.resolution_x, s.render.resolution_y = 1000, 500
    f = cam.view_frame(scene=s)
    # VERTICAL fit, wide frame: x = 0.5 * 2, y = 0.5.
    assert abs(f[0].x - 1.0) < 1e-6 and abs(f[0].y - 0.5) < 1e-6, f


@test
def workbench_render_flat_cavity_and_gaps():
    s = hcsmith.new_scene()
    hcsmith.context.scene = s
    me = s.meshes.new("cube")
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    ob = s.objects.new("cube", me)
    s.collection.objects.link(ob)
    cd = hcsmith.data.cameras.new("cam")
    cam = hcsmith.data.objects.new("cam", cd)
    s.collection.objects.link(cam)
    s.camera = cam
    cam.location = (6.0, -6.0, 4.0)
    cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
    s.render.engine = "BLENDER_WORKBENCH"
    s.render.resolution_x, s.render.resolution_y = 48, 32
    s.render.film_transparent = True
    sh = s.display.shading
    sh.light = "FLAT"
    sh.color_type = "SINGLE"
    sh.single_color = (1.0, 0.0, 0.0)
    s.display.render_aa = "OFF"
    assert s.display.render_aa == "OFF"
    assert abs(s.display.matcap_ssao_distance - 0.2) < 1e-7 and s.display.matcap_ssao_samples == 16
    hcsmith.ops.render.render()
    px = hcsmith.data.images["Render Result"].pixels
    centre = 4 * (16 * 48 + 24)
    assert [round(x, 4) for x in px[centre:centre + 4]] == [1.0, 0.0, 0.0, 1.0], px[centre:centre + 4]
    assert px[3] == 0.0, px[:4]
    # STUDIO light with the cavity: the cube is lit, and the frame differs from the frame without the cavity.
    sh.light = "STUDIO"
    s.display.render_aa = "5"
    hcsmith.ops.render.render()
    a = list(hcsmith.data.images["Render Result"].pixels)
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    s.display.matcap_ssao_distance = 0.5
    hcsmith.ops.render.render()
    b = list(hcsmith.data.images["Render Result"].pixels)
    assert a != b
    # GAPs: a clear NotImplementedError text.
    sh.show_cavity = False
    for name, value in (("light", "MATCAP"), ("show_shadows", True)):
        old = getattr(sh, name)
        setattr(sh, name, value)
        try:
            hcsmith.ops.render.render()
        except Exception as e:  # noqa: BLE001
            assert "NotImplementedError" in "%s %s" % (type(e).__name__, e), e
        else:
            raise AssertionError("%s = %r rendered" % (name, value))
        setattr(sh, name, old)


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
            print("FAIL", fn.__name__, e)
    print("%d passed, %d failed" % (len(TESTS) - failed, failed))
    sys.exit(1 if failed else 0)


main()
