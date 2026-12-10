"""M6-A gate 2 oracle: blender -b --factory-startup --python camera_gate_oracle.py -- OUT.json

24 cameras (PERSP, ORTHO x sensor_fit AUTO, HORIZONTAL, VERTICAL x 4 frames) with random pose, lens, sensor,
ortho_scale, clip_start and a non-zero shift (seed 6201), and 1000 random points for each camera type.
For each case it writes the Blender camera values, the object location / rotation_euler / scale, matrix_world,
Object.calc_matrix_camera, and for each point bpy_extras.object_utils.world_to_camera_view
(x, y in 0..1 from the lower left, z = depth). The points are in front of the camera.
"""
import json
import math
import random
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

out = sys.argv[sys.argv.index("--") + 1]
rng = random.Random(6201)
sc = bpy.context.scene
cam = bpy.data.cameras.new("gate")
ob = bpy.data.objects.new("gate", cam)
sc.collection.objects.link(ob)
sc.camera = ob
FRAMES = [((1920, 1080), (1.0, 1.0)), ((600, 900), (1.0, 1.0)), ((512, 512), (1.0, 1.0)), ((640, 480), (2.0, 1.0))]
cases = []
for kind in ("PERSP", "ORTHO"):
    for fit in ("AUTO", "HORIZONTAL", "VERTICAL"):
        for res, asp in FRAMES:
            cases.append({"type": kind, "sensor_fit": fit, "res": list(res), "asp": list(asp)})
# 1000 points for each type: 12 cases of each type, 83 or 84 points each.
for i, c in enumerate(cases):
    k = i % 12
    c["n_points"] = 1000 // 12 + (1 if k < 1000 % 12 else 0)
    c["lens"] = rng.uniform(12.0, 200.0)
    c["sensor_width"] = rng.uniform(18.0, 50.0)
    c["sensor_height"] = rng.uniform(12.0, 36.0)
    c["ortho_scale"] = rng.uniform(0.5, 40.0)
    c["clip_start"] = rng.uniform(0.01, 1.0)
    c["clip_end"] = 500.0
    c["shift_x"] = rng.choice((-1, 1)) * rng.uniform(0.02, 0.3)
    c["shift_y"] = rng.choice((-1, 1)) * rng.uniform(0.02, 0.3)
    c["location"] = [rng.uniform(-20.0, 20.0) for _ in range(3)]
    c["rotation_euler"] = [rng.uniform(-math.pi, math.pi) for _ in range(3)]
    c["scale"] = [rng.uniform(0.5, 2.0) for _ in range(3)]
res_out = {"blender": bpy.app.version_string, "seed": 6201, "cases": []}
for c in cases:
    for k in ("type", "sensor_fit", "lens", "sensor_width", "sensor_height", "ortho_scale", "clip_start", "clip_end", "shift_x", "shift_y"):
        setattr(cam, k, c[k])
    ob.location = c["location"]
    ob.rotation_euler = Euler(c["rotation_euler"], "XYZ")
    ob.scale = c["scale"]
    (w, h), (ax, ay) = c["res"], c["asp"]
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x, sc.render.pixel_aspect_y = ax, ay
    bpy.context.view_layer.update()
    mw = ob.matrix_world.normalized()
    frame = cam.view_frame(scene=sc)  # top right, bottom right, bottom left, top left (camera space)
    pts, proj = [], []
    for _ in range(c["n_points"]):
        u, v = rng.uniform(-0.25, 1.25), rng.uniform(-0.25, 1.25)
        d = rng.uniform(2.0 * c["clip_start"], 80.0)
        x0, x1 = frame[2].x, frame[1].x
        y0, y1 = frame[1].y, frame[0].y
        if c["type"] == "PERSP":
            s = d / -frame[0].z
            local = Vector(((x0 + (x1 - x0) * u) * s, (y0 + (y1 - y0) * v) * s, -d))
        else:
            local = Vector((x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, -d))
        p = mw @ local
        pts.append([p.x, p.y, p.z])
        proj.append(list(world_to_camera_view(sc, ob, p)))
    m = ob.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=w, y=h, scale_x=ax, scale_y=ay)
    row = dict(c)
    row.update(matrix_world=[list(r) for r in ob.matrix_world], winmat=[list(r) for r in m], points=pts, proj=proj)
    res_out["cases"].append(row)
with open(out, "w") as f:
    json.dump(res_out, f)
print("WROTE", out, sum(len(c["points"]) for c in res_out["cases"]), "points")
