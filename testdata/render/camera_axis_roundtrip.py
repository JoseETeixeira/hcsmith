"""Round trip of the camera and light axis correction (hcsmith -> glTF -> Blender).

1. hcsmith py camera_axis_roundtrip.py -- OUTDIR   (the oracle scene with the hcsmith API -> OUTDIR/hcs_axis.gltf;
   and camera_axis.gltf loaded and saved again -> OUTDIR/hcs_again.gltf)
2. blender -b --factory-startup --python camera_axis_roundtrip.py -- OUTDIR   (imports both files and compares
   each matrix_world with camera_axis.json "before"; prints ROUNDTRIP PASS/FAIL lines)
"""
import json
import math
import os
import sys

out = sys.argv[sys.argv.index("--") + 1]
HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import bpy
    BLENDER = True
except ImportError:
    import hcsmith
    BLENDER = False

if not BLENDER:
    s = hcsmith.new_scene()

    def add(name, data, loc, rot, scale=(1, 1, 1), parent=None):
        ob = s.objects.new(name, data)
        s.collection.objects.link(ob)
        if parent is not None:
            ob.parent = parent
        ob.rotation_mode = "XYZ"
        ob.location, ob.rotation_euler, ob.scale = loc, rot, scale
        return ob

    def tri(name):
        me = s.meshes.new(name)
        me.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
        return me

    cam = add("Cam", hcsmith.data.cameras.new("Cam"), (1, 2, 3), (0.3, 0.2, 0.9))
    add("CamChild", tri("CamChild"), (0.5, 0.0, -1.0), (0.1, 0.0, 0.0), parent=cam)
    lamp = add("Lamp", hcsmith.data.lights.new("Lamp", "SPOT"), (-2, 1, 4), (0.5, -0.3, 0.2))
    add("LampChild", tri("LampChild"), (0.0, 0.3, 0.2), (0.0, 0.2, 0.4), (1.0, 2.0, 1.0), parent=lamp)
    add("Plain", tri("Plain"), (0.0, 0.0, 1.0), (0.0, 0.0, 0.5))
    add("CamScaled", hcsmith.data.cameras.new("CamScaled"), (0, -3, 1), (1.2, 0.0, 0.0), (1.0, 2.0, 3.0))
    s.save(os.path.join(out, "hcs_axis.gltf"))
    hcsmith.load(os.path.join(HERE, "camera_axis.gltf")).save(os.path.join(out, "hcs_again.gltf"))
    print("WROTE", out)
else:
    want = json.load(open(os.path.join(HERE, "camera_axis.json")))["before"]
    for f in ("hcs_axis.gltf", "hcs_again.gltf"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=os.path.join(out, f))
        bpy.context.view_layer.update()
        for name, m in sorted(want.items()):
            ob = bpy.data.objects.get(name)
            if ob is None:
                print("ROUNDTRIP FAIL", f, name, "missing")
                continue
            d = max(abs(x - y) for r, rw in zip(ob.matrix_world, m) for x, y in zip(r, rw))
            print("ROUNDTRIP", "PASS" if d <= 1e-5 else "FAIL", f, name, "max %.2g" % d)
