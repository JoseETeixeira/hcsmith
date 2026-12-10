"""Blender oracle: the glTF axis correction of camera and light nodes (and their children).

Run: blender -b --factory-startup --python camera_axis_oracle.py -- OUTDIR
Writes OUTDIR/camera_axis.gltf (+ .bin) and OUTDIR/camera_axis.json: the matrix_world of each object
in Blender before the export and after a new import of the file (row major).
"""
import json
import os
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def add(name, data, loc, rot, scale=(1, 1, 1), parent=None):
    ob = bpy.data.objects.new(name, data)
    sc.collection.objects.link(ob)
    ob.location, ob.rotation_euler, ob.scale = loc, rot, scale
    if parent is not None:
        ob.parent = parent
    return ob


def cube(name):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
    return me


cam = add("Cam", bpy.data.cameras.new("Cam"), (1, 2, 3), (0.3, 0.2, 0.9))
add("CamChild", cube("CamChild"), (0.5, 0.0, -1.0), (0.1, 0.0, 0.0), parent=cam)
lamp = add("Lamp", bpy.data.lights.new("Lamp", "SPOT"), (-2, 1, 4), (0.5, -0.3, 0.2), (1, 1, 1))
add("LampChild", cube("LampChild"), (0.0, 0.3, 0.2), (0.0, 0.2, 0.4), (1.0, 2.0, 1.0), parent=lamp)
add("Plain", cube("Plain"), (0.0, 0.0, 1.0), (0.0, 0.0, 0.5))
add("CamScaled", bpy.data.cameras.new("CamScaled"), (0, -3, 1), (1.2, 0.0, 0.0), (1.0, 2.0, 3.0))
bpy.context.view_layer.update()


def mats():
    return {o.name: [list(r) for r in o.matrix_world] for o in sc.objects}


before = mats()
gl = os.path.join(out, "camera_axis.gltf")
bpy.ops.export_scene.gltf(filepath=gl, export_format="GLTF_SEPARATE", export_cameras=True, export_lights=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=gl)
sc = bpy.context.scene
bpy.context.view_layer.update()
after = mats()
with open(os.path.join(out, "camera_axis.json"), "w") as f:
    json.dump({"version": bpy.app.version_string, "before": before, "after": after}, f, indent=1, sort_keys=True)
print("ORACLE_OK", sorted(after))
