"""M6-C test data (blender -b only): a small skinned mesh with one action, and the Blender frames.

blender -b --factory-startup --python frames_oracle.py -- OUTDIR

Writes OUTDIR/skin_anim.glb (a 12-segment tube of 2 m, two bones, a 10-frame action: the root moves along X
and the second bone bends 90 degrees about X; scene fps 24) and the BLENDER_WORKBENCH frames
OUTDIR/blender/frame_####.png (64 x 64, film_transparent, frames 1 to 10 step 3) of the camera
(0, -6, 1) with rotation_euler (90, 0, 0) degrees, lens 50.
"""
import math
import os
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.3, depth=2.0, location=(0, 0, 1))
ob = bpy.context.object
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.loopcut_slide(MESH_OT_loopcut={"number_cuts": 7, "edge_index": 1})
bpy.ops.object.mode_set(mode="OBJECT")
arm_data = bpy.data.armatures.new("Rig")
arm = bpy.data.objects.new("Rig", arm_data)
sc.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
b1 = arm_data.edit_bones.new("lower")
b1.head, b1.tail = (0, 0, 0), (0, 0, 1)
b2 = arm_data.edit_bones.new("upper")
b2.head, b2.tail = (0, 0, 1), (0, 0, 2)
b2.parent = b1
b2.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")
g1 = ob.vertex_groups.new(name="lower")
g2 = ob.vertex_groups.new(name="upper")
for v in ob.data.vertices:
    t = min(1.0, max(0.0, (v.co.z - 0.7) / 0.6))
    if t < 1.0:
        g1.add([v.index], 1.0 - t, "REPLACE")
    if t > 0.0:
        g2.add([v.index], t, "REPLACE")
ob.parent = arm
ob.modifiers.new("Armature", "ARMATURE").object = arm
pb = arm.pose.bones
for f, x, ang in ((1, 0.0, 0.0), (10, 0.5, 90.0)):
    pb["lower"].location = (x, 0, 0)
    pb["upper"].rotation_quaternion = (math.cos(math.radians(ang) / 2), math.sin(math.radians(ang) / 2), 0, 0)
    pb["lower"].keyframe_insert("location", frame=f)
    pb["upper"].keyframe_insert("rotation_quaternion", frame=f)
sc.frame_start, sc.frame_end = 1, 10
os.makedirs(out, exist_ok=True)
glb = os.path.join(out, "skin_anim.glb")
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", export_animations=True, export_animation_mode="ACTIONS",
                          export_skins=True, export_cameras=False, export_lights=False, export_materials="NONE")
# Render the frames of the GLB as a user does: a new scene, the glTF import, a camera.
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=glb)
cd = bpy.data.cameras.new("Camera")
cam = bpy.data.objects.new("Camera", cd)
sc.collection.objects.link(cam)
cam.location = (0.0, -6.0, 1.0)
cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
sc.camera = cam
r = sc.render
r.engine = "BLENDER_WORKBENCH"
r.resolution_x = r.resolution_y = 64
r.film_transparent = True
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
sc.frame_start, sc.frame_end, sc.frame_step = 1, 10, 3
r.filepath = os.path.join(out, "blender", "frame_####")
bpy.ops.render.render(animation=True)
print("FRAMES_ORACLE", sorted(os.listdir(os.path.join(out, "blender"))))
