# Makes the sculpt parity meshes: blender -b --factory-startup --python make_meshes.py -- OUT_DIR
import bpy, sys
out = sys.argv[-1]
def clear():
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
def export(name):
    bpy.ops.export_scene.gltf(filepath=f"{out}/{name}.glb", export_format='GLB', use_selection=True, export_yup=True)
clear()
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.5)
o = bpy.context.object; o.name = "sphere"
m = o.modifiers.new("t", 'TRIANGULATE'); bpy.ops.object.modifier_apply(modifier="t")
export("uvsphere64")
clear()
bpy.ops.mesh.primitive_grid_add(x_subdivisions=64, y_subdivisions=64, size=1.0)
o = bpy.context.object; o.name = "grid"
m = o.modifiers.new("t", 'TRIANGULATE'); bpy.ops.object.modifier_apply(modifier="t")
export("grid64")
import random
random.seed(7)
clear()
bpy.ops.mesh.primitive_grid_add(x_subdivisions=64, y_subdivisions=64, size=1.0)
o = bpy.context.object; o.name = "gridnoise"
for v in o.data.vertices:
    v.co.z = random.uniform(-0.01, 0.01)
m = o.modifiers.new("t", 'TRIANGULATE'); bpy.ops.object.modifier_apply(modifier="t")
export("gridnoise64")
