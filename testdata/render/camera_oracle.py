"""Camera oracle (M6 step 0): blender -b --factory-startup --python camera_oracle.py -- OUT.json
Prints the Blender 5.2 camera defaults and, for a set of cameras, the projection of fixed world points
(bpy_extras.object_utils.world_to_camera_view: x, y in 0..1 from the lower left, z = depth) and the
projection matrix (Object.calc_matrix_camera)."""
import bpy, json, sys
from mathutils import Vector, Euler
from bpy_extras.object_utils import world_to_camera_view
out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
cam = bpy.data.cameras.new("probe")
d = {k: getattr(cam, k) for k in ("type", "lens", "sensor_width", "sensor_height", "sensor_fit", "ortho_scale", "shift_x", "shift_y", "clip_start", "clip_end", "lens_unit")}
res = {"defaults": d, "cases": []}
ob = bpy.data.objects.new("cam", cam); sc.collection.objects.link(ob); sc.camera = ob
pts = [(0, 0, 0), (1, 0.5, 0.25), (-0.7, 2.0, 1.2), (0.3, -0.4, -0.9)]
cases = [
    dict(name="persp_default", type="PERSP", loc=(4, -5, 3), rot=(60, 0, 40), res=(640, 480), asp=(1, 1)),
    dict(name="persp_lens85_shift", type="PERSP", lens=85, shift=(0.1, -0.05), loc=(0, -8, 1), rot=(85, 0, 0), res=(512, 768), asp=(1, 1)),
    dict(name="persp_fit_vert", type="PERSP", lens=35, fit="VERTICAL", loc=(3, -3, 2), rot=(70, 0, 45), res=(800, 600), asp=(1, 1)),
    dict(name="ortho_scale4", type="ORTHO", ortho=4.0, loc=(0, -10, 0.5), rot=(90, 0, 0), res=(512, 512), asp=(1, 1)),
    dict(name="ortho_tall_aspect", type="ORTHO", ortho=3.0, shift=(0.2, 0.0), loc=(5, 0, 1), rot=(90, 0, 90), res=(300, 500), asp=(2, 1)),
]
for c in cases:
    cam.type = c["type"]; cam.lens = c.get("lens", 50.0); cam.sensor_fit = c.get("fit", "AUTO")
    cam.ortho_scale = c.get("ortho", 6.0); cam.shift_x, cam.shift_y = c.get("shift", (0.0, 0.0))
    ob.location = c["loc"]; ob.rotation_euler = Euler([v * 3.141592653589793 / 180 for v in c["rot"]], "XYZ")
    sc.render.resolution_x, sc.render.resolution_y = c["res"]; sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x, sc.render.pixel_aspect_y = c["asp"]
    bpy.context.view_layer.update()
    m = ob.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=c["res"][0], y=c["res"][1], scale_x=c["asp"][0], scale_y=c["asp"][1])
    res["cases"].append(dict(c, world=[list(r) for r in ob.matrix_world], winmat=[list(r) for r in m],
                             proj=[list(world_to_camera_view(sc, ob, Vector(p))) for p in pts], points=pts))
json.dump(res, open(out, "w"), indent=1)
print("WROTE", out)
