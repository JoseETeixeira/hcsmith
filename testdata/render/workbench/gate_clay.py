"""M6-A gate 3 driver (clay colour). The same script runs in both programs:

    blender -b --factory-startup --python gate_clay.py -- LIST.txt OUTDIR
    hcsmith py gate_clay.py -- LIST.txt OUTDIR

LIST.txt: one GLB path per line. For each file it writes OUTDIR/NNN.png: BLENDER_WORKBENCH, light STUDIO,
color_type SINGLE, a new world, view transform Standard, 512 x 512, a PERSP 50 mm camera from direction
(1, -1, 0.8) on the centre of the world bounds (visible mesh objects), at 2.2 x the bounds radius / tan(half angle).
Options after OUTDIR: key=value pairs of scene.display.shading (for example light=FLAT) and aa=<render_aa>.
"""
import math
import os
import sys

try:
    import bpy
    from mathutils import Vector
    HC = False
except ImportError:
    import hcsmith as bpy
    from hcsmith.math import Vector
    HC = True

args = sys.argv[sys.argv.index("--") + 1:]
paths = [l.strip() for l in open(args[0]) if l.strip() and not l.startswith("#")]
out = args[1]
opts = dict(a.split("=", 1) for a in args[2:])
os.makedirs(out, exist_ok=True)


def scene_for(path):
    if HC:
        s = bpy.new_scene()
        bpy.context.scene = s
        s.import_file(path)
        return s
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    return bpy.context.scene


for k, path in enumerate(paths):
    sc = scene_for(path)
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for ob in sc.objects:
        if ob.type != "MESH" or not ob.visible_get() or ob.hide_render:
            continue
        mw = ob.matrix_world
        for c in ob.bound_box:
            w = mw @ Vector(c)
            lo = [min(a, b) for a, b in zip(lo, w)]
            hi = [max(a, b) for a, b in zip(hi, w)]
    centre = Vector([(a + b) / 2 for a, b in zip(lo, hi)])
    radius = max(1e-6, 0.5 * math.sqrt(sum((b - a) ** 2 for a, b in zip(lo, hi))))
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "SINGLE"
    for key, v in opts.items():
        if key == "aa":
            sc.display.render_aa = v
        else:
            setattr(sh, key, v)
    sc.render.resolution_x = sc.render.resolution_y = 512
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    sc.world = bpy.data.worlds.new("World")
    cd = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    d = Vector((1.0, -1.0, 0.8)).normalized()
    dist = 2.2 * radius / math.tan(cd.angle * 0.5)
    cd.clip_start = max(0.01, dist - 2.0 * radius) * 0.5
    cd.clip_end = dist + 4.0 * radius
    cam.location = centre + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(out, "%03d.png" % k)
    bpy.ops.render.render(write_still=True)
    print("CLAY", k, path)
