"""M6-A gate 1 driver (R1 silhouettes). The same script runs in both programs:

    blender -b --factory-startup --python gate_sil.py -- far CELLS.json OUTDIR
    blender -b --factory-startup --python gate_sil.py -- cloth LIST.txt OUTDIR
    hcsmith py gate_sil.py -- (the same arguments)

It writes one RGBA PNG for each view (film_transparent on): OUTDIR/<key>/<object>_<view>.png. The mask analysis
(IoU, the far-LOD silhouette error and the LOD pick) is in gate_sil_compare.py, the same for both programs.

far: the camera and shading of a far-LOD silhouette check (FLAT,
SINGLE white, no backface culling, render_aa OFF, VERTICAL fit, clip 1..20000, the 68 degree game camera angle,
8 azimuths x (eye, hill15) at 240 m, the resolution formula). CELLS.json: [{key, source, candidates: [[budget,
path]]}]. Each object renders alone (hide_render on the others).
cloth: for each GLB (key = the line number): clay views (clay_front, clay_side: ORTHO, STUDIO, VERTEX, cavity WORLD),
body preview views (preview_front, preview_side, preview_back: ORTHO, STUDIO, TEXTURE) and review cameras
(npc_front, npc_three, npc_back, npc_torso: PERSP 50 and 60 mm) rendered with BLENDER_WORKBENCH.
"""
import json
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
mode, inp, out = args[0], args[1], args[2]
PIXELS_PER_UNIT_AT_1 = 1080.0 / (2.0 * math.tan(math.radians(34.0)))


def new_scene():
    if HC:
        s = bpy.new_scene()
        bpy.context.scene = s
        return s
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def import_glb(sc, path):
    if HC:
        return [o for o in sc.import_file(path) if o.type == "MESH"]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=False)
    return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]


def bounds(objs):
    lo, hi = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector([min(a, b) for a, b in zip(lo, w)])
            hi = Vector([max(a, b) for a, b in zip(hi, w)])
    return lo, hi


def camera(sc, name="cam"):
    cd = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def render(sc, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def far():
    cells = json.load(open(inp))
    for cell in cells:
        resolution = int(math.ceil(max(640.0, 200.0 * PIXELS_PER_UNIT_AT_1 / 240.0) / 16.0) * 16)
        resolution = min(resolution, 1280)
        sc = new_scene()
        sc.render.engine = "BLENDER_WORKBENCH"
        sh = sc.display.shading
        sh.light = "FLAT"
        sh.color_type = "SINGLE"
        sh.single_color = (1.0, 1.0, 1.0)
        sh.show_backface_culling = False
        sc.display.render_aa = "OFF"
        sc.render.resolution_x = sc.render.resolution_y = resolution
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = True
        sc.view_settings.view_transform = "Standard"
        cam = camera(sc, "far")
        cam.data.sensor_fit = "VERTICAL"
        cam.data.clip_start = 1.0
        cam.data.clip_end = 20000.0
        objects = {"source": import_glb(sc, cell["source"])}
        for budget, path in cell["candidates"]:
            objects["t%d" % budget] = import_glb(sc, path)
        low, high = bounds(objects["source"])
        centre = (low + high) / 2.0
        views = []
        for k in range(8):
            angle = 2.0 * math.pi * k / 8
            flat = Vector((math.cos(angle), math.sin(angle), 0.0))
            eye = centre + flat * 240.0
            eye.z = low.z + 8.0
            views.append(("a%d_eye" % k, eye))
            eye = centre + flat * 240.0 * math.cos(math.radians(15.0))
            eye.z = centre.z + 240.0 * math.sin(math.radians(15.0))
            views.append(("a%d_hill15" % k, eye))
        for name, obs in objects.items():
            for other in objects.values():
                for o in other:
                    o.hide_render = other is not obs
            for vname, eye in views:
                cam.location = eye
                cam.rotation_euler = (centre - eye).to_track_quat("-Z", "Y").to_euler()
                cam.data.angle = 2.0 * math.atan(resolution / 1080.0 * math.tan(math.radians(34.0)))
                render(sc, os.path.join(out, cell["key"], "%s_%s.png" % (name, vname)))
        print("FAR", cell["key"], len(objects), "objects")


def cloth():
    paths = [l.strip() for l in open(inp) if l.strip() and not l.startswith("#")]
    for k, path in enumerate(paths):
        key = "g%d" % k
        # Matrix clay views (blender_clay.py).
        sc = new_scene()
        obs = [o for o in import_glb(sc, path) if o.visible_get()]
        sc.render.engine = "BLENDER_WORKBENCH"
        sh = sc.display.shading
        sh.light = "STUDIO"
        sh.color_type = "VERTEX"
        sh.show_cavity = True
        sh.cavity_type = "WORLD"
        sc.render.resolution_x, sc.render.resolution_y = 720, 1080
        sc.render.film_transparent = True
        sc.view_settings.view_transform = "Standard"
        sc.world = bpy.data.worlds.new("clay")
        cam = camera(sc)
        cam.data.type = "ORTHO"
        lo, hi = bounds(obs)
        centre = (lo + hi) / 2
        cam.data.ortho_scale = max(hi.z - lo.z, hi.x - lo.x, hi.y - lo.y) * 1.08
        for vname, loc, rot in (("clay_front", (centre.x, lo.y - 3.0, centre.z), (1.5708, 0, 0)),
                                ("clay_side", (hi.x + 3.0, centre.y, centre.z), (1.5708, 0, 1.5708))):
            cam.location = loc
            cam.rotation_euler = rot
            render(sc, os.path.join(out, key, "%s.png" % vname))
        # Body preview views (blender_preview.py).
        sc = new_scene()
        obs = [o for o in import_glb(sc, path) if o.visible_get()]
        lo, hi = bounds(obs)
        centre = (lo + hi) / 2
        height = hi.z - lo.z
        sc.render.engine = "BLENDER_WORKBENCH"
        sh = sc.display.shading
        sh.light = "STUDIO"
        sh.color_type = "TEXTURE"
        sh.show_backface_culling = False
        sc.render.resolution_x, sc.render.resolution_y = int(900 * 0.75), 900
        sc.render.film_transparent = True
        sc.view_settings.view_transform = "Standard"
        world = bpy.data.worlds.new("World")
        sc.world = world
        world.color = (0.18, 0.18, 0.2)
        cam = camera(sc, "Camera")
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = max(height, (hi.x - lo.x) * 1.33, (hi.y - lo.y) * 1.33) * 1.06
        for vname, offset, yaw in (("preview_front", Vector((0, -6, 0)), 0.0), ("preview_side", Vector((6, 0, 0)), 90.0),
                                   ("preview_back", Vector((0, 6, 0)), 180.0)):
            cam.location = centre + offset
            cam.rotation_euler = (math.radians(90), 0, math.radians(yaw))
            render(sc, os.path.join(out, key, "%s.png" % vname))
        # Review cameras (PERSP), Workbench defaults.
        sc = new_scene()
        obs = [o for o in import_glb(sc, path) if o.visible_get()]
        lo, hi = bounds(obs)
        centre = (lo + hi) / 2
        tall = hi.z - lo.z
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.render.resolution_x, sc.render.resolution_y = 640, 900
        sc.render.film_transparent = True
        sc.view_settings.view_transform = "Standard"
        cam = camera(sc, "Camera")
        for vname, (x, y), zf, df, lens in (("npc_front", (0.0, 1.0), 0.5, 1.9, 50), ("npc_three", (0.62, 0.78), 0.5, 1.9, 50),
                                            ("npc_back", (0.0, -1.0), 0.5, 1.9, 50), ("npc_torso", (0.62, 0.78), 0.62, 1.15, 60)):
            target = Vector((centre.x, centre.y, lo.z + tall * zf))
            cam.data.lens = lens
            cam.location = target + Vector((x * tall * df, -y * tall * df, 0.0))
            cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
            render(sc, os.path.join(out, key, "%s.png" % vname))
        print("CLOTH", key, path)


far() if mode == "far" else cloth()
