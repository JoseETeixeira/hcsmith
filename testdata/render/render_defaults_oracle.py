"""Blender oracle for the hcsmith render API defaults and the glTF camera and light export rules.

Run: blender -b --factory-startup --python render_defaults_oracle.py -- OUT.json TMPDIR
The output JSON is compared with ``hcsmith._render.DEFAULTS`` and the glTF rules of ``_render.py``.
"""
import json
import math
import os
import sys

import bpy

out_json, tmp = sys.argv[sys.argv.index("--") + 1:][:2]
sc = bpy.context.scene
r = sc.render
res = {"version": bpy.app.version_string}


def rna(struct, names):
    d = {}
    for n in names:
        v = getattr(struct, n)
        d[n] = list(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
    return d


res["render"] = rna(r, ["engine", "resolution_x", "resolution_y", "resolution_percentage", "pixel_aspect_x",
                        "pixel_aspect_y", "film_transparent", "filepath", "use_file_extension", "fps", "fps_base"])
res["render"]["image_settings"] = rna(r.image_settings, ["file_format", "color_mode", "color_depth", "compression"])
res["view_settings"] = rna(sc.view_settings, ["view_transform", "look", "exposure", "gamma"])
res["display_settings"] = rna(sc.display_settings, ["display_device"])
res["shading"] = rna(sc.display.shading, ["type", "light", "color_type", "single_color", "background_type",
                                          "show_shadows", "show_cavity"])
res["world_new"] = rna(bpy.data.worlds.new("W"), ["color"])
res["camera_new"] = rna(bpy.data.cameras.new("C"), ["type", "lens", "sensor_width", "sensor_height", "sensor_fit",
                                                    "ortho_scale", "shift_x", "shift_y", "clip_start", "clip_end"])
res["light_new"] = {}
for t in ("POINT", "SUN", "SPOT", "AREA"):
    li = bpy.data.lights.new("L" + t, t)
    names = ["type", "color", "energy", "shadow_soft_size"]
    names += {"SPOT": ["spot_size", "spot_blend"], "AREA": ["size"], "SUN": ["angle"]}.get(t, [])
    res["light_new"][t] = rna(li, names)

# frame_path rules
res["frame_path"] = {}
for p in ("/tmp/x", "/tmp/x_####", "/tmp/", "/tmp/x.png"):
    r.filepath = p
    res["frame_path"][p] = r.frame_path(frame=1)
r.filepath = "/tmp/"

# glTF export of cameras and lights
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
r.resolution_x, r.resolution_y = 1000, 500


def add(name, data):
    ob = bpy.data.objects.new(name, data)
    sc.collection.objects.link(ob)
    return ob


c = bpy.data.cameras.new("Persp")
c.lens, c.shift_x = 85.0, 0.1
add("Persp", c)
c = bpy.data.cameras.new("PerspVert")
c.lens, c.sensor_fit = 85.0, "VERTICAL"
add("PerspVert", c)
c = bpy.data.cameras.new("Ortho")
c.type, c.ortho_scale = "ORTHO", 4.0
add("Ortho", c)
li = bpy.data.lights.new("Point", "POINT")
li.energy = 1000.0
add("Point", li)
li = bpy.data.lights.new("Spot", "SPOT")
li.energy = 100.0
add("Spot", li)
li = bpy.data.lights.new("Sun", "SUN")
li.energy = 3.0
add("Sun", li)
gl = os.path.join(tmp, "oracle_export.gltf")
bpy.ops.export_scene.gltf(filepath=gl, export_format="GLTF_SEPARATE", export_cameras=True, export_lights=True)
with open(gl) as f:
    doc = json.load(f)
res["gltf_cameras"] = doc.get("cameras", [])
res["gltf_lights"] = doc.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
res["gltf_camera_nodes"] = [{"name": n["name"], "rotation": n.get("rotation")} for n in doc["nodes"] if "camera" in n]
res["w_to_cd_point"] = res["gltf_lights"][0]["intensity"] / 1000.0 if res["gltf_lights"] else None
res["pi"] = math.pi
with open(out_json, "w") as f:
    json.dump(res, f, indent=1, sort_keys=True)
print("ORACLE_OK", out_json)
