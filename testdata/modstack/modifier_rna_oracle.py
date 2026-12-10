"""Blender oracle: RNA properties, defaults and enum items of the modifier types of the census.

Run: blender -b --factory-startup --python modifier_rna_oracle.py -- OUT.json
The output makes ``_modstack_defaults.py`` (gen_modstack_defaults.py).
"""
import json
import sys

import bpy

TYPES = ["DECIMATE", "ARMATURE", "TRIANGULATE", "BOOLEAN", "BEVEL", "COLLISION", "REMESH", "CLOTH", "SOLIDIFY",
         "SUBSURF", "SMOOTH", "NODES", "WELD", "WEIGHTED_NORMAL", "MESH_CACHE", "WIREFRAME", "DATA_TRANSFER"]
out_json = sys.argv[sys.argv.index("--") + 1]
me = bpy.data.meshes.new("m")
ob = bpy.data.objects.new("o", me)
bpy.context.scene.collection.objects.link(ob)


def prop_rec(m, p):
    r = {"type": p.type, "readonly": bool(p.is_readonly)}
    v = getattr(m, p.identifier)
    if p.type == "POINTER":
        r["default"] = None
        r["fixed_type"] = p.fixed_type.identifier
    elif p.type == "COLLECTION":
        return None
    elif p.type == "ENUM":
        r["items"] = [i.identifier for i in p.enum_items]
        r["flag"] = bool(p.is_enum_flag)
        r["default"] = sorted(v) if p.is_enum_flag else v
    elif getattr(p, "array_length", 0):
        r["default"] = list(v)
    else:
        r["default"] = v
    if p.type in ("INT", "FLOAT"):
        r["min"], r["max"] = p.hard_min, p.hard_max
        if p.type == "FLOAT":
            r["subtype"] = p.subtype
    return r


base = None
res = {"version": bpy.app.version_string, "types": {}}
for t in TYPES:
    m = ob.modifiers.new("x", t)
    props = {}
    for p in m.bl_rna.properties:
        if p.identifier == "rna_type":
            continue
        r = prop_rec(m, p)
        if r is not None:
            props[p.identifier] = r
    res["types"][t] = {"name": m.name, "class": type(m).__name__, "props": props}
    ob.modifiers.remove(m)
base_ids = set.intersection(*(set(v["props"]) for v in res["types"].values()))
res["common"] = sorted(base_ids)
with open(out_json, "w") as f:
    json.dump(res, f, indent=1, sort_keys=True)
print("ORACLE_OK", len(res["types"]), "types", len(base_ids), "common")
