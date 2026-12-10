"""Make crates/hcsmith-py/python/hcsmith/_modstack_defaults.py from the Blender oracle JSON.

Run: python3 gen_modstack_defaults.py modifier_rna.json OUT.py
"""
import json
import pprint
import sys

src, out = sys.argv[1:3]
d = json.load(open(src))
common = set(d["common"])
types = {}
for t, v in sorted(d["types"].items()):
    props = {}
    for k, p in sorted(v["props"].items()):
        if k in common or p["readonly"]:
            continue
        r = {"type": p["type"], "default": p["default"]}
        for x in ("items", "flag", "fixed_type", "min", "max", "subtype"):
            if x in p:
                r[x] = p[x]
        if r.get("min") is not None and abs(r["min"]) > 1e30:
            del r["min"]
        if r.get("max") is not None and abs(r["max"]) > 1e30:
            del r["max"]
        props[k] = r
    types[t] = {"class": v["class"], "props": props}
with open(out, "w") as f:
    f.write('"""Modifier types of the census: RNA properties, defaults and enum items of Blender %s.\n\n'
            'Made by testdata/modstack/gen_modstack_defaults.py from the blender -b oracle\n'
            'testdata/modstack/modifier_rna_oracle.py. Do not edit."""\n\n' % d["version"])
    f.write("BLENDER_VERSION = %r\n\n" % d["version"])
    f.write("TYPES = ")
    f.write(pprint.pformat(types, width=118, sort_dicts=True))
    f.write("\n")
print("wrote", out, len(types))
