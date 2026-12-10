"""M6-A gate 3 analysis: python3 gate_clay_compare.py BLENDER_DIR HCSMITH_DIR [LIST.txt] > report.json

Needs numpy and Pillow. For every PNG of BLENDER_DIR: the PSNR of the 8-bit RGB pixels of the full frame (peak 255)
against the same file of HCSMITH_DIR. Limit (GATE.md): PSNR >= 40 dB on each mesh. It prints "GATE3 ..." to stderr.
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image

LIMIT_DB = 40.0


def main():
    bl, hc = sys.argv[1], sys.argv[2]
    paths = []
    if len(sys.argv) > 3:
        paths = [l.strip() for l in open(sys.argv[3]) if l.strip() and not l.startswith("#")]
    rows = []
    for i, f in enumerate(sorted(x for x in os.listdir(bl) if x.endswith(".png"))):
        a = np.asarray(Image.open(os.path.join(bl, f)).convert("RGB")).astype(np.float64)
        b = np.asarray(Image.open(os.path.join(hc, f)).convert("RGB")).astype(np.float64)
        mse = float(((a - b) ** 2).mean())
        psnr = 10.0 * math.log10(255.0 ** 2 / mse) if mse > 0 else math.inf
        rows.append({"file": f, "mesh": paths[i] if i < len(paths) else None, "psnr_db": psnr,
                     "max_abs": int(np.abs(a - b).max()), "pass": psnr >= LIMIT_DB})
    fails = sum(not r["pass"] for r in rows)
    low = min((r["psnr_db"] for r in rows), default=math.nan)
    print("GATE3 meshes %d min PSNR %.2f dB fails %d %s" % (len(rows), low, fails, "PASS" if rows and not fails else "FAIL"),
          file=sys.stderr)
    json.dump({"limit_db": LIMIT_DB, "rows": rows}, sys.stdout, indent=1)


main()
