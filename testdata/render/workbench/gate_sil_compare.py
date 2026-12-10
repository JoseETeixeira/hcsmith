"""M6-A gate 1 analysis: python3 gate_sil_compare.py BLENDER_DIR HCSMITH_DIR [CELLS.json] > report.json

Needs numpy and Pillow. Mask = alpha byte >= 128 (alpha > 0.5). For every PNG of BLENDER_DIR: the IoU with the
same file of HCSMITH_DIR. With CELLS.json (far-LOD mode): for each side, the silhouette error of
the far-LOD silhouette check (xor, perimeter, displacement) and its LOD select rule
(SELECTION mean 0.25 px, worst view 0.5 px at 240 m): the picked budget of each cell on both sides.
Limits (GATE.md): IoU >= 0.995 on each view; the same pick for each cell.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

SELECTION = {"mean_px": 0.25, "worst_view_px": 0.5}


def mask(path):
    a = np.asarray(Image.open(path).convert("RGBA"))
    return a[..., 3] >= 128


def perimeter(m):
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]
    inner[:-1, :] &= m[1:, :]
    inner[:, 1:] &= m[:, :-1]
    inner[:, :-1] &= m[:, 1:]
    return int((m & ~inner).sum())


def select(cell_dir, cell):
    names = sorted({f.rsplit("_", 2)[0] for f in os.listdir(cell_dir) if f.endswith(".png")})
    views = sorted({f[len("source_"):-4] for f in os.listdir(cell_dir) if f.startswith("source_")})
    src = {v: mask(os.path.join(cell_dir, "source_%s.png" % v)) for v in views}
    ladder = []
    for budget, _ in cell["candidates"]:
        xor = edge = 0
        worst = 0.0
        for v in views:
            m = mask(os.path.join(cell_dir, "t%d_%s.png" % (budget, v)))
            x = int((src[v] ^ m).sum())
            e = perimeter(src[v])
            xor += x
            edge += e
            if e >= 8:
                worst = max(worst, x / e)
        ladder.append((budget, xor / edge if edge else 0.0, worst))
    chosen = None
    for budget, mean, worst in ladder:
        if mean <= SELECTION["mean_px"] and worst <= SELECTION["worst_view_px"]:
            chosen = budget
            break
    if chosen is None and ladder:
        chosen = ladder[-1][0]
    return {"pick": chosen, "flagged": not any(m <= SELECTION["mean_px"] and w <= SELECTION["worst_view_px"] for _, m, w in ladder),
            "ladder": [[b, round(m, 4), round(w, 4)] for b, m, w in ladder], "names": len(names)}


def main():
    bl, hc = sys.argv[1], sys.argv[2]
    rows = []
    for root, _, files in os.walk(bl):
        for f in sorted(files):
            if not f.endswith(".png"):
                continue
            rel = os.path.relpath(os.path.join(root, f), bl)
            a = mask(os.path.join(bl, rel))
            p = os.path.join(hc, rel)
            if not os.path.exists(p):
                rows.append({"file": rel, "iou": None, "error": "missing in hcsmith"})
                continue
            b = mask(p)
            union = int((a | b).sum())
            rows.append({"file": rel, "iou": (int((a & b).sum()) / union) if union else 1.0, "blender_px": int(a.sum()),
                         "hcsmith_px": int(b.sum()), "xor_px": int((a ^ b).sum()), "empty": int(a.sum()) == 0})
    counted = [r for r in rows if r.get("iou") is not None and not r.get("empty")]
    fails = [r for r in rows if r.get("iou") is None or (not r.get("empty") and r["iou"] < 0.995)]
    rep = {"views": len(rows), "counted": len(counted), "empty_blender_views": sum(1 for r in rows if r.get("empty")),
           "min_iou": min((r["iou"] for r in counted), default=None),
           "mean_iou": (sum(r["iou"] for r in counted) / len(counted)) if counted else None,
           "fails": fails}
    if len(sys.argv) > 3:
        cells = json.load(open(sys.argv[3]))
        picks = {}
        for cell in cells:
            sb = select(os.path.join(bl, cell["key"]), cell)
            sh = select(os.path.join(hc, cell["key"]), cell)
            picks[cell["key"]] = {"blender": sb, "hcsmith": sh, "same": sb["pick"] == sh["pick"]}
        rep["picks"] = picks
        rep["same_picks"] = sum(1 for p in picks.values() if p["same"])
        rep["cells"] = len(picks)
    rep["rows"] = rows
    json.dump(rep, sys.stdout, indent=1)
    print()
    sys.stderr.write("GATE1 views %d counted %d min IoU %s fails %d%s\n" % (
        rep["views"], rep["counted"], rep["min_iou"], len(fails),
        (" picks same %d/%d" % (rep["same_picks"], rep["cells"])) if "picks" in rep else ""))


main()
