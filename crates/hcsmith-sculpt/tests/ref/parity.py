"""Sculpt kernel parity: every brush on every parity mesh, Rust `ref_dump` against the numpy reference (sculpt_ref.py).

Usage (from the repository root):
  CARGO_TARGET_DIR=DIR cargo build --release -p hcsmith-sculpt --examples
  python3 crates/hcsmith-sculpt/tests/ref/parity.py --ref-dump DIR/release/examples/ref_dump --out results.json [brush or mesh names]

Meshes: testdata/sculpt/{uvsphere64,grid64,gridnoise64}.glb (testdata/sculpt/make_meshes.py, Blender 5.2).
The tripo case reads tripo_raw.glb from HCSMITH_PRIVATE_TESTDATA, else ~/.local/share/hcsmith/private-testdata
(private file). When it is missing, the tripo case is skipped with a message. Gate: max abs difference <= 1e-5 m.
Exit code 1 when a case fails or does not run.
"""
import argparse, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
REF = os.path.join(HERE, "sculpt_ref.py")


def private_file(name):
    dirs = []
    if os.environ.get("HCSMITH_PRIVATE_TESTDATA"):
        dirs.append(os.environ["HCSMITH_PRIVATE_TESTDATA"])
    dirs.append(os.path.expanduser("~/.local/share/hcsmith/private-testdata"))
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def meshes():
    t = os.path.join(ROOT, "testdata", "sculpt")
    out = {
        "uvsphere64": dict(glb=f"{t}/uvsphere64.glb", path_m=[[0.30, -0.38, 0.10], [0.22, -0.40, 0.20], [0.10, -0.44, 0.25]], radius_m=0.12, symmetry=1),
        "grid64": dict(glb=f"{t}/grid64.glb", path_m=[[-0.45, -0.30, 0.0], [-0.10, 0.05, 0.0], [0.30, 0.20, 0.0]], radius_m=0.15, symmetry=0),
        "gridnoise64": dict(glb=f"{t}/gridnoise64.glb", path_m=[[-0.48, -0.30, 0.0], [-0.10, 0.05, 0.0], [0.30, 0.20, 0.0]], radius_m=0.15, symmetry=0),
    }
    tripo = private_file("tripo_raw.glb")
    if tripo:
        out["tripo"] = dict(glb=tripo, path_frac=[[0.5, 0.0, 0.55], [0.5, 0.0, 0.65]], radius_m=0.05, symmetry=0)
    else:
        print("SKIP tripo: tripo_raw.glb not found (set HCSMITH_PRIVATE_TESTDATA)", file=sys.stderr)
    return out


BRUSHES = ["draw", "clay_strips", "smooth", "smooth_surface", "inflate", "crease", "crease_sharp", "blob", "flatten", "fill", "scrape", "grab", "pinch", "layer", "mask"]
EXTRA = {"grab": {}, "smooth": {"strength": 0.9}, "smooth_surface": {"brush": "smooth", "strength": 0.9, "smooth_mode": "surface"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    res, bad = [], 0
    with tempfile.TemporaryDirectory(prefix="hcsmith-sculpt-parity-") as w:
        for mn, mc in meshes().items():
            for b in BRUSHES:
                if a.only and b not in a.only and mn not in a.only:
                    continue
                cfg = dict(mc, brush=b, object="*")
                cfg.update(EXTRA.get(b, {}))
                if b == "grab" and "path_m" in cfg:
                    p = cfg["path_m"]
                    cfg["path_m"] = [p[0], [p[0][0] + 0.05, p[0][1] - 0.04, p[0][2] + 0.06], [p[0][0] + 0.08, p[0][1] - 0.06, p[0][2] + 0.09]]
                for variant in ("", "_sub"):
                    c = dict(cfg)
                    if variant:
                        if b in ("smooth", "grab", "smooth_surface"):
                            continue
                        c["direction"] = "add" if b.startswith("crease") else "subtract"
                        if "path_m" in c:
                            c["mask_sphere"] = c["path_m"][0] + [0.05, 0.6]
                    cf, df = f"{w}/{mn}_{b}{variant}.cfg.json", f"{w}/{mn}_{b}{variant}.dump.json"
                    json.dump(c, open(cf, "w"))
                    o = subprocess.run([a.ref_dump, cf, df], capture_output=True, text=True)
                    if o.returncode:
                        print(mn, b, variant, "RUST FAIL", o.stderr[-500:]); bad += 1; continue
                    r = subprocess.run([sys.executable, REF, df], capture_output=True, text=True)
                    if r.returncode:
                        print(mn, b, variant, "REF FAIL", r.stderr[-800:]); bad += 1; continue
                    j = json.loads(r.stdout)
                    j.update(mesh=mn, case=b + variant, glb=c["glb"], rust_ms=json.load(open(df))["ms"])
                    res.append(j)
                    bad += 0 if j["pass_1e-5"] else 1
                    os.remove(df)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{len(res)} cases, {sum(x['pass_1e-5'] for x in res)} pass, max abs diff {max((x['max_abs_diff_m'] for x in res), default=0):.3g} m, {bad} failed or not run")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
