"""Line-by-line numpy reference of the Blender 5.2 (fbe6228) sculpt brush pipeline (calc_faces variants).

GPL-2.0-or-later (port of Blender code). Usage: python3 sculpt_ref.py DUMP.json
DUMP comes from `cargo run --example ref_dump`. The script replays the same dabs from pos0 and compares with pos1.

Blender sources (source/blender/...):
  blenkernel/intern/brush.cc:1608 BKE_brush_curve_strength
  blenkernel/intern/mesh_normals.cc:194 normals_calc_verts (acos instead of safe_acos_approx)
  editors/sculpt_paint/mesh/sculpt.cc: 6911 calc_factors_common_mesh_indexed, 7549 apply_hardness_to_distances,
    1522 calc_area_normal_and_center_node_mesh, 2185 calc_area_normal_and_center, 3048 calc_brush_plane,
    2720 update_sculpt_normal, 3405 do_brush_action, 3676 cache_calc_brushdata_symm, 4220 brush_delta_update,
    8098 calc_vert_neighbors_interior_impl, 7510 calc_brush_cube_distances
  editors/sculpt_paint/mesh/brushes/{draw,inflate,smooth,crease,clay_strips,plane,grab,pinch,layer,mask}.cc
"""
import json
import sys

import numpy as np


def curve(name, d, r):
    p = 1.0 - d / r
    out = {
        "sharp": lambda: p * p,
        "smooth": lambda: 3 * p * p - 2 * p ** 3,
        "smoother": lambda: p ** 3 * (p * (p * 6 - 15) + 10),
        "root": lambda: np.sqrt(np.maximum(p, 0)),
        "linear": lambda: p,
        "constant": lambda: np.ones_like(p),
        "sphere": lambda: np.sqrt(np.maximum(2 * p - p * p, 0)),
        "pow4": lambda: p ** 4,
        "invsquare": lambda: p * (2 - p),
    }[name]()
    return np.where(d >= r, 0.0, out)


def hardness_d(radius, hardness, d):
    if hardness == 0.0:
        return d
    thr = hardness * radius
    if hardness == 1.0:
        return np.where(d < thr, 0.0, radius)
    return np.where(d < thr, 0.0, (d / radius - hardness) / (1 - hardness) * radius)


def cube_dist(roundness, x, y):
    lx, ly = np.abs(x), np.abs(y)
    rr = 1.0 / roundness if roundness != 0 else 0.0
    h = 1.0 - roundness
    d = np.zeros_like(lx)
    side = np.maximum(lx, ly) > h
    d = np.where(side, (np.maximum(lx, ly) - h) * rr, d)
    corner = np.minimum(lx, ly) > h
    d = np.where(corner, np.sqrt((lx - h) ** 2 + (ly - h) ** 2) * rr, d)
    d = np.where(np.maximum(lx, ly) > 1.0, 1.0, d)
    return d


def flip(v, s):
    v = np.array(v, dtype=float)
    for k in range(3):
        if s & (1 << k):
            v[k] = -v[k]
    return v


def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-35 else np.zeros(3)


class Mesh:
    def __init__(self, pos, tris):
        self.pos = pos.copy()
        self.tris = tris
        n = len(pos)
        self.vfaces = [[] for _ in range(n)]
        for f, t in enumerate(tris):
            for v in t:
                self.vfaces[v].append(f)
        self.nbrs = []
        for v in range(n):
            out = []
            for f in self.vfaces[v]:
                t = list(tris[f])
                c = t.index(v)
                for x in (t[(c + 2) % 3], t[(c + 1) % 3]):
                    if x not in out:
                        out.append(x)
            self.nbrs.append(out)
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
        u, c = np.unique(e, axis=0, return_counts=True)
        self.bedges = set(map(tuple, u[c < 2]))
        self.bvert = np.zeros(n, bool)
        for a, b in self.bedges:
            self.bvert[a] = self.bvert[b] = True

    def normals(self):
        P, T = self.pos, self.tris
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        fn = np.cross(b - a, c - a)
        ln = np.linalg.norm(fn, axis=1)[:, None]
        fn = np.where(ln > 0, fn / np.where(ln > 0, ln, 1), 0)
        acc = np.zeros_like(P)
        for k in range(3):
            v = T[:, k]
            nxt, prv = T[:, (k + 1) % 3], T[:, (k + 2) % 3]
            dp = P[prv] - P[v]
            dn = P[nxt] - P[v]
            dp /= np.maximum(np.linalg.norm(dp, axis=1)[:, None], 1e-300)
            dn /= np.maximum(np.linalg.norm(dn, axis=1)[:, None], 1e-300)
            ang = np.arccos(np.clip((dp * dn).sum(1), -1, 1))
            np.add.at(acc, v, fn * ang[:, None])
        l = np.linalg.norm(acc, axis=1)[:, None]
        return np.where(l > 0, acc / np.where(l > 0, l, 1), 0)

    def interior_nbrs(self, v):
        out = list(self.nbrs[v])
        if self.bvert[v]:
            if len(out) == 2:
                return []
            out = [x for x in out if (min(x, v), max(x, v)) in self.bedges]
        return out


class Ref:
    def __init__(self, d):
        self.m = Mesh(np.array(d["pos0"]), np.array(d["tris"], dtype=np.int64))
        self.mask = np.array(d["mask0"], dtype=float)
        self.has_mask = d["has_mask"]
        self.b = d["brush"]
        self.ty = self.b["type"]
        self.symm = d["symm"]
        self.orig_pos = self.m.pos.copy()
        self.orig_nor = self.m.normals()
        self.layer_disp = np.zeros(len(self.m.pos))
        self.first = True
        self.grab_delta = np.zeros(3)
        self.flipped = self.b["dir_in"]

    # ---- brush_strength (sculpt.cc:2329), feather 1, linear pressure curve
    def bstrength(self, pressure, overlap):
        ra = self.b["strength"]
        a = ra * ra
        fl = -1.0 if self.b["dir_in"] else 1.0
        t = self.ty
        if t in ("Draw", "Layer", "Crease", "Blob"):
            return a * fl * pressure * overlap
        if t == "ClayStrips":
            return a * fl * pressure ** 1.5 * overlap * 0.3
        if t == "Mask":
            return a * fl * pressure * (1 + overlap) / 2
        if t == "Inflate":
            return (0.25 if fl > 0 else 0.125) * a * fl * pressure * overlap
        if t == "Plane":
            if fl > 0 or self.b["plane_swap"]:
                return a * pressure * (1 + overlap) / 2
            return 0.5 * a * pressure * overlap
        if t == "Smooth":
            return fl * a * pressure
        if t == "Pinch":
            return (1.0 if fl > 0 else 0.25) * a * fl * pressure * overlap
        if t == "Grab":
            return ra
        raise ValueError(t)

    def accum(self):
        if self.ty in ("Draw", "Crease", "Blob", "Inflate", "ClayStrips", "Plane"):
            return self.b["accum"]
        return True

    def common(self, P, normals, use_mask=True):
        d = np.linalg.norm(P - self.loc_s, axis=1)
        f = (1.0 - self.mask) if use_mask else np.ones(len(P))
        f = np.where(d >= self.radius, 0.0, f)
        dd = hardness_d(self.radius, self.b["hardness"], d)
        return f * curve(self.b["curve"], dd, self.radius)

    # ---- calc_area_normal_and_center
    def area(self, want_center):
        if not self.accum():
            P, N = self.orig_pos, self.orig_nor
        else:
            P, N = self.m.pos, self.m.normals()
        nr = self.radius * self.b["normal_radius_factor"]
        if self.ty == "Plane" and self.b["area_radius_factor"] > 0:
            pr = self.radius * self.b["area_radius_factor"] * (self.pressure if self.b["area_radius_pressure"] else 1.0)
        else:
            pr = self.radius * self.b["normal_radius_factor"]
        d2 = ((P - self.loc_s) ** 2).sum(1)
        d = np.sqrt(d2)
        fi = ((N @ self.view_s) <= 0).astype(int)
        nn = d2 <= nr * nr
        nc = (d2 <= pr * pr) & want_center
        w = np.clip(3 * (1 - d / nr) ** 2 - 2 * (1 - d / nr) ** 3, 0, 1)
        p = 1 - d / pr
        af = np.clip(3 * p * p - 2 * p ** 3, 0, 1)
        cw = self.loc_s + (P - self.loc_s) * (1 - af)[:, None]
        center = np.zeros(3)
        if want_center:
            found = False
            for k in (0, 1):
                s = nc & (fi == k)
                if s.any():
                    center = cw[s].sum(0) / s.sum()
                    found = True
                    break
            if not found:
                center = self.loc_s.copy()
        normal = None
        for k in (0, 1):
            s = nn & (fi == k)
            if s.any() or want_center:
                n = normalize((N[s] * w[s][:, None]).sum(0))
                if n.any():
                    normal = n
                    break
        return normal, center

    def brush_plane(self):
        if self.pass_ == 0:
            n, co = self.area(True)
            n = np.zeros(3) if n is None else n
            self.sculpt_normal = n
            self.last_center = co
            return n, co
        return flip(self.sculpt_normal, self.pass_), flip(self.last_center, self.pass_)

    def update_sculpt_normal(self, plane_n):
        if self.pass_ == 0 and (self.first or self.ty != "Grab"):
            if plane_n is not None:
                self.sculpt_normal = plane_n
            else:
                n, _ = self.area(False)
                self.sculpt_normal = np.zeros(3) if n is None else n
            self.sculpt_normal_s = self.sculpt_normal
        else:
            self.sculpt_normal_s = flip(self.sculpt_normal, self.pass_)

    def any_in(self, P, c):
        return (((P - c) ** 2).sum(1) <= self.radius ** 2).any()

    def action(self):
        t = self.ty
        use_orig = t in ("Grab", "Layer", "Smooth") or not self.accum()
        plane = None
        if t == "ClayStrips":
            fl = self.bs < 0
            disp = self.radius * self.b["plane_offset"] * (-1 if fl else 1)
            n, co = self.brush_plane()
            co = co + n * disp
            if not self.gd_s.any() or not n.any():
                return
            plane = (n, co)
        elif t == "Plane":
            n, co = self.brush_plane()
            if not self.any_in(self.orig_pos if use_orig else self.m.pos, co):
                return
            plane = (n, co)
        else:
            if not self.any_in(self.orig_pos if use_orig else self.m.pos, self.loc_s):
                return
        if t in ("Blob", "Crease", "Draw", "Layer", "ClayStrips"):
            self.update_sculpt_normal(None if plane is None else plane[0])
        getattr(self, "do_" + t)(*(plane if plane else ()))
        if t not in ("Smooth", "Mask") and self.b["auto_smooth"] > 0:
            self.smooth(self.b["auto_smooth"])

    def do_Draw(self):
        f = self.common(self.m.pos, None)
        self.m.pos += f[:, None] * (self.sculpt_normal_s * self.radius * self.bs)

    def do_Inflate(self):
        N = self.m.normals()
        f = self.common(self.m.pos, None)
        self.m.pos += N * (self.radius * self.bs) * f[:, None]

    def do_Smooth(self):
        if self.b.get("smooth_surface"):
            return self.surface_smooth()
        self.smooth(min(max(self.bs, 0), 1))

    def surface_smooth(self):
        # surface_smooth.cc do_surface_smooth_brush_mesh; sculpt_smooth.cc surface_smooth_laplacian_step /
        # surface_smooth_displace_step. Factors once per dab, clamped 0..1; all neighbours (not the interior set).
        if not hasattr(self, "sdisp"):
            self.sdisp = np.zeros_like(self.m.pos)
        alpha, beta = self.b["surface_alpha"], self.b["surface_beta"]
        f = np.clip(self.common(self.m.pos, None) * self.bs, 0.0, 1.0)
        idx = np.nonzero(f)[0]
        for _ in range(self.b["surface_iterations"]):
            P = self.m.pos
            avg = np.array([P[self.m.nbrs[v]].mean(0) if self.m.nbrs[v] else P[v] for v in idx]).reshape(-1, 3)
            self.sdisp[idx] = avg - (self.orig_pos[idx] * alpha + P[idx] * (1 - alpha))
            P = P.copy()
            P[idx] += (avg - P[idx]) * f[idx, None]
            ad = np.array([self.sdisp[self.m.nbrs[v]].mean(0) if self.m.nbrs[v] else self.sdisp[v] for v in idx]).reshape(-1, 3)
            b = ad * (1 - beta) + self.sdisp[idx] * beta
            P[idx] -= b * f[idx, None]
            self.m.pos = P

    def smooth(self, s):
        c = min(s, 1.0)
        cnt = int(c * 4)
        its = [1.0] * cnt + [4 * (c - cnt / 4)]
        for st in its:
            f = self.common(self.m.pos, None) * st
            P = self.m.pos
            newp = P.copy()
            for v in np.nonzero(f)[0]:
                nb = self.m.interior_nbrs(v)
                if nb:
                    newp[v] = P[nb].mean(0)
            self.m.pos = P + (newp - P) * f[:, None]

    def crease(self, inv):
        off = self.sculpt_normal_s * self.radius * self.bs
        cc = self.b["crease_pinch_factor"] ** 2
        if self.b["strength"] > 0:
            cc /= self.b["strength"] ** 2
        st = abs(self.bs) * cc * (-1 if inv else 1)
        f = self.common(self.m.pos, None)
        tr = (self.loc_s - self.m.pos) * (f * st)[:, None]
        pl = self.sculpt_normal_s
        ls = pl @ pl
        if ls >= np.finfo(np.float32).eps:
            tr = tr - np.outer(tr @ pl, pl) / ls
        tr += off * f[:, None]
        self.m.pos = self.m.pos + tr

    def do_Crease(self):
        self.crease(False)

    def do_Blob(self):
        self.crease(True)

    def local_inv(self, n, center, flip_z, sy):
        x = np.cross(n, self.gd_s)
        y = np.cross(n, x)
        z = -n if flip_z else n
        x, y, z = normalize(x), normalize(y), normalize(z)
        M = np.eye(4)
        M[:3, 0] = x * self.radius
        M[:3, 1] = y * self.radius * sy
        M[:3, 2] = z * self.radius
        M[:3, 3] = center
        det = np.linalg.det(M)
        if abs(det) < 1e-300 or not np.isfinite(det):
            return None
        return np.linalg.inv(M)

    def do_ClayStrips(self, n, co):
        fl = self.bs < 0
        Mi = self.local_inv(n, co, not fl, self.b["tip_scale_x"])
        if Mi is None:
            return
        L = self.m.pos @ Mi[:3, :3].T + Mi[:3, 3]
        f = 1.0 - self.mask
        f = f * np.maximum(0, L[:, 2] * (1 - L[:, 2]))
        d = cube_dist(self.b["tip_roundness"], L[:, 0], L[:, 1])
        f = np.where(d >= 1.0, 0, f)
        d = hardness_d(1.0, self.b["hardness"], d)
        f = f * curve(self.b["curve"], d, 1.0)
        self.m.pos = self.m.pos + np.outer(f, n * self.bs * self.radius)

    def do_Plane(self, n, co):
        if not self.gd_s.any():
            return
        fl = self.flipped
        co = co + n * (self.radius * self.b["plane_offset"] * (-1 if fl else 1))
        Mi = self.local_inv(n, co, False, 1.0)
        if Mi is None:
            return
        st = self.bs
        h, dp = self.b["plane_height"], self.b["plane_depth"]
        if fl:
            if self.b["plane_swap"]:
                h, dp = dp, h
            else:
                st = -st
        L = self.m.pos @ Mi[:3, :3].T + Mi[:3, 3]
        z = L[:, 2]
        dpos = np.linalg.norm(np.stack([L[:, 0], L[:, 1], z / h if h else z], 1), axis=1) if h else np.ones(len(z))
        dneg = np.linalg.norm(np.stack([L[:, 0], L[:, 1], z / dp if dp else z], 1), axis=1) if dp else np.ones(len(z))
        d = np.where(z >= 0, dpos, dneg)
        f = 1.0 - self.mask
        f = np.where(d >= 1.0, 0, f)
        d = hardness_d(1.0, self.b["hardness"], d)
        f = f * curve(self.b["curve"], d, 1.0)
        if h not in (1.0, 0.0):
            f = np.where(z > 0, f * h, f)
        if dp not in (0.0, 1.0):
            f = np.where(z < 0, f * dp, f)
        f = f * z
        self.m.pos = self.m.pos + np.outer(f, -n * self.radius * st)

    def do_Grab(self):
        f = self.common(self.orig_pos, None)
        self.m.pos = self.m.pos + np.outer(f, self.gd_s * self.bs)

    def do_Pinch(self):
        n, _ = self.brush_plane()
        if self.first or not self.gd_s.any():
            return
        x = normalize(np.cross(n, self.gd_s))
        z = normalize(n)
        f = self.common(self.m.pos, None) * self.bs
        dc = self.loc_s - self.m.pos
        tr = np.outer(dc @ x, x) + np.outer(dc @ z, z)
        self.m.pos = self.m.pos + tr * f[:, None]

    def do_Layer(self):
        f = self.common(self.orig_pos, None)
        d = self.layer_disp
        nz = f != 0
        d2 = d + f * self.bs * (1.05 - np.abs(d))
        cm = (1 - self.mask) if self.has_mask else np.ones_like(d)
        d2 = np.clip(d2, -cm, cm)
        d = np.where(nz, d2, d)
        self.layer_disp = d
        h = self.b["layer_height"]
        tr = (self.orig_pos + self.orig_nor * (h * d)[:, None] - self.m.pos) * f[:, None]
        self.m.pos = self.m.pos + tr

    def do_Mask(self):
        f = self.common(self.m.pos, None, use_mask=False)
        m = self.mask
        cur = (1 - m) if self.bs > 0 else m
        self.mask = np.clip(m + f * cur * self.bs, 0, 1)

    def step(self, dab, gl, overlap):
        self.radius = dab["radius"]
        self.pressure = dab["pressure"]
        view = np.array(dab["view"])
        loc = np.array(dab["loc"])
        grab = self.ty == "Grab"
        if self.first:
            self.loc = loc
            self.orig_grab = loc
        elif not grab:
            self.loc = loc
        if self.ty in ("Grab", "ClayStrips", "Plane", "Pinch"):
            if not self.first:
                if grab:
                    self.grab_delta = self.grab_delta + (gl - self.old_grab)
                else:
                    self.grab_delta = gl - self.old_grab
            else:
                self.grab_delta = np.zeros(3)
            self.old_grab = gl
            if grab:
                self.loc = self.orig_grab
        if grab:
            self.m.pos = self.orig_pos.copy()
        self.bs = self.bstrength(self.pressure, overlap)
        for p in range(self.symm + 1):
            if p & ~self.symm:
                continue
            self.pass_ = p
            self.loc_s = flip(self.loc, p)
            self.gd_s = flip(self.grab_delta, p)
            self.view_s = flip(view, p)
            self.action()
        self.first = False


def main():
    d = json.load(open(sys.argv[1]))
    r = Ref(d)
    gts = np.array(d["grab_targets"])
    for i, dab in enumerate(d["dabs"]):
        r.step(dab, gts[i], d["overlap"])
    p1 = np.array(d["pos1"])
    p0 = np.array(d["pos0"])
    diff = np.abs(r.m.pos - p1).max()
    moved = np.linalg.norm(p1 - p0, axis=1)
    mdiff = float(np.abs(r.mask - np.array(d["mask1"])).max())
    res = {"brush": r.ty, "dabs": len(d["dabs"]), "verts": len(p0), "moved_verts": int((moved > 0).sum()),
           "max_move_m": float(moved.max()), "max_abs_diff_m": float(diff), "mask_max_diff": mdiff,
           "pass_1e-5": bool(diff <= 1e-5 and mdiff <= 1e-5)}
    if r.symm & 1:
        # mirror test: a vertex and its X mirror (pos0 mirror pairs found by rounded coordinates)
        key = {tuple(np.round(p, 6)): i for i, p in enumerate(p0)}
        pairs = [(i, key.get(tuple(np.round(p * [-1, 1, 1], 6)))) for i, p in enumerate(p0)]
        pairs = [(i, j) for i, j in pairs if j is not None]
        err = max(float(np.abs(p1[i] * [-1, 1, 1] - p1[j]).max()) for i, j in pairs)
        res["mirror_pairs"] = len(pairs)
        res["mirror_max_err_m"] = err
    print(json.dumps(res))


if __name__ == "__main__":
    main()
