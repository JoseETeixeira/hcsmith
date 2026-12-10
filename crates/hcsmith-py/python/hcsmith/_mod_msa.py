"""Lane MS-A: the DECIMATE row of the modifier stack (Blender 5.2 ``MOD_decimate.cc`` ``modify_mesh``).

- COLLAPSE: ``BM_mesh_decimate_collapse`` (ratio, use_collapse_triangulate, use_symmetry, symmetry_axis,
  vertex_group, invert_vertex_group, vertex_group_factor).
- UNSUBDIV: ``BM_mesh_decimate_unsubdivide`` (iterations).
- DISSOLVE: ``BM_mesh_decimate_dissolve`` (angle_limit, use_dissolve_boundaries, delimit).

The geometry work is the native helper bmesh op ``_mod_decimate``
(``crates/hcsmith-core/src/modstack/decimate.rs``). This file makes the BMesh and does the early returns
of ``modify_mesh``: the mesh does not change when ratio is 1, iterations is 0, angle_limit is 0, or the
mesh has 3 faces or less.
"""

import struct as _struct

_DELIMIT = {"NORMAL": 1, "MATERIAL": 2, "SEAM": 4, "SHARP": 8, "UV": 16}


def _f32(x):
    """The value as DNA stores it (a C float)."""
    return _struct.unpack("f", _struct.pack("f", float(x)))[0]


def _group_weights(me, name):
    """``MOD_get_vgroup`` + ``BKE_defvert_find_weight``: the weight of each vertex in the group ``name``
    (0 when the vertex is not in it), or None when the mesh has no group with that name."""
    names = list(me._d.vertex_group_names())
    if name not in names:
        return None
    g = names.index(name)
    out = []
    for i in range(len(me.vertices)):
        w = 0.0
        for gi, wt in me._d.vertex_weights(i):
            if gi == g:
                w = wt
                break
        out.append(w)
    return out


def eval_decimate(ob, me, mod):
    """DECIMATE modifier eval: ``f(ob, mesh, mod) -> mesh`` (a row of ``_modstack.TYPES_EVAL``)."""
    from ._bmesh import Edit, _native_op
    t = mod.decimate_type
    if t == "COLLAPSE":
        if _f32(mod.ratio) == 1.0:
            return me
    elif t == "UNSUBDIV":
        if int(mod.iterations) == 0:
            return me
    elif t == "DISSOLVE":
        if _f32(mod.angle_limit) == 0.0:
            return me
    else:
        return me
    if len(me.polygons) <= 3:
        # Blender: "Modifier requires more than 3 input faces" (the mesh does not change).
        return me
    kw = {"decimate_type": t}
    if t == "COLLAPSE":
        kw.update(ratio=float(mod.ratio), use_collapse_triangulate=bool(mod.use_collapse_triangulate),
                  use_symmetry=bool(mod.use_symmetry), symmetry_axis=str(mod.symmetry_axis),
                  vertex_group_factor=float(mod.vertex_group_factor),
                  invert_vertex_group=bool(mod.invert_vertex_group))
        if mod.vertex_group and _f32(mod.vertex_group_factor) > 0.0:
            w = _group_weights(me, mod.vertex_group)
            if w is not None:
                kw["vweights"] = w
    elif t == "UNSUBDIV":
        kw["iterations"] = int(mod.iterations)
    else:
        delimit = 0
        for name in (mod.delimit or ()):
            delimit |= _DELIMIT[name]
        kw.update(angle_limit=float(mod.angle_limit), use_dissolve_boundaries=bool(mod.use_dissolve_boundaries),
                  delimit=delimit)
    bm = Edit(use_operators=False)
    bm.from_mesh(me)
    _native_op("_mod_decimate")(bm, **kw)
    bm.to_mesh(me)
    return me
