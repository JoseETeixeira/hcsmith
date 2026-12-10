"""Lane MS-D: the REMESH, SUBSURF and DATA_TRANSFER rows of the modifier stack (CLOTH and COLLISION:
``_mod_msd_cloth.py``).

- REMESH (Blender 5.2 ``MOD_remesh.cc``, mode VOXEL): the native helper bmesh op ``_mod_remesh``
  (``crates/hcsmith-core/src/modstack/remesh.rs``, a port of the OpenVDB 13 level set and mesher).
  When Blender gives no mesh (voxel size 0, or no surface), the row returns None: the stack keeps the
  mesh, and ``modifier_apply`` keeps the modifier (``_modstack`` lead patch).
  ``adaptivity`` over 0 applies (the OpenVDB adaptive mesher: quads, then triangles). The modes BLOCKS,
  SMOOTH and SHARP use the same op with a port of Blender ``intern/dualcon``
  (``crates/hcsmith-core/src/modstack/dualcon.rs``); ``octree_depth`` over 20 raises.

- DATA_TRANSFER (Blender 5.2 ``MOD_datatransfer.cc``): the corner data ``data_types_loops`` CUSTOM_NORMAL and
  UV (``layers_uv_select_src`` ALL or ACTIVE, ``layers_uv_select_dst`` NAME) with ``loop_mapping``
  POLYINTERP_NEAREST or NEAREST_POLYNOR, and ``use_max_distance``, through the native helper bmesh op
  ``_mod_datatransfer`` (``crates/hcsmith-core/src/modstack/datatransfer.rs``). The source is the evaluated
  mesh of ``object``. ``use_object_transform`` applies. Other data types, other corner mappings, the mix modes
  other than REPLACE, a ``mix_factor`` other than 1 and ``vertex_group`` are not ported. When ``object`` is
  not a mesh, the modifier is disabled (``_modstack.IS_DISABLED``).

- SUBSURF (Blender 5.2 ``MOD_subsurf.cc``): the native helper bmesh op ``_mod_subsurf``
  (``crates/hcsmith-core/src/modstack/subsurf.rs``). The viewport ``levels`` apply (``modifier_apply``,
  ``Object.to_mesh`` and the exports evaluate the viewport stack). All 6 uv_smooth modes apply.
  Semi-sharp creases and ``use_custom_normals`` are not ported.
"""


def eval_subsurf(ob, me, mod):
    """SUBSURF modifier eval: ``f(ob, mesh, mod) -> mesh`` (a row of ``_modstack.TYPES_EVAL``)."""
    from ._bmesh import Edit, _native_op
    levels = int(mod.levels)
    if levels == 0 or len(me.polygons) == 0:
        return me
    if mod.use_custom_normals:
        raise NotImplementedError("SUBSURF modifier: use_custom_normals is not ported yet")
    bm = Edit(use_operators=False)
    bm.from_mesh(me)
    _native_op("_mod_subsurf")(bm, levels=levels, subdivision_type=str(mod.subdivision_type),
                               use_limit_surface=bool(mod.use_limit_surface),
                               quality=int(mod.quality),
                               boundary_smooth=str(mod.boundary_smooth), uv_smooth=str(mod.uv_smooth),
                               use_creases=bool(mod.use_creases))
    bm.to_mesh(me)
    return me


def eval_remesh(ob, me, mod):
    """REMESH modifier eval: ``f(ob, mesh, mod) -> mesh`` (a row of ``_modstack.TYPES_EVAL``)."""
    from ._bmesh import Edit, _native_op
    mode = str(mod.mode)
    if mode != "VOXEL":
        if float(mod.scale) == 0.0:
            return None  # Blender: no mesh ("Zero scale cannot be solved")
        bm = Edit(use_operators=False)
        bm.from_mesh(me)
        _native_op("_mod_remesh")(bm, mode=mode, octree_depth=int(mod.octree_depth), scale=float(mod.scale),
                                  sharpness=float(mod.sharpness), threshold=float(mod.threshold),
                                  use_remove_disconnected=bool(mod.use_remove_disconnected),
                                  use_smooth_shade=bool(mod.use_smooth_shade))
        bm.to_mesh(me)
        return me
    if float(mod.voxel_size) == 0.0 or len(me.polygons) == 0:
        return None  # Blender: no mesh ("Zero voxel size cannot be solved", or no triangles)
    bm = Edit(use_operators=False)
    bm.from_mesh(me)
    r = _native_op("_mod_remesh")(bm, voxel_size=float(mod.voxel_size),
                                  adaptivity=float(mod.adaptivity), use_smooth_shade=bool(mod.use_smooth_shade))
    if isinstance(r, dict) and r.get("empty"):
        return None  # Blender: volumeToMesh gave no points or no polygons
    bm.to_mesh(me)
    return me


def _cols(m):
    """A 4x4 matrix as a list of columns (the native ``m[col][row]`` order)."""
    return [[float(m[r][c]) for r in range(4)] for c in range(4)]


def eval_data_transfer(ob, me, mod):
    """DATA_TRANSFER modifier eval: ``f(ob, mesh, mod) -> mesh`` (a row of ``_modstack.TYPES_EVAL``)."""
    from ._bmesh import Edit, _native_op
    src = mod.object
    if src is None or src.type != "MESH" or src.data is None:
        return None  # Blender is_disabled (``_modstack.IS_DISABLED``): no source object
    for dom in ("vert", "edge", "poly"):
        if getattr(mod, "use_%s_data" % dom) and getattr(mod, "data_types_%ss" % dom):
            raise NotImplementedError("DATA_TRANSFER modifier: %s data is not ported yet (use loop CUSTOM_NORMAL)" % dom)
    types = set(mod.data_types_loops)
    if not types:
        return me
    if not mod.use_loop_data:
        raise NotImplementedError("DATA_TRANSFER modifier: data_types_loops with use_loop_data False is not ported "
                                  "(set use_loop_data = True)")
    if types - {"CUSTOM_NORMAL", "UV"}:
        raise NotImplementedError("DATA_TRANSFER modifier: loop data %s is not ported yet (use CUSTOM_NORMAL, UV)"
                                  % sorted(types - {"CUSTOM_NORMAL", "UV"}))
    if str(mod.loop_mapping) not in ("POLYINTERP_NEAREST", "NEAREST_POLYNOR"):
        raise NotImplementedError("DATA_TRANSFER modifier: loop_mapping %s is not ported yet "
                                  "(use POLYINTERP_NEAREST, NEAREST_POLYNOR)" % mod.loop_mapping)
    if str(mod.mix_mode) != "REPLACE" or float(mod.mix_factor) != 1.0:
        raise NotImplementedError("DATA_TRANSFER modifier: mix_mode %s with mix_factor %r is not ported yet "
                                  "(use REPLACE and 1.0)" % (mod.mix_mode, mod.mix_factor))
    if str(mod.vertex_group):
        raise NotImplementedError("DATA_TRANSFER modifier: vertex_group is not ported yet")
    if "UV" in types and (str(mod.layers_uv_select_src) not in ("ALL", "ACTIVE") or str(mod.layers_uv_select_dst) != "NAME"):
        raise NotImplementedError("DATA_TRANSFER modifier: UV layers %s to %s are not ported yet (use ALL or ACTIVE "
                                  "to NAME)" % (mod.layers_uv_select_src, mod.layers_uv_select_dst))
    sm = src.to_mesh()
    n = len(sm.vertices)
    pos = [0.0] * (3 * n)
    sm.vertices.foreach_get("co", pos)
    nc = len(sm.loops)
    cv = [0] * nc
    sm.loops.foreach_get("vertex_index", cv)
    tot = [0] * len(sm.polygons)
    sm.polygons.foreach_get("loop_total", tot)
    offs = [0]
    for t in tot:
        offs.append(offs[-1] + t)
    kw = dict(src_positions=pos, src_face_offsets=offs, src_corner_verts=cv, loop_mapping=str(mod.loop_mapping))
    # Blender 5.2 Mesh::face_normals mixes the corner normals when the mesh has custom normals
    # (NEAREST_POLYNOR uses these face normals): then the source corner normals are necessary too.
    custom = "custom_normal" in sm.attributes
    if "CUSTOM_NORMAL" in types or (custom and str(mod.loop_mapping) == "NEAREST_POLYNOR"):
        nor = [0.0] * (3 * nc)
        sm.loops.foreach_get("normal", nor)
        kw["src_corner_normals"] = nor
        kw["src_custom_normals"] = custom
    if "UV" in types:
        # DT_LAYERS_ALL_SRC: all UV maps; DT_LAYERS_ACTIVE_SRC: the active one. DT_LAYERS_NAME_DST.
        layers = list(sm.uv_layers)
        if str(mod.layers_uv_select_src) == "ACTIVE":
            layers = [sm.uv_layers.active] if sm.uv_layers.active is not None else []
        src_uv = []
        for lay in layers:
            d = [0.0] * (2 * nc)
            lay.data.foreach_get("uv", d)
            src_uv.append([lay.name, d])
        kw["src_uv"] = src_uv
        if "CUSTOM_NORMAL" not in types:
            # The corner map of the first type (DT_TYPE_LNOR before DT_TYPE_UV) has the UV islands only for UV alone.
            seams = []  # hcsmith meshes do not store uv_seam yet: then no edge is a seam (as a glTF import)
            for e in sm.edges:
                if getattr(e, "use_seam", False):
                    seams.extend(e.vertices)
            kw["src_seams"] = seams
    if mod.use_max_distance:
        kw["max_distance"] = float(mod.max_distance)
    if mod.use_object_transform:
        kw["local"] = _cols(ob.matrix_world)
        kw["target"] = _cols(src.matrix_world)
    bm = Edit(use_operators=False)
    bm.from_mesh(me)
    r = _native_op("_mod_datatransfer")(bm, **kw)
    if isinstance(r, dict) and r.get("changed"):
        bm.to_mesh(me)
    return me
