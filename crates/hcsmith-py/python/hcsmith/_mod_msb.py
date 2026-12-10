"""BOOLEAN modifier (lane MS-B): port of ``MOD_boolean.cc`` (Blender v5.2.0, GPL-2.0-or-later).

The eval row ``BOOLEAN`` of ``_modstack.TYPES_EVAL``. It does what ``modify_mesh`` and
``non_float_boolean_mesh`` do:

- ``is_disabled``: OBJECT operand without a mesh object, or COLLECTION operand without a collection
  (the EXACT solver accepts that): the stack skips the modifier.
- ``BMD_error_messages``: COLLECTION + INTERSECT with the FLOAT solver, an empty collection without
  EXACT, or a collection with a non-mesh object: the mesh does not change.
- The operands: the evaluated mesh of ``object`` (its own stack), or each mesh object of the
  collection (not the target), in the target space (``world_to_object @ matrix_world``).
- Materials: INDEX uses ``BKE_object_material_remap_calc``; TRANSFER makes the result slots from the
  target slots and adds the operand materials (``get_material_remap_transfer``).
- The geometry: ``hcsmith_core::modstack::boolean`` (stage B2: the exact port of EXACT; stage B1:
  boolmesh for MANIFOLD; the FLOAT solver, ``BM_mesh_intersect``, is not ported). A solver error (non-manifold input) keeps
  the input mesh, as in Blender; ``last_error`` has the Blender message.
"""

import _hcsmith_native as _n

from . import math as _math

#: The last error of each BOOLEAN modifier (``(object name, modifier name)`` -> Blender message).
last_error = {}

#: The UV map names of the last result of each BOOLEAN modifier (``(object name, modifier name)`` ->
#: ``(active, default)``, a name or None). See ``_result_uv_map_names``.
last_uv_map_names = {}


def is_disabled(ob, mod):
    """``is_disabled`` of MOD_boolean.cc."""
    if mod.operand_type == "OBJECT":
        o = mod.object
        return o is None or o.type != "MESH"
    return mod.collection is None and mod.solver != "EXACT"


def _collection_objects(col):
    """``FOREACH_COLLECTION_OBJECT_RECURSIVE``: the objects of the collection and its children."""
    return list(col.all_objects) if col is not None else []


def _error_messages(ob, mod):
    """``BMD_error_messages``: True when the modifier returns its input mesh."""
    use_exact = mod.solver == "EXACT"
    use_manifold = mod.solver == "MANIFOLD"
    msg = None
    if mod.operand_type == "COLLECTION":
        col = mod.collection
        if mod.operation == "INTERSECT" and not (use_exact or use_manifold):
            msg = "Cannot execute, intersect only available using exact solver"
        if not use_exact and not _collection_objects(col):
            msg = "Cannot execute, non-exact solver and empty collection"
        if col is not None and any(o.type != "MESH" for o in _collection_objects(col)):
            msg = "Cannot execute, the selected collection contains non mesh objects"
    if msg:
        last_error[(ob.name, mod.name)] = msg
        return True
    return False


def _slots(me):
    """Material slot ids of a mesh (scene material index or None)."""
    return list(me._d.materials())


def _remap_index_based(dst_slots, src_slots):
    """``get_material_remap_index_based`` = ``BKE_object_material_remap_calc(dst, src)``."""
    n = len(src_slots)
    if n <= 0:
        return [0]
    remap = [i if i < len(dst_slots) else 0 for i in range(n)]
    where = {}
    for i, m in enumerate(dst_slots):
        where[m] = i  # BLI_ghash_reinsert: the last slot of a material wins
    for i, m in enumerate(src_slots):
        if i < len(dst_slots) and m == dst_slots[i]:
            continue
        if m in where:
            remap[i] = where[m]
    return remap


def _uv_map_names_of(me):
    """``(active_uv_map_name, default_uv_map_name)`` of an input mesh; an empty name is None.

    With the lead mesh API ``uv_map_names`` (patch P3) the stored names are used. Without it, hcsmith
    has one rule: the first UV map is the active and the default map (``uv_layers.new`` on a mesh with
    no map sets both, as Blender)."""
    get = getattr(me._d, "uv_map_names", None)
    if get is not None:
        return tuple(get())
    names = list(me._d.uv_names())
    return (names[0], names[0]) if names else (None, None)


def _result_uv_map_names(meshes, out_uv_names):
    """The UV map names of the EXACT and MANIFOLD result (Blender 5.2).

    ``join_meshes_with_transforms`` (``realize_instances``): ``BKE_mesh_copy_parameters_for_eval``
    copies the names of the first mesh (the target) when they are set, then
    ``mesh_ensure_default_uv_map`` sets an empty default name to the first corner FLOAT2 attribute of
    the joined mesh. ``imesh_to_mesh`` (and the MANIFOLD output) copies the names of the joined mesh.
    No step sets an empty ACTIVE name: when the target has no UV map, the evaluated mesh has no active
    UV map (``mesh_ensure_active_uv_map`` runs only on ``modifier_apply``)."""
    active, default = _uv_map_names_of(meshes[0])
    if default is None and out_uv_names:
        default = out_uv_names[0]
    return active, default


def _store_uv_map_names(me, ob, mod, names):
    last_uv_map_names[(ob.name, mod.name)] = names
    put = getattr(me._d, "uv_map_names_set", None)
    if put is not None:
        put(*names)


def _matrix_cols(m):
    """A 4x4 matrix as 16 floats, column major (Blender ``float4x4``)."""
    return [float(m[r][c]) for c in range(4) for r in range(4)]


def eval_boolean(ob, me, mod):
    """``modify_mesh`` of MOD_boolean.cc: ``me`` is the evaluated mesh of ``ob`` before this modifier."""
    last_error.pop((ob.name, mod.name), None)
    last_uv_map_names.pop((ob.name, mod.name), None)
    if is_disabled(ob, mod):
        return me
    if _error_messages(ob, mod):
        return me
    if mod.solver == "FLOAT":
        raise NotImplementedError("BOOLEAN modifier: solver 'FLOAT' (BM_mesh_intersect) is not ported; "
                                  "use 'EXACT' or 'MANIFOLD'")
    # non_float_boolean_mesh
    world_to_object = ob.matrix_world.inverted()
    transfer = mod.material_mode == "TRANSFER"
    materials = None
    if transfer:
        materials = []
        for m in (_slots(me) or [None]):
            if m not in materials:
                materials.append(m)  # VectorSet::add_multiple
    meshes, transforms, remaps = [me], [_matrix_cols(_math.Matrix.Identity(4))], [[]]

    def add(o):
        om = o.to_mesh()
        if om is None:
            return
        meshes.append(om)
        transforms.append(_matrix_cols(world_to_object @ o.matrix_world))
        src = _slots(o.data) if o.data is not None else []
        if not transfer:
            remaps.append(_remap_index_based(_slots(ob.data), src))
        else:
            mp = []
            for i in range(len(_slots(om))):
                m = src[i] if i < len(src) else None
                if m is None:
                    mp.append(-1)
                else:
                    if m not in materials:
                        materials.append(m)  # VectorSet::index_of_or_add
                    mp.append(materials.index(m))
            remaps.append(mp)

    if mod.operand_type == "OBJECT":
        add(mod.object)
    else:
        for o in _collection_objects(mod.collection):
            if o.type == "MESH" and o != ob:
                add(o)
    if len(meshes) == 1 and mod.solver != "EXACT":
        return me
    # Only the target (an empty collection with EXACT): Blender runs the EXACT boolean on the one
    # mesh (the self-intersection pass); stage B2 does the same.
    out, err = _n.mod_boolean([m._d for m in meshes], transforms, remaps, mod.operation, mod.solver,
                              bool(mod.use_self), bool(mod.use_hole_tolerant), materials)
    if err is not None:
        kind, ids = err
        names = [ob.name] + [o.name for o in ([mod.object] if mod.operand_type == "OBJECT" else
                                               [o for o in _collection_objects(mod.collection)
                                                if o.type == "MESH" and o != ob])]
        if kind == "NON_MANIFOLD" and ids:
            msg = "Cannot execute, object(s) %s have non-manifold geometry" % ", ".join(
                "'%s'" % names[i] for i in ids)
        elif kind == "NON_MANIFOLD":
            msg = "Cannot execute, non-manifold inputs"
        elif kind == "RESULT_TOO_BIG":
            msg = "Boolean result is too big for solver to handle"
        else:
            msg = "Cannot execute, unknown error"
        if mod.solver == "EXACT":
            # Blender EXACT accepts open and self-intersecting meshes; stage B1 (boolmesh) does not.
            raise NotImplementedError("BOOLEAN modifier %r: solver 'EXACT' on this input needs the EXACT port "
                                      "(lane MS-B stage B2); boolmesh says: %s" % (mod.name, msg))
        last_error[(ob.name, mod.name)] = msg
        return me
    from . import Mesh
    res = Mesh(out, me._scene)
    out.name = me._d.name
    _store_uv_map_names(res, ob, mod, _result_uv_map_names(meshes, list(out.uv_names())))
    return res
