"""Mesh primitive operators: ``hcsmith.ops.mesh.primitive_*_add`` (``bpy.ops.mesh.primitive_*_add``).

Port of Blender 5.2 ``editors/mesh/editmesh_add.cc`` (``add_primitive_*_exec``) and
``editors/object/object_add.cc`` (``ED_object_add_type``, ``ED_object_new_primitive_matrix``) on the
ported bmesh ops ``create_grid``, ``create_cube``, ``create_cone``, ``create_uvsphere`` and
``create_icosphere`` (``crates/hcsmith-core/src/bm``). Object mode only (``enter_editmode=True`` raises).

Each operator makes a new mesh and object with the Blender name (``Plane``, ``Cube``, ``Cylinder``,
``Sphere``, ``Icosphere``; ``.001``, ``.002`` ... when the name is used), links it to
``scene.collection``, sets ``location`` and ``rotation`` (object ``rotation_euler``) and selects it as
the only selected and the active object (``context.object``). ``scale`` and the size values go into the
mesh, as in Blender (the plane ignores ``scale``, as in Blender). With ``calc_uvs=True`` (default) the
mesh has the UV map ``UVMap``.

The arguments follow the operator rules of Blender (``bpy.ops`` ``_parse_args`` and ``pyrna``): the
positional arguments are an execution context (a string, checked) and an undo flag (an int, not used),
the string first, checked before the keywords. An int outside the C int range raises ValueError; an
int above the float range raises TypeError. Other out-of-range numbers are clamped to the hard range
(``vertices`` 3 to 10000000, ``segments`` and ``ring_count`` 3 to 100000, ``subdivisions`` 1 to 10,
the sizes 0 to 1e12, each item of ``location``, ``rotation`` and ``scale`` -1e12 to 1e12, also inf).
A wrong type raises TypeError; a vector without 3 values raises ValueError. A NaN raises ValueError (Blender makes NaN vertices; JSON has
no NaN). ``align`` ``VIEW`` and ``CURSOR`` are ``WORLD`` (no view, as Blender in background mode; the
factory 3D cursor has no rotation, and hcsmith has no 3D cursor). A zero ``radius`` of a cylinder or UV
sphere raises (the bmesh op needs ``BM_edge_collapse``, which is not ported).
"""

import math
from numbers import Integral, Real

from . import context, data, ops
from . import math as _math
from ._bmesh import Edit, mesh as _bmesh_module

_bmops = _bmesh_module.ops
_ERR = "Converting py args to operator properties: "
_CONTEXTS = ('INVOKE_DEFAULT', 'INVOKE_REGION_WIN', 'INVOKE_REGION_CHANNELS', 'INVOKE_REGION_PREVIEW', 'INVOKE_AREA',
             'INVOKE_SCREEN', 'EXEC_DEFAULT', 'EXEC_REGION_WIN', 'EXEC_REGION_CHANNELS', 'EXEC_REGION_PREVIEW',
             'EXEC_AREA', 'EXEC_SCREEN')
_SIZE_MAX = 1e12  # OBJECT_ADD_SIZE_MAXF


def _primitive_matrix(rotation, scale):
    """``ED_object_new_primitive_matrix`` for a new object with ``rotation``: the mesh matrix is the
    inverse of the object rotation times the rotation (float32, as Blender), then the scale."""
    rmat = _math.Euler(rotation, "XYZ").to_matrix()
    imat = (rmat.inverted() @ rmat).inverted()
    prim = imat.to_4x4()
    for i in range(3):
        for j in range(3):
            prim[i][j] *= scale[j]
    return prim


def _no_nan(v):
    if math.isnan(v):
        raise ValueError("%sNaN is not supported (Blender makes NaN vertices)" % _ERR)
    return v


def _float(op, name, v):
    try:
        f = float(v) if isinstance(v, Real) else None
    except OverflowError:  # an int above the float range
        f = None
    if f is None:
        raise TypeError("%sMESH_OT_%s.%s expected a float type, not %s" % (_ERR, op, name, type(v).__name__))
    return min(max(_no_nan(f), 0.0), _SIZE_MAX)


def _int(op, name, v, lo, hi):
    if not isinstance(v, Integral):
        raise TypeError("%sMESH_OT_%s.%s expected an int type, not %s" % (_ERR, op, name, type(v).__name__))
    if not -2**31 <= v < 2**31:
        raise ValueError("%sMESH_OT_%s.%s value not in 'int' range ((-0x7fffffff - 1), 0x7fffffff)" % (_ERR, op, name))
    return min(max(int(v), lo), hi)


def _bool(op, name, v):
    if not isinstance(v, Integral) or v not in (0, 1):
        raise TypeError("%sMESH_OT_%s.%s expected True/False or 0/1, not %s" % (_ERR, op, name, type(v).__name__))
    return bool(v)


def _enum(v, items):
    if v not in items:
        raise TypeError("%senum \"%s\" not found in %s" % (_ERR, v, items))
    return v


def _vec3(v):
    try:
        items = list(v)
    except TypeError:
        raise TypeError(_ERR) from None
    if len(items) != 3:
        raise ValueError("%ssequences of dimension 0 should contain 3 items, not %d" % (_ERR, len(items)))
    out = []
    for x in items:
        try:
            f = float(x) if isinstance(x, Real) else None
        except OverflowError:  # an int above the float range (Blender: SystemError)
            f = None
        if f is None:
            raise TypeError("%sexpected sequence items of type float, not %s" % (_ERR, type(x).__name__))
        out.append(min(max(_no_nan(f), -_SIZE_MAX), _SIZE_MAX))
    return tuple(out)


def _check_exec_args(op, args):
    """``bpy.ops`` ``_parse_args``: one string (the execution context) and one int (the undo flag), the
    string first."""
    exec_ctx = undo = None
    for arg in args:
        if exec_ctx is None and isinstance(arg, str):
            if undo is not None:
                raise ValueError("string arg must come before the boolean")
            exec_ctx = arg
        elif undo is None and isinstance(arg, int):
            undo = arg
        else:
            raise ValueError("1-2 args execution context is supported")
    if exec_ctx is not None and exec_ctx not in _CONTEXTS:
        raise TypeError('Calling operator "bpy.ops.mesh.%s" error, expected a string enum in %s' % (op, _CONTEXTS))


def _add(op, name, build, enter_editmode, align, location, rotation, scale, calc_uvs, use_scale=True):
    """Check the other arguments (the operator checked ``args`` first), then make the mesh
    (``build(bm, matrix, calc_uvs)``) and the object."""
    calc_uvs = _bool(op, "calc_uvs", calc_uvs)
    if _bool(op, "enter_editmode", enter_editmode):
        raise NotImplementedError("bpy.ops.mesh.%s: enter_editmode=True is not supported (no edit mode in hcsmith)" % op)
    location, rotation, scale = _vec3(location), _vec3(rotation), _vec3(scale)
    _enum(align, ("WORLD", "VIEW", "CURSOR"))
    scene = context.scene
    me = data.meshes.new(name)
    try:
        if calc_uvs:
            # ED_mesh_uv_ensure on the mesh, then the edit mesh from it (make_prim_init).
            me.uv_layers.new(name="UVMap")
        bm = Edit()
        bm.from_mesh(me)
        try:
            build(bm, _primitive_matrix(rotation, scale if use_scale else (1.0, 1.0, 1.0)), calc_uvs)
            bm.to_mesh(me)
        finally:
            bm.free()
    except BaseException:
        data.meshes.remove(me)  # the name is free again
        raise
    ob = data.objects.new(name, me)
    scene.collection.objects.link(ob)
    ob.location = location
    ob.rotation_euler = rotation
    for other in scene.objects:
        other.select_set(False)
    ob.select_set(True)
    scene.active_object = ob
    return {"FINISHED"}


class _MeshOps:
    """``hcsmith.ops.mesh`` (``bpy.ops.mesh``): the primitive operators."""

    @staticmethod
    def primitive_plane_add(*args, size=2.0, calc_uvs=True, enter_editmode=False, align="WORLD",
                            location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
        """``bpy.ops.mesh.primitive_plane_add``: ``create_grid`` 1 x 1 with ``size / 2`` (no ``scale``)."""
        op = "primitive_plane_add"
        _check_exec_args(op, args)
        size = _float(op, "size", size)
        return _add(op, "Plane", lambda bm, m, uvs: _bmops.create_grid(
            bm, x_segments=1, y_segments=1, size=size / 2.0, matrix=m, calc_uvs=uvs),
            enter_editmode, align, location, rotation, scale, calc_uvs, use_scale=False)

    @staticmethod
    def primitive_cube_add(*args, size=2.0, calc_uvs=True, enter_editmode=False, align="WORLD",
                           location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
        """``bpy.ops.mesh.primitive_cube_add``: ``create_cube`` with ``size``."""
        op = "primitive_cube_add"
        _check_exec_args(op, args)
        size = _float(op, "size", size)
        return _add(op, "Cube", lambda bm, m, uvs: _bmops.create_cube(bm, size=size, matrix=m, calc_uvs=uvs),
                    enter_editmode, align, location, rotation, scale, calc_uvs)

    @staticmethod
    def primitive_cylinder_add(*args, vertices=32, radius=1.0, depth=2.0, end_fill_type="NGON", calc_uvs=True,
                               enter_editmode=False, align="WORLD", location=(0.0, 0.0, 0.0),
                               rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
        """``bpy.ops.mesh.primitive_cylinder_add``: ``create_cone`` with ``radius1 = radius2 = radius``;
        ``end_fill_type`` NOTHING, NGON or TRIFAN."""
        op = "primitive_cylinder_add"
        _check_exec_args(op, args)
        vertices = _int(op, "vertices", vertices, 3, 10000000)
        radius, depth = _float(op, "radius", radius), _float(op, "depth", depth)
        fill = _enum(end_fill_type, ("NOTHING", "NGON", "TRIFAN"))
        return _add(op, "Cylinder", lambda bm, m, uvs: _bmops.create_cone(
            bm, segments=vertices, radius1=radius, radius2=radius, depth=depth, cap_ends=fill != "NOTHING",
            cap_tris=fill == "TRIFAN", matrix=m, calc_uvs=uvs),
            enter_editmode, align, location, rotation, scale, calc_uvs)

    @staticmethod
    def primitive_uv_sphere_add(*args, segments=32, ring_count=16, radius=1.0, calc_uvs=True, enter_editmode=False,
                                align="WORLD", location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0),
                                scale=(1.0, 1.0, 1.0)):
        """``bpy.ops.mesh.primitive_uv_sphere_add``: ``create_uvsphere`` (u = segments, v = ring_count)."""
        op = "primitive_uv_sphere_add"
        _check_exec_args(op, args)
        segments = _int(op, "segments", segments, 3, 100000)
        ring_count = _int(op, "ring_count", ring_count, 3, 100000)
        radius = _float(op, "radius", radius)
        return _add(op, "Sphere", lambda bm, m, uvs: _bmops.create_uvsphere(
            bm, u_segments=segments, v_segments=ring_count, radius=radius, matrix=m, calc_uvs=uvs),
            enter_editmode, align, location, rotation, scale, calc_uvs)

    @staticmethod
    def primitive_ico_sphere_add(*args, subdivisions=2, radius=1.0, calc_uvs=True, enter_editmode=False,
                                 align="WORLD", location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0),
                                 scale=(1.0, 1.0, 1.0)):
        """``bpy.ops.mesh.primitive_ico_sphere_add``: ``create_icosphere``."""
        op = "primitive_ico_sphere_add"
        _check_exec_args(op, args)
        subdivisions = _int(op, "subdivisions", subdivisions, 1, 10)
        radius = _float(op, "radius", radius)
        return _add(op, "Icosphere", lambda bm, m, uvs: _bmops.create_icosphere(
            bm, subdivisions=subdivisions, radius=radius, matrix=m, calc_uvs=uvs),
            enter_editmode, align, location, rotation, scale, calc_uvs)


ops._ns["mesh"] = _MeshOps()
