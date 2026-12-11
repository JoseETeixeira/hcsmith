"""Tests of the primitive operators, Scene.unit_settings and the mathutils buffer protocol (M7.2).

Run: hcsmith py test_primitives_units.py
Only the standard library and hcsmith are used. REF: values of Blender 5.2 (blender -b --factory-startup,
``bpy.ops.wm.read_factory_settings(use_empty=True)``, the same operator calls in the same order). REF_ROT and
the values in the rule tests: also Blender 5.2 (one primitive in an empty scene for each call).
"""
import ctypes
import hashlib
import os
import struct
import tempfile

import hcsmith
from hcsmith import _units
from hcsmith import math as mu

REF = {'cylinder': {'name': 'Cylinder',
              'mesh': 'Cylinder',
              'verts': 24,
              'edges': 36,
              'faces': 14,
              'tris': 44,
              'first': [[0.0, 0.003000000026077032, -0.019999999552965164],
                        [0.0, 0.003000000026077032, 0.019999999552965164],
                        [0.001500000013038516, 0.0025980761274695396, -0.019999999552965164]],
              'last': [-0.001500000013038516, 0.0025980761274695396, 0.019999999552965164],
              'sum': [0.0, 0.0, 0.0],
              'loc': [0.10000000149011612, 0.20000000298023224, 0.30000001192092896],
              'rot': [0.0, 0.0, 0.0],
              'mode': 'XYZ',
              'uv': ['UVMap'],
              'selected': ['Cylinder'],
              'active': 'Cylinder',
              'face_sizes': [4, 12],
              'tri0': [0, 1, 3],
              'uv0': [1.0, 0.5]},
 'cylinder_trifan': {'name': 'Cylinder.001',
                     'mesh': 'Cylinder.001',
                     'verts': 14,
                     'edges': 30,
                     'faces': 18,
                     'tris': 24,
                     'first': [[0.0, 0.0, -3.0], [0.0, 0.0, 3.0], [0.0, 2.0, -3.0]],
                     'last': [-0.8660253882408142, 1.0, 3.0],
                     'sum': [0.0, 0.0, 0.0],
                     'loc': [0.0, 0.0, 0.0],
                     'rot': [0.0, 0.0, 0.0],
                     'mode': 'XYZ',
                     'uv': [],
                     'selected': ['Cylinder.001'],
                     'active': 'Cylinder.001',
                     'face_sizes': [3, 4],
                     'tri0': [0, 2, 4],
                     'uv0': None},
 'sphere': {'name': 'Sphere',
            'mesh': 'Sphere',
            'verts': 62,
            'edges': 132,
            'faces': 72,
            'tris': 120,
            'first': [[0.0, 0.0, 1.0], [0.0, 0.5, 0.8660253882408142], [0.0, 0.8660253882408142, 0.5]],
            'last': [-0.25, 0.4330126941204071, -0.8660253882408142],
            'sum': [-1.7881393432617188e-07, 7.152557373046875e-07, 0.0],
            'loc': [0.0, 0.0, 0.0],
            'rot': [0.0, 0.0, 0.0],
            'mode': 'XYZ',
            'uv': ['UVMap'],
            'selected': ['Sphere'],
            'active': 'Sphere',
            'face_sizes': [3, 4],
            'tri0': [1, 0, 7],
            'uv0': [0.75, 0.8333333134651184]},
 'plane': {'name': 'Plane',
           'mesh': 'Plane',
           'verts': 4,
           'edges': 4,
           'faces': 1,
           'tris': 2,
           'first': [[-0.25, -0.25, 0.0], [0.25, -0.25, 0.0], [-0.25, 0.25, 0.0]],
           'last': [0.25, 0.25, 0.0],
           'sum': [0.0, 0.0, 0.0],
           'loc': [1.0, 0.0, 0.0],
           'rot': [0.0, 0.0, 0.0],
           'mode': 'XYZ',
           'uv': ['UVMap'],
           'selected': ['Plane'],
           'active': 'Plane',
           'face_sizes': [4],
           'tri0': [0, 1, 3],
           'uv0': [0.0, 0.0]},
 'cube': {'name': 'Cube',
          'mesh': 'Cube',
          'verts': 8,
          'edges': 12,
          'faces': 6,
          'tris': 12,
          'first': [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, -0.5]],
          'last': [0.5, 0.5, 0.5],
          'sum': [0.0, 0.0, 0.0],
          'loc': [0.0, 0.0, 0.0],
          'rot': [0.0, 0.0, 0.0],
          'mode': 'XYZ',
          'uv': ['UVMap'],
          'selected': ['Cube'],
          'active': 'Cube',
          'face_sizes': [4],
          'tri0': [0, 1, 3],
          'uv0': [0.375, 0.0]},
 'ico': {'name': 'Icosphere',
         'mesh': 'Icosphere',
         'verts': 42,
         'edges': 120,
         'faces': 80,
         'tris': 80,
         'first': [[0.0, 0.0, -0.5],
                   [0.36180365085601807, -0.2628626525402069, -0.22360976040363312],
                   [-0.1381940096616745, -0.42532461881637573, -0.22360992431640625]],
         'last': [0.08122777938842773, 0.24999763071537018, 0.4253271818161011],
         'sum': [0.0, 0.0, -5.960464477539063e-08],
         'loc': [0.0, 0.0, 0.0],
         'rot': [0.0, 0.0, 0.0],
         'mode': 'XYZ',
         'uv': ['UVMap'],
         'selected': ['Icosphere'],
         'active': 'Icosphere',
         'face_sizes': [3],
         'tri0': [0, 13, 12],
         'uv0': [0.18181900680065155, 0.0]},
 'cylinder_open': {'name': 'Cylinder.002',
                   'mesh': 'Cylinder.002',
                   'verts': 16,
                   'edges': 24,
                   'faces': 8,
                   'tris': 16,
                   'first': [[0.0, 0.5, -0.5], [0.0, 0.5, 0.5], [0.3535533845424652, 0.3535533845424652, -0.5]],
                   'last': [-0.3535533845424652, 0.3535533845424652, 0.5],
                   'sum': [0.0, 0.0, 0.0],
                   'loc': [0.0, 0.0, 0.0],
                   'rot': [0.0, 0.0, 0.0],
                   'mode': 'XYZ',
                   'uv': ['UVMap'],
                   'selected': ['Cylinder.002'],
                   'active': 'Cylinder.002',
                   'face_sizes': [4],
                   'tri0': [0, 1, 3],
                   'uv0': [1.0, 0.0]}}

# Vertex positions rounded to 5 decimals.
REF_ROT = {'rot_scale': {'faces': 9,
                         'loc': [1.0, -2.0, 0.5],
                         'rot': [0.3, -0.7, 1.1],
                         'scale': [1.0, 1.0, 1.0],
                         'verts': [[-0.0, 0.6, -0.375], [0.0, 0.6, 0.375], [0.23455, 0.37409, -0.375],
                                   [0.23455, 0.37409, 0.375], [0.29248, -0.13351, -0.375], [0.29248, -0.13351, 0.375],
                                   [0.13017, -0.54058, -0.375], [0.13017, -0.54058, 0.375], [-0.13017, -0.54058, -0.375],
                                   [-0.13017, -0.54058, 0.375], [-0.29248, -0.13351, -0.375], [-0.29248, -0.13351, 0.375],
                                   [-0.23455, 0.37409, -0.375], [-0.23455, 0.37409, 0.375]]},
           'rot_scale_plane': {'faces': 1,
                               'loc': [0.1, 0.2, 0.3],
                               'rot': [0.0, 0.0, 0.7854],
                               'scale': [1.0, 1.0, 1.0],
                               'verts': [[-0.75, -0.75, 0.0], [0.75, -0.75, 0.0], [-0.75, 0.75, 0.0], [0.75, 0.75, 0.0]]},
           'rot_scale_uv': {'faces': 20,
                            'loc': [0.0, 0.0, 0.0],
                            'rot': [1.2, 0.4, -2.0],
                            'scale': [1.0, 1.0, 1.0],
                            'verts': [[-0.0, 0.0, 1.4], [0.0, 0.74246, 0.98995], [0.0, 0.74246, -0.98995], [0.0, 0.0, -1.4],
                                      [0.23537, 0.22943, 0.98995], [0.33287, 0.32447, 0.0], [0.23537, 0.22943, -0.98995],
                                      [0.14547, -0.60066, 0.98995], [0.20572, -0.84947, -0.0], [0.14547, -0.60066, -0.98995],
                                      [-0.14547, -0.60066, 0.98995], [-0.20572, -0.84947, -0.0], [-0.14547, -0.60066, -0.98995],
                                      [-0.23537, 0.22943, 0.98995], [-0.33287, 0.32447, -0.0], [-0.23537, 0.22943, -0.98995],
                                      [0.0, 1.05, 0.0]]}}

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def close(a, b, eps=1e-6):
    a, b = list(a), list(b)
    assert len(a) == len(b), (a, b)
    assert all(abs(x - y) <= eps for x, y in zip(a, b)), (a, b)


def record(key):
    ob = hcsmith.context.object
    me = ob.data
    co = [list(v.co) for v in me.vertices]
    got = {'name': ob.name, 'mesh': me.name, 'verts': len(me.vertices), 'edges': len(me.edges), 'faces': len(me.polygons),
           'tris': len(me.loop_triangles), 'mode': ob.rotation_mode, 'uv': [u.name for u in me.uv_layers],
           'selected': [o.name for o in hcsmith.context.selected_objects], 'active': ob.name,
           'face_sizes': sorted(set(len(p.vertices) for p in me.polygons)), 'tri0': list(me.loop_triangles[0].vertices)}
    ref = REF[key]
    for k, v in got.items():
        assert v == ref[k], (key, k, v, ref[k])
    for a, b in zip(co[:3], ref['first']):
        close(a, b)
    close(co[-1], ref['last'])
    close([sum(c[i] for c in co) for i in range(3)], ref['sum'], 1e-5)
    close(ob.location, ref['loc'])
    close(ob.rotation_euler, ref['rot'])
    if ref['uv0'] is not None:
        close(me.uv_layers[0].data[0].uv, ref['uv0'])


@test
def test_primitive_operators_match_blender():
    hcsmith.new_scene()
    mesh = hcsmith.ops.mesh
    assert mesh.primitive_cylinder_add(vertices=12, radius=.003, depth=.04, location=(0.1, 0.2, 0.3)) == {'FINISHED'}
    record('cylinder')
    mesh.primitive_cylinder_add(vertices=6, radius=1, depth=2, end_fill_type='TRIFAN', calc_uvs=False, scale=(1, 2, 3))
    record('cylinder_trifan')
    mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=1)
    record('sphere')
    mesh.primitive_plane_add(size=0.5, location=(1, 0, 0), rotation=(0.0, 0.0, 0.0))
    record('plane')
    mesh.primitive_cube_add(size=1.0)
    record('cube')
    mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.5)
    record('ico')
    mesh.primitive_cylinder_add(vertices=8, radius=0.5, depth=1, end_fill_type='NOTHING')
    record('cylinder_open')
    assert len(hcsmith.context.scene.objects) == 7


@test
def test_primitive_rotation_scale_match_blender():
    mesh = hcsmith.ops.mesh
    for key, call in (('rot_scale', lambda: mesh.primitive_cylinder_add(
                           vertices=7, radius=0.3, depth=1.5, location=(1, -2, 0.5), rotation=(0.3, -0.7, 1.1),
                           scale=(1.0, 2.0, 0.5))),
                      ('rot_scale_uv', lambda: mesh.primitive_uv_sphere_add(
                           segments=5, ring_count=4, radius=0.7, rotation=(1.2, 0.4, -2.0), scale=(0.5, 1.5, 2.0))),
                      # The plane ignores scale (as Blender).
                      ('rot_scale_plane', lambda: mesh.primitive_plane_add(
                           size=1.5, rotation=(0.0, 0.0, 0.785398), scale=(2.0, 1.0, 1.0), location=(0.1, 0.2, 0.3)))):
        hcsmith.new_scene()
        call()
        ob, ref = hcsmith.context.object, REF_ROT[key]
        assert len(ob.data.polygons) == ref['faces'], key
        assert len(ob.data.vertices) == len(ref['verts']), key
        for v, r in zip(ob.data.vertices, ref['verts']):
            close(v.co, r, 1e-5)
        close(ob.rotation_euler, ref['rot'], 1e-5)
        close(ob.location, ref['loc'], 1e-5)
        close(ob.scale, ref['scale'], 1e-5)


def counts():
    me = hcsmith.context.object.data
    return len(me.vertices), len(me.polygons)


def raises(kind, call):
    n = len(hcsmith.context.scene.objects)
    try:
        call()
    except kind:
        assert len(hcsmith.context.scene.objects) == n, 'a failed call left an object'
        return
    raise AssertionError('no %s' % kind.__name__)


@test
def test_primitive_operator_rules_match_blender():
    """pyrna rules: clamps, error types, execution context arguments, align (Blender 5.2 values)."""
    hcsmith.new_scene()
    mesh = hcsmith.ops.mesh
    raises(TypeError, lambda: mesh.primitive_cylinder_add(end_fill_type='CAP'))
    raises(TypeError, lambda: mesh.primitive_cylinder_add(vertices=5.0))
    raises(TypeError, lambda: mesh.primitive_cube_add(size='a'))
    raises(TypeError, lambda: mesh.primitive_cube_add(location=('x', 0, 0)))
    raises(ValueError, lambda: mesh.primitive_cube_add(location=(1, 2)))
    raises(TypeError, lambda: mesh.primitive_cube_add(location=1.0))
    raises(TypeError, lambda: mesh.primitive_cube_add(align='XX'))
    raises(TypeError, lambda: mesh.primitive_cube_add(foo=1))
    raises(TypeError, lambda: mesh.primitive_cube_add(calc_uvs='a'))
    raises(NotImplementedError, lambda: mesh.primitive_uv_sphere_add(enter_editmode=True))  # no edit mode
    raises(ValueError, lambda: mesh.primitive_cylinder_add(radius=-1))  # radius 0: BM_edge_collapse is not ported
    raises(TypeError, lambda: mesh.primitive_cube_add('EXEC_DEFUALT'))
    raises(ValueError, lambda: mesh.primitive_cube_add('EXEC_DEFAULT', True, 1))
    raises(ValueError, lambda: mesh.primitive_cube_add('EXEC_DEFAULT', 'a'))
    raises(ValueError, lambda: mesh.primitive_cube_add(1.5))
    raises(ValueError, lambda: mesh.primitive_cube_add(1.5, size='a'))  # the positional arguments first
    raises(TypeError, lambda: mesh.primitive_cube_add('EXEC_DEFUALT', size='a'))
    raises(ValueError, lambda: mesh.primitive_cylinder_add(vertices=2**31))  # not in the C int range
    raises(TypeError, lambda: mesh.primitive_cube_add(size=10**400))
    raises(TypeError, lambda: mesh.primitive_cube_add(location=(10**400, 0, 0)))
    try:
        mesh.primitive_cube_add(1, 'EXEC_DEFAULT')
    except ValueError as e:
        assert str(e) == 'string arg must come before the boolean', str(e)
    else:
        raise AssertionError('int before string accepted')
    raises(ValueError, lambda: mesh.primitive_cube_add(size=float('nan')))  # Blender: NaN vertices
    assert len(hcsmith.context.scene.objects) == 0
    # Clamped to the hard range.
    mesh.primitive_cylinder_add(vertices=2)
    assert hcsmith.context.object.name == 'Cylinder' and counts() == (6, 5)
    mesh.primitive_uv_sphere_add(segments=2, ring_count=2)
    assert counts() == (8, 9)
    mesh.primitive_ico_sphere_add(subdivisions=0)
    assert counts() == (12, 20)
    for call, first, last in ((lambda: mesh.primitive_cube_add(size=-1), (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)),
                              (lambda: mesh.primitive_cube_add(size=0), (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)),
                              (lambda: mesh.primitive_plane_add(size=-1), (0, 0, 0), (0, 0, 0)),
                              (lambda: mesh.primitive_cylinder_add(depth=-1), (0, 1, 0), (-0.19509, 0.98079, 0)),
                              (lambda: mesh.primitive_cube_add(align='VIEW'), (-1, -1, -1), (1, 1, 1)),
                              (lambda: mesh.primitive_cube_add('EXEC_DEFAULT', size=1), (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)),
                              (lambda: mesh.primitive_cube_add('EXEC_DEFAULT', True, size=1), (-0.5, -0.5, -0.5),
                               (0.5, 0.5, 0.5)),
                              (lambda: mesh.primitive_cube_add('INVOKE_DEFAULT', 1), (-1, -1, -1), (1, 1, 1)),
                              (lambda: mesh.primitive_cube_add(size=float('inf')), (-5e11, -5e11, -5e11), (5e11, 5e11, 5e11)),
                              (lambda: mesh.primitive_cube_add(size=1e30), (-5e11, -5e11, -5e11), (5e11, 5e11, 5e11))):
        call()
        vs = hcsmith.context.object.data.vertices
        close(vs[0].co, first, 1e-5 * max(1.0, abs(first[0])))
        close(vs[len(vs) - 1].co, last, 1e-5 * max(1.0, abs(last[0])))
    # A given rotation wins over align CURSOR (Blender: "If rotation is set, always use it").
    mesh.primitive_cube_add(align='CURSOR', rotation=(0.5, 0, 0))
    close(hcsmith.context.object.rotation_euler, (0.5, 0, 0))
    close(hcsmith.context.object.data.vertices[0].co, (-1, -1, -1))
    mesh.primitive_cube_add(True)  # the undo flag alone
    # location, rotation and scale items: -1e12 .. 1e12 (float32 999999995904), also inf.
    big = 999999995904.0
    for kw, attr, want, v0 in ((dict(location=(1e30, -1e30, 0)), 'location', (big, -big, 0), (-1, -1, -1)),
                               (dict(location=(float('inf'), 0, 0)), 'location', (big, 0, 0), (-1, -1, -1)),
                               (dict(rotation=(1e30, 0, 0)), 'rotation_euler', (big, 0, 0), (-1, -1, -1)),
                               (dict(scale=(1e30, 1, 1)), 'scale', (1, 1, 1), (-big, -1, -1)),
                               (dict(scale=(float('inf'), 1, 1)), 'scale', (1, 1, 1), (-big, -1, -1)),
                               (dict(scale=(-2, 1, 1)), 'scale', (1, 1, 1), (2, -1, -1))):
        mesh.primitive_cube_add(**kw)
        ob = hcsmith.context.object
        assert tuple(getattr(ob, attr)) == want, (kw, tuple(getattr(ob, attr)))
        assert tuple(ob.data.vertices[0].co) == v0, (kw, tuple(ob.data.vertices[0].co))
    assert [m.name for m in hcsmith.data.meshes][-2:] == ['Cube.014', 'Cube.015']
    # A new mesh keeps its name until meshes.remove, also when no object uses it (Blender: M, Q.001).
    a, b = hcsmith.data.meshes.new('M'), hcsmith.data.meshes.new('M')
    assert (a.name, b.name) == ('M', 'M.001')
    hcsmith.new_scene()
    hcsmith.data.meshes.remove(hcsmith.data.meshes.new('M'))
    hcsmith.data.meshes.new('Q')
    assert [hcsmith.data.meshes.new('M').name, hcsmith.data.meshes.new('Q').name] == ['M', 'Q.001']
    # A failed operator frees its mesh name.
    raises(ValueError, lambda: mesh.primitive_cylinder_add(radius=0))
    assert hcsmith.data.meshes.new('Cylinder').name == 'Cylinder'


@test
def test_unit_settings():
    scene = hcsmith.new_scene()
    u = scene.unit_settings
    assert (u.system, u.system_rotation, u.scale_length, u.use_separate) == ('METRIC', 'DEGREES', 1.0, False)
    assert (u.length_unit, u.mass_unit, u.time_unit, u.temperature_unit) == ('METERS', 'KILOGRAMS', 'SECONDS', 'KELVIN')
    # scale_length is a float32 in 1e-9 .. 1e9 (Blender 5.2 values).
    for v, want in ((1.1, 1.100000023841858), (0.5e-9, 9.999999717180685e-10), (-5.0, 9.999999717180685e-10),
                    (1e12, 1e9), (float('inf'), 1e9), (float('-inf'), 9.999999717180685e-10), (3, 3.0), (0.5, 0.5)):
        u.scale_length = v
        assert scene.unit_settings.scale_length == want, (v, u.scale_length)
    # A new system sets the base length and mass units; time and temperature stay.
    u.time_unit = 'MILLISECONDS'
    for system, units in (('IMPERIAL', ['FEET', 'POUNDS', 'MILLISECONDS', 'KELVIN']),
                          ('NONE', ['ADAPTIVE', 'ADAPTIVE', 'MILLISECONDS', '']),
                          ('METRIC', ['METERS', 'KILOGRAMS', 'MILLISECONDS', 'KELVIN'])):
        u.system = system
        assert [u.length_unit, u.mass_unit, u.time_unit, u.temperature_unit] == units, (system, units)
    u.length_unit = 'CENTIMETERS'
    assert scene.unit_settings.length_unit == 'CENTIMETERS'
    # temperature_unit keeps its enum value across a system change (Blender 5.2: set the unit in the first
    # system, select the second system, read the unit).
    for first, unit, second, want in (
            ('METRIC', 'CELSIUS', 'IMPERIAL', 'FAHRENHEIT'), ('IMPERIAL', 'FAHRENHEIT', 'METRIC', 'CELSIUS'),
            ('METRIC', 'CELSIUS', 'NONE', ''), ('IMPERIAL', 'FAHRENHEIT', 'NONE', ''),
            ('METRIC', 'KELVIN', 'IMPERIAL', 'KELVIN'), ('IMPERIAL', 'KELVIN', 'METRIC', 'KELVIN'),
            ('METRIC', 'KELVIN', 'NONE', ''), ('METRIC', 'CELSIUS', 'METRIC', 'CELSIUS'),
            ('IMPERIAL', 'FAHRENHEIT', 'IMPERIAL', 'FAHRENHEIT'), ('METRIC', 'ADAPTIVE', 'NONE', 'ADAPTIVE'),
            ('IMPERIAL', 'ADAPTIVE', 'METRIC', 'ADAPTIVE'), ('NONE', 'ADAPTIVE', 'IMPERIAL', 'ADAPTIVE')):
        u.system = first
        u.temperature_unit = unit
        u.system = second
        assert scene.unit_settings.temperature_unit == want, (first, unit, second, u.temperature_unit)
    # Two steps (Blender 5.2): FAHRENHEIT in IMPERIAL, then NONE reads '', then METRIC reads CELSIUS.
    u.system = 'IMPERIAL'
    u.temperature_unit = 'FAHRENHEIT'
    u.system = 'NONE'
    assert u.temperature_unit == ''
    u.system = 'METRIC'
    assert u.temperature_unit == 'CELSIUS'
    # A stored temperature unit of the other system (for example in a file of an earlier hcsmith) reads as Blender.
    _units._Struct.__setattr__(u, 'temperature_unit', 'FAHRENHEIT')
    assert u.temperature_unit == 'CELSIUS'
    # Restore the state of the tests below (METRIC, KELVIN, CENTIMETERS).
    u.temperature_unit = 'KELVIN'
    u.length_unit = 'CENTIMETERS'
    for attr, value, items in (('system', 'METERS', "('NONE', 'METRIC', 'IMPERIAL')"),
                               ('length_unit', 'FEET', "('ADAPTIVE', 'KILOMETERS', 'METERS', 'CENTIMETERS', "
                                                       "'MILLIMETERS', 'MICROMETERS')"),
                               ('temperature_unit', 'XX', "('ADAPTIVE', 'KELVIN', 'CELSIUS')"),
                               ('system_rotation', 'XX', "('DEGREES', 'RADIANS')")):
        try:
            setattr(u, attr, value)
        except TypeError as e:
            assert str(e) == 'bpy_struct: item.attr = val: enum "%s" not found in %s' % (value, items), str(e)
        else:
            raise AssertionError('enum not checked: %s' % attr)
    u.system = 'NONE'  # one item: Blender writes ('ADAPTIVE'), not a Python tuple
    try:
        u.length_unit = 'METERS'
    except TypeError as e:
        assert str(e) == 'bpy_struct: item.attr = val: enum "METERS" not found in (\'ADAPTIVE\')', str(e)
    else:
        raise AssertionError('enum not checked: NONE length_unit')
    u.system = 'METRIC'
    try:
        u.scale_length = float('nan')  # Blender stores NaN; glTF extras are JSON
    except ValueError:
        pass
    else:
        raise AssertionError('NaN stored')
    for attr, value in (('scale_length', 'a'), ('scale_length', 10**400), ('use_separate', 'a')):
        try:
            setattr(u, attr, value)
        except TypeError:
            pass
        else:
            raise AssertionError('type not checked: %s' % attr)
    u.use_separate = 1
    assert u.use_separate is True
    # The settings are scene extras: a glTF save and load keeps them.
    u.system, u.length_unit, u.scale_length = 'IMPERIAL', 'INCHES', 0.25
    hcsmith.ops.mesh.primitive_cube_add()
    with tempfile.TemporaryDirectory(prefix='hcsmith_py_test_') as d:
        path = os.path.join(d, 'units.glb')
        scene.save(path)
        again = hcsmith.load(path).unit_settings
    assert (again.system, again.length_unit, again.scale_length, again.use_separate) == ('IMPERIAL', 'INCHES', 0.25, True)
    # A system that is not a Blender item (a foreign file) gives '' units, not an error.
    _units._Struct.__setattr__(u, 'system', 'metric')
    assert (u.length_unit, u.mass_unit) == ('', '')
    u.system = 'METRIC'
    assert u.length_unit == 'METERS'


@test
def test_buffer_protocol_float32():
    v = mu.Vector((0.1, 2, 3))
    m = memoryview(v)
    assert (m.format, m.itemsize, m.shape, m.readonly) == ('f', 4, (3,), True)
    assert m.tolist() == list(v)
    try:
        m[0] = 1.0
    except TypeError:
        pass
    else:
        raise AssertionError('buffer must be read-only')
    mat = mu.Matrix(((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16)))
    mm = memoryview(mat)
    assert mm.shape == (4, 4) and mm.format == 'f'
    assert mm.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    assert memoryview(mu.Matrix.Identity(3)).shape == (3, 3)
    assert memoryview(mu.Quaternion((1, 2, 3, 4))).tolist() == [1, 2, 3, 4]
    assert memoryview(mu.Euler((1, 2, 3), 'XYZ')).tolist() == [1, 2, 3]
    assert memoryview(mu.Color((0.25, 0.5, 1.0))).tolist() == [0.25, 0.5, 1.0]
    # Column order (Blender: strides (4, 16), F-contiguous); a SIMPLE request gives the column-order bytes.
    assert (mm.strides, mm.f_contiguous, mm.c_contiguous) == ((4, 16), True, False)
    cols = [mat[r][c] for c in range(4) for r in range(4)]
    assert hashlib.sha256(mat).digest() == hashlib.sha256(struct.pack('16f', *cols)).digest()
    assert memoryview(mu.Matrix(((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)))).strides == (4, 12)
    # A PyBUF_WRITABLE request raises BufferError (Blender 5.2 gives a writable live view: a documented GAP).
    api = ctypes.pythonapi
    api.PyObject_GetBuffer.argtypes = (ctypes.py_object, ctypes.c_void_p, ctypes.c_int)
    api.PyObject_GetBuffer.restype = ctypes.c_int
    view = ctypes.create_string_buffer(96)
    try:
        api.PyObject_GetBuffer(v, view, 0x1)
    except BufferError:
        pass
    else:
        raise AssertionError('writable buffer given')
    # The buffer is a copy at export time (Blender: a view of the live values).
    v.x = 7.0
    assert m.tolist()[0] == struct.unpack('f', struct.pack('f', 0.1))[0]
    # A wrapped vector reads the current value of its owner.
    hcsmith.new_scene()
    hcsmith.ops.mesh.primitive_cube_add()
    ob = hcsmith.context.object
    ob.location = (1, 2, 3)
    assert memoryview(ob.location).tolist() == [1, 2, 3]


def main():
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", fn.__name__, type(e).__name__, e)
    print("PY_TESTS %d passed %d failed" % (len(TESTS) - failed, failed))
    if failed:
        raise SystemExit(1)


main()
