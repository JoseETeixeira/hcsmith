"""Tests of the BOOLEAN modifier row (lane MS-B). Run: hcsmith py test_mod_msb.py -- TMPDIR

Only the standard library and hcsmith are used. The expected values come from Blender 5.2
(blender -b probes of lane MS-B).
"""
import hcsmith
from hcsmith import _mod_msb

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def cube(scene, name, c=(0.0, 0.0, 0.0), h=1.0):
    me = scene.meshes.new(name)
    v = [(c[0] + x * h, c[1] + y * h, c[2] + z * h) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    ob = scene.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def volume(me):
    co = [tuple(v.co) for v in me.vertices]
    s = 0.0
    for p in me.polygons:
        vs = list(p.vertices)
        a = co[vs[0]]
        for k in range(1, len(vs) - 1):
            b, c = co[vs[k]], co[vs[k + 1]]
            s += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                  + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return s


def close(a, b, eps=1e-6):
    assert abs(a - b) <= eps, (a, b)


@test
def defaults_and_row():
    s = hcsmith.new_scene()
    a = cube(s, "A")
    m = a.modifiers.new("Boolean", "BOOLEAN")
    assert (m.operation, m.solver, m.operand_type, m.material_mode) == ("DIFFERENCE", "EXACT", "OBJECT", "INDEX")
    close(m.double_threshold, 1e-6)
    from hcsmith import _modstack
    assert _modstack.TYPES_EVAL["BOOLEAN"] is _mod_msb.eval_boolean


@test
def disabled_without_object():
    # Blender: is_disabled -> the stack skips the modifier.
    s = hcsmith.new_scene()
    a = cube(s, "A")
    a.modifiers.new("Boolean", "BOOLEAN")
    me = a.to_mesh()
    assert (len(me.vertices), len(me.polygons)) == (8, 6)
    assert _mod_msb.is_disabled(a, a.modifiers[0])


@test
def operations_volume():
    for op, vol in (("DIFFERENCE", 7.0), ("UNION", 15.0), ("INTERSECT", 1.0)):
        for solver in ("EXACT", "MANIFOLD"):
            s = hcsmith.new_scene()
            a = cube(s, "A")
            b = cube(s, "B", (1.0, 1.0, 1.0))
            m = a.modifiers.new("Boolean", "BOOLEAN")
            m.object, m.operation, m.solver = b, op, solver
            close(volume(a.to_mesh()), vol)


@test
def operand_transform():
    # The operand is in the target space: world_to_object @ operand.matrix_world.
    s = hcsmith.new_scene()
    a = cube(s, "A")
    b = cube(s, "B")
    a.location = (5.0, 0.0, 0.0)
    b.location = (6.0, 1.0, 1.0)
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object = b
    close(volume(a.to_mesh()), 7.0)


@test
def empty_operand():
    # Blender: an operand with 0 faces: UNION and DIFFERENCE keep the target, INTERSECT is empty.
    for op, nf in (("UNION", 6), ("DIFFERENCE", 6), ("INTERSECT", 0)):
        s = hcsmith.new_scene()
        a = cube(s, "A")
        b = cube(s, "B")
        b.data.clear_geometry()
        m = a.modifiers.new("Boolean", "BOOLEAN")
        m.object, m.operation = b, op
        me = a.to_mesh()
        assert (len(me.polygons) > 0) == (nf > 0), (op, len(me.polygons))


@test
def manifold_non_manifold_operand():
    # Blender MANIFOLD: the mesh does not change and the modifier has an error.
    s = hcsmith.new_scene()
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    me = b.data
    me.from_pydata([tuple(v.co) for v in me.vertices], [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1)])
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object, m.solver = b, "MANIFOLD"
    out = a.to_mesh()
    assert (len(out.vertices), len(out.polygons)) == (8, 6)
    assert "non-manifold" in _mod_msb.last_error[("A", "Boolean")]


@test
def material_remap_index_based():
    assert _mod_msb._remap_index_based([1, 2], [2]) == [1]
    assert _mod_msb._remap_index_based([1], [5, 6]) == [0, 0]
    assert _mod_msb._remap_index_based([1, 2], [1, 3]) == [0, 1]
    assert _mod_msb._remap_index_based([], []) == [0]
    assert _mod_msb._remap_index_based([4, 4], [4]) == [0]  # same slot: keep the index


@test
def material_transfer():
    s = hcsmith.new_scene()
    ma, mc = s.materials.new("A_mat"), s.materials.new("C_mat")
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    a.data.materials.append(ma)
    b.data.materials.append(mc)
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object, m.material_mode = b, "TRANSFER"
    out = a.to_mesh()
    assert [x.name for x in out.materials] == ["A_mat", "C_mat"]
    mats = {p.material_index for p in out.polygons}
    assert mats == {0, 1}, mats


@test
def exact_ngons_and_open_operand():
    # Stage B2 (exact EXACT port). Blender 5.2: the difference of two cubes has 9 polygons (the
    # cut faces stay n-gons); an open operand with use_hole_tolerant gives the same volume.
    s = hcsmith.new_scene()
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object, m.operation, m.solver = b, "DIFFERENCE", "EXACT"
    me = a.to_mesh()
    assert len(me.polygons) == 9, len(me.polygons)
    close(volume(me), 7.0)
    me_b = s.meshes.new("Open")
    v = [(1.0 + x, 1.0 + y, 1.0 + z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    me_b.from_pydata(v, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4)])
    b.data = me_b
    m.use_hole_tolerant = True
    me = a.to_mesh()
    close(volume(me), 7.0)


@test
def uv_map_names():
    # Blender 5.2 evaluated mesh: the active UV map is the target one (none when the target has no
    # map); the default map is the target one, else the first map of the joined mesh.
    s = hcsmith.new_scene()
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    b.data.uv_layers.new(name="CutUV")
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object, m.operation, m.solver = b, "DIFFERENCE", "EXACT"
    a.to_mesh()
    assert _mod_msb.last_uv_map_names[("A", "Boolean")] == (None, "CutUV"), _mod_msb.last_uv_map_names
    a.data.uv_layers.new(name="UVMap")
    a.to_mesh()
    assert _mod_msb.last_uv_map_names[("A", "Boolean")] == ("UVMap", "UVMap"), _mod_msb.last_uv_map_names


@test
def uv_map_names_p3():
    # Blender 5.2: uv_layers.new sets an empty active or default name; a removed active map gives the
    # map at the same index (clamped); the evaluated BOOLEAN result of a target with no UV map has no
    # active map, and modifier_apply sets one (mesh_ensure_active_uv_map: the default map).
    s = hcsmith.new_scene()
    me = s.meshes.new("M")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    assert me.uv_layers.active is None
    me.uv_layers.new(name="A")
    me.uv_layers.new(name="B")
    assert me.uv_layers.active.name == "A"
    me.uv_layers.active = me.uv_layers["B"]
    assert me._d.uv_map_names() == ("B", "A")
    me.uv_layers.remove(me.uv_layers["B"])
    assert me._d.uv_map_names() == ("A", "A")
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    b.data.uv_layers.new(name="CutUV")
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object, m.operation, m.solver = b, "DIFFERENCE", "EXACT"
    assert a.to_mesh().uv_layers.active is None
    hcsmith.ops.object.modifier_apply(modifier="Boolean", object=a)
    assert a.data._d.uv_map_names() == ("CutUV", "CutUV"), a.data._d.uv_map_names()


@test
def merge_customdata_ulps():
    # BKE_mesh_merge_customdata_for_apply_modifier: corners of one vertex within 12 ulp get the value
    # of the first corner; 13 ulp stay apart.
    import struct

    def ulp(x, n):
        return struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", x))[0] + n))[0]

    s = hcsmith.new_scene()
    me = s.meshes.new("M")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)], [], [(0, 1, 2), (0, 3, 4), (0, 4, 1)])
    uv = me.uv_layers.new(name="UVMap")
    vals = [0.25, 0.5, 0.1, 0.1, 0.2, 0.2, ulp(0.25, 12), 0.5, 0.3, 0.3, 0.4, 0.4, ulp(0.25, 13), 0.5, 0.6, 0.6, 0.7, 0.7]
    uv.data.foreach_set("uv", vals)
    me._d.merge_customdata_for_apply_modifier()
    got = [0.0] * len(vals)
    uv.data.foreach_get("uv", got)
    assert got[6] == 0.25, got[6]
    assert got[12] == ulp(0.25, 13), got[12]


@test
def float_solver_not_ported():
    s = hcsmith.new_scene()
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object, m.solver = b, "FLOAT"
    try:
        a.to_mesh()
    except NotImplementedError as e:
        assert "FLOAT" in str(e)
    else:
        raise AssertionError("NotImplementedError was not raised")


@test
def apply_removes_row():
    s = hcsmith.new_scene()
    a = cube(s, "A")
    b = cube(s, "B", (1.0, 1.0, 1.0))
    m = a.modifiers.new("Boolean", "BOOLEAN")
    m.object = b
    hcsmith.ops.object.modifier_apply(modifier="Boolean", object=a)
    assert len(a.modifiers) == 0
    close(volume(a.data), 7.0)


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
