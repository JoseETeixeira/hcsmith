"""Tests of the DECIMATE modifier (lane MS-A). Run: hcsmith py test_mod_msa.py -- TMPDIR

The expected numbers come from Blender 5.2.0 (blender -b, the same script with bpy). With --blender the
script prints the numbers of the host and does not compare them.
"""
import math
import sys

try:
    import bpy as _host
    BLENDER = True
except ImportError:
    import hcsmith as _host
    BLENDER = False

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def grid(name, n=8, z=lambda x, y: 0.0):
    """An n x n quad grid on [-1, 1]^2 with a UV map (u, v) = (x, y) scaled to [0, 1]."""
    if BLENDER:
        _host.ops.wm.read_factory_settings(use_empty=True)
        scene = _host.context.scene
        me = _host.data.meshes.new(name)
    else:
        scene = _host.new_scene()
        me = scene.meshes.new(name)
    s = 2.0 / n
    v = [(-1 + i * s, -1 + j * s, z(-1 + i * s, -1 + j * s)) for j in range(n + 1) for i in range(n + 1)]
    f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
         for j in range(n) for i in range(n)]
    me.from_pydata(v, [], f)
    uv = me.uv_layers.new(name="UVMap")
    for li, lo in enumerate(me.loops):
        co = v[lo.vertex_index]
        uv.data[li].uv = ((co[0] + 1) / 2, (co[1] + 1) / 2)
    if BLENDER:
        ob = _host.data.objects.new(name, me)
    else:
        ob = scene.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def evaluated(ob):
    if BLENDER:
        dg = _host.context.evaluated_depsgraph_get()
        return ob.evaluated_get(dg).to_mesh()
    return ob.to_mesh()


def apply(ob, name):
    if BLENDER:
        with _host.context.temp_override(object=ob, active_object=ob):
            return _host.ops.object.modifier_apply(modifier=name)
    return _host.ops.object.modifier_apply(modifier=name, object=ob)


def bump(x, y):
    return 0.3 * math.sin(2.1 * x) * math.cos(1.7 * y)


def counts(me):
    return (len(me.vertices), len(me.edges), len(me.polygons))


RESULTS = {}


def check(key, got, want):
    RESULTS[key] = got
    if not BLENDER:
        assert got == want, "%s: got %r, Blender 5.2 gives %r" % (key, got, want)


@test
def collapse_ratio():
    for ratio, tri, want in ((0.5, False, (41, 89, 49)), (0.25, False, (22, 51, 30)),
                             (0.25, True, (22, 53, 32)), (0.1, True, (10, 21, 12))):
        ob = grid("g", 8, bump)
        m = ob.modifiers.new("Dec", "DECIMATE")
        m.ratio, m.use_collapse_triangulate = ratio, tri
        check("collapse:%s:%s" % (ratio, tri), counts(evaluated(ob)), want)


@test
def collapse_symmetry():
    for axis, want in (("X", (26, 59, 34)), ("Y", (26, 57, 32)), ("Z", (26, 59, 34))):
        ob = grid("g", 8, bump)
        m = ob.modifiers.new("Dec", "DECIMATE")
        m.ratio, m.use_symmetry, m.symmetry_axis = 0.3, True, axis
        check("symmetry:%s" % axis, counts(evaluated(ob)), want)


@test
def collapse_apply():
    ob = grid("g", 8, bump)
    m = ob.modifiers.new("Dec", "DECIMATE")
    m.ratio = 0.3
    r = apply(ob, "Dec")
    check("apply", (sorted(r), counts(ob.data), len(ob.modifiers)), (["FINISHED"], (26, 59, 34), 0))


@test
def collapse_vertex_group():
    for factor, inv, want in ((1.0, False, ((28, 57, 30), [-1.0, -1.0, 0.03337])),
                             (3.0, True, ((28, 55, 28), [-0.99951, -0.99907, 0.03872]))):
        ob = grid("g", 8, bump)
        g = ob.vertex_groups.new(name="W")
        for v in ob.data.vertices:
            g.add([v.index], (v.co.x + 1.0) / 2.0, "REPLACE")
        m = ob.modifiers.new("Dec", "DECIMATE")
        m.ratio, m.vertex_group, m.vertex_group_factor, m.invert_vertex_group = 0.3, "W", factor, inv
        me = evaluated(ob)
        check("vgroup:%s:%s" % (factor, inv), (counts(me), [round(c, 5) for c in me.vertices[0].co]), want)


@test
def unsubdiv():
    for it in (1, 2, 3):
        ob = grid("g", 8)
        m = ob.modifiers.new("Dec", "DECIMATE")
        m.decimate_type, m.iterations = "UNSUBDIV", it
        check("unsubdiv:%d" % it, counts(evaluated(ob)), {1: (44, 84, 41), 2: (32, 61, 30), 3: (27, 57, 31)}[it])


@test
def dissolve():
    for deg, bound, want in ((5.0, False, (76, 128, 53)), (40.0, True, (2, 1, 0))):
        ob = grid("g", 8, bump)
        m = ob.modifiers.new("Dec", "DECIMATE")
        m.decimate_type, m.angle_limit, m.use_dissolve_boundaries = "DISSOLVE", math.radians(deg), bound
        m.delimit = {"UV"}
        check("dissolve:%s:%s" % (deg, bound), counts(evaluated(ob)), want)


@test
def no_change_values():
    """ratio 1.0, iterations 0 and angle_limit 0.0 give the input mesh (MOD_decimate early returns)."""
    for kind, attr, val in (("COLLAPSE", "ratio", 1.0), ("UNSUBDIV", "iterations", 0), ("DISSOLVE", "angle_limit", 0.0)):
        ob = grid("g", 4, bump)
        m = ob.modifiers.new("Dec", "DECIMATE")
        m.decimate_type = kind
        setattr(m, attr, val)
        check("nochange:%s" % kind, counts(evaluated(ob)), (25, 40, 16))


@test
def enum_values():
    ob = grid("g", 2)
    m = ob.modifiers.new("Dec", "DECIMATE")
    got = []
    for name, bad in (("decimate_type", "NONE"), ("symmetry_axis", "W")):
        try:
            setattr(m, name, bad)
            got.append("accepted")
        except (TypeError, ValueError):
            got.append("error")
    m.delimit = {"NORMAL", "MATERIAL", "SEAM", "SHARP", "UV"}
    got.append(sorted(m.delimit))
    check("enums", got, ["error", "error", ["MATERIAL", "NORMAL", "SEAM", "SHARP", "UV"]])


def main():
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("ok", fn.__name__)
        except AssertionError as e:
            failed += 1
            print("FAIL", fn.__name__, e)
    if BLENDER:
        for k, v in RESULTS.items():
            print("RESULT", k, v)
    print("%d tests, %d failed" % (len(TESTS), failed))
    if failed:
        raise SystemExit(1)


main()
