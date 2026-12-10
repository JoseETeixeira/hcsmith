"""Tests of the hcsmith Python API. Run: hcsmith py test_api.py -- TMPDIR

Only the standard library and hcsmith are used (no numpy). Each test prints "ok NAME"; the
first failure raises and the exit code is not 0.
"""
import math as pymath
import os
import sys
import tempfile

import hcsmith
from hcsmith import math as mu
from hcsmith import mesh as bmesh
from hcsmith.math.bvhtree import BVHTree
from hcsmith.math.kdtree import KDTree

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def close(a, b, eps=1e-6):
    a, b = list(a), list(b)
    assert len(a) == len(b), (a, b)
    assert all(abs(x - y) <= eps for x, y in zip(a, b)), (a, b)


def cube(scene, name="cube"):
    me = scene.meshes.new(name)
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    ob = scene.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


@test
def argv_after_double_dash():
    # hcsmith.argv: the arguments after "--" (the Blender script rule), else all script arguments. The test
    # passes for "hcsmith py test_api.py -- DIR" (the cargo runner) and for "hcsmith py test_api.py".
    if "--" in sys.argv:
        assert hcsmith.argv == sys.argv[sys.argv.index("--") + 1:]
    else:
        assert hcsmith.argv == sys.argv[1:]


@test
def vector_basics():
    v = mu.Vector((3.0, 4.0, 0.0))
    assert v.length == 5.0
    close(v.normalized(), (0.6, 0.8, 0.0))
    assert (v @ v) == 25.0
    close(v.cross(mu.Vector((0, 0, 1))), (4.0, -3.0, 0.0))
    close(v.xy, (3.0, 4.0))
    w = v.copy()
    w.x = 1.0
    assert v.x == 3.0 and w.x == 1.0
    assert mu.Vector((1, 2, 3)) == mu.Vector((1, 2, 3))


@test
def matrix_quaternion_euler():
    e = mu.Euler((0.1, 0.2, 0.3), "XYZ")
    m = e.to_matrix()
    q = e.to_quaternion()
    close(q.to_matrix().col[0], m.col[0])
    close(m.to_euler("XYZ"), e)
    t = mu.Matrix.Translation((1, 2, 3)) @ m.to_4x4()
    close(t.translation, (1, 2, 3))
    close((t @ t.inverted()).col[0], (1, 0, 0, 0), 1e-6)
    r = mu.Matrix.Rotation(pymath.radians(90), 4, "Z")
    close(r @ mu.Vector((1, 0, 0)), (0, 1, 0), 1e-6)
    close(mu.Quaternion((0, 0, 1), pymath.pi / 2) @ mu.Vector((1, 0, 0)), (0, 1, 0), 1e-6)


@test
def wrapped_matrix_row_writes_back():
    m = mu.Matrix.Identity(3)
    m[0][1] = 5.0
    assert m[0][1] == 5.0
    m.col[2][0] = 7.0
    assert m[0][2] == 7.0


@test
def geometry_functions():
    g = mu.geometry
    hit = g.intersect_ray_tri((0, 0, 0), (1, 0, 0), (0, 1, 0), (0.2, 0.2, -1), (0, 0, 1))
    close(hit, (0.2, 0.2, 0.0))
    close(g.normal((0, 0, 0), (1, 0, 0), (0, 1, 0)), (0, 0, 1))
    assert abs(g.area_tri((0, 0, 0), (1, 0, 0), (0, 1, 0)) - 0.5) < 1e-7


@test
def kdtree_find():
    t = KDTree(4)
    for i, p in enumerate([(0, 0, 0), (1, 0, 0), (0, 2, 0), (5, 5, 5)]):
        t.insert(p, i)
    t.balance()
    co, index, dist = t.find((0.9, 0.1, 0))
    assert index == 1 and abs(dist - pymath.sqrt(0.02)) < 1e-6
    assert [r[1] for r in t.find_n((0, 0, 0), 2)] == [0, 1]
    assert sorted(r[1] for r in t.find_range((0, 0, 0), 1.5)) == [0, 1]


@test
def bvhtree_nearest_and_ray():
    verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    tree = BVHTree.FromPolygons(verts, [(0, 1, 2, 3)])
    loc, no, index, dist = tree.find_nearest((0.5, 0.5, 2.0))
    close(loc, (0.5, 0.5, 0.0))
    close(no, (0, 0, 1))
    assert index == 0 and abs(dist - 2.0) < 1e-6
    loc, no, index, dist = tree.ray_cast((0.25, 0.5, 1.0), (0, 0, -1))
    close(loc, (0.25, 0.5, 0.0))
    tri = BVHTree.FromPolygons(verts, [(0, 1, 2), (0, 2, 3)], all_triangles=True)
    assert tri.find_nearest((0.9, 0.1, 1.0))[2] == 0
    assert tri.find_nearest((0.1, 0.9, 1.0))[2] == 1
    assert tri.find_nearest((0.5, 0.5, 9.0), 1.0) == (None, None, None, None)


@test
def mesh_from_pydata_and_attributes():
    scene = hcsmith.new_scene()
    ob = cube(scene)
    me = ob.data
    assert (len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)) == (8, 12, 6, 24)
    me.calc_loop_triangles()
    assert len(me.loop_triangles) == 12
    close(me.polygons[0].normal, (-1, 0, 0))
    assert abs(sum(p.area for p in me.polygons) - 24.0) < 1e-5
    co = [0.0] * 24
    me.vertices.foreach_get("co", co)
    assert co[:3] == [-1.0, -1.0, -1.0]


@test
def ngon_center_is_blender_face_center_calc():
    # Blender bke::mesh::face_center_calc: n > 4 adds position * float32(1 / n) in corner order.
    import array
    f32 = lambda x: array.array("f", [x])[0]
    scene = hcsmith.new_scene()
    me = scene.meshes.new("ngon")
    pts = [(0.1, 0.3, 0.7), (1.3, 0.2, 0.1), (2.1, 1.7, 0.3), (0.9, 2.9, 0.5), (-0.7, 1.1, 0.9), (-0.3, 0.5, 0.2), (0.4, 0.05, 0.6)]
    me.from_pydata(pts, [], [tuple(range(len(pts)))])
    w = f32(1.0 / f32(len(pts)))
    want = [0.0, 0.0, 0.0]
    for p in pts:
        for k in range(3):
            want[k] = f32(want[k] + f32(f32(p[k]) * w))
    assert list(me.polygons[0].center) == want, (list(me.polygons[0].center), want)
    bm = bmesh.new()
    bm.from_mesh(me)
    s = [0.0, 0.0, 0.0]
    for p in pts:
        for k in range(3):
            s[k] = f32(s[k] + f32(p[k]))
    assert list(bm.faces[0].calc_center_median()) == [f32(x * w) for x in s]
    bm.free()


@test
def object_transform_and_world_matrix():
    scene = hcsmith.new_scene()
    ob = cube(scene)
    ob.location = (1.0, 2.0, 3.0)
    ob.rotation_euler = (0.0, 0.0, pymath.radians(90))
    close(ob.matrix_world.translation, (1, 2, 3))
    close(ob.matrix_world @ mu.Vector((1, 0, 0)), (1, 3, 3), 1e-6)
    close(ob.dimensions, (2, 2, 2), 1e-6)


@test
def bmesh_weld_delete_triangulate():
    scene = hcsmith.new_scene()
    me = scene.meshes.new("two")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)], [], [(0, 1, 2), (3, 4, 5)])
    bm = bmesh.new()
    bm.from_mesh(me)
    assert sum(1 for e in bm.edges if e.is_boundary) == 6
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
    assert len(bm.verts) == 4
    assert sum(1 for e in bm.edges if e.is_boundary) == 4
    bm.to_mesh(me)
    bm.free()
    assert len(me.vertices) == 4 and len(me.polygons) == 2
    quad = scene.meshes.new("quad")
    quad.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    bm = bmesh.new()
    bm.from_mesh(quad)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    assert len(bm.faces) == 2
    bm.free()


@test
def glb_save_load_round_trip():
    scene = hcsmith.new_scene()
    ob = cube(scene)
    ob.location = (0.0, 0.0, 5.0)
    d = tempfile.mkdtemp(prefix="hcsmith_py_test_")
    path = os.path.join(d, "cube.glb")
    scene.save(path)
    again = hcsmith.load(path)
    obs = [o for o in again.objects if o.type == "MESH"]
    assert len(obs) == 1 and obs[0].name == "cube"
    close(obs[0].matrix_world.translation, (0, 0, 5), 1e-6)
    assert len(obs[0].data.vertices) >= 8
    # An unchanged loaded scene writes the source bytes again.
    path2 = os.path.join(d, "again.glb")
    again.save(path2)
    assert open(path, "rb").read() == open(path2, "rb").read()
    os.remove(path)
    os.remove(path2)
    os.rmdir(d)


@test
def id_sorted_is_blender_id_order():
    class N:
        def __init__(self, name):
            self.name = name
    names = ["a10", "a9", "B", "a_", "aZ", "ab", "A", "a.1", "a 1", "b2x", "b10x", "Ab", "aB"]
    # Order from Blender 5.2 bpy.data.objects for the same names in the same creation order.
    want = ["A", "a 1", "a.1", "a10", "a9", "a_", "ab", "Ab", "aB", "aZ", "B", "b10x", "b2x"]
    assert [n.name for n in hcsmith.id_sorted(N(x) for x in names)] == want


@test
def ops_and_spec():
    scene = hcsmith.new_scene()
    hcsmith.context.scene = scene
    names = [n for n in dir(hcsmith.ops) if not n.startswith("_")]
    assert "box" in names
    text = hcsmith.spec()
    for must in ("hcsmith.math", "Vector", "BVHTree", "Scene", "hcsmith.ops"):
        assert must in text, must


@test
def sidecar_reader():
    # A minimal hcs-1 sidecar (M3 converter form): one n-gon mesh object, one action blob in _store.
    import json
    import struct
    import zlib
    d = tempfile.mkdtemp(prefix="hcsmith_py_sidecar_")
    os.makedirs(os.path.join(d, "_store", "actions"))
    pos = struct.pack("<15f", *range(15))
    bin_ = pos + struct.pack("<i", 0) + b"\0" * 4
    open(os.path.join(d, "m.hcs.bin"), "wb").write(bin_)
    head = json.dumps({"layers": [{"name": "L", "strips": [{"type": "KEYFRAME", "channelbags": [
        {"slot_handle": 1, "groups": [], "fcurves": [["location", 2, 3, "CONSTANT", None, 0, "NONE", "AUTO_RAINBOW"]]}]}]}],
        "arrays": [{"name": "co", "dtype": "<f4", "width": 2, "nbytes": 24}]}).encode()
    blob = struct.pack("<I", len(head)) + head + struct.pack("<6f", 1, 0, 5, 1, 9, 0)
    open(os.path.join(d, "_store", "actions", "a.z"), "wb").write(zlib.compress(blob))
    doc = {"format": "hcs-1", "bin": "m.hcs.bin", "glb": "m.glb", "source": {"path": "m.blend"}, "data": {
        "objects": {"Pent": {"type": "MESH", "data": {"$id": "meshes/Pent.001"}, "parent": None,
                             "vertex_groups": [{"name": "g"}], "modifiers": [], "constraints": []}},
        "meshes": {"Pent.001": {"mesh": {"counts": {"verts": 5, "edges": 0, "faces": 1, "corners": 0},
                                         "attributes": [{"name": "position", "data_type": "FLOAT_VECTOR", "domain": "POINT",
                                                         "data": {"$bin": [0, 60], "dtype": "<f4", "shape": [5, 3]}}],
                                         "face_offsets": {"$bin": [60, 4], "dtype": "<i4", "shape": [1]}, "uv_layers": []}}},
        "actions": {"Walk": {"action": {"channels": "_store/actions/a.z", "slots": [{"identifier": "OBPent"}]}}}}}
    json.dump(doc, open(os.path.join(d, "m.hcs.json"), "w"))
    s = hcsmith.sidecar(os.path.join(d, "m.glb"))
    assert s["names"]["objects"] == ["Pent"] and s["names"]["meshes"] == ["Pent.001"]
    assert s["objects"]["Pent"]["data"] == "Pent.001" and s["objects"]["Pent"]["vertex_groups"] == ["g"]
    assert s["meshes"]["Pent.001"]["verts"] == 5 and s["meshes"]["Pent.001"]["faces"] == 1
    assert s["actions"]["Walk"] == {"fcurves": 1, "keys": 3, "slots": ["OBPent"]}
    assert hcsmith.sidecar(os.path.join(d, "m.hcs.json"), "objects") == ["Pent"]
    act = hcsmith.sidecar(os.path.join(d, "m.glb"), "actions", "Walk")
    assert act["channels_header"]["layers"][0]["strips"][0]["channelbags"][0]["fcurves"][0][0] == "location"
    import shutil
    shutil.rmtree(d)


@test
def matrix_world_uses_the_blender_euler_path():
    # BKE_object_apply_mat4 then BKE_object_to_mat4 (Euler path): the values of Blender 5.2 after
    # view_layer.update(), bit for bit (the census operand of patch P2 and a ZXY rotation).
    s = hcsmith.new_scene()
    m = [[-0.8513972163200378, -0.52452152967453, 0.0, 0.23240000009536743],
         [0.52452152967453, -0.8513972163200378, 0.0, 0.14317500591278076],
         [0.0, 0.0, 1.0, 0.21649999916553497], [0.0, 0.0, 0.0, 1.0]]
    ob = s.objects.new("cutter", None)
    s.collection.objects.link(ob)
    ob.matrix_world = mu.Matrix(m)
    assert [list(r) for r in ob.matrix_world] == m
    assert list(ob.rotation_euler) == [0.0, -0.0, 2.589439630508423]
    e = mu.Euler((0.7, -1.1, 1.9), "ZXY").to_matrix().to_4x4()
    e[0][3], e[1][3], e[2][3] = 1.0, -1.5, 3.0
    ob2 = s.objects.new("zxy", None)
    s.collection.objects.link(ob2)
    ob2.rotation_mode = "ZXY"
    ob2.matrix_world = e
    assert [list(r) for r in ob2.matrix_world] == [
        [-0.6899436116218567, -0.2436274141073227, -0.681632936000824, 1.0],
        [0.723770260810852, -0.24726548790931702, -0.6442176699638367, -1.5],
        [-0.011595213785767555, -0.9378195405006409, 0.34692952036857605, 3.0], [0.0, 0.0, 0.0, 1.0]]
    # Euler to Euler mode change keeps the values (BKE_rotMode_change_values)
    ob3 = s.objects.new("mode", None)
    s.collection.objects.link(ob3)
    ob3.rotation_euler = (0.9, -0.4, 1.3)
    ob3.rotation_mode = "ZYX"
    assert list(ob3.rotation_euler) == [0.8999999761581421, -0.4000000059604645, 1.2999999523162842]
    assert [list(r) for r in ob3.matrix_world][0] == [0.24638277292251587, -0.8874958753585815, -0.3894183337688446, 0.0]
    # a native change of the quaternion leaves the Euler path (no stale Euler)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    close(list(ob.matrix_world[0])[:3], [1.0, 0.0, 0.0])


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
