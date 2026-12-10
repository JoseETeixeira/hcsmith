"""Tests of bpy.data.collections in hcsmith. Run: hcsmith py test_collections.py -- TMPDIR

Only the standard library and hcsmith are used. The expected values come from Blender 5.2
(blender -b, the same program): names, users, link and unlink errors, all_objects, scene.objects,
users_collection, the BOOLEAN collection pointer, and the remove rules.
"""
import json
import os
import sys
import tempfile

import hcsmith

data = hcsmith.data
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def tmpdir():
    return sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else tempfile.mkdtemp(prefix="hcs_col_")


def tri(name, x=0.0):
    me = data.meshes.new(name)
    me.from_pydata([(x, 0, 0), (x + 1, 0, 0), (x, 1, 0)], [], [(0, 1, 2)])
    return data.objects.new(name, me)


def names(xs):
    return [x.name for x in xs]


def raises(exc, text, fn, *a):
    try:
        fn(*a)
    except exc as e:
        assert str(e).strip() == text, "%r != %r" % (str(e).strip(), text)
        return
    raise AssertionError("%s was not raised" % exc.__name__)


@test
def names_users_and_link_errors():
    sc = hcsmith.new_scene()
    A = data.collections.new("A")
    B = data.collections.new("B")
    data.collections.new("A")
    assert names(data.collections) == ["A", "A.001", "B"]
    assert data.collections.keys() == ["A", "A.001", "B"] and len(data.collections) == 3
    assert A.users == 0
    sc.collection.children.link(A)
    assert A.users == 1
    raises(RuntimeError, "Error: Collection 'A' already in collection 'Scene Collection'", sc.collection.children.link, A)
    A.children.link(B)
    assert B.users == 1
    raises(RuntimeError, "Error: Collection 'A' already in collection 'B'", B.children.link, A)
    raises(RuntimeError, "Error: Collection 'A.001' not in collection 'A'", A.children.unlink, data.collections["A.001"])
    assert (A.hide_viewport, A.hide_render, A.hide_select) == (False, False, False)


@test
def objects_all_objects_and_scene_objects():
    sc = hcsmith.new_scene()
    a, b, c, d = tri("a"), tri("b", 2), tri("c", 4), tri("d", 6)
    A = data.collections.new("A")
    B = data.collections.new("B")
    sc.collection.children.link(A)
    A.children.link(B)
    B.objects.link(c)
    A.objects.link(b)
    A.objects.link(a)
    B.objects.link(a)
    raises(RuntimeError, "Error: Object 'a' already in collection 'A'", A.objects.link, a)
    assert names(A.objects) == ["b", "a"]
    assert names(A.all_objects) == ["b", "a", "c"]
    assert names(sc.objects) == ["b", "a", "c"]
    assert names(sc.collection.objects) == []
    assert names(sc.collection.all_objects) == ["b", "a", "c"]
    assert names(a.users_collection) == ["A", "B"]
    sc.collection.objects.link(d)
    assert names(d.users_collection) == ["Scene Collection"]
    raises(RuntimeError, "Error: Object 'b' not in collection 'B'", B.objects.unlink, b)
    A.objects.unlink(b)
    assert names(sc.objects) == ["d", "a", "c"]
    data.objects.remove(a)
    assert names(A.objects) == [] and names(B.objects) == ["c"]


@test
def boolean_collection_pointer():
    sc = hcsmith.new_scene()
    c, d = tri("c", 4), tri("d", 6)
    B = data.collections.new("B")
    sc.collection.children.link(B)
    B.objects.link(c)
    sc.collection.objects.link(d)
    m = d.modifiers.new("bo", "BOOLEAN")
    assert B.users == 1
    m.operand_type = "COLLECTION"
    m.collection = B
    assert B.users == 2
    assert m.collection.name == "B" and names(m.collection.all_objects) == ["c"]
    raises(TypeError, "bpy_struct: item.attr = val: BooleanModifier.collection expected a Collection type, not Object",
           setattr, m, "collection", d)
    B.name = "Bx"
    assert m.collection.name == "Bx"
    data.collections.remove(B)
    assert m.collection is None
    assert names(c.users_collection) == [] and names(sc.objects) == ["d"]


@test
def roof_slab_flow():
    # the steps of the census roof slab: scratch collections, BOOLEAN operands by collection, cleanup
    sc = hcsmith.new_scene()
    scratch = data.collections.new("low_parts")
    sc.collection.children.link(scratch)
    parts = []
    for i in range(3):
        o = tri("piece_%d" % i, i * 0.5)
        scratch.objects.link(o)
        parts.append(o)
    cutters = data.collections.new("low_cutters")
    sc.collection.children.link(cutters)
    for i in range(2):
        cutters.objects.link(tri("cutter", i * 0.3))
    base = parts[0]
    scratch.objects.unlink(base)
    sc.collection.objects.link(base)
    u = base.modifiers.new("union", "BOOLEAN")
    u.operation, u.solver = "UNION", "MANIFOLD"
    u.operand_type, u.collection = "COLLECTION", scratch
    dm = base.modifiers.new("coffers", "BOOLEAN")
    dm.operation, dm.solver = "DIFFERENCE", "MANIFOLD"
    dm.operand_type, dm.collection = "COLLECTION", cutters
    assert names(sc.objects) == ["piece_0", "piece_1", "piece_2", "cutter", "cutter.001"]
    assert names(u.collection.all_objects) == ["piece_1", "piece_2"]
    assert names(dm.collection.all_objects) == ["cutter", "cutter.001"]
    assert [scratch.users, cutters.users] == [2, 2]
    assert names(base.users_collection) == ["Scene Collection"]
    for col in (scratch, cutters):
        for obj in list(col.objects):
            data.objects.remove(obj)
        data.collections.remove(col)
    assert names(sc.objects) == ["piece_0"] and len(data.collections) == 0
    assert u.collection is None and dm.collection is None


@test
def save_keeps_the_objects_of_linked_collections():
    sc = hcsmith.new_scene()
    A = data.collections.new("A")
    sc.collection.children.link(A)
    A.objects.link(tri("in_a"))
    Z = data.collections.new("Z")  # not under the scene collection
    Z.objects.link(tri("in_z", 3))
    p = os.path.join(tmpdir(), "col.gltf")
    sc.save(p)
    doc = json.load(open(p))
    assert sorted(n["name"] for n in doc["nodes"]) == ["in_a"], doc["nodes"]


@test
def object_copy_is_in_no_collection():
    # Blender 5.2: ob.copy() gives "Src.001" with users_collection == [] and not in scene.objects.
    sc = hcsmith.new_scene()
    ob = tri("Src")
    sc.collection.objects.link(ob)
    c = ob.copy()
    assert c.name == "Src.001" and names(c.users_collection) == [], (c.name, names(c.users_collection))
    assert "Src.001" not in names(sc.objects)
    raises(RuntimeError, "Error: Object 'Src' already in collection 'Scene Collection'", sc.collection.objects.link, ob)
    sc.collection.objects.link(c)
    assert names(c.users_collection) == ["Scene Collection"] and "Src.001" in names(sc.objects)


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
