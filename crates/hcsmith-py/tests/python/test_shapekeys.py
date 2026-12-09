"""Tests of the hcsmith shape key API (lane M5-A). Run: hcsmith py test_shapekeys.py -- TMPDIR

Only the standard library and hcsmith are used. The expected values are the Blender 5.2 rules
(rna_object_api.cc shape_key_add, rna_key.cc value and slider rules, key.cc relative mixing,
object.cc insert_meshkey and BKE_object_shapekey_remove, the glTF exporter morph rules).
"""
import json
import os
import struct
import sys
import tempfile

import hcsmith

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def cube(scene, name="cube"):
    me = scene.meshes.new(name)
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    ob = scene.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def glb_json(p):
    with open(p, "rb") as f:
        f.read(12)
        n, _ = struct.unpack("<II", f.read(8))
        return json.loads(f.read(n))


@test
def add_and_names():
    sc = hcsmith.new_scene()
    ob = cube(sc)
    assert ob.data.shape_keys is None
    assert ob.active_shape_key is None
    b = ob.shape_key_add(name="Basis")
    assert b.name == "Basis" and b.value == 1.0
    k1 = ob.shape_key_add()  # default name "Key"
    k2 = ob.shape_key_add(name="Key")
    assert (k1.name, k2.name) == ("Key", "Key.001"), (k1.name, k2.name)
    ks = ob.data.shape_keys
    assert ks.key_blocks.keys() == ["Basis", "Key", "Key.001"]
    assert ks.reference_key.name == "Basis" and ks.use_relative
    assert ks.key_blocks.get("nope") is None and ks.key_blocks.find("Key") == 1
    assert ob.active_shape_key_index == 0 and ob.active_shape_key.name == "Basis"
    ob.active_shape_key_index = 7
    assert ob.active_shape_key_index == 2
    k2.name = "Key"
    assert k2.name == "Key.001"
    k2.name = "Smile"
    assert ks.key_blocks[2].name == "Smile" and k2.relative_key.name == "Basis"


@test
def value_slider_rules():
    sc = hcsmith.new_scene()
    ob = cube(sc)
    ob.shape_key_add(name="Basis")
    k = ob.shape_key_add(name="A")
    k.value = 3.0
    assert k.value == 1.0
    k.slider_max = 2.0
    k.value = 1.5
    assert k.value == 1.5
    k.slider_max = 1.25
    assert k.value == 1.25
    k.slider_min = 5.0
    assert abs(k.slider_min - (1.25 - 0.001)) < 1e-6


@test
def mix_vgroup_relative_from_mix():
    sc = hcsmith.new_scene()
    ob = cube(sc)
    ob.shape_key_add(name="Basis")
    a = ob.shape_key_add(name="A", from_mix=False)
    b = ob.shape_key_add(name="B", from_mix=False)
    for i in range(8):
        co = a.data[i].co
        a.data[i].co = (co[0], co[1], co[2] + 1.0)
        co = b.data[i].co
        b.data[i].co = (co[0] * 2.0, co[1], co[2] + 1.0)
    a.value = 0.5
    b.value = 0.0
    me = ob.to_mesh()
    assert me.shape_keys is None
    assert me.vertices[0].co.z == -0.5, me.vertices[0].co
    # B relative to A: B - A = x * 1 (only x moves).
    b.relative_key = a
    b.value = 1.0
    me = ob.to_mesh()
    assert me.vertices[0].co.x == -2.0 and me.vertices[0].co.z == -0.5, me.vertices[0].co
    # A vertex group limits A.
    vg = ob.vertex_groups.new(name="half")
    vg.add([0], 0.5, "REPLACE")
    a.vertex_group = "half"
    me = ob.to_mesh()
    assert me.vertices[0].co.z == -0.75 and me.vertices[1].co.z == 1.0, (me.vertices[0].co, me.vertices[1].co)
    # from_mix copies the mix; mute removes a key from the mix.
    m = ob.shape_key_add(name="M", from_mix=True)
    assert tuple(m.data[0].co) == tuple(me.vertices[0].co)
    m.value = 0.0
    b.mute = True
    assert ob.to_mesh().vertices[0].co.x == -1.0


@test
def remove_and_clear():
    sc = hcsmith.new_scene()
    ob = cube(sc)
    ob.shape_key_add(name="Basis")
    a = ob.shape_key_add(name="A", from_mix=False)
    a.data[0].co = (5.0, 5.0, 5.0)
    b = ob.shape_key_add(name="B", from_mix=False)
    b.relative_key = a
    ob.active_shape_key_index = 2
    ob.shape_key_remove(a)
    assert ob.data.shape_keys.key_blocks.keys() == ["Basis", "B"]
    assert b.relative_key.name == "Basis" and ob.active_shape_key_index == 1
    ob.shape_key_remove(ob.data.shape_keys.key_blocks["Basis"])
    assert ob.data.shape_keys.key_blocks.keys() == ["B"]
    ob.shape_key_clear()
    assert ob.data.shape_keys is None and ob.active_shape_key_index == 0


@test
def foreach_and_normals():
    sc = hcsmith.new_scene()
    ob = cube(sc)
    ob.shape_key_add(name="Basis")
    k = ob.shape_key_add(name="Up", from_mix=False)
    co = [0.0] * 24
    k.data.foreach_get("co", co)
    k.data.foreach_set("co", [c * 2.0 for c in co])
    co2 = [0.0] * 24
    k.points.foreach_get("co", co2)
    assert co2 == [c * 2.0 for c in co]
    assert len(k.normals_split_get()) == 24 * 3 and len(k.normals_vertex_get()) == 24
    assert len(k.normals_polygon_get()) == 18


@test
def gltf_round_trip():
    d = tempfile.mkdtemp()
    sc = hcsmith.new_scene()
    ob = cube(sc)
    ob.shape_key_add(name="Basis")
    k = ob.shape_key_add(name="Up", from_mix=False)
    for i in range(8):
        c = k.data[i].co
        k.data[i].co = (c[0], c[1], c[2] + 0.5)
    k.slider_max = 2.0
    k.value = 1.25
    m = ob.shape_key_add(name="Muted", from_mix=False)
    m.mute = True
    p = os.path.join(d, "k.glb")
    sc.save(p)
    g = glb_json(p)
    mj = g["meshes"][0]
    assert mj["extras"]["targetNames"] == ["Up"], mj.get("extras")
    assert mj["weights"] == [1.25], mj.get("weights")
    assert all(len(pr["targets"]) == 1 and set(pr["targets"][0]) == {"POSITION", "NORMAL"} for pr in mj["primitives"])
    sc2 = hcsmith.load(p)
    ob2 = [o for o in sc2.objects if o.type == "MESH"][0]
    kb = ob2.data.shape_keys.key_blocks
    assert kb.keys() == ["Basis", "Up"]
    # The importer: value from the weights, the slider range grows to the weight.
    assert kb["Up"].value == 1.25 and kb["Up"].slider_max == 1.25, (kb["Up"].value, kb["Up"].slider_max)
    p2 = os.path.join(d, "k_nomorph.glb")
    sc.save(p2, morph=False)
    mj = glb_json(p2)["meshes"][0]
    assert "weights" not in mj and "targets" not in mj["primitives"][0]


@test
def op_shape_key_from_mesh():
    d = tempfile.mkdtemp()
    sc = hcsmith.new_scene()
    a = cube(sc, "base")
    t = cube(sc, "target")
    for v in t.data.vertices:
        v.co = (v.co[0] * 1.5, v.co[1], v.co[2])
    p = os.path.join(d, "two.glb")
    sc.save(p)
    r = sc.op("shape_key_from_mesh", object="base", target="target", value=0.5)
    assert r["result"]["keys"] == ["Basis", "target"], r
    kb = a.data.shape_keys.key_blocks
    assert kb.keys() == ["Basis", "target"] and kb["target"].value == 0.5
    xs = [kb["target"].data[i].co.x for i in range(len(a.data.vertices))]
    assert sorted(set(xs)) == [-1.5, 1.5], xs
    p2 = os.path.join(d, "joined.glb")
    sc.save(p2)
    g = glb_json(p2)
    mj = [m for m in g["meshes"] if (m.get("extras") or {}).get("targetNames")][0]
    assert mj["extras"]["targetNames"] == ["target"] and mj["weights"] == [0.5], mj



@test
def transform_shape_keys_flag():
    # BKE_mesh_transform(do_keys): shape_keys=False (default) keeps the key blocks; True moves them.
    sc = hcsmith.new_scene()
    ob = cube(sc)
    ob.shape_key_add(name="Basis")
    k = ob.shape_key_add(name="up")
    k.data[0].co = (-1.0, -1.0, -0.5)
    up = hcsmith.math.Matrix.Translation((0.0, 0.0, 10.0))
    ob.data.transform(up)
    assert tuple(ob.data.vertices[0].co) == (-1.0, -1.0, 9.0), tuple(ob.data.vertices[0].co)
    kb = ob.data.shape_keys.key_blocks["up"]
    assert tuple(kb.data[0].co) == (-1.0, -1.0, -0.5), tuple(kb.data[0].co)
    assert tuple(kb.data[1].co) == (-1.0, -1.0, 1.0), tuple(kb.data[1].co)
    ob.data.transform(up, shape_keys=True)
    assert tuple(ob.data.vertices[0].co) == (-1.0, -1.0, 19.0), tuple(ob.data.vertices[0].co)
    assert tuple(kb.data[0].co) == (-1.0, -1.0, 9.5), tuple(kb.data[0].co)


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
