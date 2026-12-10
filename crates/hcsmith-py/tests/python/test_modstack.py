"""Tests of the hcsmith modifier stack (MODSTACK MS-0). Run: hcsmith py test_modstack.py -- TMPDIR

Only the standard library and hcsmith are used. The rules are those of Blender 5.2 (rna_modifier.cc
ranges and enums, BKE_modifier_unique_name, mesh_calc_modifiers, modifier_apply_obdata).
"""
import json
import os
import sys
import tempfile

import hcsmith

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def tmpdir():
    return sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else tempfile.mkdtemp(prefix="hcs_ms0_")


def cube(scene, name="cube"):
    me = scene.meshes.new(name)
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    ob = scene.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError("%s was not raised" % exc.__name__)


@test
def stack_collection_rules():
    s = hcsmith.new_scene()
    ob = cube(s)
    assert len(ob.modifiers) == 0 and ob.modifiers.active is None
    a = ob.modifiers.new("Tri", "TRIANGULATE")
    b = ob.modifiers.new("Tri", "TRIANGULATE")
    c = ob.modifiers.new("Dec", "DECIMATE")
    assert ob.modifiers.keys() == ["Tri", "Tri.001", "Dec"], ob.modifiers.keys()
    assert ob.modifiers.active == c and c.is_active and not a.is_active
    assert a.type == "TRIANGULATE" and a.quad_method == "SHORTEST_DIAGONAL" and a.min_vertices == 4
    assert c.ratio == 1.0 and c.decimate_type == "COLLAPSE" and a.show_viewport and a.show_render
    b.name = "Tri"
    assert b.name == "Tri.001"
    b.name = "Second"
    assert ob.modifiers.find("Second") == 1 and ob.modifiers["Second"] == b and "Second" in ob.modifiers
    e = raises(TypeError, setattr, a, "quad_method", "NOPE")
    assert "SHORTEST_DIAGONAL" in str(e), e
    a.min_vertices = 3  # Blender 5.2 clamps to the hard range: 4
    c.ratio = 1.5
    assert a.min_vertices == 4 and c.ratio == 1.0, (a.min_vertices, c.ratio)
    c.ratio = -1.0
    assert c.ratio == 0.0
    raises(AttributeError, setattr, a, "ratio", 0.5)
    raises(TypeError, ob.modifiers.new, "X", "NOT_A_TYPE")
    ob.modifiers.move(2, 0)
    assert ob.modifiers.keys() == ["Dec", "Tri", "Second"]
    hcsmith.context.scene.active_object = ob
    assert hcsmith.ops.object.modifier_move_to_index(modifier="Dec", index=99) == {"FINISHED"}
    assert ob.modifiers.keys() == ["Tri", "Second", "Dec"]
    ob.modifiers.remove(b)
    assert ob.modifiers.keys() == ["Tri", "Dec"]
    raises(ReferenceError, getattr, b, "name")
    hcsmith.ops.object.modifier_add(type="TRIANGULATE")
    assert ob.modifiers.keys() == ["Tri", "Dec", "Triangulate"]
    ob.modifiers.clear()
    assert len(ob.modifiers) == 0


@test
def stack_is_saved_in_the_node_extras():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Tri", "TRIANGULATE")
    m.quad_method = "BEAUTY"
    m.show_render = False
    p = os.path.join(tmpdir(), "stack.gltf")
    s.save(p)
    doc = json.load(open(p))
    ex = [n for n in doc["nodes"] if n.get("name") == "cube"][0]["extras"]["hcsmith_modifiers"]
    assert ex[0]["type"] == "TRIANGULATE" and ex[0]["props"] == {"quad_method": "BEAUTY"} and ex[0]["show_render"] is False, ex
    s2 = hcsmith.load(p)
    m2 = s2.objects["cube"].modifiers["Tri"]
    assert m2.quad_method == "BEAUTY" and m2.show_render is False and m2.min_vertices == 4


@test
def triangulate_eval_and_apply():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Tri", "TRIANGULATE")
    ev = ob.to_mesh()
    assert len(ev.polygons) == 12 and len(ev.vertices) == 8 and len(ob.data.polygons) == 6
    m.min_vertices = 5
    assert len(ob.to_mesh().polygons) == 6
    m.min_vertices = 4
    m.show_viewport = False
    assert len(ob.to_mesh().polygons) == 6
    assert hcsmith.ops.object.modifier_apply(modifier="Tri", object=ob) == {"CANCELLED"}
    assert "Tri" in ob.modifiers
    m.show_viewport = True
    name = ob.data.name
    assert hcsmith.ops.object.modifier_apply(modifier="Tri", object=ob) == {"FINISHED"}
    assert len(ob.data.polygons) == 12 and ob.data.name == name and len(ob.modifiers) == 0


@test
def exports_apply_the_stack():
    s = hcsmith.new_scene()
    ob = cube(s)
    ob.modifiers.new("Tri", "TRIANGULATE")
    d = tmpdir()
    p = os.path.join(d, "plain.gltf")
    s.save(p)
    s2 = hcsmith.load(p)
    assert s2.objects["cube"].modifiers.keys() == ["Tri"]  # glTF stores triangles: the stack row stays
    p = os.path.join(d, "applied.gltf")
    s.save(p, export_apply=True)
    s3 = hcsmith.load(p)
    assert len(s3.objects["cube"].data.polygons) == 12 and len(s3.objects["cube"].modifiers) == 0
    assert len(ob.data.polygons) == 6 and ob.modifiers.keys() == ["Tri"]  # the scene does not change
    p = os.path.join(d, "applied.obj")
    s.save(p)
    assert sum(1 for l in open(p) if l.startswith("f ")) == 12
    s.save(p, apply_modifiers=False)
    assert sum(1 for l in open(p) if l.startswith("f ")) == 6
    assert len(ob.data.polygons) == 6 and ob.modifiers.keys() == ["Tri"]


@test
def stub_types_name_their_lane():
    s = hcsmith.new_scene()
    ob = cube(s)
    # A type that no lane has ported yet (the lanes replace their stub rows one by one).
    from hcsmith import _modstack
    stub = next((t for t in sorted(_modstack._LANE) if t not in _modstack.TYPES_EVAL), None)
    if stub is None:
        return
    ob.modifiers.new("Stub", stub)
    e = raises(NotImplementedError, ob.to_mesh)
    assert stub in str(e) and _modstack._LANE[stub] in str(e), e


@test
def apply_on_a_mesh_with_shape_keys():
    s = hcsmith.new_scene()
    ob = cube(s)
    ob.shape_key_add(name="Basis")
    ob.modifiers.new("Tri", "TRIANGULATE")
    e = raises(RuntimeError, hcsmith.ops.object.modifier_apply, modifier="Tri", object=ob)
    assert "shape keys" in str(e), e


@test
def armature_pointer_takes_an_object():
    s = hcsmith.new_scene()
    ob = cube(s)
    other = cube(s, "other")
    m = ob.modifiers.new("Armature", "ARMATURE")
    assert m.object is None and m.use_vertex_groups is True
    m.object = other
    assert m.object == other
    raises(TypeError, setattr, m, "object", "other")
    m.object = None
    assert m.object is None
    assert len(ob.to_mesh().polygons) == 6  # no armature object: the modifier does nothing


@test
def bevel_eval_and_apply():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Bevel", "BEVEL")
    assert m.width == m.width_pct and abs(m.width - 0.1) < 1e-6 and m.limit_method == "ANGLE"
    m.width_pct = 0.25  # one DNA field (value) under two RNA names
    assert m.width == 0.25
    m.width = 0.1
    ev = ob.to_mesh()  # all 12 cube edges are over the 30 degree limit: 6 + 12 + 8 faces
    assert len(ev.polygons) == 26 and len(ev.vertices) == 24, (len(ev.polygons), len(ev.vertices))
    assert max(abs(c) for v in ev.vertices for c in v.co) <= 1.0 + 1e-6
    m.affect = "VERTICES"
    assert len(ob.to_mesh().polygons) == 14  # 6 faces + 8 corner triangles
    m.affect = "EDGES"
    m.angle_limit = 1.7  # over 90 degrees: no edge
    assert len(ob.to_mesh().polygons) == 6
    m.angle_limit = 0.5
    m.profile_type = "CUSTOM"
    e = raises(NotImplementedError, ob.to_mesh)
    assert "CUSTOM" in str(e), e
    m.profile_type = "SUPERELLIPSE"
    assert hcsmith.ops.object.modifier_apply(modifier="Bevel", object=ob) == {"FINISHED"}
    assert len(ob.data.polygons) == 26 and len(ob.modifiers) == 0


@test
def apply_rules_disabled_no_mesh_and_material_slots():
    """Blender 5.2 rules (lane MS-B P1): the stack skips a disabled modifier; a modifier that gives no mesh
    keeps the mesh, and modifier_apply returns FINISHED but the modifier stays; apply takes the material
    slots of the result."""
    from hcsmith import _modstack as ms
    s = hcsmith.new_scene()
    ob = cube(s)
    ob.modifiers.new("Dec", "DECIMATE")
    old_eval, old_dis = ms.TYPES_EVAL["DECIMATE"], ms.IS_DISABLED.get("DECIMATE")

    def boom(ob, me, mod):
        raise AssertionError("a disabled modifier must not run")

    def no_mesh(ob, me, mod):
        return None

    def add_slot(ob, me, mod):
        me.materials.append(s.materials.new("FromOperand"))
        return me
    try:
        ms.TYPES_EVAL["DECIMATE"], ms.IS_DISABLED["DECIMATE"] = boom, (lambda mod: True)
        assert len(ob.to_mesh().polygons) == 6
        e = raises(RuntimeError, hcsmith.ops.object.modifier_apply, modifier="Dec", object=ob)
        assert "Modifier is disabled, skipping apply" in str(e) and ob.modifiers.keys() == ["Dec"], e
        del ms.IS_DISABLED["DECIMATE"]
        ms.TYPES_EVAL["DECIMATE"] = no_mesh
        assert len(ob.to_mesh().polygons) == 6
        assert hcsmith.ops.object.modifier_apply(modifier="Dec", object=ob) == {"FINISHED"}
        assert ob.modifiers.keys() == ["Dec"] and len(ob.data.polygons) == 6
        ms.TYPES_EVAL["DECIMATE"] = add_slot
        assert len(ob.material_slots) == 0
        assert hcsmith.ops.object.modifier_apply(modifier="Dec", object=ob) == {"FINISHED"}
        assert len(ob.material_slots) == 1 and ob.material_slots[0].material.name == "FromOperand"
        assert len(ob.modifiers) == 0
    finally:
        ms.TYPES_EVAL["DECIMATE"] = old_eval
        ms.IS_DISABLED.pop("DECIMATE", None)
        if old_dis is not None:
            ms.IS_DISABLED["DECIMATE"] = old_dis


@test
def defaults_module_has_the_census_types():
    from hcsmith import _modstack_defaults as d
    assert d.BLENDER_VERSION.startswith("5.2"), d.BLENDER_VERSION
    assert len(d.TYPES) == 17 and d.TYPES["BEVEL"]["props"]["segments"]["default"] == 1, d.TYPES["BEVEL"]["props"]["segments"]
    assert d.TYPES["TRIANGULATE"]["class"] == "TriangulateModifier"


def skinned_root_joint_gltf(path):
    """One triangle skinned to one joint; the joint and the mesh are scene roots (no skeleton root)."""
    import base64
    import struct
    pos = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    joints = struct.pack("<12B", *([0, 0, 0, 0] * 3))
    weights = struct.pack("<12f", *([1, 0, 0, 0] * 3))
    ibm = struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    buf = pos + joints + weights + ibm
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "body", "mesh": 0, "skin": 0}, {"name": "root_bone"}],
        "meshes": [{"name": "body", "primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
        "skins": [{"name": "rig_skin", "joints": [1], "inverseBindMatrices": 3}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 64},
        ],
        "buffers": [{"byteLength": len(buf), "uri": "data:application/octet-stream;base64," + base64.b64encode(buf).decode()}],
    }
    with open(path, "w") as f:
        json.dump(doc, f)


@test
def skin_without_skeleton_root_gets_the_importer_armature():
    # Blender 5.2 glTF importer: the dummy root becomes an armature object named after the skin, the
    # parent of the scene roots; the mesh gets the modifier "Armature" with that object.
    d = tmpdir()
    src = os.path.join(d, "rootjoint.gltf")
    skinned_root_joint_gltf(src)
    s = hcsmith.load(src)
    arm = s.objects["rig_skin"]
    body = s.objects["body"]
    assert arm.type == "ARMATURE" and arm.parent is None and body.parent == arm, (arm.type, body.parent)
    assert [(m.name, m.type, m.object) for m in body.modifiers] == [("Armature", "ARMATURE", arm)]
    assert "hcsmith_import_root" not in arm.extras
    same = os.path.join(d, "same.gltf")
    s.save(same)
    assert open(same, "rb").read() == open(src, "rb").read()
    body.data.vertices[0].co.x += 0.25
    changed = os.path.join(d, "changed.gltf")
    s.save(changed)
    doc = json.load(open(changed))
    assert [n["name"] for n in doc["nodes"]] == ["body", "root_bone"] and doc["scenes"][0]["nodes"] == [0, 1], doc["nodes"]
    arm.location.z += 1.0
    s.save(changed)
    doc = json.load(open(changed))
    names = [n["name"] for n in doc["nodes"]]
    assert names[-1] == "rig_skin" and [names[i] for i in doc["scenes"][0]["nodes"]] == ["rig_skin"], doc
    assert "hcsmith_import_root" not in json.dumps(doc)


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
