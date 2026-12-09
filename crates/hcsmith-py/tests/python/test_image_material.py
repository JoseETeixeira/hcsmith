"""Tests of hcsmith.image and the material model (lane M4-A). Run: hcsmith py test_image_material.py -- TMPDIR

Only the standard library and hcsmith are used. The expected values come from Blender 5.2
(bpy.data.images, bpy.data.materials.new, io_scene_gltf2 export). Each test prints "ok NAME".
"""
import json
import os
import struct
import sys
import tempfile

import hcsmith
from hcsmith import image as _image

TESTS = []
TMP = tempfile.mkdtemp(prefix="hcsmith-m4a-")


def test(fn):
    TESTS.append(fn)
    return fn


def glb_json(path):
    b = open(path, "rb").read()
    n = struct.unpack_from("<I", b, 12)[0]
    return json.loads(b[20:20 + n])


def clear_images():
    for im in list(_image.images):
        _image.images.remove(im)


def quad(scene, mat):
    D = hcsmith.data
    me = D.meshes.new("M_" + mat.name)
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    me.uv_layers.new(name="UVMap")
    me.materials.append(mat)
    ob = D.objects.new("O_" + mat.name, me)
    scene.collection.objects.link(ob)


def checker(name):
    im = hcsmith.data.images.new(name, 4, 4, alpha=True)
    px = []
    for y in range(4):
        for x in range(4):
            v = 1.0 if (x + y) % 2 else 0.0
            px += [v, 0.5, 1.0 - v, 1.0]
    im.pixels = px
    return im


@test
def image_png_save_load_round_trip():
    clear_images()
    im = checker("chk")
    path = os.path.join(TMP, "chk.png")
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    back = hcsmith.data.images.load(path)
    assert tuple(back.size) == (4, 4)
    a = [round(v * 255) for v in im.pixels]
    b = [round(v * 255) for v in back.pixels]
    assert a == b, (a[:8], b[:8])


@test
def image_scale_box_filter():
    clear_images()
    im = checker("chk2")
    im.scale(2, 2)
    assert tuple(im.size) == (2, 2)
    assert len(im.pixels) == 16


@test
def default_material_tree():
    clear_images()
    sc = hcsmith.new_scene()
    m = hcsmith.data.materials.new("m")
    t = m.node_tree
    assert sorted(n.name for n in t.nodes) == ["Material Output", "Principled BSDF"]
    assert t.nodes.active.name == "Material Output"
    assert [(l.from_node.name, l.to_socket.name) for l in t.links] == [("Principled BSDF", "Surface")]
    assert m.use_backface_culling is False
    p = t.nodes["Principled BSDF"]
    assert abs(p.inputs["Roughness"].default_value - 0.5) < 1e-7
    assert tuple(p.location) == (-200.0, 100.0)


@test
def material_export_fields():
    clear_images()
    sc = hcsmith.new_scene()
    D = hcsmith.data
    m = D.materials.new("emit")
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Emission Color"].default_value = (1.0, 0.5, 0.2, 1)
    p.inputs["Emission Strength"].default_value = 3.0
    p.inputs["Specular IOR Level"].default_value = 0.14
    p.inputs["IOR"].default_value = 1.46
    quad(sc, m)
    m2 = D.materials.new("tex")
    t = m2.node_tree
    tex = t.nodes.new("ShaderNodeTexImage")
    tex.image = checker("chk3")
    tex.extension = "EXTEND"
    mp = t.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.0, 3.0, 1.0)
    t.links.new(mp.outputs[0], tex.inputs["Vector"])
    t.links.new(tex.outputs["Color"], t.nodes["Principled BSDF"].inputs["Base Color"])
    quad(sc, m2)
    path = os.path.join(TMP, "fields.glb")
    sc.save(path)
    d = glb_json(path)
    mats = {x["name"]: x for x in d["materials"]}
    e = mats["emit"]
    assert e["doubleSided"] is True
    assert all(abs(a - b) < 1e-6 for a, b in zip(e["emissiveFactor"], [1.0, 0.5, 0.2])), e["emissiveFactor"]
    assert e["extensions"]["KHR_materials_emissive_strength"] == {"emissiveStrength": 3.0}
    assert abs(e["extensions"]["KHR_materials_specular"]["specularFactor"] - 0.28) < 1e-6
    assert abs(e["extensions"]["KHR_materials_ior"]["ior"] - 1.46) < 1e-6
    x = mats["tex"]["pbrMetallicRoughness"]["baseColorTexture"]
    assert x["extensions"]["KHR_texture_transform"]["scale"] == [2.0, 3.0]
    tx = d["textures"][x["index"]]
    assert d["samplers"][tx["sampler"]] == {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
    assert "KHR_texture_transform" in d["extensionsRequired"]
    assert "hcsmith_nodes" in mats["tex"]["extras"]


@test
def recipe_round_trip_and_stable_second_save():
    clear_images()
    sc = hcsmith.new_scene()
    D = hcsmith.data
    m = D.materials.new("far")
    tree = m.node_tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    em = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(em.outputs["Emission"], out.inputs["Surface"])
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = checker("chk4")
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    tree.links.new(tex.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (0.6, 0.5, 0.4, 1.0)
    tree.links.new(mix.outputs[2], em.inputs["Color"])
    m.cycles.emission_sampling = "NONE"

    def dump(mat):
        t = mat.node_tree
        return (sorted((n.name, n.bl_idname, tuple(n.location)) for n in t.nodes),
                sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier) for l in t.links),
                list(t.nodes["Mix"].inputs[7].default_value), t.nodes["Mix"].blend_type, mat.cycles.emission_sampling)

    before = dump(m)
    quad(sc, m)
    p1 = os.path.join(TMP, "rt1.glb")
    sc.save(p1)
    clear_images()
    sc2 = hcsmith.load(p1)
    m2 = sc2.materials["far"]
    assert dump(m2) == before, (dump(m2), before)
    assert m2.node_tree.nodes["Image Texture"].image is not None
    m2.pass_index = m2.pass_index
    p2 = os.path.join(TMP, "rt2.glb")
    sc2.save(p2)
    a, b = glb_json(p1), glb_json(p2)
    for k in ("materials", "images", "textures", "samplers"):
        assert a.get(k) == b.get(k), k
    f = a["materials"][0]
    # NodeNav.get_factor: a MULTIPLY Mix with a constant gives the factor (Blender exporter).
    assert all(abs(a - b) < 1e-6 for a, b in zip(f["emissiveFactor"], [0.6, 0.5, 0.4])), f["emissiveFactor"]
    assert "emissiveTexture" in f and f["pbrMetallicRoughness"] == {"baseColorFactor": [0.0, 0.0, 0.0, 1.0]}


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
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)
    print("PY_TESTS %d passed %d failed" % (len(TESTS) - failed, failed))
    if failed:
        raise SystemExit(1)


main()
