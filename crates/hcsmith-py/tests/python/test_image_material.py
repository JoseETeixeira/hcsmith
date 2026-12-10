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



# ---- Lane M6-G: Scene.op writes the materials, images and all colour layers into the glTF document.
# The core op `save` writes the document as it is (no Python flush), so it shows what an op sees.


def glb_read(path):
    b = open(path, "rb").read()
    n = struct.unpack_from("<I", b, 12)[0]
    doc = json.loads(b[20:20 + n])
    off = 20 + n
    binc = b""
    if off + 8 <= len(b):
        m = struct.unpack_from("<I", b, off)[0]
        binc = b[off + 8:off + 8 + m]
    return doc, binc


def view_bytes(doc, binc, vi):
    v = doc["bufferViews"][vi]
    o = v.get("byteOffset", 0)
    return binc[o:o + v["byteLength"]]


def accessor_bytes(doc, binc, ai):
    a = doc["accessors"][ai]
    size = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[a["componentType"]]
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    v = doc["bufferViews"][a["bufferView"]]
    stride = v.get("byteStride", size * comps)
    raw = view_bytes(doc, binc, a["bufferView"])[a.get("byteOffset", 0):]
    return b"".join(raw[i * stride:i * stride + size * comps] for i in range(a["count"]))


def indices(doc, binc, prim):
    a = doc["accessors"][prim["indices"]]
    fmt = {5121: "B", 5123: "H", 5125: "I"}[a["componentType"]]
    raw = accessor_bytes(doc, binc, prim["indices"])
    return list(struct.unpack("<%d%s" % (a["count"], fmt), raw))


def colour_glb(path, name, layers):
    """Write a GLB: a 4 x 4 vertex grid (9 quads as 18 triangles) with `layers` colour layers
    (COLOR_i, float VEC4, a different colour on each vertex) and one material `name`_A."""
    pos, uv, cols = [], [], [[] for _ in range(layers)]
    for y in range(4):
        for x in range(4):
            v = y * 4 + x
            pos += [x * 0.5, 0.1 * ((x * y) % 3), -y * 0.5]
            uv += [x / 3.0, y / 3.0]
            for li in range(layers):
                cols[li] += [((v * 7 + li * 3) % 11) / 10.0, ((v * 5 + li) % 13) / 12.0, (li + 1) / 4.0, ((v * 3) % 5) / 4.0]
    idx = []
    for y in range(3):
        for x in range(3):
            a, b, c, d = y * 4 + x, y * 4 + x + 1, y * 4 + x + 5, y * 4 + x + 4
            idx += [a, d, c, a, c, b]
    blobs = [struct.pack("<%df" % len(pos), *pos), struct.pack("<%df" % len(uv), *uv)]
    blobs += [struct.pack("<%df" % len(c), *c) for c in cols]
    blobs.append(struct.pack("<%dH" % len(idx), *idx) + b"\0\0")
    views, off = [], 0
    for bl in blobs:
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(bl)})
        off += len(bl)
    accs = [{"bufferView": 0, "componentType": 5126, "count": 16, "type": "VEC3",
             "min": [min(pos[i::3]) for i in range(3)], "max": [max(pos[i::3]) for i in range(3)]},
            {"bufferView": 1, "componentType": 5126, "count": 16, "type": "VEC2"}]
    accs += [{"bufferView": 2 + li, "componentType": 5126, "count": 16, "type": "VEC4"} for li in range(layers)]
    accs.append({"bufferView": 2 + layers, "componentType": 5123, "count": len(idx), "type": "SCALAR"})
    attrs = {"POSITION": 0, "TEXCOORD_0": 1}
    attrs.update({"COLOR_%d" % li: 2 + li for li in range(layers)})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}],
           "meshes": [{"name": name, "primitives": [{"attributes": attrs, "indices": 2 + layers, "material": 0}]}],
           "materials": [{"name": name + "_A"}], "accessors": accs, "bufferViews": views,
           "buffers": [{"byteLength": off}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    binc = b"".join(blobs)
    binc += b"\0" * (-len(binc) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(binc)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(binc), b"BIN\0") + binc)
    return path


def mesh_object(scene):
    return [o for o in scene.objects if o.type == "MESH"][0]


def swap_material(ob, name):
    m = hcsmith.data.materials.new(name)
    ob.data.materials.clear()
    ob.data.materials.append(m)
    return m


def mesh_prims(doc):
    return [p for m in doc["meshes"] for p in m["primitives"]]


@test
def op_keeps_color_0_after_material_swap():
    # G2a: the COLOR_0 accessor bytes after a material swap and Scene.op equal the source file.
    clear_images()
    sc = hcsmith.load(colour_glb(os.path.join(TMP, "g2a_fix.glb"), "g2a", 1))
    src = os.path.join(TMP, "g2a_src.glb")
    sc.save(src, colors=True)
    sd, sb = glb_read(src)
    sc2 = hcsmith.load(src)
    swap_material(mesh_object(sc2), "g2a_B")
    sc2.op("list")
    out = os.path.join(TMP, "g2a_op.glb")
    sc2.op("save", path=out)
    od, ob_ = glb_read(out)
    (ps,), (po,) = mesh_prims(sd), mesh_prims(od)
    assert "COLOR_0" in ps["attributes"], ps["attributes"]
    assert "COLOR_0" in po["attributes"], po["attributes"]
    assert accessor_bytes(sd, sb, ps["attributes"]["COLOR_0"]) == accessor_bytes(od, ob_, po["attributes"]["COLOR_0"])
    assert od["materials"][po["material"]]["name"].startswith("g2a_B"), od["materials"][po["material"]]


@test
def op_keeps_all_colour_layers_after_material_swap():
    # G2b: COLOR_0 and COLOR_1 for each triangle corner equal the mesh values before the swap.
    clear_images()
    sc = hcsmith.load(colour_glb(os.path.join(TMP, "g2b_fix.glb"), "g2b", 2))
    ob = mesh_object(sc)
    me = ob.data
    n = len(me.loops)
    assert [x.name for x in me.color_attributes] == ["Color", "Color.001"], list(me.color_attributes)
    cols = []
    for li in range(2):
        # Mesh.attributes[...].data has no colour access yet: the native layer data (corner domain).
        buf = me._d.color_data(li)
        cols.append([struct.pack("<4f", *buf[4 * c:4 * c + 4]) for c in range(n)])
    co = [0.0] * (3 * len(me.vertices))
    me.vertices.foreach_get("co", co)
    lv = [0] * n
    me.loops.foreach_get("vertex_index", lv)

    def key(x, y, z):
        return struct.pack("<3f", x, z, -y)

    want = sorted((key(*co[3 * lv[c]:3 * lv[c] + 3]), cols[0][c], cols[1][c]) for t in me.loop_triangles for c in t.loops)
    swap_material(ob, "g2b_B")
    sc.op("list")
    out = os.path.join(TMP, "g2b_op.glb")
    sc.op("save", path=out)
    d, b = glb_read(out)
    (p,) = mesh_prims(d)
    assert "COLOR_1" in p["attributes"], p["attributes"]
    pos = accessor_bytes(d, b, p["attributes"]["POSITION"])
    c0 = accessor_bytes(d, b, p["attributes"]["COLOR_0"])
    c1 = accessor_bytes(d, b, p["attributes"]["COLOR_1"])
    got = sorted((pos[12 * i:12 * i + 12], c0[16 * i:16 * i + 16], c1[16 * i:16 * i + 16]) for i in indices(d, b, p))
    assert len(got) == len(want) == 54, (len(got), len(want))
    assert got == want


@test
def op_writes_node_tree_and_image_like_save():
    # G2c: after a node tree and image change, the op document equals the Scene.save file for
    # materials, textures, samplers and images (also the image bytes).
    clear_images()
    sc = hcsmith.new_scene()
    m = hcsmith.data.materials.new("g2c")
    t = m.node_tree
    tex = t.nodes.new("ShaderNodeTexImage")
    im = checker("chk_g2c")
    tex.image = im
    t.links.new(tex.outputs["Color"], t.nodes["Principled BSDF"].inputs["Base Color"])
    quad(sc, m)
    p0 = os.path.join(TMP, "g2c_0.glb")
    sc.save(p0)
    t.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.25
    mp = t.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
    t.links.new(mp.outputs[0], tex.inputs["Vector"])
    im.pixels = [0.25, 0.5, 0.75, 1.0] * 16
    sc.op("list")
    pa = os.path.join(TMP, "g2c_op.glb")
    sc.op("save", path=pa)
    pb = os.path.join(TMP, "g2c_save.glb")
    sc.save(pb)
    (d0, b0), (da, ba), (db, bb) = glb_read(p0), glb_read(pa), glb_read(pb)
    assert da["materials"] != d0["materials"], "the op does not see the node tree change"
    for k in ("materials", "textures", "samplers"):
        assert da.get(k) == db.get(k), (k, da.get(k), db.get(k))
    strip = lambda d: [{k: v for k, v in x.items() if k != "bufferView"} for x in d.get("images", [])]
    assert strip(da) == strip(db), (strip(da), strip(db))
    ia = [view_bytes(da, ba, x["bufferView"]) for x in da["images"]]
    ib = [view_bytes(db, bb, x["bufferView"]) for x in db["images"]]
    assert ia == ib

    def used(d, b):
        tx = d["textures"][d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        return view_bytes(d, b, d["images"][tx["source"]]["bufferView"])

    assert used(da, ba) != used(d0, b0), "the op does not see the image change"


@test
def save_after_op_is_unchanged():
    # G2d: Scene.save (colors=False) after a material swap and Scene.op gives the same primitives
    # as Scene.save with no op (no COLOR_0).
    clear_images()
    src = colour_glb(os.path.join(TMP, "g2d_src.glb"), "g2d", 2)
    outs = []
    for with_op in (True, False):
        s = hcsmith.load(src)
        swap_material(mesh_object(s), "g2d_B")
        if with_op:
            s.op("list")
        out = os.path.join(TMP, "g2d_%d.glb" % with_op)
        s.save(out)
        d, b = glb_read(out)
        (p,) = mesh_prims(d)
        assert "COLOR_0" not in p["attributes"], p["attributes"]
        outs.append((sorted(p["attributes"]), [accessor_bytes(d, b, p["attributes"][k]) for k in sorted(p["attributes"])],
                     accessor_bytes(d, b, p["indices"])))
    assert outs[0] == outs[1]
    # A Scene.op after that save sees the colour layers again.
    out = os.path.join(TMP, "g2d_op2.glb")
    s.op("save", path=out)
    (p,) = mesh_prims(glb_read(out)[0])
    assert "COLOR_0" in p["attributes"] and "COLOR_1" in p["attributes"], p["attributes"]



# ---- Lane M6-H: one glTF image for a changed image, colour attribute data, Scene.op flushes actions.


def image_rows(path):
    """(image count, the image of each base colour texture, the RGBA8 pixels of each image after a load)."""
    d = glb_json(path)
    used = [d["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"] for m in d["materials"]]
    clear_images()
    sc = hcsmith.load(path)
    from hcsmith import _material
    _material.sync_scene(sc)
    pix = []
    for i in range(len(d.get("images", []))):
        im = _image.images.scene_image(sc, i)
        pix.append(None if im is None else [round(v * 255) for v in im.pixels])
    return len(d.get("images", [])), used, pix


@test
def save_replaces_changed_image():
    # H1: like the Blender exporter, a changed image gives one glTF image with the new pixels
    # (after a load + node tree change, and in a second save of a new scene).
    new = [0.2, 0.4, 0.6, 1.0] * 16
    want = [round(v * 255) for v in new]
    clear_images()
    sc = hcsmith.new_scene()
    m = hcsmith.data.materials.new("h1")
    tex = m.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = checker("chk_h1")
    m.node_tree.links.new(tex.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    quad(sc, m)
    p0 = os.path.join(TMP, "h1_0.glb")
    sc.save(p0)
    # A second save of the new scene after a pixel change only.
    tex.image.pixels = new
    p1 = os.path.join(TMP, "h1_1.glb")
    sc.save(p1)
    n, used, pix = image_rows(p1)
    assert (n, used) == (1, [0]), (n, used)
    assert pix[0] == want, pix[0][:8]
    # A loaded file: pixel change and node tree change.
    clear_images()
    sc2 = hcsmith.load(p0)
    m2 = sc2.materials["h1"]
    m2.node_tree.nodes["Image Texture"].image.pixels = new
    m2.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.25
    p2 = os.path.join(TMP, "h1_2.glb")
    sc2.save(p2)
    n, used, pix = image_rows(p2)
    assert (n, used) == (1, [0]), (n, used)
    assert pix[0] == want, pix[0][:8]


# Blender 5.2 values (float32 bits) of Mesh.attributes["col"].data items 1..3 after
# foreach_set("color"), foreach_set("color_srgb"), data[1].color = C1, data[2].color_srgb = C2.
_H2_BLENDER = {
    "CORNER_BYTE_COLOR": ("BYTE_COLOR", "CORNER",
        [0x3e99e0e2, 0x3b0b3e5e, 0x3f800000, 0x3ee6e6e8, 0x3b83e1c6, 0x3e5d0a8b, 0x3f4a9284, 0x3e4cccce, 0x3d0798df, 0x3ecdd00b, 0x3a6eb40f, 0x3f800000],
        [0x3f159596, 0x3ce0e0e1, 0x3f800000, 0x3ee6e6e7, 0x3d50d0d1, 0x3f008081, 0x3f66e6e7, 0x3e4ccccd, 0x3e4ccccd, 0x3f2aaaab, 0x3c40c0c1, 0x3f800000]),
    "CORNER_FLOAT_COLOR": ("FLOAT_COLOR", "CORNER",
        [0x3e99999a, 0x3b09a027, 0x3f99999a, 0x3ee66666, 0x3b80f911, 0x3e5b2d9d, 0x3f4993db, 0x3e4ccccd, 0x3d0798de, 0x3ecdc45b, 0x3a4ae5d8, 0x3fa66666],
        [0x3f157471, 0x3cde43ed, 0x3f8aa922, 0x3ee66666, 0x3d4ccf0e, 0x3efffd54, 0x3f666417, 0x3e4ccccd, 0x3e4cd0a8, 0x3f2aa8b1, 0x3c23d70a, 0x3fa66666]),
    "POINT_BYTE_COLOR": ("BYTE_COLOR", "POINT",
        [0x3e99e0e2, 0x3b0b3e5e, 0x3f800000, 0x3ee6e6e8, 0x3b83e1c6, 0x3e5d0a8b, 0x3f4a9284, 0x3e4cccce, 0x3d0798df, 0x3ecdd00b, 0x3a6eb40f, 0x3f800000],
        [0x3f159596, 0x3ce0e0e1, 0x3f800000, 0x3ee6e6e7, 0x3d50d0d1, 0x3f008081, 0x3f66e6e7, 0x3e4ccccd, 0x3e4ccccd, 0x3f2aaaab, 0x3c40c0c1, 0x3f800000]),
    "POINT_FLOAT_COLOR": ("FLOAT_COLOR", "POINT",
        [0x3e99999a, 0x3b09a027, 0x3f99999a, 0x3ee66666, 0x3b80f911, 0x3e5b2d9d, 0x3f4993db, 0x3e4ccccd, 0x3d0798de, 0x3ecdc45b, 0x3a4ae5d8, 0x3fa66666],
        [0x3f157471, 0x3cde43ed, 0x3f8aa922, 0x3ee66666, 0x3d4ccf0e, 0x3efffd54, 0x3f666417, 0x3e4ccccd, 0x3e4cd0a8, 0x3f2aa8b1, 0x3c23d70a, 0x3fa66666]),
}
_H2_VALS = [-0.1, 0.0, 0.0005, 0.002, 0.0031, 0.01, 0.04, 0.2, 0.5, 0.73, 0.999, 1.0, 1.3, 0.333, 0.6666, 0.12345]


@test
def colour_attribute_data_access():
    # H2: Mesh.attributes[...].data of colour layers (POINT / CORNER x FLOAT_COLOR / BYTE_COLOR):
    # read and write of "color" and "color_srgb" give the Blender 5.2 values.
    f32 = lambda b: struct.unpack("<f", struct.pack("<I", b))[0]
    for key, (typ, dom, col, srgb) in sorted(_H2_BLENDER.items()):
        me = hcsmith.data.meshes.new("h2_" + key)
        me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0.5, 0)], [], [(0, 1, 2, 3), (1, 4, 2)])
        me.color_attributes.new("col", typ, dom)
        a = me.attributes["col"]
        assert (a.data_type, a.domain, len(a.data)) == (typ, dom, 5 if dom == "POINT" else 7), (key, a.data_type, a.domain)
        assert me.color_attributes["col"].data_type == typ
        n = len(a.data) * 4
        assert list(a.data[0].color) == [1.0, 1.0, 1.0, 1.0], (key, list(a.data[0].color))
        a.data.foreach_set("color", [_H2_VALS[(i * 7) % 16] for i in range(n)])
        a.data.foreach_set("color_srgb", [_H2_VALS[(i * 7 + 3) % 16] for i in range(n)])
        a.data[1].color = (0.3, 0.0021, 1.2, 0.45)
        a.data[2].color_srgb = (0.05, 0.5, 0.9, 0.2)
        got_c, got_s = [0.0] * n, [0.0] * n
        a.data.foreach_get("color", got_c)
        me.color_attributes["col"].data.foreach_get("color_srgb", got_s)
        for got, want, what in ((got_c[4:16], col, "color"), (got_s[4:16], srgb, "color_srgb")):
            bad = [(i, g, f32(w)) for i, (g, w) in enumerate(zip(got, want)) if abs(g - f32(w)) > 1e-6]
            assert not bad, (key, what, bad)
        if typ == "BYTE_COLOR":
            assert [round(x * 255) for x in got_s[4:16]] == [round(f32(w) * 255) for w in srgb], key
            # Each byte value comes back from color_srgb as it was written.
            k = [((i * 37) % 256) / 255.0 for i in range(n)]
            a.data.foreach_set("color_srgb", k)
            back = [0.0] * n
            a.data.foreach_get("color_srgb", back)
            assert [round(x * 255) for x in back] == [round(x * 255) for x in k], key
            assert all(abs(x - y) <= 1e-6 for x, y in zip(back, k)), key


def animations(path):
    """The glTF animations of a file, with each accessor index replaced by the accessor values."""
    d, b = glb_read(path)
    out = []
    for an in d.get("animations", []):
        smp = [{k: (accessor_bytes(d, b, v).hex() if k in ("input", "output") else v) for k, v in s.items()} for s in an["samplers"]]
        ch = [{"sampler": c["sampler"], "path": c["target"]["path"], "node": d["nodes"][c["target"]["node"]].get("name")} for c in an["channels"]]
        out.append({"name": an.get("name"), "samplers": smp, "channels": ch})
    return out


@test
def op_writes_actions_like_save():
    # H3: after an action change, the document that Scene.op sees has the same glTF animations as
    # the Scene.save file.
    clear_images()
    sc = hcsmith.new_scene()
    m = hcsmith.data.materials.new("h3")
    quad(sc, m)
    ob = sc.objects["O_h3"]
    rounds = []
    for r, keys in enumerate(([(1, (0.0, 0.0, 0.0)), (11, (1.0, 2.0, 0.5))], [(11, (3.0, -1.0, 0.25))])):
        for frame, loc in keys:
            ob.location = loc
            ob.keyframe_insert("location", frame=frame)
        sc.op("list")
        pa = os.path.join(TMP, "h3_op_%d.glb" % r)
        sc.op("save", path=pa)
        pb = os.path.join(TMP, "h3_save_%d.glb" % r)
        sc.save(pb)
        a, b = animations(pa), animations(pb)
        assert b, "Scene.save wrote no animation"
        assert a == b, (r, a, b)
        rounds.append(a)
    assert rounds[0] != rounds[1], "the op does not see the action change"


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
