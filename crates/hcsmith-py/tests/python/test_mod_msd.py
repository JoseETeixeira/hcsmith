"""Tests of the lane MS-D modifier rows (REMESH, SUBSURF, DATA_TRANSFER, CLOTH, COLLISION).
Run: hcsmith py test_mod_msd.py -- TMPDIR

Only the standard library and hcsmith are used. The expected values come from Blender 5.2 (blender -b)
or from the Catmull-Clark rules. The parity gate is the lane MS-D gate.
"""
import os
import sys
import tempfile

import hcsmith

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def tmpdir():
    return sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else tempfile.mkdtemp(prefix="hcs_msd_")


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


def close(a, b, eps=1e-6):
    return all(abs(x - y) <= eps for x, y in zip(a, b))


@test
def subsurf_defaults_are_blender():
    s = hcsmith.new_scene()
    m = cube(s).modifiers.new("Subdivision", "SUBSURF")
    assert m.levels == 1 and m.render_levels == 2 and m.quality == 3, (m.levels, m.render_levels, m.quality)
    assert m.subdivision_type == "CATMULL_CLARK" and m.use_limit_surface is True
    assert m.boundary_smooth == "ALL" and m.uv_smooth == "PRESERVE_BOUNDARIES" and m.use_creases is True


@test
def subsurf_catmull_clark_counts_and_order():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.use_limit_surface = False
    ev = ob.to_mesh()
    assert (len(ev.vertices), len(ev.edges), len(ev.polygons)) == (26, 48, 24), (len(ev.vertices), len(ev.edges), len(ev.polygons))
    # The vertex children come first, in the order of the coarse vertices (Catmull-Clark: corner = 5/9).
    assert close(ev.vertices[0].co, (-5 / 9, -5 / 9, -5 / 9)), tuple(ev.vertices[0].co)
    assert close(ev.vertices[7].co, (5 / 9, 5 / 9, 5 / 9)), tuple(ev.vertices[7].co)
    m.levels = 2
    ev = ob.to_mesh()
    assert (len(ev.vertices), len(ev.polygons)) == (98, 96)
    assert all(len(p.vertices) == 4 for p in ev.polygons)


@test
def subsurf_limit_surface_moves_the_corners_more():
    s = hcsmith.new_scene()
    ob = cube(s)
    ob.modifiers.new("Subdivision", "SUBSURF")
    lim = ob.to_mesh().vertices[7].co[0]
    ob.modifiers["Subdivision"].use_limit_surface = False
    ref = ob.to_mesh().vertices[7].co[0]
    assert 0.0 < lim < ref < 1.0, (lim, ref)


@test
def subsurf_simple_keeps_the_shape():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.subdivision_type = "SIMPLE"
    for lim, lev in ((True, 1), (False, 3)):
        m.use_limit_surface = lim
        m.levels = lev
        ev = ob.to_mesh()
        assert len(ev.polygons) == 6 * 4 ** lev
        assert max(max(abs(c) for c in v.co) for v in ev.vertices) <= 1.0 + 1e-6
        assert close(ev.vertices[0].co, (-1, -1, -1))


@test
def subsurf_uv_and_material_follow():
    s = hcsmith.new_scene()
    ob = cube(s)
    me = ob.data
    uv = me.uv_layers.new(name="UVMap")
    for i, lp in enumerate(me.loops):
        uv.data[i].uv = ((i % 4) in (1, 2), (i % 4) >= 2)
    me.polygons[3].material_index = 1
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.use_limit_surface = False
    ev = ob.to_mesh()
    assert [p.material_index for p in ev.polygons] == [0] * 12 + [1] * 4 + [0] * 8
    assert len(ev.uv_layers) == 1 and len(ev.uv_layers[0].data) == 96
    for d in ev.uv_layers[0].data:
        assert all(-1e-6 <= c <= 1 + 1e-6 for c in d.uv)


@test
def subsurf_limits_raise():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.levels = 4  # use_limit_surface with levels over quality 3: not ported
    e = raises(Exception, ob.to_mesh)
    assert "quality" in str(e), e
    m.levels = 1
    m.use_custom_normals = True
    raises(NotImplementedError, ob.to_mesh)


@test
def subsurf_apply_and_levels_zero():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.levels = 0
    assert len(ob.to_mesh().polygons) == 6
    m.levels = 2
    assert hcsmith.ops.object.modifier_apply(modifier="Subdivision", object=ob) == {"FINISHED"}
    assert len(ob.data.polygons) == 96 and len(ob.data.vertices) == 98 and len(ob.modifiers) == 0


@test
def subsurf_limit_at_valence_2_is_blender():
    """An interior vertex with 2 faces (OpenSubdiv evaluates a Gregory patch corner there). Expected values:
    blender -b 5.2, msd/tests/v2_probe.py case v2:1:3:P."""
    s = hcsmith.new_scene()
    v = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
         (0, -1, 1), (0, 1, 1), (0.1, 0.05, 1.2)]
    f = [(0, 3, 2, 1), (0, 1, 5, 8, 4), (1, 2, 6, 5), (2, 3, 7, 9, 6), (3, 0, 4, 7),
         (4, 8, 10, 9, 7), (8, 5, 6, 9, 10)]
    me = s.meshes.new("v2")
    me.from_pydata(v, [], f)
    uv = me.uv_layers.new(name="UVMap")
    for i, lp in enumerate(me.loops):
        x, y, z = v[lp.vertex_index]
        uv.data[i].uv = (0.5 + 0.2 * x + 0.05 * z, 0.5 + 0.2 * y + 0.11 * z * z)
    ob = s.objects.new("v2", me)
    s.collection.objects.link(ob)
    ob.modifiers.new("Subdivision", "SUBSURF").levels = 1
    ev = ob.to_mesh()
    assert close(ev.vertices[10].co, (0.025714, 0.012857, 1.051429))
    assert close(ev.uv_layers[0].data[96].uv, (0.557714, 0.625017))


@test
def subsurf_uv_smooth_modes_are_blender():
    """A 4 x 4 grid. The 4 faces at the center vertex 12 alternate between 2 UV islands A B A B. OpenSubdiv
    gives the vertex 3 values (A, B and a second B), so with SMOOTH_ALL each B face has its own smooth
    corner. Expected values: blender -b 5.2, msd/tests/fvar_probe.py cases checker:*:0."""
    def grid(mode):
        s = hcsmith.new_scene()
        v = [(x - 2.0, y - 2.0, 0.1 * ((x - 2) ** 2 - (y - 1) ** 2) / 4.0) for y in range(5) for x in range(5)]
        f = [(y * 5 + x, y * 5 + x + 1, y * 5 + x + 6, y * 5 + x + 5) for y in range(4) for x in range(4)]
        isl = [(x + y) % 2 if 1 <= x <= 2 and 1 <= y <= 2 else 0 for y in range(4) for x in range(4)]
        me = s.meshes.new("g")
        me.from_pydata(v, [], f)
        uv = me.uv_layers.new(name="UVMap")
        for i, lp in enumerate(me.loops):
            x, y, z = v[lp.vertex_index]
            k = isl[i // 4]
            uv.data[i].uv = (0.1 * x + 0.5 + 0.37 * k, 0.1 * y + 0.5 + 0.05 * x * x + 0.21 * k)
        ob = s.objects.new("g", me)
        s.collection.objects.link(ob)
        m = ob.modifiers.new("Subdivision", "SUBSURF")
        m.levels = 1
        m.use_limit_surface = False
        m.uv_smooth = mode
        return ob.to_mesh().uv_layers[0].data
    d = grid("SMOOTH_ALL")
    assert close(d[90].uv, (0.5, 0.5)) and close(d[160].uv, (0.5, 0.5))
    assert close(d[111].uv, (0.8825, 0.70375)) and close(d[149].uv, (0.8575, 0.72875))
    d = grid("PRESERVE_CORNERS")
    assert close(d[111].uv, (0.87, 0.71)) and close(d[149].uv, (0.87, 0.71))
    e = raises(TypeError, grid, "SMOOTH")  # the RNA enum setter, as in Blender
    assert "SMOOTH_ALL" in str(e), e


@test
def remesh_voxel_is_blender():
    # Counts, first vertex and first face from blender -b (Blender 5.2.0) on the same cube.
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Remesh", "REMESH")
    assert m.mode == "VOXEL" and m.adaptivity == 0.0 and m.use_smooth_shade is False
    for vs, sm, counts, co0, f0 in ((0.25, False, (488, 972, 486), (-1.0, -1.0, -1.0), [6, 5, 0, 1]),
                                     (0.3, True, (296, 588, 294), (-0.933333, -0.933333, -0.933333), [5, 4, 0, 1]),
                                     (5.0, False, (8, 12, 6), (-0.333333, -0.333333, -0.333333), [3, 2, 0, 1])):
        m.voxel_size = vs
        m.use_smooth_shade = sm
        ev = ob.to_mesh()
        assert (len(ev.vertices), len(ev.edges), len(ev.polygons)) == counts, (vs, len(ev.vertices), len(ev.edges), len(ev.polygons))
        assert close(ev.vertices[0].co, co0), (vs, tuple(ev.vertices[0].co))
        assert list(ev.polygons[0].vertices) == f0 and ev.polygons[0].use_smooth == sm


@test
def remesh_adaptivity_is_blender():
    # Counts, triangles, first vertex, first and last face from blender -b (Blender 5.2.0) on the same cube.
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Remesh", "REMESH")
    for vs, ad, counts, ntri, co0, f0, fl in ((0.25, 0.5, (92, 210, 120), 60, (-1.0, -1.0, -1.0), [13, 5, 0, 1], [82, 66, 65]),
                                              (0.1, 0.9, (398, 894, 498), 204, (-1.0, -1.0, -1.0), [7, 3, 0, 1], [386, 366, 385]),
                                              (0.3, 0.2, (224, 468, 246), 48, (-0.933333, -0.933333, -0.933333), [5, 4, 0, 1], [214, 223, 213])):
        m.voxel_size = vs
        m.adaptivity = ad
        ev = ob.to_mesh()
        assert (len(ev.vertices), len(ev.edges), len(ev.polygons)) == counts, (vs, ad, len(ev.vertices), len(ev.edges), len(ev.polygons))
        assert sum(1 for p in ev.polygons if len(p.vertices) == 3) == ntri
        assert close(ev.vertices[0].co, co0), (vs, ad, tuple(ev.vertices[0].co))
        assert list(ev.polygons[0].vertices) == f0 and list(ev.polygons[-1].vertices) == fl


@test
def remesh_dualcon_modes_are_blender():
    # Counts, first and last vertex, first and last face from blender -b (Blender 5.2.0) on the same cube.
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Remesh", "REMESH")
    for mode, depth, scale, sharp, counts, co0, co1, f0, fl in (
            ("BLOCKS", 4, 0.9, 1.0, (1352, 2700, 1350), (-1.041667,) * 3, (1.041667,) * 3, [0, 1, 3, 2], [894, 1183, 626, 337]),
            ("SMOOTH", 5, 0.75, 1.0, (3458, 6912, 3456), (-1.0,) * 3, (0.944445,) * 3, [9, 10, 12, 11], [2370, 3061, 1635, 912]),
            ("SHARP", 4, 0.9, 0.5, (1352, 2700, 1350), (-1.000002,) * 3, (1.0,) * 3, [0, 1, 3, 2], [894, 1183, 626, 337])):
        m.mode = mode
        m.octree_depth = depth
        m.scale = scale
        m.sharpness = sharp
        m.use_smooth_shade = mode == "SMOOTH"
        ev = ob.to_mesh()
        assert (len(ev.vertices), len(ev.edges), len(ev.polygons)) == counts, (mode, len(ev.vertices), len(ev.edges), len(ev.polygons))
        assert close(ev.vertices[0].co, co0) and close(ev.vertices[-1].co, co1), (mode, tuple(ev.vertices[0].co), tuple(ev.vertices[-1].co))
        assert list(ev.polygons[0].vertices) == f0 and list(ev.polygons[-1].vertices) == fl
        assert ev.polygons[0].use_smooth == (mode == "SMOOTH")


@test
def remesh_gaps_and_no_result():
    s = hcsmith.new_scene()
    ob = cube(s)
    m = ob.modifiers.new("Remesh", "REMESH")
    m.voxel_size = 0.0  # Blender: "Zero voxel size cannot be solved", the input stays
    assert len(ob.to_mesh().polygons) == 6
    m.voxel_size = 0.25
    m.mode = "SHARP"
    m.scale = 0.0  # Blender: "Zero scale cannot be solved", the input stays
    assert len(ob.to_mesh().polygons) == 6
    m.scale = 0.9
    m.mode = "VOXEL"
    m.adaptivity = 0.0
    # No mesh from the row: Blender returns FINISHED, and the mesh and the modifier stay.
    m.voxel_size = 0.0
    assert hcsmith.ops.object.modifier_apply(modifier="Remesh", object=ob) == {"FINISHED"}
    assert len(ob.data.polygons) == 6 and len(ob.modifiers) == 1
    m.voxel_size = 0.25
    assert hcsmith.ops.object.modifier_apply(modifier="Remesh", object=ob) == {"FINISHED"}
    assert len(ob.data.polygons) == 486 and len(ob.modifiers) == 0


@test
def data_transfer_custom_normals():
    s = hcsmith.new_scene()
    src = cube(s, "src")  # flat faces: the corner normals are the face normals
    me = s.meshes.new("plane")
    me.from_pydata([(-0.5, -0.5, 0.8), (0.5, -0.5, 0.9), (0.5, 0.5, 0.9), (-0.5, 0.5, 0.8)], [], [(0, 1, 2, 3)])
    ob = s.objects.new("plane", me)
    s.collection.objects.link(ob)
    me.polygons.foreach_set("use_smooth", [True])
    m = ob.modifiers.new("DT", "DATA_TRANSFER")
    assert m.loop_mapping == "NEAREST_POLYNOR" and m.use_object_transform and m.mix_mode == "REPLACE"
    assert len(ob.to_mesh().loops) == 4  # no data types: no change
    m.object = src
    m.use_loop_data = True
    m.data_types_loops = {"CUSTOM_NORMAL"}
    ev = ob.to_mesh()  # NEAREST_POLYNOR: the corner of the top face at the nearest cube vertex
    for lp in ev.loops:
        assert close(lp.normal, (0, 0, 1), 1e-4), tuple(lp.normal)
    m.loop_mapping = "POLYINTERP_NEAREST"
    ev = ob.to_mesh()
    own = list(ob.data.loops[0].normal)
    assert not close(own, (0, 0, 1), 1e-3)
    for lp in ev.loops:  # the nearest source face is the top face (normal +Z)
        assert close(lp.normal, (0, 0, 1), 1e-4), tuple(lp.normal)
    assert hcsmith.ops.object.modifier_apply(modifier="DT", object=ob) == {"FINISHED"}
    assert len(ob.modifiers) == 0 and close(ob.data.loops[2].normal, (0, 0, 1), 1e-4)


def _quad(s, name):
    me = s.meshes.new(name)
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    return me


def _uv_state(me):
    u = me.uv_layers
    return [l.name for l in u], u.active_index, [(l.active, l.active_render) for l in u]


@test
def uv_layers_active_is_blender():
    # Blender 5.2 (blender -b): the active and render UV maps by name, the removal rule, do_init.
    s = hcsmith.new_scene()
    me = _quad(s, "m")
    assert _uv_state(me) == ([], -1, []) and me.uv_layers.active is None
    me.uv_layers.new(name="A")
    assert [tuple(d.uv) for d in me.uv_layers["A"].data] == [(0, 0), (1, 0), (1, 1), (0, 1)]  # ED_mesh_uv_loop_reset
    for i, d in enumerate(me.uv_layers["A"].data):
        d.uv = (i, 0.5)
    me.uv_layers.new(name="B")
    assert _uv_state(me) == (["A", "B"], 0, [(True, True), (False, False)])
    me.uv_layers.active = me.uv_layers["B"]
    for i, d in enumerate(me.uv_layers["B"].data):
        d.uv = (9, i)
    me.uv_layers.new(name="C")
    assert [tuple(d.uv) for d in me.uv_layers["C"].data] == [(9, 0), (9, 1), (9, 2), (9, 3)]  # copies the active map
    me.uv_layers.new(name="D", do_init=False)
    assert [tuple(d.uv) for d in me.uv_layers["D"].data] == [(0, 0)] * 4
    me.uv_layers["C"].active_render = True
    assert _uv_state(me) == (["A", "B", "C", "D"], 1, [(False, False), (True, False), (False, True), (False, False)])
    me.uv_layers.remove(me.uv_layers["B"])  # the active map: the map at its index takes its place
    assert _uv_state(me)[1:] == (1, [(False, False), (True, True), (False, False)])
    me.uv_layers.active_index = 2
    me.uv_layers.remove(me.uv_layers["D"])  # the last map: the new last map
    assert _uv_state(me) == (["A", "C"], 1, [(False, False), (True, True)])
    me.uv_layers.active_index = 7  # ignored
    assert me.uv_layers.active_index == 1
    me.uv_layers.active = None
    assert me.uv_layers.active is None and me.uv_layers.active_index == -1
    me.uv_layers.new(name="E")  # no active map: the new map becomes active
    assert _uv_state(me) == (["A", "C", "E"], 2, [(False, False), (False, True), (True, False)])
    # The evaluated mesh keeps the active map.
    me2 = _quad(s, "m2")
    me2.uv_layers.new(name="X")
    me2.uv_layers.new(name="Y")
    me2.uv_layers.active_index = 1
    ob = s.objects.new("o", me2)
    s.collection.objects.link(ob)
    ob.modifiers.new("t", "TRIANGULATE")
    assert ob.to_mesh().uv_layers.active.name == "Y"


@test
def edge_sharp_and_custom_normal_flags():
    s = hcsmith.new_scene()
    me = _quad(s, "m")
    assert not me.edges[0].use_edge_sharp and not me.has_custom_normals and "sharp_edge" not in me.attributes
    me.edges[0].use_edge_sharp = False  # Blender 5.2 adds the attribute also for False
    assert "sharp_edge" in me.attributes
    me.edges[1].use_edge_sharp = True
    assert [e.use_edge_sharp for e in me.edges] == [False, True, False, False]
    raises(AttributeError, setattr, me, "has_custom_normals", True)


@test
def data_transfer_uv_skips_missing_layers():
    # MOD_datatransfer calls BKE_object_data_transfer_ex with use_create false (blender -b: the
    # destination keeps its UV maps; only the maps with a source name change).
    s = hcsmith.new_scene()
    src = _quad(s, "src")
    src.uv_layers.new(name="U1")
    src.uv_layers.new(name="U2")
    for i, d in enumerate(src.uv_layers["U2"].data):
        d.uv = (i, 2)
    so = s.objects.new("so", src)
    s.collection.objects.link(so)
    for dstuv, names in (([], []), (["K"], ["K"]), (["U2", "Z"], ["U2", "Z"])):
        dst = _quad(s, "dst")
        for k in dstuv:
            dst.uv_layers.new(name=k)
        do = s.objects.new("do", dst)
        s.collection.objects.link(do)
        m = do.modifiers.new("dt", "DATA_TRANSFER")
        m.object = so
        m.use_loop_data = True
        m.data_types_loops = {"UV"}
        e = do.to_mesh()
        assert [l.name for l in e.uv_layers] == names, (dstuv, [l.name for l in e.uv_layers])
        if "U2" in names:
            assert [tuple(d.uv) for d in e.uv_layers["U2"].data] == [(0, 2), (1, 2), (2, 2), (3, 2)]
            assert [tuple(d.uv) for d in e.uv_layers["Z"].data] == [(0, 0), (1, 0), (1, 1), (0, 1)]


@test
def data_transfer_uv_and_max_distance():
    """UV with POLYINTERP_NEAREST: mean value weights reproduce a linear UV map. A max distance below the gap
    gives no source: the corners keep their values (the ED_mesh_uv_loop_reset layout of the new destination map;
    blender -b gives the same values)."""
    s = hcsmith.new_scene()
    sme = s.meshes.new("src")
    sme.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    uv = sme.uv_layers.new(name="UVMap")
    for i, lp in enumerate(sme.loops):
        uv.data[i].uv = tuple(sme.vertices[lp.vertex_index].co)[:2]
    src = s.objects.new("src", sme)
    s.collection.objects.link(src)
    me = s.meshes.new("dst")
    pts = [(0.25, 0.25, 0.1), (0.75, 0.25, 0.1), (0.75, 0.75, 0.1), (0.25, 0.6, 0.1)]
    me.from_pydata(pts, [], [(0, 1, 2, 3)])
    me.uv_layers.new(name="UVMap")
    ob = s.objects.new("dst", me)
    s.collection.objects.link(ob)
    m = ob.modifiers.new("DT", "DATA_TRANSFER")
    m.object = src
    m.use_loop_data = True
    m.data_types_loops = {"UV"}
    for mapping in ("POLYINTERP_NEAREST", "NEAREST_POLYNOR"):
        m.loop_mapping = mapping
        ev = ob.to_mesh()
        assert [l.name for l in ev.uv_layers] == ["UVMap"]
        for i, lp in enumerate(ev.loops):
            want = pts[lp.vertex_index][:2] if mapping == "POLYINTERP_NEAREST" else \
                [round(x) for x in pts[lp.vertex_index][:2]]
            assert close(ev.uv_layers[0].data[i].uv, want, 1e-6), (mapping, i, tuple(ev.uv_layers[0].data[i].uv))
    m.use_max_distance = True
    m.max_distance = 0.05
    ev = ob.to_mesh()
    assert [tuple(d.uv) for d in ev.uv_layers[0].data] == [(0, 0), (1, 0), (1, 1), (0, 1)]


@test
def data_transfer_gaps_and_disabled():
    s = hcsmith.new_scene()
    src = cube(s, "src")
    ob = cube(s, "dst")
    m = ob.modifiers.new("DT", "DATA_TRANSFER")
    m.use_loop_data = True
    m.data_types_loops = {"CUSTOM_NORMAL"}
    m.loop_mapping = "POLYINTERP_NEAREST"
    # No source object: Blender is_disabled (the stack keeps the mesh, apply is an error).
    assert len(ob.to_mesh().polygons) == 6
    e = raises(RuntimeError, hcsmith.ops.object.modifier_apply, modifier="DT", object=ob)
    assert "Modifier is disabled, skipping apply" in str(e) and len(ob.modifiers) == 1
    m.object = src
    for k, v in (("mix_factor", 0.5), ("vertex_group", "g"), ("loop_mapping", "NEAREST_NORMAL")):
        old = getattr(m, k)
        setattr(m, k, v)
        raises(NotImplementedError, ob.to_mesh)
        setattr(m, k, old)
    m.data_types_loops = {"COLOR_CORNER"}
    raises(NotImplementedError, ob.to_mesh)
    m.data_types_loops = {"UV"}
    m.layers_uv_select_dst = "INDEX"
    raises(NotImplementedError, ob.to_mesh)
    m.layers_uv_select_dst = "NAME"
    m.data_types_loops = {"CUSTOM_NORMAL"}
    m.use_vert_data = True
    m.data_types_verts = {"VGROUP_WEIGHTS"}
    raises(NotImplementedError, ob.to_mesh)


def cloth_scene(collider=True):
    """A 6 x 6 quad grid at z = 1 with CLOTH, and a quad at z = 0.9 with COLLISION (tests/frames probe)."""
    s = hcsmith.new_scene()

    def grid(name, z, n, size):
        me = s.meshes.new(name)
        vs = [(i * size / (n - 1) - 0.5, j * size / (n - 1) - 0.5, z) for j in range(n) for i in range(n)]
        fs = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
        me.from_pydata(vs, [], fs)
        ob = s.objects.new(name, me)
        s.collection.objects.link(ob)
        return ob
    ob = grid("c", 1.0, 6, 1.0)
    cl = ob.modifiers.new("Cloth", "CLOTH")
    pl = grid("p", 0.9, 2, 4.0)
    if collider:
        pl.modifiers.new("Collision", "COLLISION")
    return s, ob, cl, pl


def z0(ob):
    return round(ob.to_mesh().vertices[0].co.z, 6)


@test
def cloth_structs_are_blender():
    s, ob, cl, pl = cloth_scene()
    st = cl.settings
    assert st.mass == 0.30000001192092896 and st.quality == 5 and st.bending_model == "ANGULAR"
    assert tuple(st.gravity) == (0.0, 0.0, -9.8100004196167)
    assert cl.collision_settings.distance_min == 0.014999999664723873 and cl.point_cache.frame_end == 250
    assert st.effector_weights.gravity == 1.0
    st.tension_stiffness = 30
    assert st.tension_stiffness_max == 30.0
    st.tension_stiffness_max = 10
    assert st.tension_stiffness_max == 30.0  # rna_ClothSettings_max_tension_set: not below the base value
    st.quality = 0
    assert st.quality == 1
    st.pin_stiffness = 3
    assert st.goal_spring == 3.0  # one DNA field (goalspring)
    st.vertex_group_mass = "nope"
    assert st.vertex_group_mass == ""
    ob.vertex_groups.new(name="pin")
    st.vertex_group_mass = "pin"
    assert st.vertex_group_mass == "pin"
    cl.point_cache.frame_step = 50
    assert cl.point_cache.frame_step == 1  # PTCacheID.max_step of cloth
    raises(AttributeError, setattr, cl.point_cache, "is_baked", True)
    raises(TypeError, setattr, st, "bending_model", "BAD")


@test
def collision_settings_lifecycle():
    s = hcsmith.new_scene()
    ob = cube(s)
    assert ob.collision is None
    c1 = ob.modifiers.new("Collision", "COLLISION")
    assert ob.modifiers.new("Collision2", "COLLISION") is None  # eModifierTypeFlag_Single
    assert ob.collision is not None and ob.collision == c1.settings
    ob.collision.cloth_friction = 8.0
    ob.modifiers.remove(c1)
    assert ob.collision is not None and ob.collision.cloth_friction == 8.0  # Object.pd stays


@test
def cloth_frames_are_blender():
    """Expected values: blender -b 5.2 --threads 4 with the same scene (msd/tests probe)."""
    s, ob, cl, pl = cloth_scene()
    s.frame_set(1)
    assert z0(ob) == 1.0  # the start frame gives the input mesh
    for f in range(2, 6):
        s.frame_set(f)
    assert z0(ob) == 0.934876, z0(ob)
    s.frame_set(3)
    assert z0(ob) == 0.978981  # a cache frame
    s.frame_set(4)
    assert z0(ob) == 0.954639
    s.frame_set(9)
    assert z0(ob) == 0.934876, z0(ob)  # a frame jump after cache frames: the old frame 5 (READ_OLD)
    s.frame_set(10)
    assert z0(ob) == 0.93485, z0(ob)  # one step from frame 5 (the value of frame 6)
    s, ob, cl, pl = cloth_scene()
    s.frame_set(1)
    s.frame_set(9)
    assert z0(ob) == 0.871274, z0(ob)  # a frame jump from the start frame: one step with timescale 8
    s.frame_set(10)
    assert z0(ob) == 0.888665, z0(ob)
    s, ob, cl, pl = cloth_scene()
    pl.hide_set(True)  # a hidden collider still collides
    for f in range(1, 31):
        s.frame_set(f)
    assert z0(ob) == 0.934263, z0(ob)
    pl.collision.use = False
    s.frame_set(1)
    for f in range(2, 31):
        s.frame_set(f)
    assert z0(ob) == -2.074578, z0(ob)


@test
def cloth_steps_from_a_state_are_bit_equal():
    """The CLOTH row steps from the cached state (x, v) of the last frame (op cloth_mesh, data.state). The
    result must be bit-equal to the steps of one solver run (collider, self collision, pins)."""
    s, ob, cl, pl = cloth_scene()
    cl.collision_settings.use_self_collision = True
    g = ob.vertex_groups.new(name="pin")
    g.add([0, 1, 2], 1.0, "REPLACE")
    cl.settings.vertex_group_mass = "pin"
    sent = []
    op = s.op

    def spy(name, **kw):
        if name == "cloth_mesh":
            sent.append(kw["data"])
        return op(name, **kw)
    s.op = spy
    for f in range(1, 8):
        s.frame_set(f)
        got = [c for v in ob.to_mesh().vertices for c in v.co]  # one op call (one step) per frame
    s.op = op
    assert len(sent) == 6 and all("state" in d and d["timescales"] == [1.0] for d in sent[1:])
    d = {k: v for k, v in sent[-1].items() if k not in ("state", "timescales")}
    one = op("cloth_mesh", data=dict(d, steps=6))["result"]["positions"]
    assert got == one
    s, ob, cl, pl = cloth_scene()
    sent.clear()
    s.op = spy
    for f in range(1, 8):
        s.frame_set(f)
    got = [c for v in ob.to_mesh().vertices for c in v.co]
    s.op = op
    assert len(sent) == 1 and "state" not in sent[0] and sent[0]["timescales"] == [1.0] * 6  # lazy steps: one call
    d = {k: v for k, v in sent[0].items() if k != "timescales"}
    assert got == op("cloth_mesh", data=dict(d, steps=6))["result"]["positions"]


@test
def cloth_setting_change_after_start_raises():
    """Blender keeps the old cache frames after a setting change (PTCACHE_OUTDATED): not ported."""
    s, ob, cl, pl = cloth_scene()
    for f in range(1, 6):
        s.frame_set(f)
    assert z0(ob) == 0.934876
    cl.settings.mass = 1.0
    raises(NotImplementedError, ob.to_mesh)
    s.frame_set(6)
    raises(NotImplementedError, ob.to_mesh)
    for f in range(1, 6):
        s.frame_set(f)  # a new chain from frame_start
    assert z0(ob) != 0.934876
    ob.location.x = 0.5
    raises(NotImplementedError, ob.to_mesh)


@test
def cloth_and_collision_apply_at_start_frame():
    s, ob, cl, pl = cloth_scene()
    before = [tuple(v.co) for v in ob.data.vertices]
    ob.modifiers.new("Collision", "COLLISION")
    s.frame_set(1)
    assert hcsmith.ops.object.modifier_apply(modifier="Cloth", object=ob) == {"FINISHED"}
    assert hcsmith.ops.object.modifier_apply(modifier="Collision", object=ob) == {"FINISHED"}
    assert len(ob.modifiers) == 0 and [tuple(v.co) for v in ob.data.vertices] == before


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
