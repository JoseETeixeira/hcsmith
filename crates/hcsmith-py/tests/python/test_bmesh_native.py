"""Tests of the native element handles and the packed op transport of ``hcsmith.mesh``.
Run: hcsmith py test_bmesh_native.py -- TMPDIR

Only the standard library and hcsmith are used. The expected values are those of the Python element
classes before the native handles and the Blender 5.2 bmesh rules (bmo_triangulate face_map,
BM_mesh_normals_update, the unique check of BPy_BMElem_PySeq_As_Array).
"""
import copy
import gc
import json
import math
import os
import sys
import weakref

import hcsmith
import hcsmith.mesh as bmesh
from hcsmith import _bmesh

TESTS = []
TMP = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "."


def test(fn):
    TESTS.append(fn)
    return fn


def grid(scene, n, quads=True, z=None, name="g"):
    """A grid of n * n quads (or 2 * n * n triangles) on the XY plane; ``z(x, y)`` moves the vertices."""
    me = scene.meshes.new(name)
    verts = [(x * 0.1, y * 0.1, z(x, y) if z else 0.0) for y in range(n + 1) for x in range(n + 1)]
    w = n + 1
    if quads:
        faces = [(y * w + x, y * w + x + 1, (y + 1) * w + x + 1, (y + 1) * w + x) for y in range(n) for x in range(n)]
    else:
        faces = [(y * w + x, y * w + x + 1, (y + 1) * w + x + 1) for y in range(n) for x in range(n)]
        faces += [(y * w + x, (y + 1) * w + x + 1, (y + 1) * w + x) for y in range(n) for x in range(n)]
    me.from_pydata(verts, [], faces)
    return me


def edit_of(me):
    bm = bmesh.Edit()
    bm.from_mesh(me)
    return bm


@test
def handle_api_is_that_of_the_python_classes():
    scene = hcsmith.new_scene()
    bm = edit_of(grid(scene, 2))
    v = bm.verts[4]
    assert v == bm.verts[4] and not (v != bm.verts[4]) and v != bm.verts[3]
    assert hash(v) == hash(bm.verts[4]) and v != 4 and bm.edges[4] != v
    assert repr(v) == "<EditVert(slot=4, index=4)>", repr(v)
    assert copy.copy(v) is v
    assert isinstance(v, _bmesh.EditVert) and isinstance(v, _bmesh._EditElem) and v._bm is bm and v._s == 4
    assert (len(v.link_edges), len(v.link_faces), len(v.link_loops)) == (4, 4, 4)
    assert (v.is_wire, v.is_manifold, v.is_boundary) == (False, True, False)
    v.co = (1, 2, 3)
    assert tuple(v.co) == (1.0, 2.0, 3.0)
    v.co.x = 5
    assert tuple(v.co) == (5.0, 2.0, 3.0)
    try:
        v.co = (1,)
        raise AssertionError("short co accepted")
    except ValueError as ex:
        assert str(ex) == "expected a sequence of length 3 (got 1)", ex
    e = v.link_edges[0]
    a, b = e.verts
    assert e.other_vert(a) == b and e.other_vert(b) == a and e.other_vert(bm.verts[0]) is None
    f = bm.faces[0]
    assert [x.index for x in f.verts] == [0, 1, 4, 3] and len(f.edges) == 4 and len(f.loops) == 4
    f.material_index = 2.0
    f.smooth = 1
    assert f.material_index == 2 and f.smooth is True
    lp = f.loops[0]
    assert lp.vert == f.verts[0] and lp.face == f and lp.link_loop_next.link_loop_prev == lp and lp.edge in f.edges
    v.select = True
    v.select_set(False)
    v.tag = 1
    v.index = 7.0
    assert (v.select, v.tag, v.index) == (False, True, 7)
    d = {x: i for i, x in enumerate(bm.verts)}
    assert d[bm.verts[2]] == 2 and len(d) == 9
    assert [type(x).__name__ for x in bm.edges[:2]] == ["EditEdge", "EditEdge"]
    try:
        v < v  # noqa: B015
        raise AssertionError("ordering accepted")
    except TypeError:
        pass

    class MyVert(_bmesh.EditVert):
        pass

    assert MyVert(bm, 4) != v and MyVert(bm, 4)._s == 4
    fs = list(bm.faces)
    bm.faces.remove(fs[0])
    assert not fs[0].is_valid and fs[1].is_valid
    bm.free()
    try:
        v.co
        raise AssertionError("freed vertex readable")
    except ReferenceError:
        pass


@test
def loop_uv_layer_item():
    scene = hcsmith.new_scene()
    me = grid(scene, 1)
    me.uv_layers.new(name="UVMap")
    bm = edit_of(me)
    uv = bm.loops.layers.uv["UVMap"]
    lp = bm.faces[0].loops[1]
    lp[uv].uv = (0.25, 0.75)
    assert tuple(lp[uv].uv) == (0.25, 0.75), tuple(lp[uv].uv)
    assert tuple(bm.faces[0].loops[1][uv].uv) == (0.25, 0.75)


@test
def handles_of_an_edit_are_not_gc_tracked_and_make_no_leak():
    scene = hcsmith.new_scene()
    me = grid(scene, 3)
    bm = edit_of(me)
    assert not any(gc.is_tracked(x) for x in bm.verts[:])
    assert not any(gc.is_tracked(x) for x in bm.faces[0].verts)
    assert not any(gc.is_tracked(x) for x in [bm.verts[0], next(iter(bm.edges)), bm.faces[0].loops[0].vert])
    try:
        bm.sel = [bm.verts[0]]
        raise AssertionError("Edit has a __dict__")
    except AttributeError:
        pass

    class MyEdit(bmesh.Edit):
        pass

    sub = MyEdit()
    sub.from_mesh(me)
    sub.keep = list(sub.verts) + [sub.faces[0]]
    assert all(gc.is_tracked(x) for x in sub.keep)
    assert sub in gc.get_referents(sub.keep[0])
    ref = weakref.ref(sub)
    del sub
    gc.collect()
    assert ref() is None, "the cycle Edit -> handle -> Edit was not collected"


@test
def triangulate_gives_packed_lists_and_maps():
    scene = hcsmith.new_scene()
    bm = edit_of(grid(scene, 3))
    quads = bm.faces[:]
    r = bmesh.ops.triangulate(bm, faces=quads)
    assert sorted(r) == ["edges", "face_map", "face_map_double", "faces"], sorted(r)
    assert len(r["faces"]) == 18 and len(r["edges"]) == 9 and r["face_map_double"] == {}
    assert all(type(f) is _bmesh.EditFace for f in r["faces"]) and all(type(e) is _bmesh.EditEdge for e in r["edges"])
    fm = r["face_map"]
    assert len(fm) == 18 and set(fm.values()) == set(quads)
    for q in quads:
        assert fm[q] == q
    assert all(len(f.verts) == 3 for f in bm.faces) and len(bm.faces) == 18
    try:
        bmesh.ops.triangulate(bm, faces=[bm.faces[0], bm.faces[0]])
        raise AssertionError("double accepted")
    except ValueError as ex:
        assert str(ex) == "faces: found the same (BMFace) used multiple times", ex
    # A handle of a slot far beyond the pool: the op raises like Blender for a removed element.
    try:
        bmesh.ops.triangulate(bm, faces=[_bmesh.EditFace(bm, 4_000_000_000), bm.faces[0]])
        raise AssertionError("dead slot accepted")
    except ReferenceError as ex:
        assert str(ex) == "BMesh data of type BMFace has been removed", ex


@test
def element_sequences_geom_and_utils():
    scene = hcsmith.new_scene()
    me = grid(scene, 2)
    me.attributes.new("w", "FLOAT", "CORNER")
    bm = edit_of(me)
    before = [tuple(f.normal) for f in bm.faces]
    assert bmesh.ops.reverse_faces(bm, faces=bm.faces) is None
    assert [tuple(f.normal) for f in bm.faces] == [(-x, -y, -z) for x, y, z in before]
    bmesh.ops.delete(bm, geom=bm.faces[:2], context="FACES")
    # DEL_FACES also removes the vertices and edges that no other face uses.
    assert (len(bm.verts), len(bm.edges), len(bm.faces)) == (6, 7, 2), (len(bm.verts), len(bm.edges), len(bm.faces))
    lp = bm.faces[0].loops[2]
    lp["w"] = 1.5
    assert bm.faces[0].loops[2]["w"] == 1.5
    f = bm.faces[0]
    a, c = f.verts[0], f.verts[2]
    nf, nl = bmesh.utils.face_split(f, a, c)
    assert type(nf) is _bmesh.EditFace and type(nl) is _bmesh.EditLoop and not gc.is_tracked(nf)
    assert len(bm.faces) == 3 and len(f.verts) == 3 and len(nf.verts) == 3
    n_v = len(bm.verts)
    ne, nv = bmesh.utils.edge_split(bm.edges[0], bm.edges[0].verts[0], 0.5)
    assert type(ne) is _bmesh.EditEdge and type(nv) is _bmesh.EditVert and len(bm.verts) == n_v + 1


@test
def ops_without_result_return_none():
    scene = hcsmith.new_scene()
    bm = edit_of(grid(scene, 2))
    assert bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, 1.0)) is None
    assert tuple(bm.verts[0].co) == (0.0, 0.0, 1.0)
    assert bmesh.ops.rotate(bm, verts=bm.verts[:], cent=(0.0, 0.0, 0.0), matrix=hcsmith.math.Matrix.Rotation(math.pi, 3, "Z")) is None
    co = tuple(bm.verts[8].co)
    assert abs(co[0] + 0.2) < 1e-6 and abs(co[1] + 0.2) < 1e-6 and co[2] == 1.0, co
    assert bmesh.ops.scale(bm, verts=bm.verts[:], vec=(2.0, 2.0, 2.0)) is None
    assert bm.verts[0].co[2] == 2.0
    assert bm.select_mode == {"VERT"}
    bm.select_mode = {"FACE"}
    assert bm.select_mode == {"FACE"}


@test
def pointmerge_vert_target_single_and_list():
    scene = hcsmith.new_scene()
    me = grid(scene, 2)
    counts = []
    for packed in (False, True):
        bm = edit_of(me)
        a, b = bm.verts[0], bm.verts[1]
        bmesh.ops.pointmerge(bm, verts=[a, b], merge_co=(0.0, 0.0, 0.0), vert_target=[b] if packed else b)
        counts.append((len(bm.verts), len(bm.edges), len(bm.faces), b.is_valid, tuple(b.co)))
    assert counts[0] == counts[1] and counts[0][0] == 8 and counts[0][3], counts


@test
def find_doubles_and_weld_verts():
    scene = hcsmith.new_scene()
    me = grid(scene, 4)
    bm = edit_of(me)
    n_v, n_f = len(bm.verts), len(bm.faces)
    bm.from_mesh(me)
    assert len(bm.verts) == 2 * n_v
    r = bmesh.ops.find_doubles(bm, verts=bm.verts[:], dist=0.0001)
    tm = r["targetmap"]
    assert len(tm) == n_v and all(type(k) is _bmesh.EditVert and type(v) is _bmesh.EditVert for k, v in tm.items())
    bmesh.ops.weld_verts(bm, targetmap=tm)
    # The welded copies of the faces are doubles of the first faces; the weld removes them.
    assert (len(bm.verts), len(bm.edges), len(bm.faces)) == (n_v, 40, n_f)
    bm2 = edit_of(me)
    bm2.from_mesh(me)
    bmesh.ops.remove_doubles(bm2, verts=bm2.verts, dist=0.0001)
    assert (len(bm2.verts), len(bm2.edges), len(bm2.faces)) == (n_v, 40, n_f)


def vert_normal(v):
    """``bm_vert_calc_normals_impl``: the face normals of the vertex, weighted by the loop angle."""
    acc = [0.0, 0.0, 0.0]
    for lp in v.link_loops:
        p, c, q = lp.link_loop_prev.vert.co, v.co, lp.link_loop_next.vert.co
        d1 = [p[i] - c[i] for i in range(3)]
        d2 = [q[i] - c[i] for i in range(3)]
        n1 = math.sqrt(sum(x * x for x in d1))
        n2 = math.sqrt(sum(x * x for x in d2))
        cosa = max(-1.0, min(1.0, sum(d1[i] * d2[i] for i in range(3)) / (n1 * n2)))
        w = math.acos(cosa)
        fno = lp.face.normal
        for i in range(3):
            acc[i] += fno[i] * w
    n = math.sqrt(sum(x * x for x in acc))
    return [x / n for x in acc]


@test
def threaded_normals_update_equals_the_serial_values():
    scene = hcsmith.new_scene()
    n = 240  # 57,600 faces and 58,081 vertices: above the serial limit of 50,000 items
    bm = edit_of(grid(scene, n, z=lambda x, y: 0.05 * math.sin(x * 0.7) * math.cos(y * 0.3)))
    bm.normal_update()
    faces = bm.faces[:]
    threaded = [tuple(f.normal) for f in faces]
    for f in faces:
        f.normal_update()
    assert threaded == [tuple(f.normal) for f in faces]
    # The vertices at each chunk border of 2 to 8 threads, and each 50th vertex (a wrong chunk order
    # of the threads moves the normals by more than 1e-3 on this surface).
    verts = bm.verts[:]
    n_v = len(verts)
    pick = set(range(0, n_v, 50)) | {n_v - 1}
    for t in range(2, 9):
        c = -(-n_v // t)
        pick |= {i for k in range(1, t) for i in (k * c - 1, k * c) if i < n_v}
    for v in (verts[i] for i in sorted(pick)):
        got, want = tuple(v.normal), vert_normal(v)
        assert all(abs(got[i] - want[i]) < 1e-5 for i in range(3)), (v.index, got, want)


@test
def to_mesh_keeps_the_name_and_the_materials():
    scene = hcsmith.new_scene()
    me = grid(scene, 2, name="keep")
    mat = scene.materials.new("m0")
    me.materials.append(mat)
    bm = edit_of(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces[0].material_index = 0
    bm.to_mesh(me)
    assert me.name == "keep" and len(me.materials) == 1 and me.materials[0].name == "m0"
    assert len(me.polygons) == 8 and len(me.vertices) == 9


@test
def object_remove_keeps_changes_of_a_shared_mesh():
    scene = hcsmith.new_scene()
    me = grid(scene, 1, name="shared")
    ob1, ob2 = scene.objects.new("a", me), scene.objects.new("b", me)
    scene.collection.objects.link(ob1)
    scene.collection.objects.link(ob2)
    bm = edit_of(me)
    bm.verts[0].co = (0.0, 0.0, 3.0)
    bm.to_mesh(me)
    scene.objects.remove(ob2)
    path = os.path.join(TMP, "test_bmesh_native_shared.glb")
    scene.save(path)
    back = hcsmith.load(path)
    os.remove(path)
    zs = sorted(v.co[2] for ob in back.objects if ob.type == "MESH" for v in ob.data.vertices)
    assert zs == [0.0, 0.0, 0.0, 3.0], zs


@test
def object_remove_keeps_changes_of_other_meshes():
    scene = hcsmith.new_scene()
    me1, me2 = grid(scene, 1, name="a"), grid(scene, 1, name="b")
    ob1, ob2 = scene.objects.new("a", me1), scene.objects.new("b", me2)
    scene.collection.objects.link(ob1)
    scene.collection.objects.link(ob2)
    bm = edit_of(me1)
    bm.verts[0].co = (0.0, 0.0, 2.0)
    bm.to_mesh(me1)
    scene.objects.remove(ob2)
    assert tuple(me1.vertices[0].co) == (0.0, 0.0, 2.0)
    path = os.path.join(TMP, "test_bmesh_native_remove.glb")
    scene.save(path)
    back = hcsmith.load(path)
    zs = sorted(v.co[2] for ob in back.objects if ob.type == "MESH" for v in ob.data.vertices)
    os.remove(path)
    assert len(zs) == 4 and max(zs) == 2.0, zs


@test
def select_mode_keeps_no_caller_object():
    # A str subclass of the caller can refer to a vertex handle: the Edit must not keep it, else the
    # cycle Edit -> mode -> handle (not tracked) -> Edit keeps the Edit after gc.collect().
    class Mode(str):
        pass

    bm = bmesh.Edit()
    m = Mode("VERT")
    m.v = bm.verts.new((1.0, 0.0, 0.0))
    bm.select_mode = {m, "FACE"}
    assert bm.select_mode == {"VERT", "FACE"} and all(type(x) is str for x in bm.select_mode)
    assert all(type(x) is str for x in bm.copy().select_mode)
    ref = weakref.ref(bm)
    del bm, m
    gc.collect()
    assert ref() is None, "the Edit was not collected"
    try:
        bmesh.Edit().select_mode = {"VERT", "EDGES"}
        raise AssertionError("bad mode accepted")
    except ValueError:
        pass


@test
def raw_find_doubles_result_goes_into_weld_verts():
    # The raw JSON of find_doubles (packed target map) goes into the raw weld_verts as it is, as before
    # the packed transport: two vertices at one point give one vertex.
    bm = bmesh.Edit()
    bm.verts.new((0.0, 0.0, 0.0))
    bm.verts.new((0.0, 0.0, 0.0))
    raw = json.loads(bm._d.bmesh_op("find_doubles", json.dumps({"verts": [{"v": 0}, {"v": 1}], "dist": 0.001})))
    assert raw["targetmap"]["__slotmap__"] == ["v", "v"], raw
    bm._d.bmesh_op("weld_verts", json.dumps({"targetmap": raw["targetmap"]}))
    bm._touch()
    assert len(bm.verts) == 1, len(bm.verts)
    # The Python dict form of the op wrapper still works.
    bm.verts.new((0.0, 0.0, 0.0))
    bmesh.ops.weld_verts(bm, targetmap=bmesh.ops.find_doubles(bm, dist=0.001)["targetmap"])
    assert len(bm.verts) == 1, len(bm.verts)


@test
def iterator_skips_removed_elements():
    scene = hcsmith.new_scene()
    bm = edit_of(grid(scene, 2))
    it = iter(bm.verts)
    bm.verts.remove(bm.verts[0])
    got = list(it)
    assert len(got) == 8 and all(v.is_valid for v in got) and [v._s for v in got] == list(range(1, 9))
    # A removal after the first advance: the iterator skips the removed vertex too.
    it = iter(bm.verts)
    first = next(it)
    bm.verts.remove(bm.verts[3])
    rest = list(it)
    assert first._s == 1 and len(rest) == 6 and all(v.is_valid for v in rest), [v._s for v in rest]
    # A vertex that is new before the first advance is in the iteration (the slots are read then).
    it = iter(bm.verts)
    bm.verts.new((5.0, 0.0, 0.0))
    assert len(list(it)) == 8
    # A new vertex in the slot of a vertex that the loop removed is visited (like BM_ITER_MESH).
    seen = []
    for v in bm.verts:
        seen.append(tuple(v.co))
        if len(seen) == 1:
            bm.verts.remove(bm.verts[2])
            bm.verts.new((7.0, 0.0, 0.0))
    assert len(seen) == 8 and (7.0, 0.0, 0.0) in seen, seen


@test
def stale_handle_after_slot_reuse_raises():
    def removed(f):
        try:
            f()
        except ReferenceError as ex:
            assert str(ex) == "BMesh data of type BMVert has been removed", ex
            return True
        return False

    bm = bmesh.Edit()
    a = bm.verts.new((1.0, 0.0, 0.0))
    bm.verts.new((9.0, 0.0, 0.0))
    s = a._s
    bm.verts.remove(a)
    b = bm.verts.new((2.0, 0.0, 0.0))
    # The new vertex takes the slot of the removed vertex (LIFO), but the old handle stays removed.
    assert b._s == s and tuple(b.co) == (2.0, 0.0, 0.0)
    assert not a.is_valid and a != b and b.is_valid
    assert removed(lambda: a.co) and removed(lambda: a._s) and removed(lambda: a.index)
    assert repr(a) == "<EditVert(slot=%d, dead)>" % s, repr(a)
    assert removed(lambda: setattr(a, "co", (0, 0, 0))) and tuple(b.co) == (2.0, 0.0, 0.0)
    assert removed(lambda: bm.verts.remove(a)) and len(bm.verts) == 2
    assert removed(lambda: bmesh.ops.delete(bm, geom=[a], context="VERTS")) and len(bm.verts) == 2
    assert removed(lambda: bmesh.ops.translate(bm, verts=[a, b], vec=(1, 0, 0)))
    # A handle that Python makes for a slot gets the element that is in the slot now.
    c = _bmesh.EditVert(bm, s)
    assert c == b and c.is_valid and tuple(c.co) == (2.0, 0.0, 0.0)
    # free(), clear() and a slot of a removed chunk: the old handles do not refer to the new elements.
    bm.free()
    bm.verts.new((3.0, 0.0, 0.0))
    assert not b.is_valid and removed(lambda: b.co) and bm.verts[0].is_valid
    d = bm.verts[0]
    bm.clear()
    bm.verts.new((4.0, 0.0, 0.0))
    assert not d.is_valid and removed(lambda: d.co)
    bm = bmesh.Edit()
    vs = [bm.verts.new((float(i), 0.0, 0.0)) for i in range(1000)]
    last, s_last = vs[-1], vs[-1]._s
    for v in vs:
        bm.verts.remove(v)
    vs = [bm.verts.new((float(-i), 0.0, 0.0)) for i in range(1000)]
    assert vs[-1]._s == s_last and not last.is_valid and removed(lambda: last.co)
    # Edit._d is set one time: a new BMeshData has stamps that old handles can match.
    for change in (lambda: setattr(bm, "_d", type(bm._d)()), lambda: delattr(bm, "_d")):
        try:
            change()
            raise AssertionError("Edit._d changed")
        except AttributeError:
            pass
    # An iterator raises when the mesh is replaced (free, clear, a modifier op).
    it = iter(bm.verts)
    next(it)
    bm2 = bm.copy()
    bm.clear()
    bm.verts.new((9.0, 0.0, 0.0))
    try:
        next(it)
        raise AssertionError("iterator went on after clear")
    except ReferenceError as e:
        assert "BMesh has been removed" in str(e), e
    # A finished iterator stays finished after the mesh is replaced.
    it = iter(bm.verts)
    list(it)
    bm.clear()
    assert next(it, None) is None
    bm = bm2
    # No copy.copy or pickle of an Edit: a shared mesh would be emptied by free() of the copy.
    for f in (copy.copy, copy.deepcopy):
        try:
            f(bm)
            raise AssertionError("copy of an Edit")
        except TypeError:
            pass

    class Delegate(bmesh.Edit):
        def __getattr__(self, name):
            return getattr(bm, name)

    dl = Delegate()
    assert dl._d is not bm._d and len(dl.verts) == 0
    # other_vert reads the slot of a duck-typed vertex before the edge: an `_s` that removes the
    # edge gives the error, not a handle.
    eb = bmesh.Edit()
    ed = eb.edges.new((eb.verts.new((0.0, 0.0, 0.0)), eb.verts.new((1.0, 0.0, 0.0))))
    s0 = ed.verts[0]._s

    class Duck:
        @property
        def _s(self):
            eb.edges.remove(ed)
            return s0

    try:
        ed.other_vert(Duck())
        raise AssertionError("other_vert of a removed edge")
    except ReferenceError as e:
        assert "BMEdge" in str(e), e
    cp = bm.copy()
    assert cp.verts[0].is_valid and len(cp.verts) == len(bm.verts)
    # A second __init__ empties the mesh in place.
    v = cp.verts[0]
    cp.__init__()
    assert len(cp.verts) == 0 and not v.is_valid
    # A value whose __bool__ removes the vertex and makes a new one in its slot: no write to the new vertex.
    w = bm.verts[0]

    class Sneaky:
        def __bool__(self):
            bm.verts.remove(w)
            bm.verts.new((8.0, 0.0, 0.0))
            return True

    assert removed(lambda: setattr(w, "select", Sneaky())) and not bm.verts[0].select
    # A modifier op that replaces the mesh (BMesh::replace_topo): the old handles are removed, also
    # when the new mesh has an element in their slot.
    scene = hcsmith.new_scene()
    bm = edit_of(grid(scene, 2))
    v, f = bm.verts[0], bm.faces[0]
    _bmesh._native_op("_mod_subsurf")(bm, levels=1)
    assert len(bm.faces) == 16 and bm.verts[0]._s == 0 and bm.verts[0].is_valid
    assert not v.is_valid and not f.is_valid and removed(lambda: v.co)
    # loop[uv] keeps the loop handle: after the removal of the face it raises, also when a new face
    # takes the loop slots.
    me = grid(scene, 1, name="uv")
    me.uv_layers.new(name="UVMap")
    bm = edit_of(me)
    uv = bm.loops.layers.uv["UVMap"]
    luv = bm.faces[0].loops[0][uv]
    vs = list(bm.verts)
    bm.faces.remove(bm.faces[0])
    bm.faces.new(vs)
    try:
        luv.uv = (1.0, 1.0)
        raise AssertionError("stale loop uv accepted")
    except ReferenceError as ex:
        assert str(ex) == "BMesh data of type BMLoop has been removed", ex
    assert tuple(bm.faces[0].loops[0][uv].uv) != (1.0, 1.0)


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
