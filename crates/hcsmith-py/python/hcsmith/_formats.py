"""OBJ, PLY and BVH motion import and export (the Blender bundled importers and exporters).

Lane M4-C owns this file, ``crates/hcsmith-formats`` and
``crates/hcsmith-py/src/native_formats.rs``. Register each format here with
``register_format(ext, importer=..., saver=...)``.

The readers and writers are ports of Blender 5.2 (``io/wavefront_obj``, ``io/ply`` and the
``io_anim_bvh`` add-on): the same options (names and defaults of ``bpy.ops.wm.obj_import``,
``bpy.ops.wm.obj_export``, ``bpy.ops.wm.ply_import``, ``bpy.ops.wm.ply_export``,
``bpy.ops.import_anim.bvh``, ``bpy.ops.export_anim.bvh``) and the same data order.
"""

import json as _json
import os as _os
import shutil as _shutil
import tempfile as _tempfile

import _hcsmith_native as _n

from . import Mesh, Object, Material, register_format, math as _math


def _link_new(scene, name, md):
    me = Mesh(md, scene)
    ob = scene.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob, me


def _apply_import_matrix(ob, trs, clamp_scale=None):
    """``BKE_object_apply_mat4(ob, mat, use_compat=True, use_parent=False)``: ``trs`` is the
    location, XYZ Euler rotation and scale of the native port (the Blender float values)."""
    loc, eul, scale = trs
    ob.rotation_mode = "XYZ"
    ob.location = loc
    ob.rotation_euler = eul
    if clamp_scale is not None:
        scale = (clamp_scale, clamp_scale, clamp_scale)
    ob.scale = scale


def _export_transform(ob):
    """The ``object_to_world`` source of an exported object (see ``export_matrix`` in
    native_formats.rs): Blender computes it from the location, rotation and scale."""
    if ob.parent is not None:
        m = ob.matrix_world
        return ("MATRIX", [float(m[r][c]) for r in range(4) for c in range(4)])
    mode = ob.rotation_mode
    if mode == "QUATERNION":
        rot = list(ob.rotation_quaternion)
    elif mode == "AXIS_ANGLE":
        rot = list(ob.rotation_axis_angle)
    else:
        rot = list(ob.rotation_euler)
    return (mode, [float(x) for x in list(ob.location) + rot + list(ob.scale)])


def _import_obj(scene, path, forward_axis="NEGATIVE_Z", up_axis="Y", global_scale=1.0, clamp_size=0.0,
                use_split_objects=True, use_split_groups=False, import_vertex_groups=False,
                validate_meshes=True, collection_separator="", **unused):
    """``bpy.ops.wm.obj_import``: one object for each OBJ object (or group), sorted by name,
    with the vertex, face and corner order of the Blender importer."""
    _check_unused("obj import", unused, ("filepath", "directory", "files", "filter_glob",
                                          "close_spline_loops", "mtl_name_collision_mode"))
    opt = {"forward_axis": forward_axis, "up_axis": up_axis, "global_scale": float(global_scale),
           "clamp_size": float(clamp_size), "use_split_objects": bool(use_split_objects),
           "use_split_groups": bool(use_split_groups), "import_vertex_groups": bool(import_vertex_groups),
           "validate_meshes": bool(validate_meshes), "collection_separator": collection_separator or ""}
    r = _n.obj_import(str(path), _json.dumps(opt))
    mats = {}
    for name, js in r["materials"]:
        i = scene._d.add_material(name)
        scene._d.set_material_json(i, js)
        mats[name] = Material(scene, i)
    obs = []
    for name, md, mat_names, clamp in r["objects"]:
        ob, me = _link_new(scene, name, md)
        for mn in mat_names:
            me.materials.append(mats[mn])
        _apply_import_matrix(ob, r["trs"], clamp)
        obs.append(ob)
    return obs


def _import_ply(scene, path, global_scale=1.0, use_scene_unit=False, forward_axis="Y", up_axis="Z",
                merge_verts=False, import_colors="SRGB", import_attributes=True, **unused):
    """``bpy.ops.wm.ply_import``: one object named after the file, with the vertex and face
    order of the file."""
    _check_unused("ply import", unused, ("filepath", "directory", "files", "filter_glob"))
    opt = {"forward_axis": forward_axis, "up_axis": up_axis, "global_scale": float(global_scale),
           "merge_verts": bool(merge_verts), "import_colors": import_colors,
           "import_attributes": bool(import_attributes)}
    r = _n.ply_import(str(path), _json.dumps(opt))
    ob, me = _link_new(scene, r["name"], r["mesh"])
    _apply_import_matrix(ob, r["trs"])
    return [ob]


def _export_objects(scene, objects, export_selected_objects):
    """The mesh objects of a Blender exporter, in the scene order: visible objects, and with
    ``export_selected_objects`` only the selected ones."""
    obs = list(scene.objects) if objects is None else list(objects)
    out = []
    for ob in obs:
        if ob.type != "MESH" or ob.data is None or ob.hide_get():
            continue
        if export_selected_objects and not ob.select_get():
            continue
        out.append(ob)
    return out


def _scene_materials(scene):
    out = []
    i = 0
    while True:
        try:
            js = scene._d.material_json(i)
        except Exception:  # noqa: BLE001
            break
        out.append((Material(scene, i).name, js))
        i += 1
    return out


def _save_obj(scene, path, objects=None, forward_axis="NEGATIVE_Z", up_axis="Y", global_scale=1.0,
              apply_modifiers=True, apply_transform=True, export_eval_mode="DAG_EVAL_VIEWPORT",
              export_selected_objects=False, export_uv=True, export_normals=True, export_colors=False,
              export_materials=True, export_pbr_extensions=False, path_mode="AUTO",
              export_triangulated_mesh=False, export_curves_as_nurbs=False, export_object_groups=False,
              export_material_groups=False, export_vertex_groups=False, export_smooth_groups=False,
              smooth_group_bitflags=False, export_animation=False, **unused):
    """``bpy.ops.wm.obj_export``: the same text as the Blender exporter (mesh objects)."""
    _check_unused("obj export", unused, ("filepath", "check_existing", "filter_glob", "collection",
                                          "start_frame", "end_frame"))
    if export_animation:
        raise NotImplementedError("obj export: export_animation is not supported")
    obs = _export_objects(scene, objects, export_selected_objects)
    items = []
    from . import _modstack
    with _modstack.applied(scene, obs if apply_modifiers else [], keep_armature=False):
        for ob in obs:
            me = ob.data
            items.append((ob.name, me.name, me._d, _export_transform(ob), list(me._d.materials())))
    opt = {"forward_axis": forward_axis, "up_axis": up_axis, "global_scale": float(global_scale),
           "apply_transform": bool(apply_transform), "export_uv": bool(export_uv),
           "export_normals": bool(export_normals), "export_colors": bool(export_colors),
           "export_materials": bool(export_materials), "export_pbr_extensions": bool(export_pbr_extensions),
           "path_mode": path_mode, "export_triangulated_mesh": bool(export_triangulated_mesh),
           "export_object_groups": bool(export_object_groups),
           "export_material_groups": bool(export_material_groups),
           "export_vertex_groups": bool(export_vertex_groups), "export_smooth_groups": bool(export_smooth_groups),
           "smooth_group_bitflags": bool(smooth_group_bitflags)}
    return _n.obj_export(str(path), items, _scene_materials(scene), _json.dumps(opt))


def _save_ply(scene, path, objects=None, forward_axis="Y", up_axis="Z", global_scale=1.0,
              apply_modifiers=True, export_selected_objects=False, export_uv=True, export_normals=False,
              export_colors="SRGB", export_attributes=True, export_triangulated_mesh=False,
              ascii_format=False, **unused):
    """``bpy.ops.wm.ply_export``: the same bytes as the Blender exporter (mesh objects)."""
    _check_unused("ply export", unused, ("filepath", "check_existing", "filter_glob", "collection"))
    obs = _export_objects(scene, objects, export_selected_objects)
    from . import _modstack
    with _modstack.applied(scene, obs if apply_modifiers else [], keep_armature=False):
        items = [(ob.data._d, _export_transform(ob)) for ob in obs]
    opt = {"forward_axis": forward_axis, "up_axis": up_axis, "global_scale": float(global_scale),
           "export_uv": bool(export_uv), "export_normals": bool(export_normals),
           "export_colors": export_colors, "export_attributes": bool(export_attributes),
           "export_triangulated_mesh": bool(export_triangulated_mesh), "ascii_format": bool(ascii_format)}
    return _n.ply_export(str(path), items, _json.dumps(opt))


def _import_bvh(scene, path, target="ARMATURE", global_scale=1.0, frame_start=1, use_fps_scale=False,
                update_scene_fps=False, update_scene_duration=False, use_cyclic=False, rotate_mode="NATIVE",
                axis_forward="-Z", axis_up="Y", **unused):
    """``bpy.ops.import_anim.bvh``: target ARMATURE gives an armature node with one joint node for
    each bone (Blender bone orientation) and a glTF animation; target OBJECT gives the empties.
    The armature node is the only new selected object (like Blender)."""
    _check_unused("bvh import", unused, ("filepath", "filter_glob"))
    opt = {"target": target, "global_scale": float(global_scale), "frame_start": int(frame_start),
           "use_fps_scale": bool(use_fps_scale), "update_scene_fps": bool(update_scene_fps),
           "update_scene_duration": bool(update_scene_duration), "use_cyclic": bool(use_cyclic),
           "rotate_mode": rotate_mode, "axis_forward": axis_forward, "axis_up": axis_up}
    tmp = _tempfile.mkdtemp(prefix="hcsmith_bvh_")
    try:
        glb = _os.path.join(tmp, "bvh.glb")
        r = _n.bvh_import(str(path), _json.dumps(opt), glb)
        obs = scene.import_file(glb)
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)
    if r["armature"] is not None:
        obs = [obs[r["armature"]]]
        scene._selected = {ob._uid for ob in obs}
    return obs


def _save_bvh(scene, path, objects=None, global_scale=1.0, frame_start=0, frame_end=0, rotate_mode="NATIVE",
              root_transform_only=False, sort_children_by_names=False, **unused):
    """``bpy.ops.export_anim.bvh`` of an armature node (``objects[0]``, else the first node of a
    BVH import). Like Blender, the file has armature space (no axis conversion). Frames 0 and 0
    mean the scene range of the import (the Blender default scene: 1 to 250)."""
    _check_unused("bvh export", unused, ("filepath", "check_existing", "filter_glob", "axis_forward", "axis_up"))
    if objects:
        arm = list(objects)[0]
    else:
        arm = next((ob for ob in scene.objects if "hcsmith_armature" in (ob.extras or {})), None)
        if arm is None:
            raise ValueError("bvh export: no armature (give objects=[armature node])")
    tmp = _tempfile.mkdtemp(prefix="hcsmith_bvh_")
    try:
        glb = _os.path.join(tmp, "scene.glb")
        scene.save(glb)
        index = list(scene._d.node_uids()).index(arm._uid)
        opt = {"global_scale": float(global_scale), "frame_start": int(frame_start), "frame_end": int(frame_end),
               "rotate_mode": rotate_mode, "root_transform_only": bool(root_transform_only),
               "sort_children_by_names": bool(sort_children_by_names)}
        return _n.bvh_export(glb, index, str(path), _json.dumps(opt))
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)


def _check_unused(what, unused, ignored):
    bad = sorted(k for k in unused if k not in ignored)
    if bad:
        raise TypeError("%s: unknown options %s" % (what, bad))


register_format(".obj", importer=_import_obj, saver=_save_obj, doc="Wavefront OBJ (Blender 5.2 importer and exporter port)")
register_format(".ply", importer=_import_ply, saver=_save_ply, doc="Stanford PLY (Blender 5.2 importer and exporter port)")
register_format(".bvh", importer=_import_bvh, saver=_save_bvh, doc="BVH motion (Blender 5.2 io_anim_bvh port)")
