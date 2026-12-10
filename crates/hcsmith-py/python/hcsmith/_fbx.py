"""FBX import and export (``bpy.ops.import_scene.fbx`` / ``bpy.ops.export_scene.fbx``).

Lane M4-B owns this file, ``crates/hcsmith-fbx`` and ``crates/hcsmith-py/src/native_fbx.rs``.
The reader and the writer are a port of the Blender 5.2 ``io_scene_fbx`` add-on: the same
option names and defaults, the same data. Armatures use the hcsmith model (``hcsmith_armature``
on the armature node, ``hcsmith_bone`` on each joint node); actions are glTF animations.
"""

import json as _json
import os as _os
import shutil as _shutil
import tempfile as _tempfile

import _hcsmith_native as _n

from . import register_format

_IMPORT_DEFAULTS = {
    "use_manual_orientation": False, "global_scale": 1.0, "bake_space_transform": False,
    "use_custom_normals": True, "colors_type": "SRGB", "use_image_search": True,
    "use_alpha_decals": False, "decal_offset": 0.0, "use_anim": True, "anim_offset": 1.0,
    "use_subsurf": False, "use_custom_props": True, "use_custom_props_enum_as_string": True,
    "ignore_leaf_bones": False, "force_connect_children": False, "automatic_bone_orientation": False,
    "primary_bone_axis": "Y", "secondary_bone_axis": "X", "use_prepost_rot": True,
    "axis_forward": "-Z", "axis_up": "Y", "mtl_name_collision_mode": "MAKE_UNIQUE",
}

_EXPORT_DEFAULTS = {
    "use_selection": False, "use_visible": False, "use_active_collection": False, "collection": "",
    "global_scale": 1.0, "apply_unit_scale": True, "apply_scale_options": "FBX_SCALE_NONE",
    "use_space_transform": True, "bake_space_transform": False,
    "object_types": ["EMPTY", "CAMERA", "LIGHT", "ARMATURE", "MESH", "OTHER"],
    "use_mesh_modifiers": True, "use_mesh_modifiers_render": True, "mesh_smooth_type": "OFF",
    "colors_type": "SRGB", "prioritize_active_color": False, "use_subsurf": False,
    "use_mesh_edges": False, "use_tspace": False, "use_triangles": False, "use_custom_props": False,
    "add_leaf_bones": True, "primary_bone_axis": "Y", "secondary_bone_axis": "X",
    "use_armature_deform_only": False, "armature_nodetype": "NULL", "bake_anim": True,
    "bake_anim_use_all_bones": True, "bake_anim_use_nla_strips": True, "bake_anim_use_all_actions": True,
    "bake_anim_force_startend_keying": True, "bake_anim_step": 1.0, "bake_anim_simplify_factor": 1.0,
    "path_mode": "AUTO", "embed_textures": False, "batch_mode": "OFF", "use_batch_own_dir": True,
    "use_metadata": True, "axis_forward": "-Z", "axis_up": "Y",
}

_IGNORED = ("filepath", "directory", "files", "filter_glob", "check_existing", "ui_tab")


def _options(what, defaults, given):
    bad = sorted(k for k in given if k not in defaults and k not in _IGNORED)
    if bad:
        raise TypeError("%s: unknown options %s" % (what, bad))
    out = {}
    for k, v in given.items():
        if k in _IGNORED:
            continue
        if isinstance(v, (set, frozenset, tuple)):
            v = sorted(v)
        out[k] = v
    return out


def _import_fbx(scene, path, **options):
    """``bpy.ops.import_scene.fbx``: meshes, materials, textures, empties, armatures (one joint
    node for each bone), skin weights, shape keys (morph targets) and actions (glTF animations).
    Returns the new objects (all selected, like Blender)."""
    opt = _options("fbx import", _IMPORT_DEFAULTS, options)
    tmp = _tempfile.mkdtemp(prefix="hcsmith_fbx_")
    try:
        glb = _os.path.join(tmp, "fbx.glb")
        warnings = _n.fbx_import(str(path), _json.dumps(opt), glb)
        obs = scene.import_file(glb)
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)
    scene._fbx_warnings = list(warnings)
    return obs


def _save_fbx(scene, path, objects=None, **options):
    """``bpy.ops.export_scene.fbx`` (binary FBX 7400) of the scene: meshes, materials, textures,
    armatures, skin weights, shape keys and baked animations (one stack for each object and
    action). ``objects``: only these objects. Returns the warnings."""
    opt = _options("fbx export", _EXPORT_DEFAULTS, options)
    tmp = _tempfile.mkdtemp(prefix="hcsmith_fbx_")
    try:
        glb = _os.path.join(tmp, "scene.glb")
        from . import _modstack
        if opt.get("use_mesh_modifiers", True):
            with _modstack.applied(scene, objects, keep_armature=True):
                scene.save(glb, objects=objects)
        else:
            scene.save(glb, objects=objects)
        return _n.fbx_export(glb, str(path), _json.dumps(opt))
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)


register_format(".fbx", importer=_import_fbx, saver=_save_fbx,
                doc="Autodesk FBX binary (Blender 5.2 io_scene_fbx port)")
