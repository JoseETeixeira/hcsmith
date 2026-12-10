"""EEVEE engine API in the bpy shape (lane M6-B).

- ``scene.eevee``: the ``SceneEEVEE`` values with the Blender 5.2 defaults (``EEVEE_DEFAULTS``). The engine
  ``BLENDER_EEVEE`` (hcsmith-render) reads ``taa_render_samples``, ``use_shadows`` and ``light_threshold``;
  the other values are kept and have no effect.
- ``scene.render.filter_size`` (1.5): the pixel filter width of the engine.
- ``scene.render.dither_intensity`` (1.0): the dither noise of an 8-bit write of a render (``Image.save_render``
  of "Render Result", ``render.render(write_still=True)``, animation frames), as in Blender.
- The view transform of ``scene.view_settings`` in ``Image.save_render`` and in the animation frames is common
  code (``image.py``, hcsmith-core ``engines::display_processor``); this lane registers the AgX and Filmic port.
"""

from . import Scene
from . import _render

# ``bpy.context.scene.eevee`` of ``blender -b --factory-startup`` 5.2.
EEVEE_DEFAULTS = {
    "taa_render_samples": 64, "taa_samples": 16, "use_shadows": True, "light_threshold": 0.01,
    "shadow_ray_count": 1, "shadow_step_count": 6, "use_raytracing": False, "use_taa_reprojection": True,
    "shadow_resolution_scale": 1.0, "use_volumetric_shadows": False, "volumetric_samples": 64,
    "clamp_surface_direct": 0.0, "clamp_surface_indirect": 10.0, "use_fast_gi": True,
    "fast_gi_method": "GLOBAL_ILLUMINATION",
}

Scene.eevee = property(lambda s: _render._Struct(s, "hcsmith_eevee", EEVEE_DEFAULTS))

_render.DEFAULTS["render"].setdefault("filter_size", 1.5)
_render.DEFAULTS["render"].setdefault("dither_intensity", 1.0)

_base_settings = _render._settings


def _settings(scene):
    """``_render._settings`` plus the EEVEE values and the pixel filter for the engine."""
    d = _base_settings(scene)
    ex = d.setdefault("extra", {})
    ex["eevee"] = scene.eevee.to_dict()
    ex["filter_size"] = float(scene.render.filter_size)
    return d


_render._settings = _settings
