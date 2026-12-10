"""MODSTACK lane MS-C: the modifier types SOLIDIFY, SMOOTH, WEIGHTED_NORMAL, WIREFRAME and WELD.

The code is an exact port of Blender 5.2 (``hcsmith_core::modstack``, one Rust file for each type).
This file gives the RNA values of the modifier and ``totcol`` (the number of material slots of the
object) to ``MeshData.modifier_eval``. The stack (``_modstack.TYPES_EVAL``) uses ``EVAL``;
``modifier_apply`` uses ``IS_DISABLED`` (Blender ``ModifierTypeInfo.is_disabled``).
"""

import json as _json

from ._modstack_defaults import TYPES as _TYPES

MSC_TYPES = ("SOLIDIFY", "SMOOTH", "WEIGHTED_NORMAL", "WIREFRAME", "WELD")


def _args(ob, mod, t):
    a = {}
    for k, p in _TYPES[t]["props"].items():
        if p["type"] == "POINTER":
            continue
        v = getattr(mod, k)
        a[k] = sorted(v) if isinstance(v, set) else v
    a["totcol"] = len(ob.material_slots)
    return a


def _make(t):
    def f(ob, me, mod):
        me._d.modifier_eval(t, _json.dumps(_args(ob, mod, t)))
        return me
    f.__name__ = "_eval_" + t.lower()
    return f


def _smooth_is_disabled(mod):
    """MOD_smooth ``is_disabled``: factor 0 or no axis."""
    return mod.factor == 0.0 or not (mod.use_x or mod.use_y or mod.use_z)


EVAL = {t: _make(t) for t in MSC_TYPES}
IS_DISABLED = {"SMOOTH": _smooth_is_disabled}
