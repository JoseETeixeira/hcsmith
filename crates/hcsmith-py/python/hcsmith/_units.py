"""``Scene.unit_settings`` (``bpy.types.UnitSettings``) with the Blender 5.2 factory values.

The values are kept in the glTF scene extras key ``hcsmith_units`` (like the render settings). hcsmith data is
always in metres, kilograms and seconds: the settings are read and stored, they do not scale any value.

As in Blender (``rna_scene.cc``, values from a Blender 5.2 probe): the unit enums list the units of the
current ``system``, a unit that the system does not list reads as ``''``, a new ``system`` sets the base
length and mass units (``rna_UnitSettings_system_update``), and ``scale_length`` is a float32 clamped to
1e-9 .. 1e9. ``temperature_unit`` keeps its enum value across a system change: ``CELSIUS`` (METRIC) and
``FAHRENHEIT`` (IMPERIAL) have the same value, so after a change between the two systems it reads as the other name.
"""

import math
from numbers import Integral, Real

from . import Scene
from ._material import _enum_error, _f32
from ._render import _Struct

DEFAULTS = {"system": "METRIC", "system_rotation": "DEGREES", "scale_length": 1.0, "use_separate": False,
            "length_unit": "METERS", "mass_unit": "KILOGRAMS", "time_unit": "SECONDS", "temperature_unit": "KELVIN"}
ENUMS = {"system": ("NONE", "METRIC", "IMPERIAL"), "system_rotation": ("DEGREES", "RADIANS")}
_TIME = ("ADAPTIVE", "DAYS", "HOURS", "MINUTES", "SECONDS", "MILLISECONDS", "MICROSECONDS")
# The unit items of each system.
UNITS = {
    "length_unit": {"NONE": ("ADAPTIVE",),
                    "METRIC": ("ADAPTIVE", "KILOMETERS", "METERS", "CENTIMETERS", "MILLIMETERS", "MICROMETERS"),
                    "IMPERIAL": ("ADAPTIVE", "MILES", "FEET", "INCHES", "THOU")},
    "mass_unit": {"NONE": ("ADAPTIVE",),
                  "METRIC": ("ADAPTIVE", "TONNES", "KILOGRAMS", "GRAMS", "MILLIGRAMS"),
                  "IMPERIAL": ("ADAPTIVE", "TONNES", "CENTUM_WEIGHTS", "STONES", "POUNDS", "OUNCES")},
    "time_unit": {"NONE": _TIME, "METRIC": _TIME, "IMPERIAL": _TIME},
    "temperature_unit": {"NONE": ("ADAPTIVE",), "METRIC": ("ADAPTIVE", "KELVIN", "CELSIUS"),
                         "IMPERIAL": ("ADAPTIVE", "KELVIN", "FAHRENHEIT")},
}
# The base length and mass units that a new system sets.
BASE = {"NONE": ("ADAPTIVE", "ADAPTIVE"), "METRIC": ("METERS", "KILOGRAMS"), "IMPERIAL": ("FEET", "POUNDS")}
# The unit items that have the same enum value in two systems (Blender 5.2 probe). The length and mass units
# need no such table: each system change sets them again.
SAME_VALUE = {"temperature_unit": {"CELSIUS": "FAHRENHEIT", "FAHRENHEIT": "CELSIUS"}}
_ERR = "bpy_struct: item.attr = val: "


class UnitSettings(_Struct):
    """``scene.unit_settings``: the enums, the system update and the ``scale_length`` range of Blender."""

    def __getattr__(self, name):
        v = _Struct.__getattr__(self, name)
        if name in UNITS:
            items = UNITS[name].get(self.system, ())
            if v not in items:
                other = SAME_VALUE.get(name, {}).get(v) if isinstance(v, str) else None
                return other if other in items else ""
        return v

    def __setattr__(self, name, v):
        items = ENUMS.get(name) or (UNITS[name].get(self.system, ()) if name in UNITS else None)
        if items is not None:
            if v not in items:
                raise _enum_error(v, items)
        elif name == "scale_length":
            try:
                f = float(v) if isinstance(v, Real) else None
            except OverflowError:  # an int above the float range
                f = None
            if f is None:
                raise TypeError("%sUnitSettings.scale_length expected a float type, not %s" % (_ERR, type(v).__name__))
            if math.isnan(f):
                raise ValueError("%sUnitSettings.scale_length: NaN cannot be stored (glTF extras are JSON)" % _ERR)
            v = _f32(min(max(f, 1e-9), 1e9))
        elif name == "use_separate":
            if not isinstance(v, Integral) or v not in (0, 1):
                raise TypeError("%sUnitSettings.use_separate expected True/False or 0/1, not %s" % (_ERR, type(v).__name__))
        _Struct.__setattr__(self, name, v)
        if name == "system":
            length, mass = BASE[v]
            _Struct.__setattr__(self, "length_unit", length)
            _Struct.__setattr__(self, "mass_unit", mass)


Scene.unit_settings = property(lambda s: UnitSettings(s, "hcsmith_units", DEFAULTS))
