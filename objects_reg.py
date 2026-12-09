"""Registers the template's extra object categories in LIBERO without editing LIBERO (research R5).

- `<category>_hue090` / `_hue180`: hue-rotated copies of a LIBERO grocery, made into `assets_gen/` (D-155, D-157).
- The nine LIBERO-PRO groceries and `red_basket` used by AN-Obj, from the fetched `external/libero_pro/assets/`.

Each new class subclasses LIBERO's own class (so size, rotation and properties are the original's) and, only while it is
constructed, points LIBERO's module-level asset root at our folder. LIBERO 3.8 venv only.
"""

import contextlib
import os
import re
from typing import Iterable, List

from libero.libero.envs.base_object import OBJECTS_DICT
from libero.libero.envs.objects import google_scanned_objects as _gso
from libero.libero.envs.objects import hope_objects as _hope
import numpy as np

import bddl_ops
import hue

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS_GEN = os.path.join(HERE, "assets_gen")
LIBERO_PRO = os.path.join(HERE, "external", "libero_pro")
LIBERO_ASSETS = os.path.join(os.path.dirname(_hope.__file__), "..", "..", "assets")
HUE_RE = re.compile(r"^(?P<base>[a-z_]+)_hue(?P<deg>\d{3})$")

# LIBERO-PRO's own class settings (lp_hope_objects.py at the pinned commit): rotation, rotation_axis.
_PI2 = (np.pi / 2, np.pi / 2)
LIBERO_PRO_HOPE = {
    "bigger_alphabet_soup": (_PI2, "z"),
    "green_bbq_sauce": (_PI2, "x"),
    "green_butter": ((0.0, 0.0), "x"),
    "green_chocolate_pudding": ((0.0, 0.0), "x"),
    "red_cream_cheese": ((0.0, 0.0), "x"),
    "blue_ketchup": (_PI2, "z"),
    "red_salad_dressing": ({"x": _PI2, "z": _PI2}, None),
    "yellow_milk": (_PI2, "z"),
    "yellow_tomato_sauce": (_PI2, "z"),
}
LIBERO_PRO_SCANNED = ("red_basket",)


def hue_category(base: str, degrees: int) -> str:
    return "{}_hue{:03d}".format(base, degrees)


def _class_name(category: str) -> str:
    return "".join(p.capitalize() for p in category.split("_"))


@contextlib.contextmanager
def _asset_root(module, root: str):
    old = module.absolute_path
    module.absolute_path = root
    try:
        yield
    finally:
        module.absolute_path = old


def _register(category: str, parent: type, module, root: str, obj_name: str, settings=None) -> None:
    if category in OBJECTS_DICT:
        return

    def __init__(self, name=category, obj_name=obj_name):
        with _asset_root(module, root):
            parent.__init__(self, name=name, obj_name=obj_name)
        self.category_name = category
        if settings is not None:
            self.rotation, self.rotation_axis = settings

    OBJECTS_DICT[category] = type(_class_name(category), (parent,), {"__init__": __init__})


def make_hue_asset(base: str, degrees: int) -> str:
    """Writes `assets_gen/assets/stable_hope_objects/<base>_hueDDD/` unless it is already there."""
    cat = hue_category(base, degrees)
    dst = os.path.join(ASSETS_GEN, "assets", "stable_hope_objects", cat)
    if not os.path.isfile(os.path.join(dst, cat + ".xml")):
        src = os.path.join(LIBERO_ASSETS, "stable_hope_objects", base)
        hue.make_hue_asset(src, base, dst, cat, degrees)
    return dst


def register_hue(base: str, degrees: int) -> str:
    cat = hue_category(base, degrees)
    make_hue_asset(base, degrees)
    _register(cat, OBJECTS_DICT[base], _hope, ASSETS_GEN, cat)
    return cat


def register_libero_pro(category: str) -> None:
    if not os.path.isdir(os.path.join(LIBERO_PRO, "assets")):
        raise FileNotFoundError("LIBERO-PRO assets missing: run fetch_libero_pro.py")
    if category in LIBERO_PRO_HOPE:
        _register(category, _hope.HopeBaseObject, _hope, LIBERO_PRO, category, LIBERO_PRO_HOPE[category])
    elif category in LIBERO_PRO_SCANNED:
        _register(category, _gso.GoogleScannedObject, _gso, LIBERO_PRO, category)
    else:
        raise KeyError(category)


def ensure_registered(bddl_text: str) -> List[str]:
    """Registers every category of the BDDL that LIBERO does not know; returns the ones it registered."""
    done = []
    for _, cat in bddl_ops.parse(bddl_text)["objects"]:
        if cat in OBJECTS_DICT:
            continue
        m = HUE_RE.match(cat)
        if m:
            register_hue(m.group("base"), int(m.group("deg")))
        elif cat in LIBERO_PRO_HOPE or cat in LIBERO_PRO_SCANNED:
            register_libero_pro(cat)
        else:
            raise KeyError("unknown object category {}".format(cat))
        done.append(cat)
    return done


def asset_files(categories: Iterable[str]) -> List[str]:
    """Files behind the registered extra categories (for sha256 in reports)."""
    out = []
    for cat in sorted(set(categories)):
        m = HUE_RE.match(cat)
        if m:
            root = os.path.join(ASSETS_GEN, "assets", "stable_hope_objects", cat)
        elif cat in LIBERO_PRO_HOPE:
            root = os.path.join(LIBERO_PRO, "assets", "stable_hope_objects", cat)
        elif cat in LIBERO_PRO_SCANNED:
            root = os.path.join(LIBERO_PRO, "assets", "stable_scanned_objects", cat)
        else:
            continue
        for d, _, files in sorted(os.walk(root)):
            out.extend(os.path.join(d, f) for f in sorted(files))
    return out
