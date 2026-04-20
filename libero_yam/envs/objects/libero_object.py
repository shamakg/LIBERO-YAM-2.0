"""Object registry for BDDL tasks using LIBERO-PRO's `libero_object` suite.

Each class wraps one asset folder under `assets/objects/libero/<category>/`
and declares a `default_quat` (w, x, y, z) that orients the raw mesh upright
on a horizontal surface. Values are lifted from LIBERO-PRO's `hope_objects.py`
and `google_scanned_objects.py`:

  HopeBaseObject default    : rotation_axis="x", rotation=(π/2, π/2)  → Rx(90)
  AlphabetSoup / TomatoSauce: rotation_axis="z", rotation=(π/2, π/2)  → Rz(90)
  Butter / CreamCheese      : rotation=(0, 0)                          → identity
  Milk                      : rotation={"x": π/2, "z": π/2}            → Rx(90)·Rz(90)
  GoogleScannedObject (Basket): default                                → Rx(90)
"""
from __future__ import annotations

import math

from libero_yam import OBJECTS_PATH
from libero_yam.envs.base_object import register_object
from libero_yam.envs.mjcf_object import MJCFObject

_LIBERO_DIR = OBJECTS_PATH / "libero"

# Quaternions in (w, x, y, z) form (MuJoCo convention on <body quat="...">).
_C = math.cos(math.pi / 4)
_S = math.sin(math.pi / 4)
_Q_IDENT = (1.0, 0.0, 0.0, 0.0)
_Q_RX90 = (_C, _S, 0.0, 0.0)          # Rx(90°)
_Q_RZ90 = (_C, 0.0, 0.0, _S)          # Rz(90°)


def _quat_mul_wxyz(q1, q2):
    """Hamilton product, both quats in (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


_Q_RX90_RZ90 = _quat_mul_wxyz(_Q_RX90, _Q_RZ90)


def _make(category: str, default_quat=_Q_RX90, asset_dir: str | None = None,
          xml_name: str | None = None):
    folder = asset_dir or category
    xml = xml_name or f"{folder}.xml"
    q = tuple(float(v) for v in default_quat)

    class _Cls(MJCFObject):
        CATEGORY_DEFAULT_QUAT = q

        def __init__(self, name: str = category):
            super().__init__(xml_path=str(_LIBERO_DIR / folder / xml), name=name)

    _Cls.__name__ = category
    return _Cls


AlphabetSoup     = register_object(type("AlphabetSoup",     (_make("alphabet_soup",     default_quat=_Q_RZ90),),      {}))
Basket           = register_object(type("Basket",           (_make("basket",            default_quat=_Q_RX90),),      {}))
BbqSauce         = register_object(type("BbqSauce",         (_make("bbq_sauce",         default_quat=_Q_RX90),),      {}))
Butter           = register_object(type("Butter",           (_make("butter",            default_quat=_Q_IDENT),),     {}))
ChocolatePudding = register_object(type("ChocolatePudding", (_make("chocolate_pudding", default_quat=_Q_RX90),),      {}))
CreamCheese      = register_object(type("CreamCheese",      (_make("cream_cheese",      default_quat=_Q_IDENT),),     {}))
Ketchup          = register_object(type("Ketchup",          (_make("ketchup",           default_quat=_Q_RX90),),      {}))
Milk             = register_object(type("Milk",             (_make("milk",              default_quat=_Q_RX90_RZ90),), {}))
OrangeJuice      = register_object(type("OrangeJuice",      (_make("orange_juice",      default_quat=_Q_RX90),),      {}))
SaladDressing    = register_object(type("SaladDressing",    (_make("salad_dressing",    default_quat=_Q_RX90),),      {}))
TomatoSauce      = register_object(type("TomatoSauce",      (_make("tomato_sauce",      default_quat=_Q_RZ90),),      {}))
