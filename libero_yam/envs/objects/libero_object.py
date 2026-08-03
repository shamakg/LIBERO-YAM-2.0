"""Object registry for BDDL tasks using LIBERO-PRO's `libero_object` suite.

Each class wraps one asset folder under `assets/objects/libero/<category>/`
and declares a `default_quat` (w, x, y, z) that makes the raw mesh stand
upright on a horizontal surface. The HOPE cans/bottles (alphabet_soup, milk,
tomato_sauce, ketchup, orange_juice, salad_dressing, bbq_sauce) ship with
their long axis along parent body +Y, so Rx(90°) brings that axis to world
+Z. The basket, butter, cream_cheese and chocolate_pudding meshes are
already authored Z-up, so they use identity.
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
_Q_RX90 = (_C, _S, 0.0, 0.0)          # Rx(90°)   — body-Y → world-Z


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


AkitaBlackBowl   = register_object(type("AkitaBlackBowl",   (_make("akita_black_bowl",  default_quat=_Q_IDENT),), {}))
AlphabetSoup     = register_object(type("AlphabetSoup",     (_make("alphabet_soup",     default_quat=_Q_RX90),),  {}))
Basket           = register_object(type("Basket",           (_make("basket",            default_quat=_Q_IDENT),), {}))
BbqSauce         = register_object(type("BbqSauce",         (_make("bbq_sauce",         default_quat=_Q_RX90),),  {}))
Butter           = register_object(type("Butter",           (_make("butter",            default_quat=_Q_IDENT),), {}))
ChocolatePudding = register_object(type("ChocolatePudding", (_make("chocolate_pudding", default_quat=_Q_IDENT),), {}))
CreamCheese      = register_object(type("CreamCheese",      (_make("cream_cheese",      default_quat=_Q_IDENT),), {}))
Ketchup          = register_object(type("Ketchup",          (_make("ketchup",           default_quat=_Q_RX90),),  {}))
Milk             = register_object(type("Milk",             (_make("milk",              default_quat=_Q_RX90),),  {}))
OrangeJuice      = register_object(type("OrangeJuice",      (_make("orange_juice",      default_quat=_Q_RX90),),  {}))
SaladDressing    = register_object(type("SaladDressing",    (_make("salad_dressing",    default_quat=_Q_RX90),),  {}))
TomatoSauce      = register_object(type("TomatoSauce",      (_make("tomato_sauce",      default_quat=_Q_RX90),),  {}))
YellowAkitaBowl  = register_object(type("YellowAkitaBowl",  (_make("yellow_akita_bowl", default_quat=_Q_IDENT),), {}))
GrayAkitaBowl    = register_object(type("GrayAkitaBowl",    (_make("gray_akita_bowl",   default_quat=_Q_IDENT),), {}))
