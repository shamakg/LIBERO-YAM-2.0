"""Flat-color bowl variants for perception generalization tests.

Same mesh as ``akita_black_bowl`` (referenced via a relative asset path, no
duplicated mesh/texture files) with the baked texture dropped in favor of a
flat ``rgba`` material — see ``assets/objects/libero/{yellow_bowl,gray_bowl}/``.
"""
from __future__ import annotations

from libero_yam import OBJECTS_PATH
from libero_yam.envs.base_object import register_object
from libero_yam.envs.mjcf_object import MJCFObject

_Q_IDENT = (1.0, 0.0, 0.0, 0.0)
_LIBERO_DIR = OBJECTS_PATH / "libero"


def _make(category: str):
    xml = str(_LIBERO_DIR / category / f"{category}.xml")

    class _Cls(MJCFObject):
        CATEGORY_DEFAULT_QUAT = _Q_IDENT

        def __init__(self, name: str = category):
            super().__init__(xml_path=xml, name=name)

    _Cls.__name__ = category
    return _Cls


YellowBowl = register_object(type("YellowBowl", (_make("yellow_bowl"),), {}))
GrayBowl = register_object(type("GrayBowl", (_make("gray_bowl"),), {}))
