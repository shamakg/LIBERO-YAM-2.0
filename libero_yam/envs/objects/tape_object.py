"""Object registry for tape spool assets copied from the TSH robosuite fork.

Assets live under ``assets/objects/yellow_tape/`` and ``assets/objects/duct_tape/``.
Both meshes are authored with the spool axis along world +Z, so identity quat
is correct (no rotation needed to place them upright on a table).
"""
from __future__ import annotations

from libero_yam import OBJECTS_PATH
from libero_yam.envs.base_object import register_object
from libero_yam.envs.mjcf_object import MJCFObject

_Q_IDENT = (1.0, 0.0, 0.0, 0.0)

### Extracted Yellow tape + duct tape from Kavish's directory
def _make_tape(category: str, xml_rel: str | None = None):
    # Default to <category>/<category>.xml; yellow_tape points at the flattened
    # convex-decomposition asset (a single mesh geom collides as its convex hull
    # — a solid disc — so the ring rolls/flips; the decomposition keeps the hole
    # and high rolling friction so it settles flat). See
    # scripts/flatten_obj2mjcf_collision.py.
    rel = xml_rel or f"{category}/{category}.xml"
    xml_path = str(OBJECTS_PATH / rel)
    q = _Q_IDENT

    class _Cls(MJCFObject):
        CATEGORY_DEFAULT_QUAT = q

        def __init__(self, name: str = category):
            super().__init__(xml_path=xml_path, name=name)

    _Cls.__name__ = category
    return _Cls

## register both objects (I couldn't find them anywhere in the base repo)
YellowTape = register_object(type("YellowTape", (_make_tape("yellow_tape", "yellow_tape/yellow_tape_decomp/yellow_tape_flat.xml"),), {}))
DuctTape   = register_object(type("DuctTape",   (_make_tape("duct_tape",   "duct_tape/obj2mjcf/duct_tape/duct_tape_flat.xml"),),   {}))
