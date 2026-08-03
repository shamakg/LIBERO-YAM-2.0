"""Seed problem class: libero_yam_tabletop_manipulation.

Evaluates the BDDL ``:goal`` block against live MuJoCo state. The goal is a
conjunction of predicates (e.g. ``(On yellow_tape_1 duct_tape_1)``) parsed by
``bddl_utils`` into ``problem["goal_state"]`` as a list of ``[name, *args]``.

Only the predicates the tabletop tasks actually use are implemented here:
  * ``on``  — top object rests on bottom object (contact + z-order).
  * ``up``  — object lifted clear of the table by a margin.
Both are evaluated relative to current state / the table top, so they
generalize across object spawn positions.
"""
from __future__ import annotations

import mujoco
import numpy as np

from libero_yam.envs.problems import register_problem

# World-z of the play_table top surface (see scene_compose.TABLE_TOP).
TABLE_TOP_Z = 0.75


@register_problem
class LiberoYamTabletop:
    problem_name = "libero_yam_tabletop_manipulation"

    # `up`: object center must clear the table top by this margin (m).
    UP_MARGIN = 0.07

    def __init__(self, problem: dict):
        self.problem = problem
        self.goal_state = problem.get("goal_state", [])

    def check_success(self, model, data) -> bool:
        if not self.goal_state:
            return False
        return all(self._eval(model, data, pred) for pred in self.goal_state)

    # --- predicate dispatch --------------------------------------------------

    def _eval(self, model, data, pred) -> bool:
        name = pred[0].lower()
        args = pred[1:]
        if name == "on":
            # (On top bottom): `top` rests on `bottom`.
            return self._on(model, data, args[0], args[1])
        if name == "up":
            return self._z(model, data, args[0]) >= TABLE_TOP_Z + self.UP_MARGIN
        raise NotImplementedError(
            f"goal predicate {name!r} not supported by LiberoYamTabletop"
        )

    # --- helpers -------------------------------------------------------------

    def _bid(self, model, name: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

    def _z(self, model, data, name: str) -> float:
        return float(data.xpos[self._bid(model, name), 2])

    def _on(self, model, data, top: str, bottom: str) -> bool:
        """True when `top` is in contact with `bottom` and sits above it.

        Each BDDL object is an outer (freejoint) body wrapping an inner body
        that carries the geoms, so we map every contacting geom back to its
        root body via `body_rootid` to identify which object it belongs to.
        """
        top_bid = self._bid(model, top)
        bottom_bid = self._bid(model, bottom)
        if top_bid < 0 or bottom_bid < 0:
            return False

        touching = False
        for i in range(data.ncon):
            c = data.contact[i]
            r1 = model.body_rootid[model.geom_bodyid[c.geom1]]
            r2 = model.body_rootid[model.geom_bodyid[c.geom2]]
            if {int(r1), int(r2)} == {top_bid, bottom_bid}:
                touching = True
                break
        if not touching:
            return False

        return self._z(model, data, top) > self._z(model, data, bottom)
