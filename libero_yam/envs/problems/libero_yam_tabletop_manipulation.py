"""Seed problem class: libero_yam_tabletop_manipulation.

Hosts success predicates for the v0 seed task. Real LIBERO has a full
BDDL-goal evaluator; this is a minimal stand-in that reads positions of
the :obj_of_interest from MuJoCo data.
"""
from __future__ import annotations

import mujoco
import numpy as np

from libero_yam.envs.problems import register_problem


@register_problem
class LiberoYamTabletop:
    """Generic tabletop problem — one or more BDDL objects must pass a
    simple z-threshold success check (the cube is lifted above 0.82 m)."""

    problem_name = "libero_yam_tabletop_manipulation"
    LIFT_THRESHOLD = 0.82

    def __init__(self, problem: dict):
        self.problem = problem
        self.obj_of_interest = problem.get("obj_of_interest", [])

    def check_success(self, model, data) -> bool:
        if not self.obj_of_interest:
            return False
        for name in self.obj_of_interest:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                return False
            z = float(data.xpos[bid, 2])
            if z < self.LIFT_THRESHOLD:
                return False
        return True
