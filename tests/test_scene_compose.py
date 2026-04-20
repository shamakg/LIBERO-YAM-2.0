"""Test BDDL -> composed scene XML."""
from __future__ import annotations

import mujoco
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs.bddl_utils import robosuite_parse_problem
from libero_yam.envs.scene_compose import compose_scene


def test_compose_and_load():
    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"
    problem = robosuite_parse_problem(str(bddl))
    assert problem["obj_of_interest"] == ["red_cube"]

    xml_path = compose_scene(problem)
    assert xml_path.exists(), xml_path

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    assert bid > 0, "red_cube body not present in composed scene"


def test_compose_caches():
    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"
    problem = robosuite_parse_problem(str(bddl))
    p1 = compose_scene(problem)
    p2 = compose_scene(problem)
    assert p1 == p2, "compose_scene is not cache-stable"
