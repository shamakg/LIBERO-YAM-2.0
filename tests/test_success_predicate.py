"""Unit test: LiberoYamTabletop.check_success fires iff obj_of_interest z
clears the threshold."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv

_BDDL = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"


@pytest.fixture
def env():
    e = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=1)
    yield e
    e.close()


def _set_body_z(env: ControlEnv, body_name: str, z: float):
    """Directly write into the cube's freejoint qpos (z-slot)."""
    model = env.env.model
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_joint")
    assert jnt_id >= 0, f"joint {body_name}_joint not found"
    qpos_addr = int(model.jnt_qposadr[jnt_id])
    env.env.data.qpos[qpos_addr + 2] = z
    mujoco.mj_forward(model, env.env.data)


def test_success_false_at_reset(env):
    env.reset()
    assert env._problem_cls.check_success(env.env.model, env.env.data) is False


def test_success_true_when_lifted(env):
    env.reset()
    _set_body_z(env, "red_cube", 1.00)
    assert env._problem_cls.check_success(env.env.model, env.env.data) is True


def test_success_false_when_just_below_threshold(env):
    env.reset()
    _set_body_z(env, "red_cube", 0.81)   # threshold is 0.82
    assert env._problem_cls.check_success(env.env.model, env.env.data) is False
