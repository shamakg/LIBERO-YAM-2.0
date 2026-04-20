"""joint_vel is present in obs, is 14-D, and non-zero when the arm is moving."""
from __future__ import annotations

import numpy as np
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv

_BDDL = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"


@pytest.fixture(scope="module")
def env():
    e = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=1)
    yield e
    e.close()


def test_joint_vel_present_and_shape(env):
    obs, _ = env.reset()
    assert "joint_vel" in obs
    assert obs["joint_vel"].shape == (14,)
    assert obs["joint_vel"].dtype == np.float32


def test_joint_vel_zero_after_reset(env):
    obs, _ = env.reset()
    assert np.max(np.abs(obs["joint_vel"])) < 1e-3, obs["joint_vel"]


def test_joint_vel_nonzero_when_moving(env):
    env.reset()
    # Command both grippers to open; grippers start near open but qpos should still
    # move (gravity-driven settling guarantees some qvel). Use an arm command
    # with a delta from current state to force motion.
    obs, _ = env.reset()
    target = obs["state"].copy()
    target[0] += 0.3   # jog left_joint1
    target[7] += 0.3   # jog right_joint1
    # Step just a few times so the arm has non-zero velocity mid-motion.
    for _ in range(3):
        obs, *_ = env.step_single(target)
    assert np.max(np.abs(obs["joint_vel"][:6])) > 0.01, obs["joint_vel"][:6]
    assert np.max(np.abs(obs["joint_vel"][7:13])) > 0.01, obs["joint_vel"][7:13]
