"""Cover the chunked step() path + action_space + reset(state=...) override."""
from __future__ import annotations

import numpy as np
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv

_BDDL = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"


@pytest.fixture
def env():
    e = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=5)
    yield e
    e.close()


def test_action_space_shape(env):
    low, high = env.env.action_space.low, env.env.action_space.high
    assert low.shape == (5, 14)
    assert high.shape == (5, 14)


def test_step_chunked(env):
    env.reset()
    t0 = float(env.env.data.time)
    action_chunk = np.zeros((5, 14), dtype=np.float32)
    final_obs, chunk_history, reward, done, trunc, info = env.step(action_chunk)
    assert final_obs["state"].shape == (14,)
    assert "joint_vel" in final_obs
    t1 = float(env.env.data.time)
    expected = 5 * env.env._control_decimation * env.env._physics_dt
    assert abs((t1 - t0) - expected) < 1e-9
    # chunk_history's state should be (chunk_dim, 14)
    assert chunk_history["state"].shape == (5, 14)


def test_step_chunked_clips_each_row(env):
    env.reset()
    bad = np.zeros((5, 14), dtype=np.float32)
    bad[:, 1] = 10.0   # out of joint_limits for every row
    # Should not raise; clipping happens per-row.
    env.step(bad)


def test_reset_with_14d_state_override(env):
    obs, _ = env.reset()
    state_tgt = obs["state"].copy()
    state_tgt[0] = -1.5
    state_tgt[6] = 0.0  # close left gripper
    obs2, _ = env.reset(state=state_tgt)
    assert obs2["state"][0] == pytest.approx(-1.5, abs=1e-5)
    assert abs(obs2["state"][6]) < 1e-3


def test_reset_with_full_qpos_override(env):
    obs, _ = env.reset()
    full_qpos = env.env.data.qpos.copy()
    full_qpos[0] = -0.9   # left_joint1 slot 0 in qpos
    obs2, _ = env.reset(state=full_qpos)
    # state[0] = left_joint1 radians
    assert obs2["state"][0] == pytest.approx(-0.9, abs=1e-5)
