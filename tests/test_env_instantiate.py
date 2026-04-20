"""Smoke test: build the env, reset, step, check shapes."""
from __future__ import annotations

import sys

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


def test_no_robosuite_imported():
    assert "robosuite" not in sys.modules, \
        "robosuite was imported; LIBERO-YAM must not depend on robosuite"


def test_no_robots_realtime_imported():
    assert "robots_realtime" not in sys.modules, \
        "robots_realtime was imported; LIBERO-YAM must be self-contained"


def test_reset_state_shape(env):
    obs, _ = env.reset()
    assert obs["state"].shape == (14,)
    assert obs["state"].dtype == np.float32
    assert isinstance(obs["prompt"], str)
    for key in ("images", "state", "prompt", "camera_timestamps", "masks"):
        assert key in obs


def test_step_zeros(env):
    env.reset()
    t0 = float(env.env.data.time)
    for _ in range(20):
        env.step_single(np.zeros(14, dtype=np.float32))
    t1 = float(env.env.data.time)
    expected = 20 * env.env._control_decimation * env.env._physics_dt
    assert abs((t1 - t0) - expected) < 1e-9


def test_gripper_convention(env):
    env.reset()
    # The default init_q has both grippers near open (~1.0). Close and let
    # settle; then open and let settle.
    close = np.zeros(14, dtype=np.float32)
    # Hold arm at current pose (action writes ctrl directly; zero arm = go-to-home)
    # which can clip; set arm action to current qpos to isolate the gripper.
    state0 = env.env.get_obs()["state"]
    close[0:6] = state0[0:6]
    close[7:13] = state0[7:13]

    open_ = close.copy()
    open_[6] = 1.0
    open_[13] = 1.0

    for _ in range(150):
        env.step_single(close)
    obs, *_ = env.step_single(close)
    # Closed in the real-robot convention is state == 0. After settling from
    # open (qpos ~0.0495) under kp=20, small residual is expected.
    assert obs["state"][6] < 0.10 and obs["state"][13] < 0.10, obs["state"][[6, 13]]

    for _ in range(150):
        env.step_single(open_)
    obs, *_ = env.step_single(open_)
    assert obs["state"][6] > 0.9 and obs["state"][13] > 0.9, obs["state"][[6, 13]]
