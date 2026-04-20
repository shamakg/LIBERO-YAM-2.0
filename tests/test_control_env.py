"""Test the two wrapper-level passes: YAML gain override and joint-limit clip."""
from __future__ import annotations

import warnings

import mujoco
import numpy as np
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv, YamControlConfig

_BDDL = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"


def _act_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)


def test_gains_applied_defaults():
    env = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=1)
    model = env.env.model
    cfg = env.cfg
    for side in ("left", "right"):
        for j in range(6):
            aid = _act_id(model, f"{side}_joint{j+1}")
            kp, kd = cfg.kp[j], cfg.kd[j]
            assert model.actuator_gainprm[aid, 0] == pytest.approx(kp)
            assert model.actuator_biasprm[aid, 1] == pytest.approx(-kp)
            assert model.actuator_biasprm[aid, 2] == pytest.approx(-kd)
        aid = _act_id(model, f"{side}_gripper")
        assert model.actuator_gainprm[aid, 0] == pytest.approx(cfg.kp[6])
        assert model.actuator_biasprm[aid, 1] == pytest.approx(-cfg.kp[6])
        assert model.actuator_biasprm[aid, 2] == pytest.approx(-cfg.kd[6])
    env.close()


def test_gains_applied_custom():
    custom = YamControlConfig(kp=np.ones(7) * 42.0, kd=np.zeros(7))
    env = ControlEnv(
        bddl_file=_BDDL, render_cameras=False, chunk_dim=1, control_config=custom
    )
    model = env.env.model
    for side in ("left", "right"):
        for j in range(6):
            aid = _act_id(model, f"{side}_joint{j+1}")
            assert model.actuator_gainprm[aid, 0] == pytest.approx(42.0)
            assert model.actuator_biasprm[aid, 2] == pytest.approx(0.0)
    env.close()


def test_clip_warns_once_and_leaves_gripper_alone():
    env = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=1)
    env.reset()
    bad = np.zeros(14, dtype=np.float32)
    bad[1] = 10.0   # left_joint2 massively above YAML hi = 3.14
    bad[6] = 1.0    # gripper fully open (index 6, outside arm clip range by design)
    bad[13] = 1.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        env.step_single(bad)
        n_after_first = sum(1 for w in caught if "joint_limits" in str(w.message))
    assert n_after_first == 1, f"expected 1 warning, got {n_after_first}"

    assert env.env.data.ctrl[_act_id(env.env.model, "left_joint2")] == pytest.approx(3.14, abs=1e-3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        env.step_single(bad)
        n_after_second = sum(1 for w in caught if "joint_limits" in str(w.message))
    assert n_after_second == 0, "second excursion should not warn again"
    env.close()
