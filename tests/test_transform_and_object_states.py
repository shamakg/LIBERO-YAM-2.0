"""Smoke tests for libero_yam.utils.transform_utils and
libero_yam.envs.object_states."""
from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv
from libero_yam.envs.object_states import ObjectState, SiteObjectState
from libero_yam.utils import transform_utils as T

_BDDL = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"


# ------------------------------- transform_utils ----------------------------
def test_quat_mat_roundtrip():
    q = np.array([0.1, 0.2, 0.3, 0.927], dtype=np.float64)
    q = q / np.linalg.norm(q)
    M = T.quat2mat(q)
    q2 = T.mat2quat(M)
    # Either the same quat or its negation represents the same rotation.
    assert np.allclose(q, q2, atol=1e-10) or np.allclose(q, -q2, atol=1e-10)


def test_quat_multiply_identity():
    q = np.array([0.1, -0.2, 0.3, 0.9], dtype=np.float64)
    q /= np.linalg.norm(q)
    identity = np.array([0, 0, 0, 1.0])
    assert np.allclose(T.quat_multiply(q, identity), q, atol=1e-12)


def test_axisangle_quat_roundtrip():
    axis = np.array([0.3, -0.4, 0.5])
    axis = axis / np.linalg.norm(axis)
    angle = math.radians(42.0)
    q = T.axisangle2quat(axis * angle)
    recovered = T.quat2axisangle(q)
    assert np.allclose(recovered, axis * angle, atol=1e-10)


def test_pose_mat_roundtrip():
    pos = np.array([1.2, -3.4, 0.5])
    quat = np.array([0.1, -0.2, 0.3, 0.927]); quat /= np.linalg.norm(quat)
    H = T.pose2mat((pos, quat))
    pos2, quat2 = T.mat2pose(H)
    assert np.allclose(pos2, pos, atol=1e-12)
    assert np.allclose(quat2, quat, atol=1e-10) or np.allclose(quat2, -quat, atol=1e-10)


# ------------------------------- object_states -----------------------------
@pytest.fixture(scope="module")
def env():
    e = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=1)
    yield e
    e.close()


def test_object_state_pos_matches_mujoco(env):
    env.reset()
    obj = ObjectState("red_cube")
    bid = mujoco.mj_name2id(env.env.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    assert np.allclose(obj.get_pos(env.env.model, env.env.data), env.env.data.xpos[bid])


def test_object_state_quat_xyzw(env):
    env.reset()
    obj = ObjectState("red_cube")
    q = obj.get_quat(env.env.model, env.env.data)
    assert q.shape == (4,)
    # Should be unit quaternion (allowing for small numerical noise).
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-6


def test_object_state_missing_body_raises(env):
    env.reset()
    with pytest.raises(KeyError):
        ObjectState("no_such_body").get_pos(env.env.model, env.env.data)
