"""Forward-kinematics helpers for the bimanual YAM env.

Computes per-arm TCP poses expressed in that arm's base frame — the format
expected by external policies (e.g. graph-as-policy's sim_bridge) and by
hand-rolled oracle controllers.
"""
from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

DEFAULT_TCP_OFFSET = (0.0, 0.0, 0.1347)


def _model_data(env):
    """Accept MuJoCoYAMEnv, ControlEnv, or any object exposing model/data."""
    if hasattr(env, "model") and hasattr(env, "data"):
        return env.model, env.data
    if hasattr(env, "env"):
        inner = env.env
        if hasattr(inner, "model") and hasattr(inner, "data"):
            return inner.model, inner.data
    raise AttributeError("env exposes neither (model, data) nor .env.(model, data)")


def _bid(model, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(f"body {name!r} not in model")
    return bid


def arm_tcp_in_base(
    env,
    arm_id: int,
    tcp_offset: Sequence[float] = DEFAULT_TCP_OFFSET,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (tcp_pos[3], tcp_quat_wxyz[4]) in the arm's base frame.

    ``arm_id=0`` ⇒ left arm, ``arm_id=1`` ⇒ right arm. Body names follow the
    LIBERO-YAM scene convention: ``{side}_arm`` for the mount and
    ``{side}_link_6`` for link 6 (the gripper-carrying flange).
    """
    model, data = _model_data(env)
    side = "left" if arm_id == 0 else "right"
    base_bid = _bid(model, f"{side}_arm")
    ee_bid = _bid(model, f"{side}_link_6")

    base_pos = np.asarray(data.xpos[base_bid], dtype=np.float64)
    base_quat = np.asarray(data.xquat[base_bid], dtype=np.float64)
    ee_pos = np.asarray(data.xpos[ee_bid], dtype=np.float64)
    ee_quat = np.asarray(data.xquat[ee_bid], dtype=np.float64)

    base_quat_inv = np.zeros(4, dtype=np.float64)
    mujoco.mju_negQuat(base_quat_inv, base_quat.copy())

    delta = ee_pos - base_pos
    ee_pos_in_base = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(ee_pos_in_base, delta.copy(), base_quat_inv)

    ee_quat_in_base = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(ee_quat_in_base, base_quat_inv, ee_quat.copy())

    tcp_offset_in_base = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(
        tcp_offset_in_base,
        np.asarray(tcp_offset, dtype=np.float64),
        ee_quat_in_base,
    )
    tcp_pos = ee_pos_in_base + tcp_offset_in_base
    return tcp_pos.astype(np.float64), ee_quat_in_base.astype(np.float64)


def link6_world_pose(env, arm_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (link6_pos[3], link6_quat_wxyz[4]) in the world frame."""
    model, data = _model_data(env)
    side = "left" if arm_id == 0 else "right"
    bid = _bid(model, f"{side}_link_6")
    return (
        np.asarray(data.xpos[bid], dtype=np.float64).copy(),
        np.asarray(data.xquat[bid], dtype=np.float64).copy(),
    )


def arm_base_world_pose(env, arm_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (base_pos[3], base_quat_wxyz[4]) in the world frame."""
    model, data = _model_data(env)
    side = "left" if arm_id == 0 else "right"
    bid = _bid(model, f"{side}_arm")
    return (
        np.asarray(data.xpos[bid], dtype=np.float64).copy(),
        np.asarray(data.xquat[bid], dtype=np.float64).copy(),
    )
