"""Camera intrinsics + extrinsics extraction for MuJoCo cameras.

Used by external consumers (e.g. graph-as-policy) that need to feed
calibrated camera matrices to perception services. MuJoCo only exposes
``cam_fovy`` (vertical FOV in degrees) and per-step ``cam_xpos``/``cam_xmat``;
this module wraps that into the standard 3×3 K and 4×4 SE(3) matrices.
"""
from __future__ import annotations

import mujoco
import numpy as np


def _model_data(env):
    if hasattr(env, "model") and hasattr(env, "data"):
        return env.model, env.data
    if hasattr(env, "env"):
        inner = env.env
        if hasattr(inner, "model") and hasattr(inner, "data"):
            return inner.model, inner.data
    raise AttributeError("env exposes neither (model, data) nor .env.(model, data)")


def _cam_id(model, name: str) -> int:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid < 0:
        raise KeyError(f"camera {name!r} not in model")
    return cid


def intrinsics(env, name: str, height: int, width: int) -> np.ndarray:
    """Return (3, 3) K matrix derived from ``cam_fovy`` and image size.

    MuJoCo's ``fovy`` is the *vertical* full FOV in degrees. Pixel focal
    length is ``f = 0.5 * height / tan(fovy/2)`` (square pixels assumed).
    Principal point sits at the image center.
    """
    model, _ = _model_data(env)
    cid = _cam_id(model, name)
    fovy_deg = float(model.cam_fovy[cid])
    f = 0.5 * float(height) / np.tan(fovy_deg * np.pi / 360.0)
    K = np.array(
        [
            [f, 0.0, 0.5 * float(width)],
            [0.0, f, 0.5 * float(height)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K


def extrinsics(env, name: str) -> np.ndarray:
    """Return (4, 4) world-from-camera SE(3) matrix at the current sim time."""
    _, data = _model_data(env)
    model, _ = _model_data(env)
    cid = _cam_id(model, name)
    pose_mat = np.eye(4, dtype=np.float64)
    pose_mat[:3, :3] = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    pose_mat[:3, 3] = np.asarray(data.cam_xpos[cid], dtype=np.float64)
    return pose_mat


def pose_quat_xyz(env, name: str) -> np.ndarray:
    """Return (7,) [tx, ty, tz, qw, qx, qy, qz] camera pose in world."""
    model, data = _model_data(env)
    cid = _cam_id(model, name)
    R = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    quat_wxyz = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat_wxyz, R.flatten().copy())
    return np.concatenate([np.asarray(data.cam_xpos[cid], dtype=np.float64), quat_wxyz])
