"""Minimal, mujoco-native port of LIBERO-PRO's object-states API.

Differences vs. upstream:
  * Uses `mujoco.mj_name2id` + direct `MjData` access — no robosuite sim wrapper.
  * Pose is exposed via `get_pos()` / `get_quat()` taking an `MjModel`/`MjData`
    pair, rather than via a `self.env.sim.data.body_xpos` chain.
  * Container / contact / affordance logic deferred to v1 (requires the
    full object registry on the env, which LIBERO-YAM doesn't ship in v0).

Quaternion convention: (x, y, z, w) to match `libero_yam.utils.transform_utils`.
"""
from __future__ import annotations

import mujoco
import numpy as np

from libero_yam.utils import transform_utils


class BaseObjectState:
    def get_pos(self, model, data) -> np.ndarray:
        raise NotImplementedError

    def get_quat(self, model, data) -> np.ndarray:
        raise NotImplementedError


class ObjectState(BaseObjectState):
    """Pose-tracking state for a body with a known MJCF name."""

    object_state_type = "object"

    def __init__(self, body_name: str):
        self.body_name = body_name

    def _bid(self, model) -> int:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body_name)
        if bid < 0:
            raise KeyError(f"body {self.body_name!r} not in model")
        return bid

    def get_pos(self, model, data) -> np.ndarray:
        return data.xpos[self._bid(model)].copy()

    def get_quat(self, model, data) -> np.ndarray:
        # MuJoCo stores body orientation as (w, x, y, z). Convert to (x, y, z, w).
        q_wxyz = data.xquat[self._bid(model)]
        return np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)


class SiteObjectState(BaseObjectState):
    """Pose-tracking state for a MuJoCo site (named coordinate frame)."""

    object_state_type = "site"

    def __init__(self, site_name: str):
        self.site_name = site_name

    def _sid(self, model) -> int:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.site_name)
        if sid < 0:
            raise KeyError(f"site {self.site_name!r} not in model")
        return sid

    def get_pos(self, model, data) -> np.ndarray:
        return data.site_xpos[self._sid(model)].copy()

    def get_quat(self, model, data) -> np.ndarray:
        M = data.site_xmat[self._sid(model)].reshape(3, 3)
        return transform_utils.mat2quat(M)
