"""Offscreen render path: three cameras, non-empty frames, ControlEnv.render
camera selection."""
from __future__ import annotations

import os

import numpy as np
import pytest

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv

_BDDL = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"


@pytest.fixture(scope="module")
def env():
    os.environ.setdefault("MUJOCO_GL", "egl")
    e = ControlEnv(bddl_file=_BDDL, render_cameras=True, chunk_dim=1)
    yield e
    e.close()


def _nonzero_variance(img: np.ndarray) -> bool:
    return float(img.std()) > 1.0


def test_obs_contains_three_cameras(env):
    obs, _ = env.reset()
    assert set(obs["images"].keys()) >= {"top", "left", "right"}
    for name in ("top", "left", "right"):
        img = obs["images"][name]
        assert img.shape == (480, 640, 3)
        assert img.dtype == np.uint8
        assert _nonzero_variance(img), f"camera {name!r} renders black"


def test_render_no_arg_returns_all_frames(env):
    env.reset()
    frames = env.render()
    assert isinstance(frames, dict)
    assert set(frames.keys()) >= {"top", "left", "right"}


def test_render_with_camera_returns_single_frame(env):
    env.reset()
    img = env.render(camera="top")
    assert img.shape == (480, 640, 3)
    assert img.dtype == np.uint8
    assert _nonzero_variance(img)


def test_render_bad_camera_raises(env):
    with pytest.raises(KeyError):
        env.render(camera="no_such_camera")


def test_render_when_disabled_raises(tmp_path):
    e = ControlEnv(bddl_file=_BDDL, render_cameras=False, chunk_dim=1)
    with pytest.raises(RuntimeError):
        e.render(camera="top")
    e.close()
