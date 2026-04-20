"""Instantiate the seed env, step it with zero action, print some stats.

Run: python scripts/sanity_check_env.py
"""
from __future__ import annotations

import numpy as np

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv


def main():
    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"
    env = ControlEnv(bddl_file=bddl, render_cameras=False, chunk_dim=1)
    obs, _ = env.reset()
    assert obs["state"].shape == (14,), f"state dim mismatch: {obs['state'].shape}"
    assert set(obs.keys()) >= {"images", "state", "prompt", "camera_timestamps", "masks"}
    print(f"reset OK. state dim = {obs['state'].shape}, prompt = {obs['prompt']!r}")

    n = 100
    zero = np.zeros(14, dtype=np.float32)
    for i in range(n):
        obs, _, done, _, _ = env.step_single(zero)
        if done:
            print(f"done flagged at step {i}")
            break
    t = float(env.env.data.time)
    expected = n * env.env._control_decimation * env.env._physics_dt
    print(f"stepped {n} times. data.time = {t:.4f}s (expected {expected:.4f}s)")
    env.close()
    print("sanity_check_env: PASS")


if __name__ == "__main__":
    main()
