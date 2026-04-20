"""Render the LIBERO-YAM tabletop scene with the LIBERO-PRO libero_object task
(alphabet_soup + basket + 3 distractors), settle physics, and save:
  * a tiled multi-camera image,
  * a short video with the arms performing a small motion.

Run: python scripts/demo_libero_scene.py
"""
from __future__ import annotations

import os
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv


def tile_frames(imgs: dict) -> np.ndarray:
    return np.concatenate([imgs[k] for k in ("top", "left", "right") if k in imgs], axis=1)


def main():
    os.environ.setdefault("MUJOCO_GL", "egl")

    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_alphabet_soup_into_basket.bddl"
    out_dir = Path("/mnt/spare-ssd/syu/Yam-sim/LIBERO-YAM")

    env = ControlEnv(
        bddl_file=bddl, render_cameras=True,
        camera_height=480, camera_width=640, chunk_dim=1,
    )
    obs, _ = env.reset()
    print(f"scene loaded. prompt: {obs['prompt']!r}")

    m, d = env.env.model, env.env.data
    print("BDDL objects placed:")
    for cat, names in env.problem["objects"].items():
        for nm in names:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
            print(f"  {nm:22s} ({cat:18s}) pos={d.xpos[bid].round(3)}")

    # Let physics settle (objects drop onto table).
    state_hold = obs["state"].copy()
    for _ in range(60):
        env.step_single(state_hold)

    # Save tiled snapshot after settling.
    obs = env.env.get_obs()
    snap = tile_frames(obs["images"])
    imageio.imwrite(str(out_dir / "libero_scene_tiled.png"), snap)
    print(f"wrote {out_dir/'libero_scene_tiled.png'} ({snap.shape})")

    # Record a 4-second video with both arms waving.
    n = 120
    t = np.linspace(0, 2 * np.pi, n, dtype=np.float32)
    action_traj = np.tile(state_hold[None, :], (n, 1))
    action_traj[:, 1] += 0.25 * np.sin(t)
    action_traj[:, 2] += 0.15 * np.sin(t + np.pi / 2)
    action_traj[:, 8] -= 0.25 * np.sin(t)
    action_traj[:, 9] -= 0.15 * np.sin(t + np.pi / 2)
    grip = 0.5 + 0.5 * np.sin(2 * t)
    action_traj[:, 6] = grip
    action_traj[:, 13] = 1.0 - grip

    vid_path = out_dir / "libero_scene.mp4"
    with imageio.get_writer(str(vid_path), fps=30, codec="h264", quality=8) as writer:
        writer.append_data(tile_frames(obs["images"]))
        for i in range(n):
            obs, _, done, _, _ = env.step_single(action_traj[i])
            writer.append_data(tile_frames(obs["images"]))

    env.close()
    print(f"wrote {vid_path} ({n + 1} frames)")


if __name__ == "__main__":
    main()
