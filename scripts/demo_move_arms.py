"""Sample: move the left and right arms on a sinusoidal trajectory and save
a video of the top/left/right cameras tiled side-by-side.

Run: python scripts/demo_move_arms.py --out /tmp/yam_demo.mp4
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv


def build_trajectory(state0: np.ndarray, n_steps: int) -> np.ndarray:
    """Build a (n_steps, 14) target-joint trajectory starting from state0.

    Both arms wave joint2 and joint3 through a small sinusoidal arc and
    alternately open/close their grippers.
    """
    t = np.linspace(0.0, 2 * np.pi, n_steps, dtype=np.float32)
    traj = np.tile(state0.astype(np.float32)[None, :], (n_steps, 1))

    # Left arm: joint2 sweeps +/-0.4, joint3 sweeps +/-0.3, mirrored on right.
    traj[:, 1] += 0.4 * np.sin(t)
    traj[:, 2] += 0.3 * np.sin(t + np.pi / 2)
    traj[:, 8] -= 0.4 * np.sin(t)
    traj[:, 9] -= 0.3 * np.sin(t + np.pi / 2)

    # Grippers: cycle open (1.0) / closed (0.0) every half-period.
    grip = 0.5 + 0.5 * np.sin(2 * t)
    traj[:, 6] = grip
    traj[:, 13] = 1.0 - grip
    return traj


def tile_frames(imgs: dict) -> np.ndarray:
    """Stack top/left/right side-by-side into one frame."""
    order = [imgs[k] for k in ("top", "left", "right") if k in imgs]
    return np.concatenate(order, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/yam_demo.mp4")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")

    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"
    env = ControlEnv(
        bddl_file=bddl,
        render_cameras=True,
        camera_height=360,
        camera_width=480,
        chunk_dim=1,
    )

    obs, _ = env.reset()
    state0 = obs["state"].copy()
    print(f"reset OK. initial state[0:7] = {state0[:7]}")

    traj = build_trajectory(state0, args.steps)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(str(out), fps=args.fps, codec="h264", quality=8) as writer:
        writer.append_data(tile_frames(obs["images"]))
        for i in range(args.steps):
            obs, _, done, _, _ = env.step_single(traj[i])
            writer.append_data(tile_frames(obs["images"]))
            if i % 30 == 0:
                print(
                    f"step {i:3d}/{args.steps}  "
                    f"done={done}  "
                    f"left_j2={obs['state'][1]:+.3f}  "
                    f"right_j2={obs['state'][8]:+.3f}  "
                    f"grips={obs['state'][6]:.2f}/{obs['state'][13]:.2f}"
                )

    env.close()
    print(f"wrote {out} ({args.steps + 1} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()
