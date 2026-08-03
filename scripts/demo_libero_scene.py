"""Render the LIBERO-YAM tabletop scene with the LIBERO-PRO libero_object task
(alphabet_soup + basket + 3 distractors). Lift every BDDL object into the sky
and let gravity drop them onto the table. Save:
  * a video of the fall + settling,
  * a tiled multi-camera snapshot of the final resting scene.

Run: python scripts/demo_libero_scene.py
"""
from __future__ import annotations

import os

# Must be set before `import mujoco` — the Python bindings latch the GL
# backend at import time, so a later `os.environ[...] = ...` is ignored.
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv


def tile_frames(imgs: dict) -> np.ndarray:
    return np.concatenate([imgs[k] for k in ("top", "left", "right") if k in imgs], axis=1)


def main():
    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "two_tape_handover.bddl"
    out_dir = Path("/home/shamakg/gap/LIBERO-YAM/outputs")

    env = ControlEnv(
        bddl_file=bddl, render_cameras=True,
        camera_height=480, camera_width=640, chunk_dim=1,
    )
    obs, _ = env.reset()
    m, d = env.env.model, env.env.data
    print(f"scene loaded. prompt: {obs['prompt']!r}")

    # LIBERO props ship with solref="0.001 1" (1 ms time constant) and
    # solimp="0.998 0.998 0.001" (extremely stiff). At 2 ms physics_dt that
    # produces undersampled, rock-hard contacts; the props land and keep
    # tumbling instead of settling. Relax to MuJoCo defaults.
    m.geom_solref[m.geom_solref[:, 0] < 0.02, 0] = 0.02
    m.geom_solimp[:, 0] = np.minimum(m.geom_solimp[:, 0], 0.9)
    m.geom_solimp[:, 1] = np.minimum(m.geom_solimp[:, 1], 0.95)

    # Lift every BDDL object a short way above its resting pose and let it drop
    # to settle. Staggered so they don't interpenetrate mid-air. Keep this small:
    # a big drop makes flat objects (e.g. the tape spools) bounce onto their rim
    # and tip — a few cm settles cleanly.
    object_names = [nm for names in env.problem["objects"].values() for nm in names]
    for i, nm in enumerate(object_names):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_joint")
        if jid < 0:
            continue
        qadr = m.jnt_qposadr[jid]
        d.qpos[qadr + 2] += 0.03 + 0.02 * i
    mujoco.mj_forward(m, d)

    print("BDDL objects lifted to:")
    for nm in object_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        print(f"  {nm:22s} pos={d.xpos[bid].round(3)}")

    # Record the drop + settle (~7 s). Arms are held at the reset pose.
    state_hold = obs["state"].copy()
    n = 200
    vid_path = out_dir / "libero_scene.mp4"
    with imageio.get_writer(str(vid_path), fps=30, codec="h264", quality=8) as writer:
        writer.append_data(tile_frames(env.env.get_obs()["images"]))
        for _ in range(n):
            obs, _, _, _, _ = env.step_single(state_hold)
            writer.append_data(tile_frames(obs["images"]))
    print(f"wrote {vid_path} ({n + 1} frames)")

    # Tiled snapshot of the settled scene.
    snap = tile_frames(env.env.get_obs()["images"])
    imageio.imwrite(str(out_dir / "libero_scene_tiled.png"), snap)
    print(f"wrote {out_dir/'libero_scene_tiled.png'} ({snap.shape})")

    print("BDDL objects settled at:")
    for nm in object_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        print(f"  {nm:22s} pos={d.xpos[bid].round(3)}")

    env.close()


if __name__ == "__main__":
    main()
