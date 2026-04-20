"""Produce init_files/<suite>/<task>.pt by pickling env.data.qpos after reset.

Run: python scripts/generate_init_state.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from libero_yam import BDDL_FILES_PATH, INIT_FILES_PATH
from libero_yam.envs import ControlEnv


def main():
    suite = "libero_yam_tabletop"
    bddl_dir = BDDL_FILES_PATH / suite
    init_dir = INIT_FILES_PATH / suite
    init_dir.mkdir(parents=True, exist_ok=True)

    for bddl in sorted(bddl_dir.glob("*.bddl")):
        env = ControlEnv(bddl_file=bddl, render_cameras=False, chunk_dim=1)
        obs, _ = env.reset()
        qpos = env.env.data.qpos.copy()
        out = init_dir / f"{bddl.stem}.pt"
        torch.save({"qpos": qpos, "state": obs["state"].copy()}, out)
        print(f"wrote {out} (qpos shape {qpos.shape})")
        env.close()


if __name__ == "__main__":
    main()
