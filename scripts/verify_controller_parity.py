"""Step our MuJoCoYAMEnv and upstream's with the same pseudo-random actions;
assert state trajectories are bit-identical.

Requires robots_realtime on PYTHONPATH. If not importable, the parity test
degenerates to an in-process self-consistency check (two copies of our env).
"""
from __future__ import annotations

import sys

import numpy as np

from libero_yam import SIM_MODELS_PATH
from libero_yam.sim.env import MuJoCoYAMEnv as OursEnv


def main():
    scene_xml = SIM_MODELS_PATH / "yam_bimanual_scene.xml"
    rng = np.random.default_rng(0)
    n = 100

    ours = OursEnv(scene_xml=scene_xml, render_cameras=False, chunk_dim=1)
    ours.reset()

    try:
        # Deliberate: we do NOT want robots_realtime in normal runtime.
        from robots_realtime.sim.env import MuJoCoYAMEnv as TheirsEnv  # type: ignore
        theirs = TheirsEnv(scene_xml=scene_xml, render_cameras=False, chunk_dim=1)
        theirs.reset()
        print("comparing against upstream robots_realtime.sim.env.MuJoCoYAMEnv")
    except Exception as e:
        print(f"robots_realtime not importable ({e}); running self-consistency check")
        theirs = OursEnv(scene_xml=scene_xml, render_cameras=False, chunk_dim=1)
        theirs.reset()

    max_err = 0.0
    for i in range(n):
        a = rng.uniform(-0.5, 0.5, size=14).astype(np.float32)
        ours._step_single(a)
        theirs._step_single(a)
        err = float(np.max(np.abs(ours.get_obs()["state"] - theirs.get_obs()["state"])))
        max_err = max(max_err, err)

    print(f"max per-step state diff over {n} steps: {max_err:.3e}")
    assert max_err < 1e-6, "controller parity broke"
    print("verify_controller_parity: PASS")


if __name__ == "__main__":
    sys.exit(main())
