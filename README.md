# LIBERO-YAM

A LIBERO-style BDDL benchmark for the bimanual YAM robot.

The simulation controller is byte-identical to `robots_realtime/sim/env.py` (the
same sim used by the `bottles.yaml` example). LIBERO-YAM adds a BDDL authoring
layer above it: task specs + new objects + new backgrounds, all via BDDL + XML.

## Quick start

```bash
pip install -e .
python scripts/sanity_check_env.py
```

```python
from libero_yam.envs import ControlEnv
import numpy as np

env = ControlEnv(bddl_file="libero_yam/bddl_files/libero_yam_tabletop/pick_up_cube.bddl")
obs, _ = env.reset()
for _ in range(100):
    obs, reward, done, trunc, info = env.step_single(np.zeros(14))
```

## Action / observation format

Identical to upstream `MuJoCoYAMEnv`:

- **Action** (14D): `[left_j1..6, left_grip, right_j1..6, right_grip]`. Arm joints in
  radians; gripper in `[0, 1]` where 0=closed, 1=open.
- **Observation**: `{"images": {cam: (H,W,3) uint8}, "state": (14,) float32,
  "prompt": str, "camera_timestamps": dict, "masks": dict}`.

## Controller

The sim stack is unchanged from `robots_realtime`: MuJoCo `<position>` actuators
with `gravcomp="1"` on arm bodies; 17 mj_step substeps per env.step at
physics_dt=0.002 → ~30 Hz control.

Two wrapper-level adaptations in `ControlEnv`:

1. Override XML actuator gains with deployed YAML values from
   `robot_configs/yam/left.yaml` (`kp=[80,80,80,10,10,10,20]`, `kd=[5,5,5,1.5,1.5,1.5,0.5]`).
2. Clip arm commands to YAML `joint_limits` (tighter than XML mechanical ranges).

## Authoring new content

- **New object**: drop `my_obj.xml` under `libero_yam/assets/objects/`, register a
  wrapper via `@register_object` in `libero_yam/envs/objects/`.
- **New scene/background**: drop `my_scene.xml` under `libero_yam/assets/scenes/`,
  register a problem subclass with `@register_problem`.
- **New task**: author BDDL under `libero_yam/bddl_files/<suite>/*.bddl`.


## oracle code using curobo
`/mnt/spare-ssd/syu/Yam-sim/graph-as-policy/.venv/bin/python scripts/oracle_pick_cream_cheese.py`