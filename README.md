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

## Rendering the demo video

`scripts/demo_yam.py` lifts every BDDL prop, drops it on the table, and records
the settle under four tiled camera views (gate-mounted `top`, a free
"opposite" camera past the far long edge of the table, plus both wrist D405s).
Final output is a 2×2 panel separated by white divider lines — the same
`yam_demo.mp4` shipped in the repo root.

**System setup** (Ubuntu / Linux):

```bash
# 1. Python 3.10+ and a venv
python3.10 -m venv .venv
source .venv/bin/activate

# 2. Package + required runtime deps
pip install -e .

# 3. Video encoding. imageio-ffmpeg is the preferred backend (imageio picks
#    it up automatically). If you can't install it, system ffmpeg works as a
#    fallback — demo_yam.py will detect the missing backend and shell out to
#    the ffmpeg binary.
pip install imageio imageio-ffmpeg        # preferred
sudo apt-get install -y ffmpeg            # fallback (system binary)

# 4. Headless GPU rendering for MuJoCo. On a server without a display you
#    need the EGL backend; this must be set BEFORE `import mujoco`.
export MUJOCO_GL=egl
```

**Run**:

```bash
python scripts/demo_yam.py --out yam_demo.mp4
# optional flags: --steps 200  --fps 30  --bddl <suite>/<task>.bddl
```

The script prints the settled pose of every BDDL object and writes a 1284×964
H.264 MP4. If you render a different BDDL task (via `--bddl`) the opposite
camera's `lookat` may need adjusting for the new scene; tune the
`OPPOSITE_*` constants at the top of `scripts/demo_yam.py`.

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


## Oracle pick-and-place demo

`scripts/oracle_pick_cream_cheese.py` runs a scripted pick-and-place with
cuRobo IK: the left arm picks up the cream cheese and drops it in the basket.

**Dependencies** (on top of the base install):

```bash
pip install -e ".[dev]"                         # torch, imageio, h5py
pip install scipy trimesh imageio-ffmpeg
# cuRobo (from graph-as-policy submodule):
cd /path/to/graph-as-policy
git submodule update --init third_party/curobo
CUDA_HOME=/usr/local/cuda-12.8 pip install -e third_party/curobo
```

**Run**:

```bash
CUDA_HOME=/usr/local/cuda-12.8 .venv/bin/python scripts/oracle_pick_cream_cheese.py
```

The first run JIT-compiles cuRobo CUDA kernels (a few minutes); subsequent runs
are fast. Output is `yam_oracle.mp4` in the repo root.

**How it works**:

1. Load the BDDL scene and settle physics.
2. Solve IK (cuRobo) for each waypoint: above object, descend, close gripper,
   lift, transport, descend into basket, release.
3. Drive the arm with PD correction to compensate for joint friction steady-state
   error.
4. The gripper PD is stiffened (kp=80) so fingers hold open during fast arm
   motions.

The IK solver (`scripts/yam_ik.py`) and robot config
(`libero_yam/assets/curobo_configs/yam.yml`) are self-contained in this repo.