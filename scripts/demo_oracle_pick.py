"""Oracle scripted pick: left arm moves above the cube, rotates to top-down,
descends, closes the gripper, and lifts.

Uses damped-least-squares IK on the `left_grasp_site` to turn world-frame
targets into joint-position commands; targets are then sent to the sim via
ControlEnv.step_single at the normal 30 Hz control rate.

Run:
  python scripts/demo_oracle_pick.py --out /tmp/yam_oracle.mp4
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from libero_yam import BDDL_FILES_PATH
from libero_yam.envs import ControlEnv, YamControlConfig

# Top-down grasp: align the grasp_site's local +x axis (its "approach" direction
# — verified at init_q by inspecting data.site_xmat) with world -z (into table).
# We leave roll about that axis free, so the IK has one redundant DOF.
APPROACH_AXIS_LOCAL = np.array([1.0, 0.0, 0.0])
APPROACH_DIR_WORLD = np.array([0.0, 0.0, -1.0])

CUBE_BODY = "red_cube"
LEFT_SITE = "left_grasp_site"
LEFT_ARM_JOINTS = [f"left_joint{j}" for j in range(1, 7)]
LEFT_GRIPPER_JOINT = "left_left_finger"   # actuated slide joint
RIGHT_ARM_JOINTS = [f"right_joint{j}" for j in range(1, 7)]
RIGHT_GRIPPER_JOINT = "right_left_finger"


def jnt_qposadr(model, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.jnt_qposadr[jid])


def jnt_dofadr(model, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.jnt_dofadr[jid])


def site_id(model, name: str) -> int:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    assert sid >= 0, name
    return sid


def body_id(model, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert bid >= 0, name
    return bid


# -----------------------------------------------------------------------------
# Damped-least-squares IK on a named site. Supports pose (6-D) or position-only
# (3-D) objectives. Pose mode also pushes the site's local `approach_axis`
# (unit vector in site-local frame) to align with `approach_dir_world`.
# -----------------------------------------------------------------------------
def solve_ik(
    model,
    data,
    target_site_id: int,
    target_pos: np.ndarray,
    arm_dof_idx: np.ndarray,
    arm_qpos_idx: np.ndarray,
    arm_qpos_limits: np.ndarray,   # (6, 2) [(lo, hi)] — clamp IK into here
    approach_axis_local: np.ndarray | None = None,
    approach_dir_world: np.ndarray | None = None,
    max_iters: int = 500,
    pos_tol: float = 1.5e-3,
    rot_tol: float = 3e-2,
    damping: float = 0.1,
    step_size: float = 0.5,
) -> np.ndarray:
    """Solve for a 6-dim arm qpos that places the named site at `target_pos`.

    If both `approach_axis_local` and `approach_dir_world` are given, also
    aligns `R_site @ approach_axis_local` with `approach_dir_world` (2-DoF
    orientation constraint — free roll about the approach axis).

    Mutates `data.qpos` during the solve (kinematics only — no dynamics).
    """
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    use_approach = approach_axis_local is not None and approach_dir_world is not None
    if use_approach:
        axis_local = np.asarray(approach_axis_local, dtype=np.float64)
        axis_local /= np.linalg.norm(axis_local)
        dir_world = np.asarray(approach_dir_world, dtype=np.float64)
        dir_world /= np.linalg.norm(dir_world)

    for _ in range(max_iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        cur_pos = data.site_xpos[target_site_id]
        err_pos = target_pos - cur_pos

        if use_approach:
            R = data.site_xmat[target_site_id].reshape(3, 3)
            cur_axis_world = R @ axis_local
            # Angular velocity that rotates cur_axis → dir_world is their cross;
            # magnitude ≈ sin(angle). Good for small angles.
            err_rot = np.cross(cur_axis_world, dir_world)
            err = np.concatenate([err_pos, err_rot])

            if np.linalg.norm(err_pos) < pos_tol and np.linalg.norm(err_rot) < rot_tol:
                break

            mujoco.mj_jacSite(model, data, jacp, jacr, target_site_id)
            J = np.vstack([jacp[:, arm_dof_idx], jacr[:, arm_dof_idx]])  # (6, 6)
        else:
            err = err_pos
            if np.linalg.norm(err_pos) < pos_tol:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, target_site_id)
            J = jacp[:, arm_dof_idx]  # (3, 6)

        JJT = J @ J.T
        dq = J.T @ np.linalg.solve(JJT + damping**2 * np.eye(JJT.shape[0]), err)
        data.qpos[arm_qpos_idx] += step_size * dq
        # Clamp qpos into the allowed range so IK doesn't drift past limits.
        data.qpos[arm_qpos_idx] = np.clip(
            data.qpos[arm_qpos_idx], arm_qpos_limits[:, 0], arm_qpos_limits[:, 1]
        )

    return data.qpos[arm_qpos_idx].copy()


# -----------------------------------------------------------------------------
# Oracle — compose the full 14-D target given per-phase left-arm targets.
# -----------------------------------------------------------------------------
def build_oracle_targets(env: ControlEnv, cube_pos: np.ndarray, obs0: dict):
    """Return a list of (name, left_arm_q, left_grip, right_arm_q, right_grip, n_steps)."""
    model = env.env.model
    # Snapshot-restore around IK so we don't corrupt env state mid-solve.
    data_snap = np.zeros_like(env.env.data.qpos)
    data_snap[:] = env.env.data.qpos

    sid = site_id(model, LEFT_SITE)
    arm_qpos_idx = np.array([jnt_qposadr(model, j) for j in LEFT_ARM_JOINTS])
    arm_dof_idx = np.array([jnt_dofadr(model, j) for j in LEFT_ARM_JOINTS])
    # Pull per-joint mechanical ranges directly from the model.
    arm_jnt_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in LEFT_ARM_JOINTS]
    arm_qpos_limits = np.array([model.jnt_range[jid] for jid in arm_jnt_ids])
    right_arm_q = obs0["state"][7:13].copy()
    right_grip = float(obs0["state"][13])

    # Hover: 15 cm above cube top (top-down approach).
    hover_target = cube_pos + np.array([0.0, 0.0, 0.17])
    # Grasp: aim 3 cm below cube center to cancel the arm's PD steady-state
    # sag under gravity — with our gains joint2 settles ~0.03 rad below its
    # commanded qpos at a folded-down pose, which translates to ~3 cm in z.
    grasp_target = cube_pos + np.array([0.0, 0.0, -0.03])
    # Lift: 20 cm above original cube position.
    lift_target = cube_pos + np.array([0.0, 0.0, 0.20])

    # Fallback seeds if the primary warm-start fails. Covers "tuck down" and
    # "mid-fold" as alternate basins in IK.
    fallback_seeds = [
        obs0["state"][0:6].copy(),                              # current init_q
        np.array([-0.3, 1.5, 1.2, 0.0, -1.3, 0.0]),             # tuck down
        np.array([-0.3, 2.2, 0.8, 0.0, -1.0, 0.0]),             # mid-fold
    ]

    def _solve(tgt_pos, label, primary_seed, with_orient=True):
        seeds = [primary_seed] + fallback_seeds
        best_q, best_err, best_achieved = None, np.inf, None
        for seed in seeds:
            env.env.data.qpos[arm_qpos_idx] = seed
            kwargs = dict(approach_axis_local=APPROACH_AXIS_LOCAL,
                          approach_dir_world=APPROACH_DIR_WORLD) if with_orient else {}
            q = solve_ik(model, env.env.data, sid, tgt_pos,
                         arm_dof_idx, arm_qpos_idx, arm_qpos_limits, **kwargs)
            achieved = env.env.data.site_xpos[sid].copy()
            err = np.linalg.norm(tgt_pos - achieved)
            # Prefer primary seed unless it fails to converge (err > 5 mm).
            if best_q is None or err < best_err - 5e-3:
                best_err, best_q, best_achieved = err, q, achieved
        print(f"  IK[{label:6s}]  q={np.round(best_q,2)}  achieved={best_achieved.round(3)}  err={best_err:.4f}")
        return best_q

    # Solve sequentially, warm-starting each IK from the previous phase's q so
    # the wrist doesn't flip mid-motion.
    env.env.data.qpos[:] = data_snap
    q_hover = _solve(hover_target, "hover", primary_seed=obs0["state"][0:6].copy(),
                     with_orient=True)
    q_grasp = _solve(grasp_target, "grasp", primary_seed=q_hover, with_orient=False)
    q_lift  = _solve(lift_target,  "lift",  primary_seed=q_grasp, with_orient=False)

    # Restore state after IK solve.
    env.env.data.qpos[:] = data_snap
    mujoco.mj_forward(model, env.env.data)

    return [
        ("hover",   q_hover, 1.0, right_arm_q, right_grip, 60),   # open, move above
        ("descend", q_grasp, 1.0, right_arm_q, right_grip, 120),  # descend slowly, gripper open
        ("close",   q_grasp, 0.0, right_arm_q, right_grip, 120),  # close and hold
        ("lift",    q_lift,  0.0, right_arm_q, right_grip, 90),   # lift while clamping
    ]


def tile_frames(imgs: dict) -> np.ndarray:
    return np.concatenate([imgs[k] for k in ("top", "left", "right") if k in imgs], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/yam_oracle.mp4")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")

    # Oracle IK produces solutions that exceed the deployed YAML joint limits,
    # so we relax the wrapper's arm_joint_limits to the XML mechanical range.
    # We also stiffen the wrist gains (YAML ships kp=10 for soft sim-to-real
    # matching; for a scripted pick we need tight tracking, so bump to 60).
    relaxed_cfg = YamControlConfig(
        kp=np.array([250, 250, 250, 120, 120, 120, 80]),
        kd=np.array([12, 12, 12, 5, 5, 5, 2]),
        arm_joint_limits=np.array(
            [
                [-2.618, 3.054],
                [0.000, 3.665],
                [0.000, 3.665],
                [-1.571, 1.571],
                [-1.571, 1.571],
                [-2.094, 2.094],
            ]
        ),
    )

    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_up_cube.bddl"
    env = ControlEnv(
        bddl_file=bddl, render_cameras=True,
        camera_height=360, camera_width=480, chunk_dim=1,
        control_config=relaxed_cfg,
    )
    # Relax actuator forcerange too — XML caps dm4340 at ±28 Nm, which
    # saturates when joint2 is folded under gravity. 10x is plenty of headroom.
    for side in ("left", "right"):
        for name in [f"{side}_joint{j}" for j in range(1, 7)] + [f"{side}_gripper"]:
            aid = mujoco.mj_name2id(env.env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            env.env.model.actuator_forcerange[aid] = [-280.0, 280.0]

    obs, _ = env.reset()

    # Cube world position from MuJoCo kinematics.
    cube_bid = body_id(env.env.model, CUBE_BODY)
    cube_pos = env.env.data.xpos[cube_bid].copy()
    print(f"cube world pos: ({cube_pos[0]:.3f}, {cube_pos[1]:.3f}, {cube_pos[2]:.3f})")

    phases = build_oracle_targets(env, cube_pos, obs)
    total = sum(p[-1] for p in phases)
    print(f"oracle plan: {total} control steps across {len(phases)} phases")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(out), fps=args.fps, codec="h264", quality=8) as writer:
        writer.append_data(tile_frames(obs["images"]))
        step_i = 0
        for name, q_left, grip_left, q_right, grip_right, n in phases:
            action = np.zeros(14, dtype=np.float32)
            action[0:6] = q_left
            action[6] = grip_left
            action[7:13] = q_right
            action[13] = grip_right
            for _ in range(n):
                obs, _, done, _, _ = env.step_single(action)
                writer.append_data(tile_frames(obs["images"]))
                step_i += 1
            cube_z = env.env.data.xpos[cube_bid, 2]
            gsp = env.env.data.site_xpos[site_id(env.env.model, LEFT_SITE)]
            q_now = obs["state"][0:6]
            print(
                f"  [{step_i:3d}] after {name:8s}  "
                f"grasp_site=({gsp[0]:.3f},{gsp[1]:.3f},{gsp[2]:.3f})  "
                f"cube_z={cube_z:.3f}  done={done}  "
                f"grip={obs['state'][6]:.2f}  "
                f"q={np.round(q_now, 2)}"
            )

    env.close()
    print(f"wrote {out}")
    final_cube_z = float(env.env.data.xpos[cube_bid, 2]) if False else cube_z
    if done:
        print("oracle: PICK SUCCESS (cube cleared lift threshold)")
    else:
        print(f"oracle: did not trigger success predicate (final cube_z={cube_z:.3f}, "
              f"threshold=0.82)")


if __name__ == "__main__":
    main()
