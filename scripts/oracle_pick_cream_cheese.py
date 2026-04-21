"""Oracle pick-and-place for LIBERO-YAM:
the LEFT arm picks up cream_cheese with cuRobo IK and places it in the basket.

IK: graph-as-policy's `third_party/curobo_api.py::solve_ik` (NVIDIA cuRobo,
same solver the sim_bridge gRPC service uses). The YAM config is
`services/sim_bridge/env/yam_description/yam.yml` — joint order is the
natural `joint1..joint6`, TCP offset is `[0, 0, 0.1347]` in link_6 frame
(matches the MuJoCo grasp_site in LIBERO-YAM's `i2rt_yam/yam.xml`).

The deployed YAM PD controller (kp=[80,80,80,10,10,10,20], kd=[5,...,0.5])
has a real steady-state error on the wrist joints because of 0.01 N·m of
joint `frictionloss`. We don't override the gains — instead we run a
fixed-point correction at every waypoint: command q_target, read the
achieved q, and push the command further in the compensating direction
until the arm actually lands at q_target.

Run: /path/to/graph-as-policy/.venv/bin/python scripts/oracle_pick_cream_cheese.py
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

import yam_ik  # noqa: E402

from libero_yam import BDDL_FILES_PATH  # noqa: E402
from libero_yam.envs import ControlEnv  # noqa: E402


# Link_6 → gripper-tip offset, expressed in the link_6 frame (+Z points at
# the grasp site in the LIBERO-YAM sim XML).
YAM_TCP_OFFSET = np.array([0.0, 0.0, 0.1347], dtype=np.float64)
VIDEO_FPS = 30
PAUSE_AFTER_LIFT_SEC = 3.0
OPPOSITE_CAM_LOOKAT = np.array([0.56, 0.02, 0.84], dtype=np.float64)
OPPOSITE_CAM_DISTANCE = 0.94
OPPOSITE_CAM_AZIMUTH = 10.0
OPPOSITE_CAM_ELEVATION = -34.0


def tile_frames(imgs: dict) -> np.ndarray:
    if "opposite" not in imgs:
        return np.concatenate([imgs[k] for k in ("top", "left", "right") if k in imgs], axis=1)

    first = next(iter(imgs.values()))
    blank = np.zeros_like(first)
    top_row = np.concatenate([imgs.get("top", blank), imgs.get("opposite", blank)], axis=1)
    bottom_row = np.concatenate([imgs.get("left", blank), imgs.get("right", blank)], axis=1)
    return np.concatenate([top_row, bottom_row], axis=0)


def make_opposite_camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = OPPOSITE_CAM_LOOKAT
    cam.distance = OPPOSITE_CAM_DISTANCE
    cam.azimuth = OPPOSITE_CAM_AZIMUTH
    cam.elevation = OPPOSITE_CAM_ELEVATION
    return cam


def capture_frame(
    env: ControlEnv,
    obs_images: dict[str, np.ndarray],
    opposite_camera: mujoco.MjvCamera,
) -> np.ndarray:
    imgs = dict(obs_images)
    env.env.renderer.update_scene(env.env.data, camera=opposite_camera)
    imgs["opposite"] = env.env.renderer.render().copy()
    return tile_frames(imgs)


def world_target_to_base_frame(
    world_pos: np.ndarray,
    world_quat_wxyz: np.ndarray,
    base_pos: np.ndarray,
    base_quat_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate a world-frame TCP pose into the arm's base frame.
    Both YAM arms spawn with identity base orientation, so we only need
    to subtract the base position; we still compose via quaternions for
    generality in case the base is ever rotated.
    """
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, base_quat_wxyz.astype(np.float64))
    R = R.reshape(3, 3)
    rel_pos = R.T @ (world_pos - base_pos)
    rel_quat = np.zeros(4, dtype=np.float64)
    inv_base_q = np.zeros(4, dtype=np.float64)
    mujoco.mju_negQuat(inv_base_q, base_quat_wxyz.astype(np.float64))
    mujoco.mju_mulQuat(rel_quat, inv_base_q, world_quat_wxyz.astype(np.float64))
    return rel_pos, rel_quat


def solve_left_ik(
    tcp_pos_world: np.ndarray,
    tcp_quat_world_wxyz: np.ndarray,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    seed: np.ndarray | None,
) -> np.ndarray:
    """Solve IK holding the **exact** target orientation — no xy tilt.

    `rotation_threshold` is 0.01 rad (~0.6°) so cuRobo only returns
    solutions that match the commanded top-down quat almost exactly. The
    seed (previous step's joints) biases cuRobo toward a continuous
    solution branch, so joint 6 doesn't wrap and the gripper fingers
    never yaw between waypoints.
    """
    rel_pos, rel_quat = world_target_to_base_frame(
        tcp_pos_world, tcp_quat_world_wxyz, base_pos, base_quat
    )
    ok, sol = yam_ik.solve_ik(
        target_position=rel_pos,
        target_quat_wxyz=rel_quat,
        robot_file="yam.yml",
        tcp_offset=YAM_TCP_OFFSET,
        seed_config=seed,
        num_seeds=64,
        position_threshold=0.01,
        rotation_threshold=0.01,
    )
    if not ok:
        raise RuntimeError(
            f"cuRobo IK failed for TCP world={tcp_pos_world.round(3)} quat={tcp_quat_world_wxyz.round(3)}"
        )
    return sol.astype(np.float32)


def get_site_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return site world pose as (pos, quat_wxyz)."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if sid < 0:
        raise KeyError(f"site {site_name!r} not found")
    pos = data.site_xpos[sid].copy()
    mat = data.site_xmat[sid].copy()
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    return pos, quat


def quat_angle_error_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    """Smallest rotation angle between two quaternions in radians."""
    a = np.asarray(q1, dtype=np.float64).copy()
    b = np.asarray(q2, dtype=np.float64).copy()
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    dot = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
    return 2.0 * float(np.arccos(dot))


def step_with_correction(
    env: ControlEnv,
    q_target_left: np.ndarray,
    grip_target_left: float,
    right_hold: np.ndarray,
    n_steps: int,
    frames: list[np.ndarray],
    opposite_camera: mujoco.MjvCamera,
    correction_gain: float = 1.0,
    correction_every: int = 6,
):
    """Drive the left arm toward `q_target_left` under deployed PD gains.

    Because the PD has a steady-state error (joint frictionloss opposes the
    restoring torque), the naïve command q_cmd=q_target leaves the arm ~10°
    off on the wrists. We refresh the commanded joints every few steps with
    `q_cmd = q_target - gain·(q_actual − q_target)`, which is a proportional
    feedback loop in configuration space. A small gain avoids oscillation.
    """
    m = env.env.model
    d = env.env.data
    qpos_idx = env.env._qpos_indices[0:6]
    action = np.zeros(14, dtype=np.float32)
    action[7:13] = right_hold[:6]
    action[13] = right_hold[6]
    action[6] = float(np.clip(grip_target_left, 0.0, 1.0))

    q_cmd = q_target_left.copy()
    for step in range(n_steps):
        if step > 0 and step % correction_every == 0:
            q_actual = np.array([d.qpos[i] for i in qpos_idx], dtype=np.float32)
            q_cmd = q_target_left + correction_gain * (q_target_left - q_actual)

        action[0:6] = q_cmd
        obs, *_ = env.step_single(action)
        frames.append(capture_frame(env, obs["images"], opposite_camera))


def move_to_tcp(
    env: ControlEnv,
    tcp_target_world: np.ndarray,
    tcp_quat_wxyz: np.ndarray,
    grip_target: float,
    *,
    left_base_pos: np.ndarray,
    left_base_quat: np.ndarray,
    seed: np.ndarray,
    right_hold: np.ndarray,
    prev_tcp_world: np.ndarray | None,
    prev_grip: float,
    n_interp: int,
    n_hold: int,
    frames: list[np.ndarray],
    opposite_camera: mujoco.MjvCamera,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Linearly interpolate from prev TCP to the target (IK per step) and
    then hold the target with the PD correction loop."""
    start_tcp = prev_tcp_world if prev_tcp_world is not None else tcp_target_world
    start_grip = prev_grip

    prev_q = seed
    for s in range(1, n_interp + 1):
        alpha = s / n_interp
        tcp_now = (1 - alpha) * start_tcp + alpha * tcp_target_world
        grip_now = (1 - alpha) * start_grip + alpha * grip_target
        q = solve_left_ik(tcp_now, tcp_quat_wxyz, left_base_pos, left_base_quat, prev_q)
        step_with_correction(
            env, q, grip_now, right_hold, n_steps=1, frames=frames, opposite_camera=opposite_camera,
            correction_gain=0.0, correction_every=1,
        )
        prev_q = q

    # Hold with correction at the final target.
    q_final = solve_left_ik(
        tcp_target_world, tcp_quat_wxyz, left_base_pos, left_base_quat, prev_q
    )
    step_with_correction(
        env, q_final, grip_target, right_hold, n_steps=n_hold, frames=frames, opposite_camera=opposite_camera,
    )
    return tcp_target_world.copy(), grip_target, q_final


def main():
    bddl = BDDL_FILES_PATH / "libero_yam_tabletop" / "pick_alphabet_soup_into_basket.bddl"
    out_dir = Path("/home/syu/LIBERO-YAM")

    env = ControlEnv(
        bddl_file=bddl, render_cameras=True,
        camera_height=480, camera_width=640, chunk_dim=1,
    )
    obs, _ = env.reset()
    m, d = env.env.model, env.env.data
    opposite_camera = make_opposite_camera(m)
    print(f"scene loaded. prompt: {obs['prompt']!r}")

    # Soften LIBERO's stiff contacts so cream_cheese settles cleanly.
    m.geom_solref[m.geom_solref[:, 0] < 0.02, 0] = 0.02
    m.geom_solimp[:, 0] = np.minimum(m.geom_solimp[:, 0], 0.9)
    m.geom_solimp[:, 1] = np.minimum(m.geom_solimp[:, 1], 0.95)

    # Stiffen gripper PD so fingers hold open during fast arm motions.
    for side in ("left", "right"):
        grip_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_gripper")
        m.actuator_gainprm[grip_act, 0] = 80.0
        m.actuator_biasprm[grip_act, 1] = -80.0
        m.actuator_biasprm[grip_act, 2] = -5.0

    # Let the scene finish settling from its authored poses.
    state_hold = obs["state"].copy()
    for _ in range(40):
        obs, *_ = env.step_single(state_hold)
    state_hold = obs["state"].copy()
    right_hold = state_hold[7:14]

    cc_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cream_cheese_1")
    bk_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "basket_1")
    left_base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_arm")
    basket_top_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "basket_1__top_site")
    cc_pos = d.xpos[cc_bid].copy()
    bk_pos = d.xpos[bk_bid].copy()
    basket_top_z = float(d.site_xpos[basket_top_sid][2]) if basket_top_sid >= 0 else float(bk_pos[2] + 0.04)
    left_base_pos = d.xpos[left_base_bid].copy()
    left_base_quat = d.xquat[left_base_bid].copy()
    print(f"cream_cheese @ {cc_pos.round(3)}")
    print(f"basket       @ {bk_pos.round(3)}")
    print(f"basket top z @ {basket_top_z:.3f}")
    print(f"left arm base @ {left_base_pos.round(3)}")

    # Gripper orientation — strictly top-down (link_6 +Z → world -Z) AND
    # finger-close axis aligned with the cream_cheese short edge. At YAM
    # q=0 the two fingers separate along link_6 +X (measured empirically
    # from MuJoCo: left/right finger world-xyz difference, projected into
    # link_6 frame, is ~(0.082, 0.015, -0.003) — dominant component X).
    # Cream_cheese lands with its long axis along world X and medium
    # ("shorter") edge along world Y. So we want link_6 +X → world +Y.
    # The quat (0, √2/2, √2/2, 0) = 180° rotation about the (X+Y)/√2 axis
    # does exactly this: link_6 X→world Y, link_6 Y→world X, link_6 Z→-Z.
    # Same quat is reused at every waypoint — no pitch/yaw/roll changes
    # along the path (matches real_franka/compute_drop.py:15's fixed
    # rotation pattern).
    down_quat = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0], dtype=np.float64)

    # Transport the grasped object at a fixed world-z.
    HOVER_DZ_CC = 0.04
    GRASP_DZ    = 0.01
    TRANSPORT_Z = 0.92
    BASKET_DROP_DZ = 0.075  # release height — above basket floor, below rim

    align_above_cc = np.array([cc_pos[0], cc_pos[1], cc_pos[2] + HOVER_DZ_CC])
    grasp_pose     = cc_pos + np.array([0.0, 0.0, GRASP_DZ])
    # Keep XY fixed during the lift segment; only Z changes.
    lift_pose      = np.array([cc_pos[0], cc_pos[1], TRANSPORT_Z])
    above_basket   = np.array([bk_pos[0], bk_pos[1], TRANSPORT_Z])
    drop_pose      = bk_pos + np.array([0.0, 0.0, BASKET_DROP_DZ])

    print("warming cuRobo (first call JITs)...")
    seed = solve_left_ik(align_above_cc, down_quat, left_base_pos, left_base_quat, None)
    print("  done.")
    print("IK precheck:")
    seed = solve_left_ik(lift_pose, down_quat, left_base_pos, left_base_quat, seed)
    print(f"  lift         reachable @ {lift_pose.round(3)}")
    seed = solve_left_ik(above_basket, down_quat, left_base_pos, left_base_quat, seed)
    print(f"  above_basket reachable @ {above_basket.round(3)}")
    print()
    print("Motion plan (TCP world pose; rotation = Y-fingers top-down quat):")
    print(f"  above_cc        z = {align_above_cc[2]:.3f}")
    print(f"  grasp           z = {grasp_pose[2]:.3f}")
    print(f"  lift            z = {lift_pose[2]:.3f}")
    print(f"  hold_after_lift t = {PAUSE_AFTER_LIFT_SEC:.1f} s")
    print(f"  above_basket    z = {above_basket[2]:.3f}")
    print(f"  drop            z = {drop_pose[2]:.3f}")
    print()

    frames = [capture_frame(env, env.env.get_obs()["images"], opposite_camera)]
    prev_tcp = None
    prev_grip = float(state_hold[6])
    pause_after_lift_steps = int(round(PAUSE_AFTER_LIFT_SEC * VIDEO_FPS))

    # User-requested motion plan, strict top-down with Y-fingers quat:
    #   1. Move above cream_cheese.
    #   2. Gripper already aligned to its shorter edge (via down_quat).
    #   3. Straight-down descent to grasp.
    #   4. Close, then lift (max feasible height, not 40 cm — see above).
    #   5. Move to center of basket.
    #   6. Descend + release.
    waypoints = [
        ("above_cc",       align_above_cc, 1.0, 40, 15),
        ("descend_grasp",  grasp_pose,     1.0, 25, 15),
        ("open_at_grasp",  grasp_pose,     1.0,  0, 30),  # let gripper re-open & settle
        ("close",          grasp_pose,     0.0, 10, 30),
        ("lift",           lift_pose,      0.0, 25, 10),
        ("hold_after_lift", lift_pose,     0.0,  0, pause_after_lift_steps),
        ("move_to_basket", above_basket,   0.0, 60, 20),
        ("descend_drop",   drop_pose,      0.0, 25, 15),
        ("release",        drop_pose,      1.0, 10, 20),
        ("retract",        above_basket,   1.0, 25, 10),
    ]

    for label, tcp, grip, n_interp, n_hold in waypoints:
        print(f"  → {label}: TCP={tcp.round(3)} grip={grip}")
        prev_tcp, prev_grip, seed = move_to_tcp(
            env, tcp, down_quat, grip,
            left_base_pos=left_base_pos, left_base_quat=left_base_quat,
            seed=seed, right_hold=right_hold,
            prev_tcp_world=prev_tcp, prev_grip=prev_grip,
            n_interp=n_interp, n_hold=n_hold, frames=frames, opposite_camera=opposite_camera,
        )
        actual_pos, actual_quat = get_site_pose(m, d, "left_grasp_site")
        pos_err = actual_pos - tcp
        quat_err_deg = np.degrees(quat_angle_error_rad(actual_quat, down_quat))
        print(
            "     actual left_grasp_site"
            f" pos={actual_pos.round(3)}"
            f" quat={actual_quat.round(3)}"
            f" pos_err={pos_err.round(3)}"
            f" quat_err_deg={quat_err_deg:.2f}"
        )

    # Final settle — let cream_cheese fall and come to rest in the basket.
    print("  → settle")
    step_with_correction(
        env, seed, prev_grip, right_hold, n_steps=40, frames=frames, opposite_camera=opposite_camera
    )

    vid = out_dir / "yam_oracle.mp4"
    with imageio.get_writer(str(vid), fps=VIDEO_FPS, codec="h264", quality=8) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {vid} ({len(frames)} frames)")

    final_cc = d.xpos[cc_bid]
    final_bk = d.xpos[bk_bid]
    in_basket_xy = float(np.linalg.norm(final_cc[:2] - final_bk[:2]))
    print(f"final cream_cheese @ {final_cc.round(3)} Δbasket_xy={in_basket_xy:.3f} m")

    env.close()


if __name__ == "__main__":
    main()
