"""Visualize the fitted YAM cuRobo collision spheres in Viser.

Companion to ``viz_collision.py``. Builds the LIBERO-YAM connector (MuJoCo scene
+ cuRobo backend), then overlays, for BOTH arms at their home configs:

  - grey (translucent): each arm's MuJoCo collision meshes (the true geometry)
  - red  (translucent): the cuRobo collision spheres (from yam_spheres.yml),
                        placed via cuRobo FK -> world frame

so you can eyeball how well the sphere model wraps the real links.

Usage:
    cd /home/shamakg/gap/graph-as-policy
    source ../env.sh
    MUJOCO_GL=egl uv run python ../LIBERO-YAM/scripts/viz_yam_spheres.py [--port 8080]
    # open the printed URL
"""
from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np
import trimesh
import viser
from scipy.spatial.transform import Rotation

import gap
from curobo._src.state.state_joint import JointState
from libero_yam.sim.kinematics import arm_base_world_pose

BDDL = "/home/shamakg/gap/LIBERO-YAM/libero_yam/bddl_files/libero_yam_tabletop/two_tape_handover.bddl"

_SPHERE, _CAPSULE, _CYLINDER, _BOX, _MESH = 2, 3, 5, 6, 7
# Arm-related body-name prefixes (skip table/tape so the view stays clean).
_ARM_PREFIX = ("left_", "right_", "base")


def _mat2wxyz(R):
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)


def _geom_to_trimesh(model, gi):
    """MuJoCo geom -> trimesh primitive in local frame (mirrors viz_collision)."""
    gt, size = model.geom_type[gi], model.geom_size[gi]
    if gt == _SPHERE:
        return trimesh.creation.icosphere(subdivisions=2, radius=float(size[0]))
    if gt == _CAPSULE:
        return trimesh.creation.capsule(radius=float(size[0]), height=2 * float(size[1]), count=[8, 8])
    if gt == _CYLINDER:
        return trimesh.creation.cylinder(radius=float(size[0]), height=2 * float(size[1]), sections=12)
    if gt == _BOX:
        return trimesh.creation.box(extents=2 * size[:3].astype(float))
    if gt == _MESH:
        mi = model.geom_dataid[gi]
        if mi < 0:
            return None
        va, vn = int(model.mesh_vertadr[mi]), int(model.mesh_vertnum[mi])
        fa, fn = int(model.mesh_faceadr[mi]), int(model.mesh_facenum[mi])
        verts = np.array(model.mesh_vert[va:va + vn], dtype=np.float32)
        faces = np.array(model.mesh_face[fa:fa + fn], dtype=np.int32).reshape(-1, 3)
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return None


def arm_sphere_world(conn, planner, arm_id, grip_qpos=0.0):
    """cuRobo collision spheres for ``arm_id`` at its current config, in world frame."""
    q = conn._current_joints(arm_id)
    ss = JointState.from_numpy(
        joint_names=planner.joint_names,
        position=np.asarray(q, np.float32)[None],
        device_cfg=planner.config.device_cfg,
    )
    kin_state = planner.compute_kinematics(ss)
    s = kin_state.robot_spheres.reshape(-1, 4).cpu().numpy()
    n = s.shape[0]
    n_finger = 6
    if grip_qpos != 0.0 and n >= 2 * n_finger and kin_state.tool_poses is not None:
        qw = kin_state.tool_poses.quaternion.reshape(4).cpu().numpy()
        R6 = Rotation.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix()
        slide = R6[:, 0]
        s[n - 2 * n_finger:n - n_finger, :3] += grip_qpos * slide
        s[n - n_finger:n, :3] -= grip_qpos * slide
    base = np.asarray(arm_base_world_pose(conn.env._control, arm_id)[0])
    return [(s[i, :3] + base, float(s[i, 3])) for i in range(len(s)) if s[i, 3] > 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    conn = gap.connector.libero_yam(bddl=BDDL)
    model, data = conn.env.model, conn.env.data
    planner = conn.ik._motion_planner()

    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    mesh_h, sph_h = [], []

    # Arm collision meshes (grey reference).
    for gi in range(model.ngeom):
        if not (model.geom_contype[gi] or model.geom_conaffinity[gi]):
            continue
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gi])) or ""
        if not bname.startswith(_ARM_PREFIX):
            continue
        mesh = _geom_to_trimesh(model, gi)
        if mesh is None:
            continue
        mesh.visual.face_colors = (150, 150, 150, 90)
        h = server.scene.add_mesh_trimesh(
            f"/arm_mesh/{gi}", mesh=mesh,
            position=data.geom_xpos[gi].astype(np.float32),
            wxyz=_mat2wxyz(data.geom_xmat[gi].reshape(3, 3)))
        mesh_h.append(h)

    # cuRobo collision spheres (red overlay).
    total = 0
    for arm in (0, 1):
        for i, (c, r) in enumerate(arm_sphere_world(conn, planner, arm)):
            h = server.scene.add_icosphere(
                f"/spheres/arm{arm}/{i}", radius=r, position=tuple(float(v) for v in c),
                color=(230, 40, 40), opacity=0.35)
            sph_h.append(h); total += 1

    server.scene.add_grid("/grid", width=2.5, height=2.5, cell_size=0.1)
    server.scene.add_frame("/world", axes_length=0.15, axes_radius=0.003)

    with server.gui.add_folder("Layers"):
        cb_m = server.gui.add_checkbox("Arm collision meshes (grey)", initial_value=True)
        cb_s = server.gui.add_checkbox("cuRobo spheres (red)", initial_value=True)

    with server.gui.add_folder("Gripper"):
        grip_slider = server.gui.add_slider("Opening", min=0.0, max=1.0, step=0.01, initial_value=0.0)

    @cb_m.on_update
    def _(_):
        for h in mesh_h:
            h.visible = cb_m.value

    @cb_s.on_update
    def _(_):
        for h in sph_h:
            h.visible = cb_s.value

    pending_grip = [None]

    @grip_slider.on_update
    def _on_grip(_):
        pending_grip[0] = grip_slider.value

    def _rebuild_scene(grip_frac):
        grip_qpos = grip_frac * 0.0475
        for act_id in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_id) or ""
            if "left_finger" in aname or "right_finger" in aname or "gripper" in aname:
                data.ctrl[act_id] = grip_frac
        mujoco.mj_step(model, data, nstep=50)
        for h in mesh_h:
            h.remove()
        mesh_h.clear()
        for gi in range(model.ngeom):
            if not (model.geom_contype[gi] or model.geom_conaffinity[gi]):
                continue
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gi])) or ""
            if not bname.startswith(_ARM_PREFIX):
                continue
            mesh = _geom_to_trimesh(model, gi)
            if mesh is None:
                continue
            mesh.visual.face_colors = (150, 150, 150, 90)
            h = server.scene.add_mesh_trimesh(
                f"/arm_mesh/{gi}", mesh=mesh,
                position=data.geom_xpos[gi].astype(np.float32),
                wxyz=_mat2wxyz(data.geom_xmat[gi].reshape(3, 3)))
            h.visible = cb_m.value
            mesh_h.append(h)
        for h in sph_h:
            h.remove()
        sph_h.clear()
        for arm in (0, 1):
            for i, (c, r) in enumerate(arm_sphere_world(conn, planner, arm, grip_qpos)):
                h = server.scene.add_icosphere(
                    f"/spheres/arm{arm}/{i}", radius=r,
                    position=tuple(float(v) for v in c),
                    color=(230, 40, 40), opacity=0.35)
                h.visible = cb_s.value
                sph_h.append(h)

    print(f"\n{total} collision spheres across both arms. Open the URL above.")
    print("Toggle layers in the GUI. Use the Gripper slider to test finger tracking. Ctrl+C to exit.\n")
    try:
        while True:
            if pending_grip[0] is not None:
                val = pending_grip[0]
                pending_grip[0] = None
                _rebuild_scene(val)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
