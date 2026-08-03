"""Visualize the YAM tape-handover scene collision meshes in Viser.

Loads the composed MuJoCo scene for two_tape_handover.bddl, applies
the default arm init_q (home pose), then renders every geom as a
trimesh primitive in Viser:
  - Red (semi-transparent):  collision geoms (contype > 0)
  - Grey (very transparent): visual-only meshes (contype == 0)
  - Simulation color:        task objects (tape)

Usage:
    cd /home/shamakg/gap/graph-as-policy
    uv run python ../LIBERO-YAM/scripts/viz_collision.py [--port 8080]
    # Open browser at the printed URL.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import viser
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent  # LIBERO-YAM/
sys.path.insert(0, str(REPO))

from libero_yam.envs.bddl_utils import robosuite_parse_problem
from libero_yam.envs.scene_compose import compose_scene

BDDL = REPO / "libero_yam/bddl_files/libero_yam_tabletop/two_tape_handover.bddl"

# 6 arm joint init angles (radians) from default_sim_config
LEFT_ARM_Q  = [-0.20656902,  0.47283894,  0.99431604, -0.7043946,  -0.30842298, -0.32864118]
RIGHT_ARM_Q = [ 0.20160982,  0.39005876,  1.1182956,  -0.8726253,   0.13332571,  0.42629892]
GRIPPER_OPEN = 0.04  # finger slide ~open (range 0..0.0475)

# MuJoCo geom type IDs
_PLANE    = 0
_SPHERE   = 2
_CAPSULE  = 3
_ELLIPSOID= 4
_CYLINDER = 5
_BOX      = 6
_MESH     = 7

COLLISION_RGBA = (255,  76,  25, 100)  # translucent red
VISUAL_RGBA    = (128, 128, 128,  38)  # very transparent grey


def _mat2wxyz(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)


def _geom_to_trimesh(model: mujoco.MjModel, gi: int) -> trimesh.Trimesh | None:
    """Return a trimesh primitive in local geom frame, or None if unsupported."""
    gt   = model.geom_type[gi]
    size = model.geom_size[gi]

    if gt == _SPHERE:
        return trimesh.creation.icosphere(subdivisions=2, radius=float(size[0]))

    if gt == _CAPSULE:
        # size[0]=radius, size[1]=half-length of cylinder part
        return trimesh.creation.capsule(radius=float(size[0]), height=2*float(size[1]), count=[8, 8])

    if gt == _CYLINDER:
        return trimesh.creation.cylinder(radius=float(size[0]), height=2*float(size[1]), sections=12)

    if gt == _BOX:
        return trimesh.creation.box(extents=2*size[:3].astype(float))

    if gt == _MESH:
        mi = model.geom_dataid[gi]
        if mi < 0:
            return None
        va, vn = int(model.mesh_vertadr[mi]), int(model.mesh_vertnum[mi])
        fa, fn = int(model.mesh_faceadr[mi]), int(model.mesh_facenum[mi])
        verts = np.array(model.mesh_vert[va : va + vn], dtype=np.float32)
        faces = np.array(model.mesh_face[fa : fa + fn], dtype=np.int32).reshape(-1, 3)
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    return None


def _set_arm_joints(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    joint_vals = [
        ("left_joint1",  LEFT_ARM_Q[0]),  ("left_joint2",  LEFT_ARM_Q[1]),
        ("left_joint3",  LEFT_ARM_Q[2]),  ("left_joint4",  LEFT_ARM_Q[3]),
        ("left_joint5",  LEFT_ARM_Q[4]),  ("left_joint6",  LEFT_ARM_Q[5]),
        ("left_left_finger",  GRIPPER_OPEN),
        ("left_right_finger", -GRIPPER_OPEN),
        ("right_joint1", RIGHT_ARM_Q[0]), ("right_joint2", RIGHT_ARM_Q[1]),
        ("right_joint3", RIGHT_ARM_Q[2]), ("right_joint4", RIGHT_ARM_Q[3]),
        ("right_joint5", RIGHT_ARM_Q[4]), ("right_joint6", RIGHT_ARM_Q[5]),
        ("right_left_finger",  GRIPPER_OPEN),
        ("right_right_finger", -GRIPPER_OPEN),
    ]
    for jname, val in joint_vals:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val


def populate_viser(server: viser.ViserServer, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Add all geoms to Viser. Returns handles keyed by layer name."""
    handles: dict[str, list] = {"collision": [], "visual": [], "objects": []}

    for gi in range(model.ngeom):
        gt = model.geom_type[gi]
        if gt in (_PLANE, 1):  # skip plane and hfield
            continue

        mesh = _geom_to_trimesh(model, gi)
        if mesh is None:
            continue

        contype = int(model.geom_contype[gi])
        group   = int(model.geom_group[gi])
        rgba    = model.geom_rgba[gi]

        if contype > 0:
            face_rgba = COLLISION_RGBA
            layer = "collision"
        elif group == 2:
            face_rgba = VISUAL_RGBA
            layer = "visual"
        else:
            face_rgba = (
                int(rgba[0] * 255), int(rgba[1] * 255),
                int(rgba[2] * 255), int(rgba[3] * 200),
            )
            layer = "objects"

        mesh.visual.face_colors = face_rgba

        xpos = data.geom_xpos[gi].astype(np.float32)
        xmat = data.geom_xmat[gi].reshape(3, 3).astype(np.float64)
        wxyz = _mat2wxyz(xmat)

        raw   = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi)
        gname = raw if raw else f"geom_{gi}"
        h = server.scene.add_mesh_trimesh(f"/scene/{layer}/{gi}_{gname}", mesh=mesh, position=xpos, wxyz=wxyz)
        handles[layer].append(h)

    # GUI toggles for each layer
    with server.gui.add_folder("Layers"):
        cb_col = server.gui.add_checkbox("Collision (orange)", initial_value=True)
        cb_vis = server.gui.add_checkbox("Visual meshes (grey)", initial_value=False)
        cb_obj = server.gui.add_checkbox("Task objects (tape)", initial_value=True)

    def _set_visible(layer_handles, visible):
        for h in layer_handles:
            h.visible = visible

    # Apply initial visibility
    _set_visible(handles["visual"], False)

    @cb_col.on_update
    def _(_): _set_visible(handles["collision"], cb_col.value)

    @cb_vis.on_update
    def _(_): _set_visible(handles["visual"], cb_vis.value)

    @cb_obj.on_update
    def _(_): _set_visible(handles["objects"], cb_obj.value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    problem  = robosuite_parse_problem(str(BDDL))
    xml_path = compose_scene(problem)
    print(f"Scene XML: {xml_path}")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data  = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    _set_arm_joints(model, data)
    mujoco.mj_fwdPosition(model, data)

    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    populate_viser(server, model, data)

    server.scene.add_frame("/world", position=(0, 0, 0), axes_length=0.15, axes_radius=0.003)
    server.scene.add_grid("/grid", width=2.5, height=2.5, cell_size=0.1, position=(0, 0, 0))

    print("\nOpen the URL above in your browser.")
    print("  Red  (semi-transparent) = collision geoms")
    print("  Grey (faint)            = visual-only meshes")
    print("  Other colors            = task objects (tape)")
    print("Press Ctrl+C to exit.\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
