"""Standalone cuRobo IK solver for the YAM arm."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import RobotConfig
from curobo.util_file import load_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

_ASSETS = Path(__file__).resolve().parent.parent / "libero_yam" / "assets"
_YAM_CFG = _ASSETS / "curobo_configs" / "yam.yml"
_YAM_URDF_DIR = _ASSETS / "sim_models" / "i2rt_yam" / "urdf"


def _wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _pick_nearest(q_solutions: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    dq = _wrap_to_pi(q_solutions - q_ref[None, :])
    return q_solutions[int(np.argmin(np.sum(dq * dq, axis=-1)))]


def _load_yam_config(tensor_args: TensorDeviceType) -> RobotConfig:
    cfg_dict = load_yaml(str(_YAM_CFG))
    # Patch paths to be absolute so cuRobo can find the URDF + meshes.
    kin = cfg_dict["robot_cfg"]["kinematics"]
    kin["urdf_path"] = str(_YAM_URDF_DIR / "yam.urdf")
    kin["asset_root_path"] = str(_YAM_URDF_DIR)
    return RobotConfig.from_dict(cfg_dict, tensor_args)


def solve_ik(
    target_position: np.ndarray,
    target_quat_wxyz: np.ndarray,
    robot_file: str = "yam.yml",
    tcp_offset: np.ndarray | None = None,
    seed_config: np.ndarray | None = None,
    num_seeds: int = 32,
    position_threshold: float = 0.005,
    rotation_threshold: float = 0.05,
) -> tuple[bool, np.ndarray | None]:
    """Solve IK for the YAM arm.

    If *tcp_offset* is given the target is the desired TCP pose; the solver
    subtracts the offset (expressed in the EE orientation frame) so cuRobo
    solves for the correct link_6 pose.

    Returns ``(success, joint_angles)``.
    """
    tensor_args = TensorDeviceType()
    robot_cfg = _load_yam_config(tensor_args)

    pos = np.asarray(target_position, dtype=np.float64).flatten()
    quat = np.asarray(target_quat_wxyz, dtype=np.float64).flatten()
    if tcp_offset is not None:
        R_ee = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_ee, quat)
        pos = pos - R_ee.reshape(3, 3) @ np.asarray(tcp_offset, dtype=np.float64)

    ik_cfg = IKSolverConfig.load_from_robot_config(
        robot_cfg,
        world_model=None,
        tensor_args=tensor_args,
        num_seeds=num_seeds,
        position_threshold=position_threshold,
        rotation_threshold=rotation_threshold,
        self_collision_check=False,
    )
    ik_solver = IKSolver(ik_cfg)

    goal_pose = Pose(
        position=tensor_args.to_device(torch.from_numpy(pos.astype(np.float32)).unsqueeze(0)),
        quaternion=tensor_args.to_device(torch.from_numpy(quat.astype(np.float32)).unsqueeze(0)),
    )

    retract = None
    if seed_config is not None:
        retract = tensor_args.to_device(
            torch.from_numpy(np.asarray(seed_config, dtype=np.float32).flatten()).unsqueeze(0)
        )

    ik_result = ik_solver.solve_single(goal_pose, retract_config=retract)
    ok = bool(ik_result.success.item()) if ik_result.success is not None else False
    if not ok:
        return False, None

    n_joints = len(robot_cfg.kinematics.cspace.joint_names)
    q_sols = ik_result.solution.detach().cpu().numpy()
    q_sols = np.atleast_2d(q_sols)[:, :n_joints]
    if seed_config is not None:
        q = _pick_nearest(q_sols, np.asarray(seed_config, dtype=np.float32).flatten()[:n_joints])
    else:
        q = q_sols[0]
    return True, q
