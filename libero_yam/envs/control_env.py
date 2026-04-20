"""LIBERO-YAM user-facing env wrapper.

Wraps the ported MuJoCoYAMEnv with:
  (a) BDDL scene composition on construction.
  (b) Deployed-YAML gain override (pass (a) in plan).
  (c) Arm joint-limit clip before stepping (pass (b) in plan).
  (d) Obs augmentation: adds `joint_vel` (14-D) to the upstream obs dict, keyed
      the same way as `state`. Upstream keys are preserved byte-for-byte.

Action format is identical to upstream. Obs format is a superset.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import mujoco
import numpy as np

from libero_yam.envs.bddl_utils import robosuite_parse_problem
from libero_yam.envs.problems import lookup_problem
from libero_yam.envs.scene_compose import compose_scene
from libero_yam.envs.yam_control_config import YamControlConfig
from libero_yam.sim.env import MuJoCoYAMEnv


class ControlEnv:
    """BDDL-aware wrapper over MuJoCoYAMEnv."""

    def __init__(
        self,
        bddl_file: str | Path,
        *,
        render_cameras: bool = True,
        camera_height: int = 480,
        camera_width: int = 640,
        chunk_dim: int = 30,
        prompt: str | None = None,
        physics_dt: float = 0.002,
        control_decimation: int = 17,
        control_config: YamControlConfig | None = None,
    ):
        self._bddl_file = str(bddl_file)
        self.problem = robosuite_parse_problem(self._bddl_file)
        scene_xml_path = compose_scene(self.problem)

        self.cfg = control_config or YamControlConfig()

        language = self.problem.get("language_instruction", "") or ""
        if not isinstance(language, str):
            language = " ".join(str(x) for x in language)

        self.env = MuJoCoYAMEnv(
            scene_xml=scene_xml_path,
            render_cameras=render_cameras,
            camera_height=camera_height,
            camera_width=camera_width,
            chunk_dim=chunk_dim,
            prompt=prompt if prompt is not None else language,
            physics_dt=physics_dt,
            control_decimation=control_decimation,
        )
        self._apply_yaml_gains()
        self._restore_single_box_prop_inertia()
        self._build_qvel_indices()
        self._limit_warned = False

    # ------------------------------------------------------------------
    # The arena sets compiler boundinertia="0.001"; butter and cream_cheese
    # are thin ~10 g slabs whose real principal inertias are ~1e-6, so
    # MuJoCo clips them up to an isotropic 1e-3. That makes the body behave
    # like a featureless sphere — contact torque spins it forever. Detect
    # single-collision-box props and overwrite body inertia / mass with
    # physical values computed from the box's own size.
    # ------------------------------------------------------------------
    def _restore_single_box_prop_inertia(self):
        m = self.env.model
        density = 1000.0
        for category, names in self.problem.get("objects", {}).items():
            for nm in names:
                inner_bid = mujoco.mj_name2id(
                    m, mujoco.mjtObj.mjOBJ_BODY, f"{nm}__object"
                )
                if inner_bid < 0:
                    continue
                box_gids: list[int] = []
                for gid in range(m.ngeom):
                    if int(m.geom_bodyid[gid]) != inner_bid:
                        continue
                    if int(m.geom_type[gid]) == mujoco.mjtGeom.mjGEOM_BOX:
                        box_gids.append(gid)
                if len(box_gids) != 1:
                    continue
                gid = box_gids[0]
                a, b, c = (float(s) for s in m.geom_size[gid])
                mass = density * 8.0 * a * b * c
                m.body_mass[inner_bid] = mass
                m.body_inertia[inner_bid] = np.array(
                    [
                        mass / 3.0 * (b * b + c * c),
                        mass / 3.0 * (a * a + c * c),
                        mass / 3.0 * (a * a + b * b),
                    ],
                    dtype=np.float64,
                )
                m.body_ipos[inner_bid] = m.geom_pos[gid]
                m.body_iquat[inner_bid] = m.geom_quat[gid]

        problem_name = self.problem.get("problem_name", "libero_yam_tabletop_manipulation")
        try:
            self._problem_cls = lookup_problem(problem_name)(self.problem)
        except KeyError:
            self._problem_cls = lookup_problem("libero_yam_tabletop_manipulation")(self.problem)

    # ------------------------------------------------------------------
    # pass (a): override XML actuator gains with deployed YAML kp/kd
    # ------------------------------------------------------------------
    def _apply_yaml_gains(self):
        model = self.env.model
        for side in ("left", "right"):
            arm_acts = [_act_id(model, f"{side}_joint{j}") for j in range(1, 7)]
            grip_act = _act_id(model, f"{side}_gripper")
            for j, aid in enumerate(arm_acts):
                kp, kd = float(self.cfg.kp[j]), float(self.cfg.kd[j])
                model.actuator_gainprm[aid, 0] = kp
                model.actuator_biasprm[aid, 1] = -kp
                model.actuator_biasprm[aid, 2] = -kd
            kp, kd = float(self.cfg.kp[6]), float(self.cfg.kd[6])
            model.actuator_gainprm[grip_act, 0] = kp
            model.actuator_biasprm[grip_act, 1] = -kp
            model.actuator_biasprm[grip_act, 2] = -kd

    # ------------------------------------------------------------------
    # joint-velocity index map — mirrors env._qpos_indices ordering
    # ------------------------------------------------------------------
    def _build_qvel_indices(self):
        model = self.env.model
        self._qvel_indices: list[int] = []
        for robot_name in self.env.robot_names:
            for j in range(1, 7):
                jnt_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, f"{robot_name}_joint{j}"
                )
                self._qvel_indices.append(int(model.jnt_dofadr[jnt_id]))
            finger_jnt_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"{robot_name}_left_finger"
            )
            self._qvel_indices.append(int(model.jnt_dofadr[finger_jnt_id]))

    # ------------------------------------------------------------------
    # pass (d): augment obs dict with joint_vel (14-D)
    # ------------------------------------------------------------------
    def _augment_obs(self, obs: dict) -> dict:
        qvel = self.env.data.qvel
        jv = np.array([qvel[i] for i in self._qvel_indices], dtype=np.float32)
        obs["joint_vel"] = jv
        return obs

    # ------------------------------------------------------------------
    # pass (b): clip arm commands to YAML joint limits
    # ------------------------------------------------------------------
    def _clip_action(self, action_14d: np.ndarray) -> np.ndarray:
        out = np.asarray(action_14d, dtype=np.float32).copy()
        lo, hi = self.cfg.arm_joint_limits[:, 0], self.cfg.arm_joint_limits[:, 1]
        left_src, right_src = out[0:6].copy(), out[7:13].copy()
        out[0:6] = np.clip(left_src, lo, hi)
        out[7:13] = np.clip(right_src, lo, hi)
        if not self._limit_warned and (
            not np.array_equal(out[0:6], left_src)
            or not np.array_equal(out[7:13], right_src)
        ):
            warnings.warn(
                "YAM: command exceeded joint_limits; clipping. "
                "Future excursions in this env will be silent."
            )
            self._limit_warned = True
        return out

    # ------------------------------------------------------------------
    # Gym-like interface
    # ------------------------------------------------------------------
    def reset(self, state=None):
        obs, info = self.env.reset()
        if state is not None:
            s = np.asarray(state)
            if s.shape == self.env.data.qpos.shape:
                # full qpos override (produced by scripts/generate_init_state.py)
                self.env.data.qpos[:] = s
            else:
                # 14-D state-format override (arm rad + gripper [0,1])
                self.env._set_qpos_from_state(s)
            mujoco.mj_forward(self.env.model, self.env.data)
            obs = self.env.get_obs()
        return self._augment_obs(obs), info

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(
            self.env.chunk_dim, self.env.state_dim
        )
        a = np.stack([self._clip_action(a[i]) for i in range(a.shape[0])], axis=0)
        final_obs, chunk_history, reward, done_flag, trunc, info = self.env.step(a)
        return self._augment_obs(final_obs), chunk_history, reward, done_flag, trunc, info

    def step_single(self, action_14d):
        self.env._step_single(self._clip_action(action_14d))
        done = self._problem_cls.check_success(self.env.model, self.env.data)
        return self._augment_obs(self.env.get_obs()), 0.0, bool(done), False, {}

    def render(self, camera: str | None = None, **kw):
        """If `camera` is None, return `{name: (H,W,3)}` for every registered
        camera. Otherwise render only that camera and return the frame.
        """
        if not self.env._render_cameras_flag:
            raise RuntimeError(
                "render_cameras=False at env construction; offscreen rendering disabled"
            )
        if camera is None:
            return self.env._render_cameras()
        if camera not in self.env.camera_names:
            raise KeyError(
                f"camera {camera!r} not registered. Known: {self.env.camera_names}"
            )
        self.env.renderer.update_scene(self.env.data, camera=camera)
        return self.env.renderer.render().copy()

    def close(self):
        return self.env.close()


def _act_id(model, name: str) -> int:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
        raise KeyError(f"actuator {name!r} not found in model")
    return aid
