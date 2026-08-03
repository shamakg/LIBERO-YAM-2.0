"""Controller tuning config.

Defaults match `robots_realtime/robot_configs/yam/left.yaml` (and right.yaml;
the two are symmetric on these fields). These override the stiffer XML defaults
at env construction time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Values lifted from robots_realtime/robot_configs/yam/left.yaml.
# kp/kd ordering is [joint1..6, gripper]. Gripper limits live elsewhere.
_YAML_KP = np.array([80, 80, 80, 10, 10, 10, 20], dtype=float)
_YAML_KD = np.array([5, 5, 5, 1.5, 1.5, 1.5, 0.5], dtype=float)
# 6 arm joints; gripper is [0, 1] and handled separately.
_YAML_ARM_LIMITS = np.array(
    [
        [-2.09, 3.14],
        [0.00, 3.14],
        [0.05, 3.14],
        [-1.35, 1.35],
        [-1.50, 1.50],
        [-2.00, 2.00],
    ],
    dtype=float,
)


@dataclass
class YamControlConfig:
    """Per-arm kp/kd + arm-joint soft limits. Symmetric across left/right."""

    kp: np.ndarray = field(default_factory=lambda: _YAML_KP.copy())  # (7,)
    kd: np.ndarray = field(default_factory=lambda: _YAML_KD.copy())  # (7,)
    arm_joint_limits: np.ndarray = field(default_factory=lambda: _YAML_ARM_LIMITS.copy())  # (6, 2)

    def __post_init__(self):
        self.kp = np.asarray(self.kp, dtype=float)
        self.kd = np.asarray(self.kd, dtype=float)
        self.arm_joint_limits = np.asarray(self.arm_joint_limits, dtype=float)
        assert self.kp.shape == (7,), f"kp must be (7,), got {self.kp.shape}"
        assert self.kd.shape == (7,), f"kd must be (7,), got {self.kd.shape}"
        assert self.arm_joint_limits.shape == (6, 2), (
            f"arm_joint_limits must be (6,2), got {self.arm_joint_limits.shape}"
        )

    @classmethod
    def scripted_motion(cls) -> "YamControlConfig":
        """Stiffer gains for scripted/oracle motion in simulation.

        The deployed real-robot gains (kp=10 on wrists) are tuned for
        compliance and safety on hardware; for scripted position control in
        sim they produce large tracking errors. These gains match the config
        used in scripts/demo_oracle_pick.py. Pass the result to ControlEnv
        and also call ``relax_actuator_forcerange`` so the higher kp doesn't
        saturate the XML ±28 Nm caps.
        """
        return cls(
            kp=np.array([250, 250, 250, 120, 120, 120, 80], dtype=float),
            kd=np.array([12, 12, 12, 5, 5, 5, 2], dtype=float),
        )
