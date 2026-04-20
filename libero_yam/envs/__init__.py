"""Top-level user-facing API for LIBERO-YAM envs."""
from libero_yam.envs.base_object import OBJECTS_DICT, register_object
from libero_yam.envs.control_env import ControlEnv
from libero_yam.envs.mjcf_object import MJCFObject
from libero_yam.envs.problems import PROBLEM_MAPPING, lookup_problem, register_problem
from libero_yam.envs.yam_control_config import YamControlConfig

# Import subpackages to trigger registration side-effects.
from libero_yam.envs import objects as _objects  # noqa: F401
from libero_yam.envs import problems as _problems  # noqa: F401

__all__ = [
    "ControlEnv",
    "MJCFObject",
    "OBJECTS_DICT",
    "PROBLEM_MAPPING",
    "YamControlConfig",
    "lookup_problem",
    "register_object",
    "register_problem",
]
