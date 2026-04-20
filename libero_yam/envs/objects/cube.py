"""Seed object: a 4 cm red cube.

Registered as category `cube` via @register_object — BDDL :objects can
reference it as `- cube` in task files.
"""
from __future__ import annotations

from libero_yam import OBJECTS_PATH
from libero_yam.envs.base_object import register_object
from libero_yam.envs.mjcf_object import MJCFObject


@register_object
class Cube(MJCFObject):
    def __init__(self, name: str = "cube"):
        super().__init__(xml_path=str(OBJECTS_PATH / "cube.xml"), name=name)
