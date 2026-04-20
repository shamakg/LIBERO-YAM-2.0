"""Negative-path coverage for scene_compose."""
from __future__ import annotations

import pytest

from libero_yam.envs.scene_compose import compose_scene


def test_unregistered_object_raises():
    problem = {
        "problem_name": "libero_yam_tabletop_manipulation",
        "fixtures": {"arena": ["libero_yam_tabletop_base_style"]},
        "objects": {"no_such_category": ["widget"]},
        "initial_state": [],
        "goal_state": [],
        "regions": {},
        "scene_properties": {},
        "language_instruction": "",
        "obj_of_interest": [],
    }
    with pytest.raises(KeyError) as excinfo:
        compose_scene(problem)
    assert "no_such_category" in str(excinfo.value)
