"""Generate two_tape_handover.bddl using bddl_generation_utils.

Run: python scripts/generate_two_tape_handover_bddl.py
"""
from __future__ import annotations

from libero_yam import BDDL_FILES_PATH
from libero_yam.utils.bddl_generation_utils import (
    get_result,
    get_xy_region_kwargs_list_from_regions_info,
    save_to_file,
    tabletop_task_suites_generator,
)

## generation script
SUITE = "libero_yam_tabletop"
# From DEFAULT_TASK_PROMPT in gap/openpi/scripts/dataset_conversion/handover_robosuite_to_lerobot.py
## Work in Progress
LANGUAGE = "Pick up the yellow tape with Arm 0 and hand it over to Arm 1, then place it on top of the duct tape"

# XY regions on the table surface (x_min, y_min, x_max, y_max) in metres.
# Yellow tape: +y side (left arm's side).
# Duct tape:   -y side (right arm's side).
REGIONS = {
    "yellow_tape_region": {
        "target": "floor",
        "ranges": [(-0.20, 0.25, 0.10, 0.50)],
    },
    "duct_tape_region": {
        "target": "floor",
        "ranges": [(-0.20, -0.50, 0.10, -0.25)],
    },
}

FIXTURES = {"arena": ["libero_yam_tabletop_base_style"]}
OBJECTS  = {"yellow_tape": ["yellow_tape_1"], "duct_tape": ["duct_tape_1"]}
OBJ_OF_INTEREST = ["yellow_tape_1", "duct_tape_1"]

INIT_STATES = [
    ("On", "yellow_tape_1", "yellow_tape_region"),
    ("On", "duct_tape_1",   "duct_tape_region"),
]

# Success = yellow tape placed on top of the duct tape (matches :language).
# Evaluated by LiberoYamTabletop.check_success as: the two bodies are in
# contact AND the yellow tape's center is above the duct tape's center.
# This is fully relative, so it generalizes across tape spawn positions.
GOAL_STATES = [("and", ("On", "yellow_tape_1", "duct_tape_1"))]


def main():
    xy_region_kwargs = get_xy_region_kwargs_list_from_regions_info(REGIONS)

    result = tabletop_task_suites_generator(
        xy_region_kwargs_list=xy_region_kwargs,
        affordance_region_kwargs_list=None,
        fixture_object_dict=FIXTURES,
        movable_object_dict=OBJECTS,
        objects_of_interest=OBJ_OF_INTEREST,
        init_states=INIT_STATES,
        goal_states=GOAL_STATES,
        language=LANGUAGE,
    )

    out_dir = str(BDDL_FILES_PATH / SUITE)
    path = save_to_file(get_result(result), SUITE.upper(), LANGUAGE, folder=out_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
