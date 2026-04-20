"""Problem registry. Individual problem modules use @register_problem."""
PROBLEM_MAPPING: dict[str, type] = {}


def register_problem(target_class):
    key = target_class.problem_name.lower()
    PROBLEM_MAPPING[key] = target_class
    return target_class


def lookup_problem(name: str):
    key = name.lower().replace("-", "_")
    if key not in PROBLEM_MAPPING:
        raise KeyError(
            f"Problem {name!r} not registered. Known: {sorted(PROBLEM_MAPPING.keys())}"
        )
    return PROBLEM_MAPPING[key]


# Import built-in problems so their @register_problem decorators run.
from libero_yam.envs.problems import libero_yam_tabletop_manipulation  # noqa: F401,E402
