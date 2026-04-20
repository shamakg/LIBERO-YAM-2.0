"""Byte-diff test: our libero_yam/sim/env.py must equal upstream's except for
the three planned edits. config.py must be identical.
"""
from __future__ import annotations

import difflib
from pathlib import Path

OURS_PREFIX = Path(__file__).resolve().parents[1] / "libero_yam" / "sim"
UPSTREAM_PREFIX = Path(
    "/mnt/spare-ssd/syu/Yam-sim/robots_realtime/robots_realtime/sim"
)


def _diff(ours: Path, theirs: Path) -> list[str]:
    a = theirs.read_text().splitlines(keepends=False)
    b = ours.read_text().splitlines(keepends=False)
    return list(difflib.unified_diff(a, b, fromfile=str(theirs), tofile=str(ours), n=0))


def test_config_byte_identical():
    ours = OURS_PREFIX / "config.py"
    theirs = UPSTREAM_PREFIX / "config.py"
    if not theirs.exists():
        import pytest; pytest.skip(f"upstream not available: {theirs}")
    assert ours.read_text() == theirs.read_text()


def test_env_diff_is_only_planned_edits():
    ours = OURS_PREFIX / "env.py"
    theirs = UPSTREAM_PREFIX / "env.py"
    if not theirs.exists():
        import pytest; pytest.skip(f"upstream not available: {theirs}")

    allowed_new_substrings = [
        "from libero_yam.sim.config import SimConfig, default_sim_config",
        '_MODELS_DIR = Path(__file__).resolve().parents[1] / "assets" / "sim_models"',
        "_SCENE_XMLS = {}",
    ]
    forbidden_old_substrings = [
        "from robots_realtime.sim.config import SimConfig, default_sim_config",
        '_MODELS_DIR = Path(__file__).parent / "models"',
        "_SCENE_XMLS = {",     # opening brace of old dict literal
        '"bottles":',
        '"red_only":',
        "}",                    # closing brace of old dict literal
    ]

    diff = _diff(ours, theirs)
    minus = [ln[1:].rstrip() for ln in diff if ln.startswith("-") and not ln.startswith("---")]
    plus = [ln[1:].rstrip() for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
    # Ignore blank lines — they're context noise.
    minus = [ln for ln in minus if ln.strip()]
    plus = [ln for ln in plus if ln.strip()]

    for ln in minus:
        stripped = ln.strip()
        assert any(f in ln or f == stripped for f in forbidden_old_substrings), (
            f"Unexpected removal in env.py:\n  -{ln}\nFull diff:\n" + "\n".join(diff)
        )
    for ln in plus:
        assert any(f in ln for f in allowed_new_substrings), (
            f"Unexpected addition in env.py:\n  +{ln}\nFull diff:\n" + "\n".join(diff)
        )
