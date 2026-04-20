"""Arena lookups — resolves arena names in BDDL :fixtures to XML paths."""
from pathlib import Path

from libero_yam import SCENES_PATH


def get_arena_xml(name: str) -> Path:
    """Map a BDDL :fixtures arena name to its XML file."""
    p = SCENES_PATH / f"{name}.xml"
    if not p.exists():
        raise FileNotFoundError(f"Arena XML not found: {p}")
    return p
