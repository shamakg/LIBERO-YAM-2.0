"""LIBERO-YAM: a BDDL-driven bimanual-YAM simulation benchmark."""
import os
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent

ASSETS_PATH = _PKG_ROOT / "assets"
BDDL_FILES_PATH = _PKG_ROOT / "bddl_files"
INIT_FILES_PATH = _PKG_ROOT / "init_files"
SCENES_PATH = ASSETS_PATH / "scenes"
OBJECTS_PATH = ASSETS_PATH / "objects"
SIM_MODELS_PATH = ASSETS_PATH / "sim_models"

CACHE_DIR = Path(os.environ.get("LIBERO_YAM_CACHE", Path.home() / ".libero_yam" / "cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

__version__ = "0.1.0"
