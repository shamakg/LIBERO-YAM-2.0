"""BDDL -> composed MuJoCo scene XML.

Loads the base arena XML (chosen by BDDL :fixtures), splices in every
BDDL-declared object as an <MJCFObject>, writes the result to a cache file,
and returns the Path.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import numpy as np

from libero_yam import CACHE_DIR, SIM_MODELS_PATH
from libero_yam.envs.arenas import get_arena_xml
from libero_yam.envs.base_object import OBJECTS_DICT
from libero_yam.envs.mjcf_object import MJCFObject


def compose_scene(problem: dict) -> Path:
    """Build the composed scene for a BDDL problem. Cached by BDDL content hash.

    Caching key: hash of (arena_name, sorted object list, sorted init positions).
    """
    arena_name = _pick_arena_name(problem)
    arena_xml = get_arena_xml(arena_name)

    object_specs = _collect_object_specs(problem)  # list of (name, category, pos, quat)

    cache_key = _hash_key(arena_name, object_specs)
    out_path = CACHE_DIR / f"{arena_name}__{cache_key}.xml"
    if out_path.exists():
        return out_path

    tree = ET.parse(str(arena_xml))
    root = tree.getroot()

    # Strip <keyframe> blocks — upstream ships keyframes sized for the bottle
    # task, which breaks after we add/remove BDDL objects. reset() uses the
    # SimConfig init_q instead, so we don't need the keyframe.
    for kf in root.findall("keyframe"):
        root.remove(kf)

    # Rewrite <compiler meshdir=...> to an absolute path under sim_models so
    # the composed scene can be written anywhere (we cache outside the package
    # tree). Base arena XMLs inherit meshdir="i2rt_yam/assets" from upstream,
    # which is relative to sim_models/ — anchor accordingly.
    compiler = root.find("compiler")
    if compiler is not None and "meshdir" in compiler.attrib:
        current = compiler.attrib["meshdir"]
        abs_meshdir = str((SIM_MODELS_PATH / current).resolve())
        compiler.set("meshdir", abs_meshdir)

    asset_el = _ensure_child(root, "asset")
    default_el = _ensure_child(root, "default")
    worldbody_el = _ensure_child(root, "worldbody")

    seen_asset_keys: set[tuple[str, str]] = _collect_asset_keys(asset_el)
    seen_default_classes: set[str] = {
        d.get("class") for d in default_el.findall("default") if d.get("class")
    }

    for name, category, pos, quat in object_specs:
        cls = OBJECTS_DICT.get(category)
        if cls is None:
            raise KeyError(
                f"BDDL object category {category!r} not registered. "
                f"Known: {sorted(OBJECTS_DICT.keys())}"
            )
        obj: MJCFObject = cls(name=name)

        for a in obj.load_assets():
            key = (a.tag, a.get("name") or a.get("file") or "")
            if key not in seen_asset_keys:
                asset_el.append(a)
                seen_asset_keys.add(key)

        for d in obj.load_defaults():
            cls_name = d.get("class")
            if cls_name and cls_name in seen_default_classes:
                continue
            default_el.append(d)
            if cls_name:
                seen_default_classes.add(cls_name)

        worldbody_el.append(obj.load_body(pos=pos, quat=quat))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_path), xml_declaration=False, encoding="unicode")
    return out_path


# ----------------------------------------------------------------------
# BDDL helpers
# ----------------------------------------------------------------------
def _pick_arena_name(problem: dict) -> str:
    fixtures = problem.get("fixtures", {})
    for category, names in fixtures.items():
        if category == "arena" or names:
            if names:
                return names[0]
            return category
    return "libero_yam_tabletop_base_style"


def _collect_object_specs(problem: dict) -> list[tuple[str, str, tuple, tuple]]:
    """Extract (name, category, pos, quat) for each BDDL :objects entry.

    Positions are resolved in this order per object:
      1. Explicit `(pose X (x y z) (qw qx qy qz))` init atom.
      2. `(on X region_name)` / `(On X region_name)` — place X on the region
         center, with z chosen so the MJCF's `bottom_site` (or min-geom-z
         fallback) lands on the table surface. This makes objects stand
         upright instead of drifting with the bottom half buried in the table.
      3. Default: centered on the table.

    Regions are declared in problem["regions"]; each has `ranges: [[xmin, ymin,
    xmax, ymax], ...]` in TABLE-LOCAL coordinates (origin at the play_table
    top-center). We convert to world by adding the table top (0.6, 0, 0.755).
    """
    objects = problem.get("objects", {})
    regions = problem.get("regions", {})
    init = problem.get("initial_state", [])

    # World position of the play_table top surface.
    TABLE_TOP = np.array([0.6, 0.0, 0.755])
    CLEARANCE_EPS = 0.003  # tiny air gap so objects drop onto the table, not through it

    def _resolve_category(cat: str):
        cls = OBJECTS_DICT.get(cat)
        if cls is None:
            raise KeyError(
                f"BDDL object category {cat!r} not registered. "
                f"Known: {sorted(OBJECTS_DICT.keys())}"
            )
        return cls

    def _region_world_pose(cat: str, name: str, region_name: str):
        """Return (pos, quat) for the category's upright resting pose on the region."""
        reg = regions.get(region_name)
        if reg is None:
            for k, v in regions.items():
                if k.endswith("_" + region_name) or k == region_name:
                    reg = v
                    break
        if reg is None or not reg.get("ranges"):
            return None
        xmin, ymin, xmax, ymax = reg["ranges"][0]
        cls = _resolve_category(cat)
        obj = cls(name=name)
        quat = tuple(getattr(cls, "CATEGORY_DEFAULT_QUAT", (1.0, 0.0, 0.0, 0.0)))
        # bottom_z_offset is computed in the object's LOCAL frame (before quat
        # is applied). Rotate the bottom_site's local position by the default
        # quat to find the bottom of the oriented mesh in world-up direction.
        world_bot_z = _rotate_z_component(quat, obj.bottom_z_offset())
        lift = max(-world_bot_z, 0.0) + CLEARANCE_EPS
        pos = TABLE_TOP + np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), lift])
        return tuple(pos), quat

    pose_from_name: dict[str, tuple] = {}
    cat_of_name: dict[str, str] = {
        name: cat for cat, names in objects.items() for name in names
    }
    for atom in init:
        if not isinstance(atom, list) or not atom:
            continue
        head = str(atom[0]).lower()
        if head == "pose" and len(atom) >= 4:
            name = atom[1]
            pos = tuple(float(v) for v in atom[2])
            quat = tuple(float(v) for v in atom[3]) if len(atom) >= 4 else (1, 0, 0, 0)
            pose_from_name[name] = (pos, quat)
        elif head == "on" and len(atom) >= 3:
            name, region_name = atom[1], atom[2]
            cat = cat_of_name.get(name)
            if cat is None:
                continue
            pose = _region_world_pose(cat, name, region_name)
            if pose is not None:
                pose_from_name[name] = pose

    specs: list[tuple[str, str, tuple, tuple]] = []
    default_pos = (0.6, 0.0, 0.78)
    default_quat = (1.0, 0.0, 0.0, 0.0)
    for category, names in objects.items():
        for name in names:
            pos, quat = pose_from_name.get(name, (default_pos, default_quat))
            specs.append((name, category, pos, quat))
    return specs


def _hash_key(arena_name: str, object_specs: Iterable) -> str:
    h = hashlib.sha256()
    h.update(arena_name.encode())
    for spec in sorted(object_specs):
        h.update(repr(spec).encode())
    return h.hexdigest()[:12]


def _ensure_child(parent: ET.Element, tag: str) -> ET.Element:
    child = parent.find(tag)
    if child is None:
        child = ET.SubElement(parent, tag)
    return child


def _collect_asset_keys(asset_el: ET.Element) -> set[tuple[str, str]]:
    keys = set()
    for a in asset_el:
        keys.add((a.tag, a.get("name") or a.get("file") or ""))
    return keys


def _rotate_z_component(quat_wxyz: tuple[float, float, float, float], local_z: float) -> float:
    """Return the world-z component of the local point (0, 0, local_z)
    after applying the rotation represented by (w, x, y, z) quat.

    Used to figure out where an object's `bottom_site` ends up after the
    category-level upright rotation, so we can lift the body just enough for
    the rotated bottom to rest on the table.
    """
    w, x, y, z = quat_wxyz
    # Quaternion rotation of (0, 0, local_z): apply v' = q · v · q⁻¹.
    # For (0, 0, z_loc), the world result is:
    #   x_w = 2 * (x*z + w*y) * z_loc
    #   y_w = 2 * (y*z - w*x) * z_loc
    #   z_w = (1 - 2*(x² + y²)) * z_loc
    return (1.0 - 2.0 * (x * x + y * y)) * local_z
