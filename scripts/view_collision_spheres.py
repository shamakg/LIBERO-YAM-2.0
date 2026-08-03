"""View a YAM cuRobo collision-sphere file in Viser.

Uses curobo's built-in ``RobotBuilder.visualize()`` (no LIBERO-YAM sim
connector needed), so it works for any standalone ``yam_spheres.yml`` --
including stale/backup copies -- by swapping its collision_spheres block
into the current ``yam.yml`` kinematics before rendering.

Usage:
    cd /home/shamakg/gap/graph-as-policy
    source ../env.sh
    uv run --no-sync python ../LIBERO-YAM/scripts/view_collision_spheres.py \
        [--spheres path/to/yam_spheres.yml] [--port 8080] [--meshes]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from curobo.robot_builder import RobotBuilder

_ASSETS = Path(__file__).resolve().parent.parent / "libero_yam" / "assets"
_YAM_URDF_DIR = _ASSETS / "sim_models" / "i2rt_yam" / "urdf"
_YAM_YML = _ASSETS / "curobo_configs" / "yam.yml"
_DEFAULT_SPHERES = _ASSETS / "curobo_configs" / "yam_spheres.yml"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--spheres", type=Path, default=_DEFAULT_SPHERES,
        help="Standalone yam_spheres.yml to view (default: current LIBERO-YAM one)",
    )
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--meshes", action="store_true", help="Also show the collision meshes")
    ap.add_argument(
        "--link", nargs="+", default=None,
        help="Only show spheres for these link(s) (e.g. --link link_6), to "
             "isolate one link from the rest of the arm at whatever pose "
             "the viewer renders",
    )
    args = ap.parse_args()

    # Built directly (not RobotBuilder.from_config) so relative paths resolve
    # against this repo's URDF instead of curobo's own bundled assets dir.
    builder = RobotBuilder(urdf_path=str(_YAM_URDF_DIR / "yam.urdf"), asset_path=str(_YAM_URDF_DIR))
    spheres_data = yaml.safe_load(args.spheres.read_text())
    builder._collision_spheres = spheres_data["collision_spheres"]
    if args.link:
        keep = set(args.link)
        builder._collision_spheres = {
            k: (v if k in keep else []) for k, v in builder._collision_spheres.items()
        }
    builder._self_collision_ignore = spheres_data.get("self_collision_ignore", {})
    builder._self_collision_buffer = spheres_data.get("self_collision_buffer", {})
    # cspace (joint order, retract config) isn't part of a standalone spheres
    # file -- pull it from the current yam.yml bundle regardless of which
    # spheres file is being viewed.
    yam_kinematics = yaml.safe_load(_YAM_YML.read_text())["robot_cfg"]["kinematics"]
    builder._cspace_config = yam_kinematics["cspace"].copy()

    print(f"Viewing spheres from: {args.spheres}")
    builder.visualize(port=args.port, show_meshes=args.meshes, show_spheres=True)
    print(f"Open http://localhost:{args.port}  (Ctrl+C to exit)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
