"""Measure how well yam_spheres.yml covers each link's collision mesh.

Read-only diagnostic (no fitting, no writes). For every link it:
  - samples the collision mesh surface and asks what fraction lies inside
    at least one sphere  (COVERAGE — the thing we don't want gaps in);
  - reports how deep the worst uncovered pockets are (surface gap, mm);
  - samples each sphere's own surface and measures how far it pokes outside
    the mesh's convex hull  (PROTRUSION — spheres ballooning past the arm).

Frames match gen_yam_spheres.py exactly (same URDF collision origin transform),
so the numbers line up with what cuRobo actually collides against.

Usage:
    cd /home/shamakg/gap/graph-as-policy
    source ../env.sh
    uv run --no-sync python ../LIBERO-YAM/scripts/check_sphere_coverage.py \
        [--spheres path/to/yam_spheres.yml] [--samples 60000]
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS = SCRIPT_DIR.parent / "libero_yam" / "assets"
URDF_DIR = ASSETS / "sim_models" / "i2rt_yam" / "urdf"
CUROBO_DIR = ASSETS / "curobo_configs"
DEFAULT_SPHERES = CUROBO_DIR / "yam_spheres.yml"

# Fingers are separate URDF links with their own collision meshes; their
# spheres are hand-tuned, so we still want to grade them.
MESH_LINKS = [
    "base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6",
    "link_left_finger", "link_right_finger",
]


def parse_urdf_collision(urdf: Path):
    """link name -> ('mesh', fname, xyz, rpy) or ('box', size, xyz, rpy)."""
    root = ET.parse(urdf).getroot()
    out = {}
    for link in root.findall("link"):
        col = link.find("collision")
        if col is None:
            continue
        geom = col.find("geometry")
        origin = col.find("origin")
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0, 0, 0]
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0, 0, 0]
        mesh = geom.find("mesh")
        box = geom.find("box")
        if mesh is not None:
            out[link.get("name")] = ("mesh", mesh.get("filename"), xyz, rpy)
        elif box is not None:
            out[link.get("name")] = ("box", [float(v) for v in box.get("size").split()], xyz, rpy)
    return out


def origin_matrix(xyz, rpy):
    r, p, y = rpy
    R = (Rotation.from_euler("z", y) * Rotation.from_euler("y", p) * Rotation.from_euler("x", r)).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def link_mesh(info, link):
    kind, geom, xyz, rpy = info[link]
    if kind == "mesh":
        mesh = trimesh.load(URDF_DIR / geom, force="mesh")
    else:  # box
        mesh = trimesh.creation.box(extents=geom)
    mesh.apply_transform(origin_matrix(xyz, rpy))
    return mesh


def coverage(points, centers, radii):
    """Signed clearance of each point to the sphere set: <=0 means covered.

    Returns (covered_fraction, gap_array) where gap = max(0, dist_to_nearest
    sphere_surface) in metres — the depth of exposed mesh at each point.
    """
    # dist from every point to every sphere surface, then nearest sphere.
    d = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2) - radii[None, :]
    nearest = d.min(axis=1)
    covered = nearest <= 0
    return covered.mean(), np.clip(nearest, 0, None)


def protrusion(centers, radii, hull_query, per_sphere=200):
    """How far sphere surfaces poke outside the mesh convex hull, in metres.

    Hull (not raw mesh) because the collision STLs are thin shells with no
    reliable inside/outside; the hull is what gen fits to, so protrusion past
    it is genuine over-approximation. Returns (max, mean-over-outside-points).
    """
    pts = []
    for c, r in zip(centers, radii):
        u = np.random.randn(per_sphere, 3)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        pts.append(c[None, :] + r * u)
    pts = np.concatenate(pts, axis=0)
    signed = hull_query.signed_distance(pts)  # >0 inside hull, <0 outside
    outside = -signed
    outside = outside[outside > 0]
    if outside.size == 0:
        return 0.0, 0.0, 0.0
    frac = outside.size / len(pts)
    return outside.max(), outside.mean(), frac


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spheres", type=Path, default=DEFAULT_SPHERES)
    ap.add_argument("--samples", type=int, default=60000, help="surface points per link for coverage")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    info = parse_urdf_collision(URDF_DIR / "yam.urdf")
    spheres = yaml.safe_load(args.spheres.read_text())["collision_spheres"]

    print(f"Spheres: {args.spheres}")
    print(f"Surface samples per link: {args.samples}\n")
    print("coverage = surface inside a sphere. exp>2 / exp>5 = surface left "
          "exposed by MORE than 2mm / 5mm\n(shallow slivers are harmless; deep "
          "exposure is a real collision blind spot). protr = spheres past the arm.\n")
    print(f"{'link':18s} {'nsph':>4s} {'coverage':>9s} {'exp>2mm':>8s} {'exp>5mm':>8s} "
          f"{'gap_max':>8s} {'protr_max':>9s}")
    print("-" * 72)

    rows = []
    for link in MESH_LINKS:
        entries = spheres.get(link, [])
        if not entries:
            print(f"{link:18s} {0:>4d}   NO SPHERES")
            continue
        centers = np.array([e["center"] for e in entries], dtype=float)
        radii = np.array([e["radius"] for e in entries], dtype=float)

        mesh = link_mesh(info, link)
        pts, _ = trimesh.sample.sample_surface(mesh, args.samples)
        cov, gap = coverage(pts, centers, radii)
        exp2 = (gap > 0.002).mean()
        exp5 = (gap > 0.005).mean()

        hull_q = trimesh.proximity.ProximityQuery(mesh.convex_hull)
        pmax, pmean, pfrac = protrusion(centers, radii, hull_q)

        print(f"{link:18s} {len(entries):>4d} {cov*100:>8.2f}% {exp2*100:>7.2f}% {exp5*100:>7.2f}% "
              f"{gap.max()*1000:>6.1f}mm {pmax*1000:>7.1f}mm")
        rows.append((exp5, cov, link))

    print("-" * 72)
    rows.sort(reverse=True)
    print("\nBiggest real blind spots (most surface exposed >5mm):")
    for exp5, cov, link in rows[:4]:
        print(f"  {link:18s} {exp5*100:5.2f}% of surface >5mm exposed   (coverage {cov*100:.1f}%)")


if __name__ == "__main__":
    main()
