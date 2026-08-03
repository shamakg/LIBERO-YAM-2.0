"""Render collision-sphere coverage as PNGs so exposed mesh is visible.

For each requested link: sample the collision mesh, mark points NOT inside any
sphere, and draw two views (matplotlib 3D). Covered surface = light grey,
exposed surface (>2mm outside every sphere) = red, spheres = faint blue.
For link_6 it also prints where the exposure sits (fork notch vs outer faces),
since the notch is deliberately left open for the tape.

Usage:
    cd /home/shamakg/gap/graph-as-policy && source ../env.sh
    uv run --no-sync python ../LIBERO-YAM/scripts/render_sphere_coverage.py \
        --link base_link link_6 [--out /tmp/cov]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from check_sphere_coverage import (  # noqa: E402  (same dir on sys.path)
    DEFAULT_SPHERES, URDF_DIR, coverage, link_mesh, parse_urdf_collision,
)
import yaml


def sphere_wire(ax, c, r, color, n=12):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = c[0] + r * np.outer(np.cos(u), np.sin(v))
    y = c[1] + r * np.outer(np.sin(u), np.sin(v))
    z = c[2] + r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color=color, linewidth=0.3, alpha=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", nargs="+", required=True)
    ap.add_argument("--spheres", type=Path, default=DEFAULT_SPHERES)
    ap.add_argument("--out", type=Path, default=Path("/tmp/cov"))
    ap.add_argument("--samples", type=int, default=25000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import trimesh
    info = parse_urdf_collision(URDF_DIR / "yam.urdf")
    spheres = yaml.safe_load(args.spheres.read_text())["collision_spheres"]

    for link in args.link:
        entries = spheres[link]
        centers = np.array([e["center"] for e in entries], dtype=float)
        radii = np.array([e["radius"] for e in entries], dtype=float)
        mesh = link_mesh(info, link)
        pts, _ = trimesh.sample.sample_surface(mesh, args.samples)
        _, gap = coverage(pts, centers, radii)
        exposed = gap > 0.002

        fig = plt.figure(figsize=(12, 6))
        for i, (az, el) in enumerate([(45, 25), (135, 15)]):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            cov_pts, exp_pts = pts[~exposed], pts[exposed]
            ax.scatter(*cov_pts.T, s=1, c="#bbbbbb", alpha=0.25)
            ax.scatter(*exp_pts.T, s=3, c="red", alpha=0.6)
            for c, r in zip(centers, radii):
                sphere_wire(ax, c, r, "#3a7bd5")
            ax.view_init(elev=el, azim=az)
            ax.set_box_aspect(np.ptp(pts, axis=0))
            ax.set_title(f"{link}  view {i+1}\n{exposed.mean()*100:.0f}% exposed >2mm", fontsize=9)
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        out = args.out / f"coverage_{link}.png"
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
        print(f"wrote {out}")

        if link == "link_6":
            ep = pts[exposed]
            # fork notch = deliberately-open gap between the two tines, near x~0
            # in the fork region (upper z). Everything else is a genuine gap.
            in_fork = ep[:, 2] > 0.06
            notch = in_fork & (np.abs(ep[:, 0]) < 0.012)
            print(f"  link_6 exposed points: {len(ep)}")
            print(f"    in fork region (z>60mm): {in_fork.mean()*100:.0f}%")
            print(f"    near notch centreline (|x|<12mm, in fork): {notch.mean()*100:.0f}% "
                  f"<- intended open notch")
            print(f"    elsewhere (genuine blind spots): {(~notch).mean()*100:.0f}%")


if __name__ == "__main__":
    main()
