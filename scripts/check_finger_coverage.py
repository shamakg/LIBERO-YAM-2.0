"""Check whether the cuRobo finger spheres cover the REAL finger geometry.

The URDF gives each finger only a crude bounding box, so check_sphere_coverage
can't grade the fingers. The true finger collision shape lives in the MuJoCo
model (capsules for the knuckle, boxes for the pad, nested under lf_rot/lf_down).
The URDF finger frame (rpy 0,pi/2,0) matches the MJCF body quat (1 0 1 0), so the
cuRobo spheres (defined in the URDF link_<side>_finger frame) and the MuJoCo geoms
share a frame and compare directly.

This loads the MJCF, expresses every finger collision geom in the finger-link
frame, samples their surfaces, and asks what fraction sits inside a cuRobo sphere.

Usage:
    cd /home/shamakg/gap/graph-as-policy && source ../env.sh
    uv run --no-sync python ../LIBERO-YAM/scripts/check_finger_coverage.py [--render]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

ASSETS = Path(__file__).resolve().parent.parent / "libero_yam" / "assets"
MJCF = ASSETS / "sim_models" / "i2rt_yam" / "yam.xml"
SPHERES = ASSETS / "curobo_configs" / "yam_spheres.yml"

SIDES = {
    "link_left_finger": ["link_left_finger", "lf_rot", "lf_down"],
    "link_right_finger": ["link_right_finger", "rf_rot", "rf_down"],
}


def capsule_points(r, h, n=1500):
    """Surface of a MuJoCo capsule: radius r, half-length h, axis = local z."""
    pts = []
    # cylinder wall
    m = n // 2
    th = np.random.uniform(0, 2 * np.pi, m)
    z = np.random.uniform(-h, h, m)
    pts.append(np.c_[r * np.cos(th), r * np.sin(th), z])
    # two hemisphere caps
    for sign in (1, -1):
        k = n // 4
        u = np.random.randn(k, 3)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u = u[u[:, 2] * sign >= 0]
        pts.append(u * r + np.array([0, 0, sign * h]))
    return np.concatenate(pts, axis=0)


def box_points(half, n=1500):
    """Surface of a box with given half-extents."""
    hs = np.asarray(half)
    p = np.random.uniform(-1, 1, (n, 3)) * hs
    face = np.random.randint(0, 3, n)
    sign = np.random.choice([-1, 1], n)
    p[np.arange(n), face] = sign * hs[face]
    return p


def finger_geom_points(model, data, bodies):
    """All collision-geom surface points for one finger, in that finger's link frame."""
    link_bid = model.body(bodies[0]).id
    Rl = data.xmat[link_bid].reshape(3, 3)
    pl = data.xpos[link_bid]
    body_ids = {model.body(b).id for b in bodies}
    pts = []
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] not in body_ids:
            continue
        gtype = model.geom_type[gid]
        size = model.geom_size[gid]
        if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local = capsule_points(size[0], size[1])
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            local = box_points(size[:3])
        else:
            continue  # skip the 0.6mm sphere_collision contact points (negligible)
        Rg = data.geom_xmat[gid].reshape(3, 3)
        pg = data.geom_xpos[gid]
        world = local @ Rg.T + pg
        pts.append((world - pl) @ Rl)  # into link frame
    return np.concatenate(pts, axis=0)


def coverage(points, centers, radii):
    d = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2) - radii[None, :]
    nearest = d.min(axis=1)
    return (nearest <= 0).mean(), np.clip(nearest, 0, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spheres", type=Path, default=SPHERES)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("/tmp/cov"))
    args = ap.parse_args()
    np.random.seed(0)

    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # qpos=0 (finger displacement rides along rigidly)

    spheres = yaml.safe_load(args.spheres.read_text())["collision_spheres"]

    print(f"Spheres: {args.spheres}\n")
    print(f"{'finger':18s} {'nsph':>4s} {'coverage':>9s} {'exp>2mm':>8s} {'exp>5mm':>8s} {'gap_max':>8s}")
    print("-" * 60)
    results = {}
    for side, bodies in SIDES.items():
        pts = finger_geom_points(model, data, bodies)
        entries = spheres[side]
        centers = np.array([e["center"] for e in entries], float)
        radii = np.array([e["radius"] for e in entries], float)
        cov, gap = coverage(pts, centers, radii)
        e2, e5 = (gap > 0.002).mean(), (gap > 0.005).mean()
        print(f"{side:18s} {len(entries):>4d} {cov*100:>8.1f}% {e2*100:>7.1f}% {e5*100:>7.1f}% {gap.max()*1000:>6.1f}mm")
        results[side] = (pts, centers, radii, gap)

    if args.render:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        args.out.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(13, 6))
        for i, (side, (pts, centers, radii, gap)) in enumerate(results.items()):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            exp = gap > 0.002
            ax.scatter(*pts[~exp].T, s=2, c="#4caf50", alpha=0.3)
            ax.scatter(*pts[exp].T, s=6, c="red", alpha=0.7)
            for c, r in zip(centers, radii):
                u = np.linspace(0, 2 * np.pi, 12); v = np.linspace(0, np.pi, 12)
                ax.plot_wireframe(c[0] + r*np.outer(np.cos(u), np.sin(v)),
                                  c[1] + r*np.outer(np.sin(u), np.sin(v)),
                                  c[2] + r*np.outer(np.ones_like(u), np.cos(v)),
                                  color="#3a7bd5", linewidth=0.4, alpha=0.4)
            ax.set_box_aspect(np.ptp(pts, axis=0))
            ax.set_title(f"{side}\n{exp.mean()*100:.0f}% of real finger exposed >2mm", fontsize=10)
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        out = args.out / "finger_coverage.png"
        fig.tight_layout(); fig.savefig(out, dpi=115); plt.close(fig)
        print(f"\nwrote {out}")
        print("green = real finger surface covered by a cuRobo sphere, red = exposed, blue = cuRobo spheres")


if __name__ == "__main__":
    main()
