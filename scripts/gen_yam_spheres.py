"""Generate cuRobo collision spheres for the YAM arm using MORPHIT fitting.

Uses cuRobo's ``fit_spheres_to_mesh`` (MORPHIT algorithm) to produce
mesh-following spheres with variable radii, replacing the old capsule-fit
approach.  Link 6 (gripper) preserves the existing hand-tuned spheres unless
``--refit-link6`` is passed.

Outputs:
  - yam_spheres.yml  (standalone, loaded by the LIBERO-YAM connector)
  - patches the collision_spheres section in yam.yml (loaded by cuRobo bundle)

Usage:
    cd /home/shamakg/gap/graph-as-policy
    source ../env.sh
    uv run python ../LIBERO-YAM/scripts/gen_yam_spheres.py [--refit-link6]
"""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from curobo.sphere_fit import SphereFitType, fit_spheres_to_mesh

SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS = SCRIPT_DIR.parent / "libero_yam" / "assets"
URDF_DIR = ASSETS / "sim_models" / "i2rt_yam" / "urdf"
MJCF = ASSETS / "sim_models" / "i2rt_yam" / "yam.xml"
CUROBO_DIR = ASSETS / "curobo_configs"
OUT_SPHERES = CUROBO_DIR / "yam_spheres.yml"
OUT_YAM = CUROBO_DIR / "yam.yml"

CHAIN = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]
FINGER_LINKS = ["link_left_finger", "link_right_finger"]

LINK_NUM_SPHERES = {
    "base_link": 6,
    "link_1": 5,
    "link_2": 8,
    "link_3": 10,
    "link_4": 6,
    "link_5": 4,
    "link_6": 16,
}

LINK6_HAND_TUNED = [
    {"center": [0.0, 0.0, 0.028], "radius": 0.028},
    {"center": [0.0, 0.0, 0.038], "radius": 0.028},
    {"center": [-0.025, 0.039, 0.052], "radius": 0.012},
    {"center": [0.0, 0.039, 0.052], "radius": 0.012},
    {"center": [0.025, 0.039, 0.052], "radius": 0.012},
    {"center": [-0.025, -0.039, 0.052], "radius": 0.012},
    {"center": [0.0, -0.039, 0.052], "radius": 0.012},
    {"center": [0.025, -0.039, 0.052], "radius": 0.012},
]

# Fingers get no collision STL in the URDF (only a loose bounding box), so the 6
# old hand-tuned spheres covered <20% of the real finger -- a blind spot exactly
# where the two arms meet during the handover, since the other arm is injected as
# these spheres (boxed) for arm-arm avoidance. Instead fit the fingers to their
# REAL collision geometry, which lives in the MuJoCo model as capsules + pad boxes
# under the lf_rot/lf_down (rf_rot/rf_down) sub-bodies. The URDF finger frame
# (rpy 0,pi/2,0) equals the MJCF body quat (1 0 1 0), so spheres fit in the MJCF
# link frame drop straight into the cuRobo link_<side>_finger frame.
FINGER_SEGMENTS = {
    "link_left_finger": ["lf_rot", "lf_down"],
    "link_right_finger": ["rf_rot", "rf_down"],
}
_FINGER_SPACING = 0.012  # axial step of the per-primitive enclosing sphere chain (m)
_FINGER_MERGE = 0.010    # collapse spheres whose centres fall within this (m)


def parse_urdf_collision(urdf: Path):
    """Map link name -> (mesh_filename, origin_xyz, origin_rpy)."""
    root = ET.parse(urdf).getroot()
    out = {}
    for link in root.findall("link"):
        col = link.find("collision")
        if col is None:
            continue
        mesh = col.find("geometry/mesh")
        if mesh is None:
            continue
        origin = col.find("origin")
        xyz = (
            [float(v) for v in origin.get("xyz", "0 0 0").split()]
            if origin is not None
            else [0, 0, 0]
        )
        rpy = (
            [float(v) for v in origin.get("rpy", "0 0 0").split()]
            if origin is not None
            else [0, 0, 0]
        )
        out[link.get("name")] = (mesh.get("filename"), xyz, rpy)
    return out


def origin_matrix(xyz, rpy):
    r, p, y = rpy
    R = (
        Rotation.from_euler("z", y)
        * Rotation.from_euler("y", p)
        * Rotation.from_euler("x", r)
    ).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def fit_link(mesh, num_spheres, iterations=500):
    """Fit spheres to a single link mesh using MORPHIT."""
    # Always use convex hull: the YAM collision STLs are thin shells that
    # break MORPHIT's voxelizer even when technically watertight (near-zero
    # interior volume). Convex hull gives a proper solid for fitting.
    mesh = mesh.convex_hull

    result = fit_spheres_to_mesh(
        mesh,
        num_spheres=num_spheres,
        fit_type=SphereFitType.MORPHIT,
        iterations=iterations,
        compute_metrics=True,
    )
    centers = result.centers.cpu().numpy()
    radii = result.radii.cpu().numpy()

    entries = []
    for i in range(len(centers)):
        if radii[i] < 1e-4:
            continue
        entries.append(
            {
                "center": [round(float(v), 5) for v in centers[i]],
                "radius": round(float(radii[i]), 5),
            }
        )
    return entries, result.metrics


def fit_link6_multi_component(mesh, total_spheres, iterations=500):
    """Fit link_6 (the fork) per connected component instead of one whole-mesh hull.

    link_6's collision STL is two separate fork tines plus a base block (23
    connected components once you count stray sliver triangles; 4 with >=10
    verts). Hulling the WHOLE mesh at once -- the ``fit_link`` thin-shell
    workaround -- merges the tines into one solid block and fills the V-notch
    between them. That notch is load-bearing: it's what lets the tape sit
    cradled in the fork without being flagged as a collision. Hulling each
    component separately fits the true tine/base shapes (full z-extent, right
    x/y footprint) without ever bridging the gap between them.
    """
    comps = [c for c in mesh.split(only_watertight=False) if len(c.vertices) >= 10]
    pairs = [(c, c.convex_hull) for c in comps]
    pairs = [(c, h) for c, h in pairs if h.volume > 1e-8]
    vols = np.array([h.volume for _, h in pairs])
    counts = np.maximum(1, np.round(total_spheres * vols / vols.sum())).astype(int)

    # The two fork tines are connected components in their own right (verified
    # above the base/root by vertex count and volume); by volume they're the
    # 2nd- and 3rd-largest components (the base block is the largest, small
    # mounting bosses/screws are far smaller) -- an ordering, not a spatial
    # threshold, so it doesn't depend on guessing a z or x cutoff.
    tine_order = np.argsort(-vols)[1:3]

    entries = []
    for i, ((comp, hull), n) in enumerate(zip(pairs, counts)):
        # The two tines split along x near x=0 for their whole length (checked
        # at z=0.06..0.14). Even fit per tine's own hull, MorphIt's protrusion
        # tolerance still happily bulges spheres across a gap this thin
        # (~1cm), so clip each tine hard to its own side of x=0 -- the actual
        # notch guarantee, not just "don't merge hulls". clip_plane's hard
        # clamp uses a fixed 0.02 buffer (see _apply_clip_plane), so
        # offset=-0.02 puts the effective boundary at x=0 exactly.
        clip = None
        if i in tine_order:
            sign = 1.0 if comp.vertices[:, 0].mean() > 0 else -1.0
            clip = ((sign, 0.0, 0.0), -0.02)
        result = fit_spheres_to_mesh(
            hull, num_spheres=int(n), fit_type=SphereFitType.MORPHIT,
            iterations=iterations, compute_metrics=True, clip_plane=clip,
        )
        centers = result.centers.cpu().numpy()
        radii = result.radii.cpu().numpy()
        for c, r in zip(centers, radii):
            if r > 1e-4:
                entries.append({"center": [round(float(v), 5) for v in c], "radius": round(float(r), 5)})
    return entries, None


def _capsule_surface(r, h, n=2500):
    """Surface points of a MuJoCo capsule: radius r, half-length h, axis = local z."""
    th = np.random.uniform(0, 2 * np.pi, n)
    z = np.random.uniform(-h, h, n)
    wall = np.c_[r * np.cos(th), r * np.sin(th), z]
    caps = []
    for sign in (1, -1):
        u = np.random.randn(n // 2, 3)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u = u[u[:, 2] * sign >= 0]
        caps.append(u * r + np.array([0, 0, sign * h]))
    return np.concatenate([wall, *caps], axis=0)


def _box_surface(half, n=2500):
    """Surface points of a box with the given half-extents."""
    hs = np.asarray(half)
    p = np.random.uniform(-1, 1, (n, 3)) * hs
    face = np.random.randint(0, 3, n)
    p[np.arange(n), face] = np.random.choice([-1, 1], n) * hs[face]
    return p


def _finger_geom_clouds(model, data, link_body, seg_bodies):
    """Per-geom surface clouds of a finger's collision primitives, in its link frame."""
    lb = model.body(link_body).id
    Rl = data.xmat[lb].reshape(3, 3)
    pl = data.xpos[lb]
    seg_ids = {model.body(b).id for b in seg_bodies}
    clouds = []
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] not in seg_ids:
            continue
        gtype, size = model.geom_type[gid], model.geom_size[gid]
        if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local = _capsule_surface(size[0], size[1])
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            local = _box_surface(size[:3])
        else:
            continue
        Rg = data.geom_xmat[gid].reshape(3, 3)
        clouds.append((((local @ Rg.T + data.geom_xpos[gid]) - pl) @ Rl))
    return clouds


def _fit_chain(points, spacing):
    """Enclosing sphere chain marched along a convex geom's principal axis."""
    c0 = points.mean(0)
    axis = np.linalg.svd(points - c0, full_matrices=False)[2][0]
    t = (points - c0) @ axis
    lo, hi = t.min(), t.max()
    k = max(1, int(np.ceil((hi - lo) / spacing)))
    step = (hi - lo) / k
    out = []
    for i in range(k):
        c = lo + step * (i + 0.5)
        pts = points[np.abs(t - c) <= step * 0.75]
        if len(pts) < 5:
            continue
        cc = pts.mean(0)
        out.append([cc, float(np.linalg.norm(pts - cc, axis=1).max())])
    return out


def _merge_spheres(spheres, dist):
    """Collapse spheres whose centres are within `dist`, growing to enclose both."""
    spheres = [[np.asarray(c, float), r] for c, r in spheres]
    changed = True
    while changed:
        changed = False
        for i in range(len(spheres)):
            for j in range(i + 1, len(spheres)):
                ci, ri = spheres[i]
                cj, rj = spheres[j]
                d = float(np.linalg.norm(ci - cj))
                if d >= dist:
                    continue
                if d + min(ri, rj) <= max(ri, rj):  # one already contains the other
                    spheres[i] = [ci, ri] if ri >= rj else [cj, rj]
                else:
                    r = (d + ri + rj) / 2
                    spheres[i] = [ci + (cj - ci) * (r - ri) / d, r]
                spheres.pop(j)
                changed = True
                break
            if changed:
                break
    return spheres


def fit_finger_spheres():
    """Enclosing collision spheres fit to the real MuJoCo finger geometry."""
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # fingers ride rigidly on link_<side>_finger
    out = {}
    for link, segs in FINGER_SEGMENTS.items():
        spheres = []
        for cloud in _finger_geom_clouds(model, data, link, segs):
            spheres += _fit_chain(cloud, _FINGER_SPACING)
        spheres = _merge_spheres(spheres, _FINGER_MERGE)
        out[link] = [
            {"center": [round(float(v), 5) for v in c], "radius": round(float(r), 5)}
            for c, r in spheres
        ]
    return out


def patch_yam_yml(spheres: dict):
    """Replace the collision_spheres block inside yam.yml."""
    text = OUT_YAM.read_text()
    spheres_yaml = yaml.safe_dump(
        {"collision_spheres": spheres}, default_flow_style=None, sort_keys=False
    )
    indented = "\n".join("    " + line if line.strip() else line for line in spheres_yaml.splitlines())

    pattern = r"(    collision_spheres:\n)(.*?)(\n    \w|\Z)"
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        print("WARNING: could not find collision_spheres block in yam.yml, skipping patch")
        return

    end_marker = match.group(3)
    before = text[: match.start()]
    after = text[match.end() - len(end_marker) :]
    new_text = before + indented + "\n" + end_marker.lstrip("\n") if end_marker.strip() else before + indented + "\n"

    OUT_YAM.write_text(before + indented + "\n" + after)
    print(f"Patched {OUT_YAM}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--refit-link6",
        action="store_true",
        help="Regenerate link_6 spheres with MORPHIT instead of using hand-tuned values",
    )
    ap.add_argument(
        "--iterations",
        type=int,
        default=500,
        help="MORPHIT optimization iterations (default: 500)",
    )
    ap.add_argument(
        "--fingers-only",
        action="store_true",
        help="Only refit the fingers and patch them into the existing configs, "
             "leaving every other link's spheres untouched",
    )
    args = ap.parse_args()

    if args.fingers_only:
        cfg = yaml.safe_load(OUT_SPHERES.read_text())
        for link, entries in fit_finger_spheres().items():
            cfg["collision_spheres"][link] = entries
            r_vals = [e["radius"] for e in entries]
            print(f"{link:22s} {len(entries)} spheres (fit to MJCF finger geometry, "
                  f"r=[{min(r_vals):.4f}..{max(r_vals):.4f}])")
        OUT_SPHERES.write_text(yaml.safe_dump(cfg, default_flow_style=None, sort_keys=False))
        total = sum(len(v) for v in cfg["collision_spheres"].values())
        print(f"\nWrote {OUT_SPHERES} (fingers only) | {total} spheres total")
        patch_yam_yml(cfg["collision_spheres"])
        return

    info = parse_urdf_collision(URDF_DIR / "yam.urdf")

    spheres = {}
    total = 0
    for link in CHAIN:
        if link == "link_6" and not args.refit_link6:
            spheres[link] = LINK6_HAND_TUNED
            print(f"{'link_6':10s} {len(LINK6_HAND_TUNED)} spheres (hand-tuned, use --refit-link6 to regenerate)")
            total += len(LINK6_HAND_TUNED)
            continue

        fname, xyz, rpy = info[link]
        mesh = trimesh.load(URDF_DIR / fname, force="mesh")
        mesh.apply_transform(origin_matrix(xyz, rpy))

        n = LINK_NUM_SPHERES[link]
        if link == "link_6":
            entries, metrics = fit_link6_multi_component(mesh, n, args.iterations)
        else:
            entries, metrics = fit_link(mesh, n, args.iterations)
        spheres[link] = entries
        total += len(entries)

        r_vals = [e["radius"] for e in entries]
        print(
            f"{link:10s} {len(entries)} spheres, "
            f"r=[{min(r_vals):.4f}..{max(r_vals):.4f}]"
        )
        if metrics:
            print(
                f"  coverage={metrics.coverage:.3f}  "
                f"protrusion={metrics.protrusion:.3f}  "
                f"surf_gap={metrics.surface_gap_mean * 1000:.2f}mm  "
                f"vol_ratio={metrics.volume_ratio:.2f}"
            )

    for fname, entries in fit_finger_spheres().items():
        spheres[fname] = entries
        total += len(entries)
        r_vals = [e["radius"] for e in entries]
        print(f"{fname:22s} {len(entries)} spheres (fit to MJCF finger geometry, "
              f"r=[{min(r_vals):.4f}..{max(r_vals):.4f}])")

    all_links = list(CHAIN) + FINGER_LINKS

    ignore = {}
    for i, link in enumerate(CHAIN):
        nbrs = [
            CHAIN[j]
            for j in (i - 2, i - 1, i + 1, i + 2)
            if 0 <= j < len(CHAIN) and j != i
        ]
        ignore[link] = nbrs
    ignore.setdefault("link_5", []).extend(FINGER_LINKS)
    ignore.setdefault("link_6", []).extend(FINGER_LINKS)
    ignore["link_left_finger"] = ["link_5", "link_6", "link_right_finger"]
    ignore["link_right_finger"] = ["link_5", "link_6", "link_left_finger"]

    cfg = {
        "collision_link_names": all_links,
        "collision_sphere_buffer": 0.0,
        "self_collision_ignore": ignore,
        "self_collision_buffer": {link: 0.0 for link in all_links},
        "collision_spheres": spheres,
    }
    OUT_SPHERES.write_text(
        yaml.safe_dump(cfg, default_flow_style=None, sort_keys=False)
    )
    print(f"\nWrote {OUT_SPHERES} | {total} spheres across {len(spheres)} links")

    patch_yam_yml(spheres)


if __name__ == "__main__":
    main()
