"""Minimal MJCF object wrapper — a robosuite-free replacement for
`robosuite.models.objects.MujocoXMLObject`.

An `MJCFObject` owns a small MJCF fragment (one XML file) describing:
    <mujoco>
      <asset>...mesh/material defs...</asset>
      <default>...class defs...</default>
      <worldbody>
        <body name="..."> ... </body>
      </worldbody>
    </mujoco>

The class parses the file once and exposes:

* `.load_body(pos, quat)` — returns a deep-copied <body> element, with the
  outer body's name rewritten to `self.name` and its pos/quat overridden.
* `.load_assets()` / `.load_defaults()` — lists of top-level <asset> / <default>
  children to splice into a parent scene.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence
from xml.etree import ElementTree as ET

import numpy as np


class MJCFObject:
    """Wraps a single MJCF object XML fragment.

    Accepts two common shapes:
      (1) `<worldbody><body name="X"><freejoint/> ...<geom/></body></worldbody>`
          — a self-contained freejoint-attached body (e.g. our cube.xml).
      (2) `<worldbody><body><body name="object">...</body>...sites...</body></worldbody>`
          — LIBERO-PRO "scanned/hope" objects: an outer wrapper body (no name,
          pos, quat, or freejoint) around an inner geom body. We add a
          freejoint + rename + set pos/quat on the outer body.
    """

    def __init__(self, xml_path: str | Path, name: str):
        self.xml_path = str(xml_path)
        self.name = name
        tree = ET.parse(self.xml_path)
        self._root = tree.getroot()

    # ------------------------------------------------------------------
    def load_body(
        self,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> ET.Element:
        wb = self._root.find("worldbody")
        if wb is None:
            raise ValueError(f"{self.xml_path}: missing <worldbody>")
        bodies = list(wb.findall("body"))
        if len(bodies) != 1:
            raise ValueError(
                f"{self.xml_path}: expected exactly one top-level <body> under "
                f"<worldbody>, got {len(bodies)}"
            )
        body = copy.deepcopy(bodies[0])
        body.set("name", self.name)
        body.set("pos", _fmt(pos))
        body.set("quat", _fmt(quat))
        # Ensure a <freejoint> exists so the object is dynamic. Add as first
        # child so MuJoCo parses it before the geoms it attaches to.
        existing_fj = body.find("freejoint")
        if existing_fj is not None:
            existing_fj.set("name", f"{self.name}_joint")
        else:
            fj = ET.Element("freejoint", {"name": f"{self.name}_joint"})
            body.insert(0, fj)
        # Namespace mesh/material references so they match the renamed assets
        # returned by load_assets(). And namespace any site/geom/inner-body
        # names so multiple copies of the same object don't collide.
        _namespace_refs(body, self.name)
        return body

    def load_assets(self) -> list[ET.Element]:
        """Return <asset> children with:
          * `file=...` rewritten to absolute paths,
          * `name=...` prefixed with `{self.name}__` to avoid collisions,
          * inter-asset refs (e.g. material's `texture=...`) prefixed likewise."""
        asset = self._root.find("asset")
        if asset is None:
            return []
        out: list[ET.Element] = []
        obj_dir = Path(self.xml_path).parent
        for child in asset:
            c = copy.deepcopy(child)
            file_attr = c.get("file")
            if file_attr and not Path(file_attr).is_absolute():
                c.set("file", str((obj_dir / file_attr).resolve()))
            name_attr = c.get("name")
            if name_attr and not name_attr.startswith(f"{self.name}__"):
                c.set("name", f"{self.name}__{name_attr}")
            for ref in _NAMESPACE_REF_ATTRS:
                v = c.get(ref)
                if v is not None and not v.startswith(f"{self.name}__"):
                    c.set(ref, f"{self.name}__{v}")
            out.append(c)
        return out

    def load_defaults(self) -> list[ET.Element]:
        default = self._root.find("default")
        return [copy.deepcopy(c) for c in default] if default is not None else []

    def bottom_world_z(self, body_quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0)) -> float:
        """Return the minimum world-frame z of the collision geoms relative to
        the body origin, after rotating the body by `body_quat` (w, x, y, z).

        Walks every collision geom under the root <body>, builds a conservative
        set of extremal sample points per geom (box corners, axis-aligned
        extents for spheres/capsules/cylinders), transforms each through the
        geom's own pos/quat and then the body rotation, and returns the lowest
        world-z. Mesh/visual geoms (group="1" or contype=conaffinity=0) are
        skipped. Returns 0.0 if no usable geoms are found.
        """
        wb = self._root.find("worldbody")
        if wb is None:
            return 0.0
        bq = np.asarray(body_quat, dtype=float)
        min_z: float | None = None
        for g in wb.iter("geom"):
            if _is_visual_only(g):
                continue
            corners = _geom_local_extents(g)
            if corners is None:
                continue
            gpos = np.array(
                [float(v) for v in g.get("pos", "0 0 0").split()], dtype=float
            )
            gquat = np.array(
                [float(v) for v in g.get("quat", "1 0 0 0").split()], dtype=float
            )
            # geom-local -> parent body frame: rotate by gquat, translate by gpos
            parent = np.array([_quat_rotate(gquat, c) for c in corners]) + gpos
            # parent body -> world (rotation only, we want z relative to origin)
            world_z = np.array([_quat_rotate(bq, p)[2] for p in parent])
            z = float(world_z.min())
            min_z = z if min_z is None else min(min_z, z)
        return 0.0 if min_z is None else min_z


def _fmt(vec: Sequence[float]) -> str:
    arr = np.asarray(vec, dtype=float).ravel()
    return " ".join(f"{v:.6g}" for v in arr)


def _rename_freejoint(body: ET.Element, new_name: str) -> None:
    """If the body has a <freejoint>, set its name to `new_name` for uniqueness."""
    fj = body.find("freejoint")
    if fj is not None:
        fj.set("name", new_name)


_NAMESPACE_REF_ATTRS = ("mesh", "material", "texture", "target", "class")


def _is_visual_only(geom: ET.Element) -> bool:
    if geom.get("type") == "mesh":
        return True
    if geom.get("group") == "1":
        return True
    if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
        return True
    return False


def _geom_local_extents(geom: ET.Element) -> np.ndarray | None:
    """Return an (N, 3) array of sample points in geom-local frame that bound
    the geom along all axes. Supports box/sphere/capsule/cylinder. Returns None
    for unsupported types."""
    size_attr = geom.get("size", "").split()
    if not size_attr:
        return None
    size = [float(v) for v in size_attr]
    gtype = geom.get("type", "sphere")
    if gtype == "box" and len(size) >= 3:
        sx, sy, sz = size[0], size[1], size[2]
        return np.array(
            [
                [x, y, z]
                for x in (-sx, sx)
                for y in (-sy, sy)
                for z in (-sz, sz)
            ],
            dtype=float,
        )
    if gtype == "sphere" and len(size) >= 1:
        r = size[0]
        return np.array(
            [[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]],
            dtype=float,
        )
    if gtype in ("capsule", "cylinder") and len(size) >= 2:
        r, half_len = size[0], size[1]
        # Principal axis is local z; extents r radially + half_len axially.
        return np.array(
            [
                [r, 0, half_len], [-r, 0, half_len], [0, r, half_len], [0, -r, half_len],
                [r, 0, -half_len], [-r, 0, -half_len], [0, r, -half_len], [0, -r, -half_len],
            ],
            dtype=float,
        )
    return None


def _quat_rotate(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Rotate 3-vector v by quaternion q=(w, x, y, z).

    MuJoCo normalises <body|geom quat="..."> at compile time, so authored
    values like "0.00707 0 0.00707 0" that MuJoCo reads as 90° about Y
    must be treated the same here — otherwise bottom_world_z ignores the
    rotation and lifts the body by the wrong extent.
    """
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n > 0.0 and abs(n - 1.0) > 1e-9:
        w, x, y, z = w / n, x / n, y / n, z / n
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            (1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - w * z) * vy + 2 * (x * z + w * y) * vz,
            2 * (x * y + w * z) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - w * x) * vz,
            2 * (x * z - w * y) * vx + 2 * (y * z + w * x) * vy + (1 - 2 * (x * x + y * y)) * vz,
        ],
        dtype=float,
    )


def _namespace_refs(root: ET.Element, ns: str) -> None:
    """Prefix `ns__` to asset-reference attrs (mesh, material, texture) and to
    non-root `name` attrs so composed scenes don't collide between instances.
    Skips the root element itself (its name/pos/quat is set by load_body) and
    skips any <freejoint> (already named explicitly by load_body)."""
    for el in root.iter():
        if el is root:
            continue
        for attr in _NAMESPACE_REF_ATTRS:
            v = el.get(attr)
            if v is not None and not v.startswith(f"{ns}__"):
                el.set(attr, f"{ns}__{v}")
        nm = el.get("name")
        if nm and el.tag != "freejoint" and not nm.startswith(f"{ns}__"):
            el.set("name", f"{ns}__{nm}")
