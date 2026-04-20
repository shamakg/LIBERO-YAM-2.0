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

    def bottom_z_offset(self) -> float:
        """Return the local-frame z of the bottom-most extent of the object.

        LIBERO-PRO object XMLs conventionally ship a `<site name="bottom_site">`
        that marks the point which should sit on the supporting surface. We
        prefer that; if missing, fall back to the minimum-z of any geom in the
        body (rough, ignores rotation).
        """
        wb = self._root.find("worldbody")
        if wb is None:
            return 0.0
        for el in wb.iter("site"):
            nm = el.get("name", "")
            if nm == "bottom_site" or nm.endswith("_bottom_site"):
                pos = el.get("pos", "0 0 0").split()
                if len(pos) == 3:
                    return float(pos[2])
        # Fallback: scan geoms and take the minimum z pos component.
        z_candidates = []
        for g in wb.iter("geom"):
            pos = g.get("pos")
            if pos:
                parts = pos.split()
                if len(parts) == 3:
                    z_candidates.append(float(parts[2]))
        return min(z_candidates) if z_candidates else 0.0


def _fmt(vec: Sequence[float]) -> str:
    arr = np.asarray(vec, dtype=float).ravel()
    return " ".join(f"{v:.6g}" for v in arr)


def _rename_freejoint(body: ET.Element, new_name: str) -> None:
    """If the body has a <freejoint>, set its name to `new_name` for uniqueness."""
    fj = body.find("freejoint")
    if fj is not None:
        fj.set("name", new_name)


_NAMESPACE_REF_ATTRS = ("mesh", "material", "texture", "target", "class")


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
