"""Flatten an obj2mjcf-style decomposed-collision MJCF into a self-contained
asset that MJCFObject can load.

obj2mjcf emits XMLs that lean on <default class="visual"/"collision"> blocks.
LIBERO-YAM's MJCFObject namespaces every geom's `class=` attr per-instance
(e.g. yellow_tape__collision) but does NOT rename the <default> class it points
at, so those files fail to compile once composed into a scene. This converter
resolves each geom's class attributes inline and drops the <default> block,
producing the same single-<body name="object"> shape as the other LIBERO-YAM
object assets.

Run: python scripts/flatten_obj2mjcf_collision.py
"""
from __future__ import annotations

import copy
from pathlib import Path
from xml.etree import ElementTree as ET

OBJECTS = Path("/home/shamakg/gap/LIBERO-YAM/libero_yam/assets/objects")

# (source decomp xml, flattened output xml). Output sits next to the meshes so
# the relative file= refs stay valid; MJCFObject resolves them to abs paths.
JOBS = [
    (OBJECTS / "yellow_tape/yellow_tape_decomp/yellow_tape.xml",
     OBJECTS / "yellow_tape/yellow_tape_decomp/yellow_tape_flat.xml"),
    (OBJECTS / "duct_tape/obj2mjcf/duct_tape/duct_tape.xml",
     OBJECTS / "duct_tape/obj2mjcf/duct_tape/duct_tape_flat.xml"),
]


def _class_attr_map(root: ET.Element) -> dict[str, dict]:
    """Map default-class name -> the <geom> attribute dict it defines."""
    out: dict[str, dict] = {}
    default = root.find("default")
    if default is None:
        return out
    for d in default.findall("default"):
        name = d.get("class")
        g = d.find("geom")
        if name and g is not None:
            out[name] = dict(g.attrib)
    return out


def flatten(src: Path, dst: Path) -> None:
    tree = ET.parse(str(src))
    root = tree.getroot()
    classes = _class_attr_map(root)

    new = ET.Element("mujoco", {"model": root.get("model", dst.stem)})
    new.append(copy.deepcopy(root.find("asset")))

    wb = ET.SubElement(new, "worldbody")
    src_outer = root.find("worldbody").find("body")
    outer = ET.SubElement(wb, "body")
    src_inner = src_outer.find("body")
    inner = ET.SubElement(outer, "body", {"name": src_inner.get("name", "object")})

    for g in src_inner.findall("geom"):
        merged = dict(classes.get(g.get("class", ""), {}))
        merged.update({k: v for k, v in g.attrib.items() if k != "class"})
        ET.SubElement(inner, "geom", merged)

    # Carry sites (bottom/top/horizontal_radius) onto the outer body.
    for s in src_outer.findall("site"):
        outer.append(copy.deepcopy(s))

    ET.indent(new, space="  ")
    dst.write_text('<?xml version="1.0" ?>\n' + ET.tostring(new, encoding="unicode"))
    print(f"wrote {dst}  ({len(inner.findall('geom'))} geoms)")


def main():
    for src, dst in JOBS:
        flatten(src, dst)


if __name__ == "__main__":
    main()
