"""Run in a fresh, licensed Nuke terminal on a trusted rotoisfun export."""

import json
import math
from pathlib import Path
import sys

import nuke


def check_control(control, frame, expected, label):
    xy = control.getPosition(frame)
    if not all(
        math.isclose(value, target, rel_tol=1e-6, abs_tol=0.001)
        for value, target in zip((xy.x, xy.y), expected)
    ):
        raise ValueError(f"{label} at {frame}: got {xy}, expected {expected}")


def verify(project_path, script_path):
    project = json.loads(Path(project_path).read_text(encoding="utf-8"))
    nuke.scriptOpen(str(Path(script_path).resolve()))
    root = nuke.root()
    assert root.width() == project["width"] and root.height() == project["height"]
    assert root.firstFrame() == project["first"] and root.lastFrame() == project["last"]
    assert nuke.toNode("RIF_alpha") is not None
    curves = {r.name(): r["curves"] for r in nuke.allNodes("Roto")}
    for index, shape in enumerate(project.get("shapes", [])):
        if not shape.get("enabled", True):
            continue
        name = next(n for n in curves if n.startswith(f"RIF_shape_{index}_"))
        spline = curves.pop(name).rootLayer[0]
        for frame, key in shape["keys"].items():
            assert len(spline) == len(key["points"]), (name, frame)
            for i, point in enumerate(key["points"]):
                x, y = point["p"]
                check_control(spline[i].center, int(frame), (x, project["height"] - y), name)
                for handle, attr in (("i", "leftTangent"), ("o", "rightTangent")):
                    dx, dy = point.get(handle, (0, 0))
                    check_control(getattr(spline[i], attr), int(frame), (dx, -dy), name)
    assert not curves, list(curves)
    print("Verified Nuke format, range, editable splines and keyframe geometry")


verify(*sys.argv[-2:])
