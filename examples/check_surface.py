"""Audit the surface export against its solver, without re-running inference.

Install numpy and usd-core. Add OpenEXR to audit maps. No plate is needed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_maps(folder, manifest, number):
    import OpenEXR

    def planes(name, shape, keys):
        file = OpenEXR.File(str(folder / f"{name}.{number:04}.exr"), separate_channels=True)
        data = {key: value.pixels for key, value in file.channels().items()}
        require(set(data) == set(keys.split()), f"Unexpected {name} channels on {number}")
        for key, ch in data.items():
            require(ch.dtype == np.float32 and ch.shape == shape and np.isfinite(ch).all(),
                    f"Invalid {key} in {name} on {number}")
        return data

    h, w = manifest["height"], manifest["width"]
    data = planes("surface", (h, w), "R G B A Z st.R st.G st.B uv.R uv.G uv.B")
    sel = data["A"] > 0
    count = int(sel.sum())
    record = {"samples": count}
    if count:
        norm = np.sqrt(sum(data[k][sel] ** 2 for k in "RGB"))
        err = float(np.max(np.abs(norm - 1)))
        require(err < 0.00001, f"Normal length error on {number}")
        record["normal_error"] = err
        if number == manifest["reference"]:
            y, x = np.where(sel)
            diff = max(float(np.max(abs(data["st.R"][sel] * w - x - 0.5))),
                       float(np.max(abs((1 - data["st.G"][sel]) * h - y - 0.5))))
            require(diff < 0.01, f"Reference ST does not map to the same pixel on {number}")
            record["identity_error_px"] = diff
    if "atlas" in manifest["maps"]:
        n = manifest["maps"]["atlas"]["size"]
        atlas = planes("unwrap", (n, n), "R G B A")
        record["atlas_samples"] = int((atlas["A"] > 0).sum())
    return record


def check_scene(folder, mesh_file, maps):
    track = json.loads(mesh_file.read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    stage = Usd.Stage.Open(str(folder / manifest["scene"]))
    geom = UsdGeom.Mesh(stage.GetPrimAtPath("/Surface/Head"))
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/Surface/Camera"))
    require(stage.GetStartTimeCode() == manifest["first"]
            and stage.GetEndTimeCode() == manifest["last"]
            and np.isclose(stage.GetTimeCodesPerSecond(), manifest["fps"]), "Timing mismatch")
    faces = np.array(geom.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    require(np.array_equal(faces, track["triangles"]), "Position topology changed")
    if track.get("uv"):
        uv = UsdGeom.PrimvarsAPI(geom).GetPrimvar("st")
        require(np.allclose(np.array(uv.Get()), track["uv"]), "UV values changed")
        ids = np.array(uv.GetIndices()).reshape(-1, 3)
        require(np.array_equal(ids, track.get("uv_triangles", track["triangles"])),
                "UV topology changed")
    rows = []
    size = np.array([manifest["width"], manifest["height"]])
    for pose in track["frames"]:
        number = pose["frame"]
        if not manifest["first"] <= number <= manifest["last"]:
            continue
        view = camera.GetCamera(number).frustum
        matrix = np.array(view.ComputeViewMatrix() * view.ComputeProjectionMatrix())
        points = np.array(geom.GetPointsAttr().Get(number))
        clip = np.c_[points, np.ones(len(points))] @ matrix
        ndc = clip[:, :3] / clip[:, 3:4]
        require((abs(ndc[:, 2]) <= 1).all(), f"Camera clips geometry on {number}")
        actual = (ndc[:, :2] * [1, -1] + 1) * size / 2
        k = pose["camera"]
        source = np.array(pose["vertices"])
        if k["projection"] == "perspective":
            source = source / source[:, 2:]
        expected = source[:, :2] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
        err = float(np.max(abs(actual - expected)))
        require(err < 0.01, f"USD projection differs on {number} by {err} pixels")
        row = dict(frame=number, usd_error_px=err, vertices=len(points))
        if maps and manifest.get("maps"):
            row.update(check_maps(folder, manifest, number))
        rows.append(row)
    require(len(rows) == manifest["frames"], "Missing poses")
    return {"frames": len(rows), "positions": sum(r["vertices"] for r in rows),
            "max_usd_error_px": max(r["usd_error_px"] for r in rows), "checks": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mesh", type=Path, help="Defaults to mesh.json in the output folder")
    parser.add_argument("--maps", action="store_true", help="Also read all EXR passes")
    args = parser.parse_args()
    print(json.dumps(check_scene(args.folder, args.mesh or args.folder / "mesh.json", args.maps),
                     indent=2))
