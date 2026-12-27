#!/usr/bin/env python3
"""Measure the camera, independently of object deformation, on identical TUM frames."""

import argparse
import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_matchmove as tum


def scores(pred, truth):
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid camera count or pose")
    # Anchor only at frame zero. No trajectory fit or post-hoc similarity alignment.
    delta = np.linalg.norm(pred[:, :3, 3] - truth[:, :3, 3], axis=1)
    rot = Rotation.from_matrix(pred[:, :3, :3].transpose(0, 2, 1) @ truth[:, :3, :3])
    return {"center_mm": tum.measure(1000 * delta), "angle_deg": tum.measure(np.rad2deg(rot.magnitude()))}


def prepare(bag, root):
    with bag.open("rb") as stream:
        data = stream.read(tum.SIZE)
    if hashlib.sha256(data).hexdigest() != tum.SHA256:
        raise ValueError("Expected the pinned TUM office bag prefix")
    root.mkdir(parents=True)
    truth = tum.extract(BytesIO(data), root)[::3]
    encoder = cv2.VideoWriter(str(root / "office.mkv"), cv2.VideoWriter_fourcc(*"FFV1"), 10, (640, 480))
    if not encoder.isOpened():
        raise RuntimeError("Need FFV1 in OpenCV")
    try:
        for i in range(len(truth)):
            for plane, ext in (("rgb", "png"), ("z", "exr")):
                src = root / f"{plane}.{1001 + 3 * i}.{ext}"
                (root / f"{plane}.{i:04d}.{ext}").hardlink_to(src)
            encoder.write(cv2.imread(str(root / f"rgb.{i:04d}.png")))
    finally:
        encoder.release()
    print(root / "office.mkv")


def score(root, binary, caches):
    manifest = json.loads((root / "manifest.json").read_text())
    world = np.asarray([r["world_from_camera"] for r in manifest["frames"][::3]])
    truth = np.linalg.inv(world[0]) @ world
    baseline = ["--baseline-m", str(np.linalg.norm(truth[-1, :3, 3]))]
    inputs = [
        "matchmove",
        "--source",
        "rgb.####.png",
        "--first",
        "0",
        "--last",
        str(len(truth) - 1),
        "--fps",
        "10",
        "--display-ready",
        "--format",
        "materialx",
    ]
    calibrated = [*inputs, "--lens", "tum.json"]
    runs = {
        "automatic": inputs + baseline,
        "calibrated": calibrated + baseline,
        "sensor": calibrated + ["--depth-source", "z.####.exr", "--depth-channel", "Z"],
    }
    for cache in caches:
        meta = json.loads((cache / "video_scene.json").read_text())
        name = meta["backend"]
        if (
            name not in ("vggt", "vggt-omega", "4danything")
            or name in runs
            or meta["frames"] != len(truth)
        ):
            raise ValueError("Unexpected or duplicate backend or wrong clip length")
        for i in range(len(truth)):
            src = cv2.imread(str(root / f"rgb.{i:04d}.png"))
            ref = cv2.imread(str(cache / "precompute/frames" / f"{i:04d}.png"))
            if src is None or not np.array_equal(src, ref):
                raise ValueError(f"{name} frame {i} differs from the benchmark RGB")
        runs[name] = ["video-scene", "--backend", "cache", "--source", str(cache.resolve()), *baseline]
    out = root / "comparison"
    out.mkdir()
    summary = {
        "prefix_sha256": manifest["prefix_sha256"],
        "indices": list(range(0, 70, 3)),
        "baseline_m": float(baseline[1]),
        "runs": {},
    }
    for name, args in runs.items():
        dest = out / name
        subprocess.run(
            [binary, "--grade-python", sys.executable, *args, "--mesh-step", "4", "--output", str(dest)],
            cwd=root,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        solution = json.loads((dest / "solution.json").read_text())
        report = json.loads((dest / "report.json").read_text())
        row = scores(np.asarray(solution["poses"]), truth)
        row.update(
            scale=solution["scale"],
            worker_seconds=report["elapsed_seconds"],
            inference=report.get("inference"),
            static_triangles=report["scene"]["static_triangles"],
        )
        summary["runs"][name] = row
        print(name, json.dumps(row), flush=True)
    (out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("bag", type=Path)
    a.add_argument("directory", type=Path)
    b = sub.add_parser("score")
    b.add_argument("directory", type=Path)
    b.add_argument("--bin", type=Path, required=True)
    b.add_argument("--cache", type=Path, action="append", required=True)
    opt = parser.parse_args()
    if opt.action == "prepare":
        prepare(opt.bag, opt.directory.resolve())
    else:
        score(opt.directory.resolve(), str(opt.bin.resolve(strict=True)), opt.cache)
