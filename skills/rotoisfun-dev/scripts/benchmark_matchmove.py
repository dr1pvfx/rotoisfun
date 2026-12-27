#!/usr/bin/env python3
"""Measure matchmove via MCP on the first 48 MiB of TUM freiburg3_long_office_household.bag.

Use a local ROS1 bag or its exact prefix. No ROS runtime, downloads or media in git.
TUM camera convention and calibration: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats
"""

import argparse
import bz2
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time

import cv2 as cv
import numpy as np
import OpenImageIO as oiio
from scipy.spatial.transform import Rotation, Slerp

# Reuse the smoke test client even when invoked with isolated Python (-I).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_grading import Session, require

SIZE = 48 * 1024**2
SHA256 = "2988fb1cda29cb512e4aaecd450b3d4d527a40c9ac61652df11ae4e68456807a"
K = [[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]]


def uint(f):
    return int.from_bytes(f.read(4), "little")


def blob(f):
    return f.read(uint(f))


def records(f, topics):
    """Minimal length-prefixed ROS1 v2 reader for this pinned BZ2 fixture only."""
    while raw := blob(f):
        fields = BytesIO(raw)
        header = {}
        while field := blob(fields):
            key, value = field.split(b"=", 1)
            header[key] = value
        size = uint(f)
        data = f.read(size)
        if len(data) != size:
            return  # The 48 MiB boundary cuts through the final compressed chunk.
        if header[b"op"] == b"\x05":
            yield from records(BytesIO(bz2.decompress(data)), topics)
        elif header[b"op"] == b"\x07":
            topics[header[b"conn"]] = header[b"topic"]
        elif header[b"op"] == b"\x02":
            yield topics[header[b"conn"]], BytesIO(data)


def stamp(f):
    uint(f)  # Sequence number
    return uint(f) + uint(f) * 1e-9, blob(f).decode()


def pose(xyzq):
    p = np.eye(4)
    p[:3, 3] = xyzq[:3]
    p[:3, :3] = Rotation.from_quat(xyzq[3:]).as_matrix()
    return p


def extract(prefix, root):
    rgb, depths, tf = {}, {}, defaultdict(dict)
    prefix.readline()  # ROS bag version
    for topic, f in records(prefix, {}):
        if topic == b"/tf":
            for _ in range(uint(f)):
                t, parent = stamp(f)
                child = blob(f).decode()
                tf[parent, child][t] = struct.unpack("<7d", f.read(56))
        elif topic in (b"/camera/depth/image", b"/camera/rgb/image_color"):
            t, frame = stamp(f)
            h, w, encoding = uint(f), uint(f), blob(f)
            require(frame == "/openni_rgb_optical_frame" and (h, w) == (480, 640), "Unregistered images")
            f.read(5)  # Endianness and row stride, fixed for this fixture.
            if encoding == b"32FC1":
                depths[t] = np.frombuffer(blob(f), "<f4").reshape(h, w, 1)
            else:
                require(encoding == b"bgr8", "Expected BGR8")
                rgb[t] = np.frombuffer(blob(f), "u1").reshape(h, w, 3)

    # Convert the motion capture rigid body into the RGB optical frame.
    chain = ["/kinect", "/openni_camera", "/openni_rgb_frame", "/openni_rgb_optical_frame"]
    sensor = np.eye(4)
    for a, b in zip(chain, chain[1:]):
        values = np.asarray(list(tf[a, b].values()))
        require(np.ptp(values, axis=0).max() < 1e-6, "Unexpected changing sensor calibration")
        sensor = sensor @ pose(values[0])
    gt = tf["/world", "/kinect"]
    times = np.asarray(sorted(gt))
    samples = np.asarray([gt[t] for t in times])
    slerp = Slerp(times, Rotation.from_quat(samples[:, 3:]))
    rows = []
    for t in sorted(rgb):
        d = min(depths, key=lambda x: abs(t - x))
        if abs(t - d) > 0.005 or not times[0] <= t <= times[-1]:
            continue
        i = 1001 + len(rows)
        xyz = [np.interp(t, times, samples[:, j]) for j in range(3)]
        world = pose([*xyz, *slerp(t).as_quat()]) @ sensor
        rows.append(dict(i=i, rgb_stamp=t, depth_stamp=d, world_from_camera=world.tolist()))
        require(cv.imwrite(str(root / f"rgb.{i}.png"), rgb[t]), f"Cannot write RGB frame {i}")
        path = str(root / f"z.{i}.exr")
        z = np.where(np.isfinite(depths[d]), depths[d], 0.0)
        spec = oiio.ImageSpec(640, 480, 1, oiio.FLOAT)
        spec.channelnames = ["Z"]
        writer = oiio.ImageOutput.create(path)
        require(
            writer and writer.open(path, spec) and writer.write_image(z) and writer.close(),
            f"Cannot write depth frame {i}",
        )
    require(len(rows) == 70, "Expected 70 registered RGB and depth pairs")
    (root / "manifest.json").write_text(
        json.dumps(dict(prefix_sha256=SHA256, K=K, frames=rows), indent=2)
    )
    lens = dict(cx=K[0][2], cy=K[1][2], focal_px=K[1][1], squeeze=K[1][1] / K[0][0])
    (root / "tum.json").write_text(json.dumps(lens))
    truth = np.array([row["world_from_camera"] for row in rows])
    return np.linalg.inv(truth[0]) @ truth


def measure(values):
    return dict(
        rmse=float(np.sqrt(np.mean(values**2))),
        median=float(np.median(values)),
        end=float(values[-1]),
        max=float(values.max()),
    )


def benchmark(session, root, mode, truth, native):
    args = dict(
        source="rgb.####.png",
        first=1001,
        last=1070,
        lens="tum.json",
        display_ready=True,
        fps=30,
        mesh_step=4,
        output=mode,
    )
    if mode == "rgbd":
        formats = ["nk", "blender", "houdini", "obj", "usd"] + (["blend", "abc"] if native else [])
        args.update(depth_source="z.####.exr", depth_channel="Z", formats=formats, clean=True)
    else:
        # A monocular trajectory needs one measured distance to recover scale.
        args.update(baseline_m=float(np.linalg.norm(truth[-1, :3, 3])), formats=["usd"])
    dry = session.call("matchmove", dry_run=True, **args)
    require(dry["ready"], dry.get("gate", dry))
    job = session.call("submit_matchmove", **args)["job"]
    while (status := session.call("solve_status", job=job))["state"] == "running":
        time.sleep(0.4)
    require(status["state"] == "completed", status.get("error", status))
    out = root / mode
    pred = np.asarray(json.loads((out / "solution.json").read_text())["poses"])
    require(pred.shape == truth.shape and np.isfinite(pred).all(), "Invalid solved trajectory")
    translation = np.linalg.norm(pred[:, :3, 3] - truth[:, :3, 3], axis=1) * 1000
    rotation = Rotation.from_matrix(pred[:, :3, :3].transpose(0, 2, 1) @ truth[:, :3, :3])
    stats = dict(
        translation_mm=measure(translation), rotation_deg=measure(np.rad2deg(rotation.magnitude()))
    )
    result = dict(stats=stats, baseline_m=args.get("baseline_m"), truth=truth.tolist())
    (out / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({mode: stats}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument(
        "directory", type=Path, help="New directory for extracted frames, solves and scores"
    )
    parser.add_argument("--bin", default="rotoisfun")
    parser.add_argument(
        "--blender", type=Path, help="Local Blender executable for native .blend and .abc"
    )
    parser.add_argument("--mode", choices=("both", "rgbd", "sfm"), default="both")
    args = parser.parse_args()
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    command = [str(Path(binary).resolve()), "--grade-python", sys.executable]
    if args.blender:
        command.extend(["--blender", str(args.blender.resolve(strict=True))])
    with args.bag.open("rb") as source:
        prefix = source.read(SIZE)
    if hashlib.sha256(prefix).hexdigest() != SHA256:
        parser.error("Expected the first 48 MiB of rgbd_dataset_freiburg3_long_office_household.bag")
    root = args.directory.resolve()
    root.mkdir(parents=True)
    truth = extract(BytesIO(prefix), root)
    command.extend(["mcp", "--root", str(root)])
    with subprocess.Popen(
        command, cwd=root, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        watchdog = threading.Timer(600, proc.kill)
        watchdog.start()
        try:
            session = Session(proc)
            session.rpc(
                "initialize",
                dict(
                    protocolVersion="2025-06-18",
                    capabilities={},
                    clientInfo=dict(name="tum-benchmark", version="1"),
                ),
            )
            session.rpc("notifications/initialized", {}, notify=True)
            for mode in (["rgbd", "sfm"] if args.mode == "both" else [args.mode]):
                benchmark(session, root, mode, truth, bool(args.blender))
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not stop cleanly")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
