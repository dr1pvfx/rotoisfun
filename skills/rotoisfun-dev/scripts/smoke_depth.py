#!/usr/bin/env python3
"""Exercise real local MCP depth. Uses a known Z pass unless --model is supplied."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from smoke_grading import Session, np, oiio, require


def fixture(root):
    for frame in range(7):
        camera = np.ones((96, 128, 4), dtype=np.float32)
        camera[:, :, :3] = np.linspace(-.125, 3.75, 128)[None, :, None]
        camera[:, :, 3] = .75
        camera[28:60, 33+frame:55+frame, :3] = .2
        camera[0, 0, 0] = frame
        z = np.full((96, 128, 1), 90000.125, np.float32)
        z[:, :74] = 4.500123
        z[28:60, 33+frame:55+frame] = .75
        for kind, names, data in [("plate", "RGBA", camera), ("range", "Z", z)]:
            spec = oiio.ImageSpec(128, 96, len(names), oiio.FLOAT)
            spec.channelnames = list(names)
            if kind == "plate":
                spec.attribute("ocio:colorspace", "ACEScg")
            path = str(root / f"{kind}.{frame:04d}.exr")
            out = oiio.ImageOutput.create(path)
            require(out and out.open(path, spec) and out.write_image(data) and out.close(),
                    "Cannot create local EXR fixture")
    row = dict(id="depth-shot", source="plate.####.exr", first=0, last=6, cuts=[4])
    (root / "edit.json").write_text(json.dumps(dict(version=1, fps=24, shots=[row])))


def exercise(s, root, args):
    s.rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                            clientInfo=dict(name="depth-smoke", version="1")))
    s.rpc("notifications/initialized", {}, notify=True)
    tools = {t["name"]: t["inputSchema"]["properties"] for t in s.rpc("tools/list", {})["tools"]}
    for tool in ("depth", "grade_prep", "submit_grade_prep"):
        require({"depth_model", "depth_source", "depth_focal_px", "depth_strength"} <= set(tools[tool]),
                "Missing MCP depth controls")
        require("depth_models" not in tools[tool], "Trusted startup paths must stay off the wire")
    opts = dict(conform="edit.json")
    if args.model:
        opts.update(depth_model=args.model, depth_device=args.device)
        if args.focal_px:
            opts["depth_focal_px"] = args.focal_px
        if args.model.startswith("depth-pro-2-"):
            opts.update(depth_window=3, depth_overlap=1)
    else:
        opts["depth_source"] = "range.####.exr"
    dry = s.call("depth", dry_run=True, **opts)
    require(dry["ready"] and dry["preset"] == "depth", dry["missing_depth"])
    require(dry["frames"] == 7 and dry["layers"] == ["depth_near", "depth_mid", "depth_far"],
            "Unexpected depth layout")
    ticket = s.call("submit_grade_prep", output="out", preset="depth", **opts)
    while True:
        job = s.call("solve_status", job=ticket["job"])
        if job["state"] != "running":
            break
        time.sleep(.1)
    require(job["state"] == "completed", job.get("error", "Depth job failed"))
    result = job["result"]
    require(result["verified_files"] == 7, "Missing frame")
    out = root / "out" / "shot_0001"
    qc = [json.loads(r) for r in (out / "qc.jsonl").read_text().splitlines()]
    require(len(qc) == 7 and qc[4]["depth"]["reset"] == "cut", "Cut was not preserved")
    for frame in range(7):
        path = out / "master" / f"shot_0001_master.{frame:04d}.exr"
        image = oiio.ImageInput.open(str(path))
        require(image, "Cannot read depth master")
        try:
            spec = image.spec()
            names = list(spec.channelnames)
            planes = dict(zip(names, image.read_image(oiio.FLOAT).transpose(2, 0, 1)))
            for key in ("Z", "depth_raw.Z"):
                require(spec.channelformat(names.index(key)).basetype == oiio.FLOAT,
                        "Z was reduced to half")
                require(np.isfinite(planes[key]).all() and planes[key].min() > 0, "Invalid metric Z")
            require(spec.channelformat(names.index("R")).basetype == oiio.HALF, "Expected half RGBA")
        finally:
            image.close()
        require(planes["R"][0, 0] == frame and planes["A"].min() == .75,
                "Source changed or slipped against depth")
        if not args.model:
            require(planes["Z"][0, -1] == 90000.125 and planes["depth_raw.Z"][35, 40] == .75,
                    "Metric samples lost")
        np.testing.assert_allclose(sum(planes[k + ".A"] for k in dry["layers"]), 1., atol=.001)
    sheet = s.call("grade_preview", exr=str(path), channels=["Z", "depth_raw.Z", *dry["layers"]],
                   depth_range=[.5, 50])
    require(sheet["samples"][0]["units"] == "meters", "Preview is missing metric statistics")
    return dict(model=args.model or "exr", frames=7, mixed_precision=True, cut_reset=True,
                depth=sheet["samples"][0], flags=result["qc_flags"])


def check(args, root):
    fixture(root)
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    command = [str(Path(binary).resolve()), "--grade-python", sys.executable, "mcp", "--root", str(root)]
    with subprocess.Popen(command, cwd=root, text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        try:
            result = exercise(Session(proc), root, args)
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not stop cleanly")
            return result
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=os.environ.get("ROTOISFUN_BIN", "rotoisfun"))
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--focal-px", type=float)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rotoisfun-depth-") as directory:
        print(json.dumps(check(args, Path(directory).resolve())))
