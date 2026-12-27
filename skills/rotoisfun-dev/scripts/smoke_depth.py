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


def selection(frame):
    # Soft left edge extending three pixels past the foreground in the Z pass.
    mask = np.zeros((96, 128), np.float32)
    x = 30 + frame
    mask[28:60, x:x + 25] = 1.
    mask[28:60, x - 1:x + 1] = (.25, .75)
    return mask


def fixture(root, hint=False):
    for frame in range(7):
        camera = np.ones((96, 128, 4), dtype=np.float32)
        camera[:, :, :3] = np.linspace(-.125, 3.75, 128)[None, :, None]
        camera[:, :, 3] = .75
        camera[28:60, 33+frame:55+frame, :3] = .2
        camera[0, 0, 0] = frame
        z = np.full((96, 128, 1), 90000.125, np.float32)
        z[:, :74] = 4.500123
        z[28:60, 33+frame:55+frame] = .75
        images = [("plate", "RGBA", camera), ("range", "Z", z)]
        if hint:
            images.append(("selection", ["selection"], selection(frame)[..., None]))
        for kind, names, data in images:
            spec = oiio.ImageSpec(128, 96, len(names), oiio.FLOAT)
            spec.channelnames = list(names)
            if kind == "plate":
                spec.attribute("ocio:colorspace", "ACEScg")
            path = str(root / f"{kind}.{frame:04d}.exr")
            out = oiio.ImageOutput.create(path)
            require(out and out.open(path, spec) and out.write_image(data) and out.close(),
                    "Cannot create local EXR fixture")
    row = dict(id="depth-shot", source="plate.####.exr", first=0, last=6, cuts=[4])
    if hint:
        row.update(preset="custom", masks={"selection": "selection.####.exr"})
    (root / "edit.json").write_text(json.dumps(dict(version=1, fps=24, shots=[row])))


def check_hint(frame, planes, qc, known_z):
    mask = selection(frame)
    np.testing.assert_array_equal(planes["selection.A"], mask)
    np.testing.assert_allclose(qc["coverage"]["selection"], mask.mean())
    candidate = planes["depth_candidate.A"]
    require(np.isin(candidate, [0., 1.]).all(), "Expected a binary depth suggestion")
    changed = (mask >= .5) != candidate
    np.testing.assert_array_equal(planes["depth_disagree.A"], changed)
    hint = qc["depth"]["hint"]
    require(hint["mask"] == "selection" and hint["changed_pixels"] == int(changed.sum())
            and hint["changed_pixels"] <= hint["supported_pixels"] <= hint["boundary_pixels"],
            "Hint QC disagrees with exported coverage")
    raw = planes["depth_raw.Z"]
    samples = raw[(mask >= .5) & (raw < 1_000_000.)]
    require(hint["samples"] == samples.size, "Wrong selected depth sample count")
    np.testing.assert_allclose([hint["p10_m"], hint["median_m"], hint["p90_m"]],
                               np.percentile(samples, [10, 50, 90]))
    if known_z:
        expected = np.full(mask.shape, 90000.125, np.float32)
        expected[:, :74] = 4.500123
        expected[28:60, 33+frame:55+frame] = .75
        for key in ("Z", "depth_raw.Z"):
            np.testing.assert_array_equal(planes[key], expected)
        np.testing.assert_array_equal(candidate, expected == .75)
        require(hint["changed_pixels"] == 96, "Missed the three-pixel overhang")
    return changed


def exercise(s, root, args):
    s.rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                            clientInfo=dict(name="depth-smoke", version="1")))
    s.rpc("notifications/initialized", {}, notify=True)
    tools = {t["name"]: t["inputSchema"]["properties"] for t in s.rpc("tools/list", {})["tools"]}
    for tool in ("depth", "grade_prep", "submit_grade_prep"):
        require({"depth_model", "depth_source", "depth_focal_px", "depth_strength"} <= set(tools[tool]),
                "Missing MCP depth controls")
        require({"depth_size", "depth_encoder_batch", "depth_precision"} <= set(tools[tool]),
                "Missing MCP depth tuning controls")
        if args.hint:
            require({"depth_hint", "depth_hint_radius"} <= set(tools[tool]), "Missing hint controls")
        require("depth_models" not in tools[tool], "Trusted startup paths must stay off the wire")
    opts = dict(conform="edit.json")
    tuning = {k: getattr(args, k) for k in ("size", "encoder_batch", "precision")
              if getattr(args, k) is not None}
    opts.update({"depth_" + k: v for k, v in tuning.items()})
    if args.model:
        opts.update(depth_model=args.model, depth_device=args.device)
        if args.focal_px:
            opts["depth_focal_px"] = args.focal_px
        if args.model.startswith("depth-pro-2-"):
            opts.update(depth_window=3, depth_overlap=1)
    else:
        opts["depth_source"] = "range.####.exr"
    splits = ["depth_near", "depth_mid", "depth_far"]
    layers = splits.copy()
    if args.hint:
        opts.update(depth_hint="selection", depth_hint_radius=4)
        layers.extend(("depth_candidate", "depth_disagree", "selection"))
    dry = s.call("depth", dry_run=True, **opts)
    require(dry["ready"] and dry["preset"] == "depth", dry["missing_depth"])
    require(dry["frames"] == 7 and dry["layers"] == layers, "Unexpected depth layout")
    plan = dry["preview"][0]["depth"]
    for key, value in tuning.items():
        require(plan.get("input_size" if key == "size" else key) == value, f"Ignored setting {key}")
    if args.hint:
        require(plan["hint"] == "selection" and plan["hint_radius"] == 4 and
                plan["hint_source"] == "depth_raw.Z", "Incorrect hint plan")
    start = time.monotonic()
    ticket = s.call("submit_grade_prep", output="out", preset="depth", **opts)
    while True:
        job = s.call("solve_status", job=ticket["job"])
        if job["state"] != "running":
            break
        time.sleep(.1)
    require(job["state"] == "completed", job.get("error", "Depth job failed"))
    elapsed = time.monotonic() - start
    result = job["result"]
    require(result["verified_files"] == 7, "Missing frame")
    out = root / "out" / "shot_0001"
    qc = [json.loads(r) for r in (out / "qc.jsonl").read_text().splitlines()]
    require(len(qc) == 7 and qc[4]["depth"]["reset"] == "cut", "Cut was not preserved")
    changes = []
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
        np.testing.assert_allclose(sum(planes[k + ".A"] for k in splits), 1., atol=.001)
        if args.hint:
            changes.append(check_hint(frame, planes, qc[frame], not args.model))
    sheet = s.call("grade_preview", exr=str(path), channels=["Z", "depth_raw.Z", *dry["layers"]],
                   depth_range=[.5, 50])
    require(sheet["samples"][0]["units"] == "meters", "Preview is missing metric statistics")
    report = dict(model=args.model or "exr", frames=7, mixed_precision=True, cut_reset=True,
                  elapsed_s=round(elapsed, 3), prediction_size=qc[0]["depth"].get("prediction_size"),
                  tuning={k: plan[k] for k in ("input_size", "encoder_batch", "precision") if k in plan},
                  depth=sheet["samples"][0], flags=result["qc_flags"])
    if args.hint:
        # A channel subset must still consume the hidden input mask. Reuse raw Z
        # so the second pass never runs a model again.
        subset = s.call("grade_prep", preset="custom", mode="masks", conform="edit.json",
                        output="subset", channels=["depth_disagree"], depth_hint="selection",
                        depth_hint_radius=4, depth_channel="depth_raw.Z",
                        depth_source="out/shot_0001/master/shot_0001_master.####.exr")
        require(subset["layers"] == ["depth_disagree"] and subset["verified_files"] == 7,
                "Unexpected hint subset")
        for frame, expected in enumerate(changes):
            path = root / "subset/shot_0001/master" / f"shot_0001_master.{frame:04d}.exr"
            image = oiio.ImageInput.open(str(path))
            require(image, "Cannot read hint subset")
            try:
                names = list(image.spec().channelnames)
                require(set(names) == {*"RGBA", "Z", "depth_raw.Z", "depth_disagree.A"},
                        "Unrequested channels in hint subset")
                pixels = image.read_image(oiio.FLOAT)
                for channel in ("R", "depth_disagree.A"):
                    np.testing.assert_array_equal(pixels[:, :, names.index(channel)], expected)
            finally:
                image.close()
        report.update(hint=qc[0]["depth"]["hint"], subset=subset["layers"])
    return report


def check(args, root):
    fixture(root, args.hint)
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
    parser.add_argument("--hint", action="store_true",
                        help="Check depth hints against a moving soft selection (requires OpenCV)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--focal-px", type=float)
    parser.add_argument("--size", type=int, help="VDA/V2 short side or DA3 long side")
    parser.add_argument("--encoder-batch", type=int, help="VDA encoder images per batch")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), help="VDA inference precision")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rotoisfun-depth-") as directory:
        print(json.dumps(check(args, Path(directory).resolve())))
