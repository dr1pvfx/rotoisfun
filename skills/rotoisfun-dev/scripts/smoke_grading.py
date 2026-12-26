#!/usr/bin/env python3
"""Exercise offline grading over real stdio MCP. No models or Resolve connection."""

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

try:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio
except ImportError as exc:
    raise SystemExit(f"Run with numpy, OpenImageIO and opencolorio installed: {exc}")

FIRST, LAST = 1001, 1003
WIDTH, HEIGHT = 32, 24
WINDOW = [-4, 3, WIDTH, HEIGHT]


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def scene(frame):
    # Associated, signed scene RGB, a fractional source alpha and two
    # independently animated grading controls.
    rgba = np.empty((HEIGHT, WIDTH, 4), dtype=np.float32)
    rgba[:] = (1.25, .075, -.0125, .5)
    rgba[:, 14:] = (.2, .5, .7, 1)
    masks = np.zeros((HEIGHT, WIDTH, 2), np.float32)
    x = 4 + 2 * (frame - FIRST)
    masks[3:12, x:x + 8, 0] = .375
    masks[14:22, x:x + 16, 1] = .625
    return rgba, masks


def fixture(root):
    for frame in range(FIRST, LAST + 1):
        for prefix, channels, values in zip(("plate", "selections"),
                                             (list("RGBA"), ["core", "rim"]), scene(frame)):
            path = str(root / f"{prefix}.{frame}.exr")
            spec = oiio.ImageSpec(WIDTH, HEIGHT, len(channels), oiio.FLOAT)
            spec.x = spec.full_x = WINDOW[0]
            spec.y = spec.full_y = WINDOW[1]
            spec.channelnames = channels
            spec.attribute("PixelAspectRatio", 1.2)
            out = oiio.ImageOutput.create(path)
            require(out and out.open(path, spec), "Cannot create OpenEXR fixture")
            require(out.write_image(values) and out.close(), "Cannot write EXR fixture")
    custom = {k: dict(source="selections.%04d.exr", channel=k) for k in ("core", "rim")}
    row = dict(id="shot", source="plate.####.exr", first=FIRST + 1, last=LAST,
               source_first=FIRST, source_last=LAST, record_first=12, record_last=13,
               input_space="ACEScg", masks=custom, preset="custom")
    conform = dict(version=1, fps=24, shots=[row])
    (root / "edit.json").write_text(json.dumps(conform), encoding="utf-8")
    shutil.copyfile(root / "plate.1001.exr", root.parent / "outside.exr")


class Session:
    def __init__(self, process):
        self.proc = process
        self.serial = 0

    def rpc(self, method, params, notify=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            self.serial += 1
            msg["id"] = self.serial
        print(json.dumps(msg), file=self.proc.stdin, flush=True)
        if notify:
            return
        line = self.proc.stdout.readline()
        require(line, f"MCP stopped or timed out during {method}")
        reply = json.loads(line)
        require(reply.get("id") == self.serial and "result" in reply,
                f"Bad response to {method}: {reply.get('error')}")
        return reply["result"]

    def call(self, tool, expect_error=None, **args):
        reply = self.rpc("tools/call", {"name": tool, "arguments": args})
        data = reply.get("structuredContent", {})
        if expect_error:
            require(reply.get("isError") and expect_error in data.get("error", "").lower(),
                    f"Expected {tool} to reject {expect_error}, got {data}")
            return
        require(not reply.get("isError"), f"MCP {tool}: {data}")
        return data


def planes(path, depth):
    image = oiio.ImageInput.open(str(path))
    require(image, f"Cannot reopen {path}")
    try:
        spec = image.spec()
        require(spec.format == depth, f"Wrong sample precision at {path}")
        require([spec.x, spec.y, spec.width, spec.height] == WINDOW and
                [spec.full_x, spec.full_y, spec.full_width, spec.full_height] == WINDOW and
                abs(spec.get_float_attribute("PixelAspectRatio") - 1.2) < 1e-6,
                "Grading pass lost EXR geometry")
        pixels = image.read_image(oiio.FLOAT)
        return {name: pixels[:, :, i] for i, name in enumerate(spec.channelnames)}
    finally:
        image.close()


def validate(result, root, converted):
    first = FIRST if converted else FIRST + 1
    frames = list(range(first, LAST + 1))
    require(result["shots"] == 1 and result["frames"] == len(frames), "Incorrect grading range")
    require(result["verified_files"] == len(frames) * (2 if converted else 1), "Incomplete verification")
    path = Path(result["delivery"])
    require(path == root / "delivery.json", "Delivery outside the selected destination")
    doc = json.loads(path.read_text())
    row, = doc["shots"]
    report = row["grading"]
    logs = [json.loads(line) for line in (root / report["qc_file"]).read_text().splitlines()]
    require([rec["frame"] for rec in logs] == frames, "Incorrect QC frame mapping")
    if converted:
        config = ocio.Config.CreateFromFile(result["config"]["config"])
        processor = config.getProcessor("ACEScg", "ACES2065-1").getDefaultCPUProcessor()
    for entry in row["mattes"]:
        require((entry["first"], entry["last"]) == (first, LAST), "Wrong matte interval")
        for frame in frames:
            file = root / entry["pattern"].replace("####", str(frame))
            output = planes(file, oiio.FLOAT if converted else oiio.HALF)
            rgba, masks = scene(frame)
            if entry["name"] != "master":
                np.testing.assert_array_equal(output["R"], masks[:, :, 0])
                np.testing.assert_array_equal(output["G"], masks[:, :, 1])
                np.testing.assert_array_equal(output["B"], 0)
                np.testing.assert_array_equal(output["A"], 1)
                continue
            for i, channel in enumerate(("core.A", "rim.A")):
                np.testing.assert_array_equal(output[channel], masks[:, :, i])
            if converted:
                straight = np.ascontiguousarray(rgba[:, :, :3] / rgba[:, :, 3:])
                processor.applyRGB(straight)
                expected = straight * rgba[:, :, 3:]
                actual = np.stack([output[c] for c in "RGB"], axis=2)
                np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
                np.testing.assert_array_equal(output["A"], rgba[:, :, 3])
            else:
                np.testing.assert_array_equal(output["R"], masks[:, :, 0])
                np.testing.assert_array_equal(output["G"], masks[:, :, 1])


def exercise(s, root):
    s.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                         "clientInfo": {"name": "rotoisfun-grading-smoke", "version": "1"}})
    s.rpc("notifications/initialized", {}, notify=True)
    names = {t["name"] for t in s.rpc("tools/list", {})["tools"]}
    require({"grade_prep", "grade_preview", "submit_grade_prep", "solve_status", "resolve"} <= names,
            "Missing MCP grading tools")

    s.call("resolve", action="inventory", expect_error="--enable-resolve")
    s.call("grade_prep", current=True, dry_run=True, expect_error="--enable-resolve")
    s.call("grade_prep", source="../outside.exr", dry_run=True, expect_error="outside")
    s.call("grade_prep", conform="edit.json", output="../escaped", expect_error="outside")
    dry = s.call("grade_prep", conform="edit.json", output="unused", dry_run=True)
    require(dry["ready"] and dry["bits"] == 16 and dry["mode"] == "source" and
            dry["preset"] == "beauty" and not dry["packs"] and not dry["full_media"] and
            dry["frames"] == 2 and dry["preview"][0]["preset"] == "custom",
            "Incorrect grading defaults, custom override or dry run")
    require(not (root / "unused").exists(), "Dry run wrote an output")
    base = s.call("grade_prep", conform="edit.json", output="base", mode="masks")
    validate(base, root / "base", False)
    exr = next((root / "base").glob("*/master/*.exr"))
    args = dict(exr=str(exr), channels=["rim", "core"], crop=[0, 0, WIDTH, HEIGHT])
    preview = s.rpc("tools/call", {"name": "grade_preview", "arguments": args})
    require(any(block.get("type") == "image" and block.get("mimeType") == "image/png"
                for block in preview["content"]), "Missing EXR preview PNG")
    samples = preview["structuredContent"]["samples"]
    require([v["max"] for v in samples] == [.625, .375], "Preview read the wrong channels")
    s.call("grade_preview", exr=str(exr), crop=[1, 0, WIDTH, HEIGHT], expect_error="crop")
    s.call("grade_preview", exr=str(exr), channels=["R"], expect_error="missing")
    ticket = s.call("submit_grade_prep", conform="edit.json", full_media=True, output="aces",
                    mode="convert", target_space="ACES2065-1", bits=32, packs=True)
    polls = 0
    while True:
        job = s.call("solve_status", job=ticket["job"])
        polls += 1
        if job["state"] != "running":
            break
        time.sleep(.1)
    require(job["state"] == "completed", job.get("error", "Grading job incomplete"))
    result = job["result"]
    validate(result, root / "aces", True)
    require(not (root.parent / "escaped").exists(), "Output crossed the MCP boundary")
    return dict(trimmed_frames=base["frames"], full_media_frames=result["frames"],
                background_polls=polls, verified_files=base["verified_files"] + result["verified_files"],
                resolve_disabled=True, outside_root_rejected=True, linear_masks=["core.A", "rim.A"])


def check(args, root):
    root.mkdir()
    fixture(root)
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    # Deliberately omit --enable-resolve. Even a regression in the startup gate
    # cannot connect to a real application via this nonexistent interpreter.
    command = [str(Path(binary).resolve()), "--grade-python", sys.executable,
               "--resolve-python", str(root / "no-host"), "mcp", "--root", str(root)]
    with subprocess.Popen(command, cwd=root, text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        try:
            result = exercise(Session(proc), root)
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
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("Use a positive timeout")
    with tempfile.TemporaryDirectory(prefix="rotoisfun-grading-") as directory:
        print(json.dumps(check(args, Path(directory).resolve() / "shot")))
