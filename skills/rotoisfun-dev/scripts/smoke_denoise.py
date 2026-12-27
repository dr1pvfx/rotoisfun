#!/usr/bin/env python3
"""Check technical denoise and regrain via stdio MCP and CLI with synthetic HALF EXRs."""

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

FIRST, CUT, LAST = 1001, 1005, 1008
DATA = (-4, 3, 128, 96)
DISPLAY = (-7, -1, 136, 106)
SIGMA = .01


def flat(frame):
    # A small offset across the cut leaves both shots close enough for a
    # similarity-based temporal filter to mix them if it ignores the cut.
    return np.array([.18, .24, .31], np.float32) + (.003 if frame >= CUT else 0.)


def write(path, pixels, channels):
    x, y, w, h = DATA
    spec = oiio.ImageSpec(w, h, len(channels), oiio.HALF)
    spec.x, spec.y = x, y
    spec.full_x, spec.full_y, spec.full_width, spec.full_height = DISPLAY
    spec.channelnames = list(channels)
    spec.attribute("PixelAspectRatio", 1.2)
    if channels == "RGBA":
        spec.attribute("ocio:colorspace", "ACEScg")
    out = oiio.ImageOutput.create(str(path))
    require(out and out.open(str(path), spec) and out.write_image(pixels) and out.close(),
            "Cannot create local EXR fixture")


def fixture(root):
    root.mkdir()
    w, h = DATA[2:]
    mask = np.zeros((h, w, 1), np.float32)
    mask[:, :w // 2] = 1.
    for frame in range(FIRST, LAST + 1):
        scene = np.ones((h, w, 4), np.float32)
        scene[..., :3] = flat(frame)
        scene[:12, :, :3] = (-.125, 3.75, 12.5)
        scene[:, :8, 3] = .3125
        left = 20 + 4 * (frame - FIRST)
        scene[60:84, left:left + 18, :3] = (.15, .02, .75)
        scene[0, 0] = (-2.**-24, 2.**-24, 16., 0.)
        write(root / f"off.{frame}.exr", scene, "RGBA")
        write(root / f"mask.{frame}.exr", mask, "A")
        scene[..., :3] += np.random.default_rng(frame).normal(0, SIGMA, (h, w, 3))
        scene[0, 0] = (-2.**-24, 2.**-24, 16., 0.)
        # A plain float32 add-back against 3.75 and 12.5 loses both signs
        # of the smallest HALF subnormal. This pixel is inside the white mask.
        scene[8, 24, 1:3] = (2.**-24, -2.**-24)
        path = root / f"src.{frame}.exr"
        write(path, scene, "RGBA")
        shutil.copyfile(path, root.parent / f"outside.{frame}.exr")


def read(path, *, residual=False, depth=oiio.FLOAT):
    image = oiio.ImageInput.open(str(path))
    require(image, f"Cannot open {path}")
    try:
        spec = image.spec()
        require((spec.x, spec.y, spec.width, spec.height) == DATA and
                (spec.full_x, spec.full_y, spec.full_width, spec.full_height) == DISPLAY and
                abs(spec.get_float_attribute("PixelAspectRatio") - 1.2) < 1e-6,
                f"Geometry changed at {path}")
        channels = "RGB" if residual else "RGBA"
        names = set(channels)
        if residual:
            names.update(f"roundoff.{c}" for c in channels)
        require(set(spec.channelnames) == names and
                all(spec.channelformat(i).basetype == depth for i in range(len(names))),
                f"Wrong channels or precision at {path}")
        pixels = image.read_image(oiio.FLOAT)
        require(pixels is not None and np.isfinite(pixels).all(), f"Invalid samples at {path}")
        return pixels[..., [spec.channelnames.index(c) for c in channels]]
    finally:
        image.close()


def validate(root, binary, timeout):
    prep = root / "prep"
    require(json.loads((prep / "report.json").read_text()), "Empty denoise report")
    subprocess.run([binary, "--grade-python", sys.executable, "regrain",
                    "--source", "prep/clean/clean.####.exr",
                    "--residual", "prep/residual/residual.####.exr",
                    "--first", str(FIRST), "--last", str(LAST), "--output", "restored"],
                   cwd=root, stdout=subprocess.PIPE, timeout=timeout, check=True)
    errors = []
    patch = np.s_[20:50, 16:112, :3]
    for frame in range(FIRST, LAST + 1):
        src = read(root / f"src.{frame}.exr", depth=oiio.HALF)
        name = f"clean/clean.{frame}.exr"
        clean = read(prep / name)
        residual = f"residual/residual.{frame}.exr"
        grain = read(prep / residual, residual=True)
        restored = read(root / "restored/regrain" / f"regrain.{frame}.exr")
        np.testing.assert_array_equal(clean[..., 3], src[..., 3])
        require(clean[6, 32, 0] < -.1 and clean[6, 32, 2] > 12., "Signed or HDR RGB clipped")
        np.testing.assert_array_equal(grain, src[..., :3] - clean[..., :3])
        np.testing.assert_array_equal(restored, src)
        # Compare actual pixels against processing each shot in isolation.
        isolated = root / ("before" if frame < CUT else "after")
        np.testing.assert_array_equal(clean, read(isolated / name))
        np.testing.assert_array_equal(grain, read(isolated / residual, residual=True))
        errors.append([np.mean((img[patch] - flat(frame))**2) for img in (src, clean)])
        off = read(root / f"off.{frame}.exr", depth=oiio.HALF)
        np.testing.assert_array_equal(read(root / "paired" / name), off)
        paired = read(root / "paired" / residual, residual=True)
        np.testing.assert_array_equal(paired, src[..., :3] - off[..., :3])
        masked = read(root / f"masked/regrain/regrain.{frame}.exr")
        split = DATA[2] // 2
        np.testing.assert_array_equal(masked[:, :split], src[:, :split])
        np.testing.assert_array_equal(masked[:, split:], off[:, split:])
    noisy, filtered = np.sqrt(np.mean(errors, axis=0))
    require(filtered < .95 * noisy, "Too little reduction of synthetic flat-field noise")
    return dict(frames=len(errors), flat_rmse_before=float(noisy), flat_rmse_after=float(filtered),
                exact_half_roundtrip=True, isolated_cuts=True, outside_root_rejected=True,
                paired_clean=True, masked_regrain=True)


def exercise(s, root, args):
    s.rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                             clientInfo=dict(name="denoise-smoke", version="1")))
    s.rpc("notifications/initialized", {}, notify=True)
    tools = {t["name"] for t in s.rpc("tools/list", {})["tools"]}
    require({"denoise", "submit_denoise", "regrain", "submit_regrain", "solve_status"} <= tools,
            "Missing MCP plate tools")
    guide = s.call("guide", section="denoise")
    require("regrain" in guide["markdown"].lower(), "Missing plate guide")
    opts = dict(source="src.####.exr", domain="linear", input_space="ACEScg",
                method="temporal", sigma=SIGMA, strength=.75, radius=2)
    full = dict(opts, first=FIRST, last=LAST, cuts=[CUT])
    s.call("denoise", **dict(full, source="../outside.####.exr"), dry_run=True, expect_error="outside")
    s.call("denoise", **full, output="../escaped", expect_error="outside")
    dry = s.call("denoise", **full, dry_run=True, output="prep")
    require(dry["dry_run"] and not (root / "prep").exists(), "Preflight wrote output")
    ticket = s.call("submit_denoise", **full, output="prep")
    while True:
        job = s.call("solve_status", job=ticket["job"])
        if job["state"] != "running":
            break
        time.sleep(.1)
    require(job["state"] == "completed", job.get("error", "Denoise job failed"))
    s.call("denoise", **full, output="prep", expect_error="output directory")
    s.call("denoise", **opts, output="before", first=FIRST, last=CUT - 1)
    s.call("denoise", **opts, output="after", first=CUT, last=LAST)
    paired = dict(source="src.####.exr", domain="linear", input_space="ACEScg",
                  method="paired", first=FIRST, last=LAST, strength=1.)
    s.call("denoise", **paired, clean_source="../outside.####.exr", dry_run=True, expect_error="outside")
    s.call("denoise", **paired, clean_source="off.####.exr", output="paired")
    s.call("regrain", first=FIRST, last=LAST, source="paired/clean/clean.####.exr",
           residual="paired/residual/residual.####.exr", mask="mask.####.exr", output="masked")
    s.call("regrain", first=FIRST, last=FIRST, source="prep/clean/clean.####.exr",
           residual="../outside.####.exr", dry_run=True, expect_error="outside")
    s.call("regrain", first=FIRST, last=FIRST, source="prep/clean/clean.####.exr",
           residual="prep/residual/residual.####.exr", mask="../outside.####.exr",
           dry_run=True, expect_error="outside")
    require(not (root.parent / "escaped").exists(), "Output crossed MCP boundary")
    if args.neural:
        neural = dict(opts, method="neural", first=FIRST, last=CUT - 1, device=args.device)
        result = s.call("denoise", **neural, steps=8, output="neural",
                        save_checkpoint=args.checkpoint)
        if args.checkpoint:
            checkpoint, = result["checkpoints"]
            reuse = s.call("denoise", **neural, checkpoint=checkpoint, output="reuse")
            require(reuse["steps"] == 0, "Inference refitted weights")
            copied = root.parent / "outside.safetensors"
            shutil.copyfile(checkpoint, copied)
            s.call("denoise", **neural, checkpoint=str(copied), dry_run=True, expect_error="outside")
        for frame in range(FIRST, CUT):
            clean = read(root / f"neural/clean/clean.{frame}.exr")
            if args.checkpoint:
                np.testing.assert_array_equal(clean, read(root / f"reuse/clean/clean.{frame}.exr"))
            src = read(root / f"src.{frame}.exr", depth=oiio.HALF)
            grain = read(root / f"neural/residual/residual.{frame}.exr", residual=True)
            np.testing.assert_array_equal(grain, src[..., :3] - clean[..., :3])
            np.testing.assert_array_equal(clean[..., 3], src[..., 3])
            require(np.any(clean[..., :3] != src[..., :3]), "Neural output was unchanged")


def check(args, root):
    fixture(root)
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    binary = str(Path(binary).resolve())
    command = [binary, "--grade-python", sys.executable, "mcp", "--root", str(root)]
    with subprocess.Popen(command, cwd=root, text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        try:
            exercise(Session(proc), root, args)
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not stop cleanly")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
    return dict(validate(root, binary, args.timeout), checkpoint=args.checkpoint, neural_device=args.device if args.neural else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=os.environ.get("ROTOISFUN_BIN", "rotoisfun"))
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--neural", action="store_true", help="Also exercise a short local Torch fit")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Neural fit device")
    parser.add_argument("--checkpoint", action="store_true", help="Save and reload neural weights with safetensors")
    args = parser.parse_args()
    args.neural = args.neural or args.checkpoint
    with tempfile.TemporaryDirectory(prefix="rotoisfun-denoise-") as directory:
        print(json.dumps(check(args, Path(directory).resolve() / "shot")))
