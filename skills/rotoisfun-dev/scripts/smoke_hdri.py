#!/usr/bin/env python3
"""Exercise local HDRI generation over CLI and real stdio MCP. No models or footage needed."""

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


W, H = 256, 128
PROJECT = "managed.roto"
FRAMES = [1001, 1002, 1003]
LINEAR = "Linear Rec.709 (sRGB)"
BACKGROUND = [3.5, .125, -.25]


def write_exr(path, rgb):
    h, w, c = rgb.shape
    spec = oiio.ImageSpec(w, h, c, oiio.FLOAT)
    spec.attribute("ocio:colorspace", LINEAR)
    out = oiio.ImageOutput.create(str(path))
    require(out and out.open(str(path), spec) and out.write_image(rgb) and out.close(),
            "Cannot create lighting fixture")


def fixture(root):
    rgb = np.full((H, W, 3), BACKGROUND, np.float32)
    rgb[52:76, 100:156] = (64, 32, 16)
    for n in FRAMES:
        write_exr(root / f"plate.{n}.exr", rgb)
    write_exr(root / "bad.exr", rgb[:64])
    write_exr(root.parent / "outside.exr", rgb)
    media = root.parent / "media"
    media.mkdir()
    write_exr(media / "allowed.exr", rgb)
    camera = dict(width=W, height=H, first=20, K=[[128, 0, 127.5], [0, 128, 63.5], [0, 0, 1]],
                  poses=[np.eye(4).tolist()] * 2)
    (root / "camera.json").write_text(json.dumps(camera))
    shutil.copyfile(root / "camera.json", root.parent / "outside.json")
    return media


def read_delivery(result, output, frames):
    require(result["verified"] and Path(result["output"]) == output, "Unexpected HDRI destination")
    saved = json.loads((output / "report.json").read_text())
    require(saved["environment"] == result["environment"] == "environment.exr", "Missing EXR path")
    rows = (output / saved["frame_log"]).read_text().splitlines()
    require([json.loads(r)["frame"] for r in rows] == frames, "Incorrect source frame mapping")
    for key in ("preview", "coverage_mask", "lighting"):
        require((output / saved[key]).read_bytes().startswith(b"\x89PNG"), f"Invalid {key}")
    image = oiio.ImageInput.open(str(output / saved["environment"]))
    require(image, "Cannot reopen lighting EXR")
    try:
        spec = image.spec()
        require((spec.width, spec.height) == (W, H) and spec.format == oiio.FLOAT
                and list(spec.channelnames) == list("RGB")
                and spec.get_string_attribute("ocio:colorspace") == LINEAR,
                "Incorrect lighting dimensions, planes, precision or color")
        rgb = image.read_image(oiio.FLOAT)
        require(np.isfinite(rgb).all(), "Nonfinite lighting")
        return rgb
    finally:
        image.close()


def exchange(s, root):
    """Check the off-host handoff with known RGB, independent of CUDA quality."""
    import cv2 as cv

    image = np.full((1024, 2048, 3), 128, np.uint8)
    image[510:514, 1022:1026] = 255
    require(cv.imwrite(str(root / "sky.png"), image), "Cannot write SDR reference")
    args = dict(source="sky.png", input_space="srgb", projection="latlong")
    prep = s.call("hdri", **args, sdr_expansion="prepare", output="prep")
    original = root / "prep" / prep["diffhdr_input"]
    np.testing.assert_array_equal(cv.imread(str(original)), image)
    vendor = root / "result"
    vendor.mkdir()
    shutil.copyfile(original, vendor / "input_ldr.png")
    mask = image == 255
    require(cv.imwrite(str(vendor / "mask.png"), mask.astype(np.uint8) * 255), "Cannot write mask")
    predicted = np.full(image.shape, ((128 / 255 + .055) / 1.055)**2.4, np.float32)
    predicted[mask] = 64
    write_exr(vendor / "predicted.exr", predicted)
    returned = s.call("hdri", **args, diffhdr_result="result", output="returned")
    require(abs(returned["rgb_max"] - 64) < .02 and returned["kind"] == "diffhdr",
            "Imported DiffHDR highlights did not survive the merge")
    np.testing.assert_array_equal(cv.imread(str(root / "returned" / returned["expansion_mask"])) > 0,
                                  mask)
    shutil.copyfile(original, root.parent / "input_ldr.png")
    s.call("hdri", **args, diffhdr_result="..", dry_run=True, expect_error="outside")
    s.call("hdri", **args, diffhdr_result="result", yaw=90, output="wrong", expect_error="different")
    require(not (root / "wrong").exists(), "Published an unrelated model result")


def exercise(s, root):
    s.rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                             clientInfo=dict(name="hdri-smoke", version="1")))
    s.rpc("notifications/initialized", {}, notify=True)
    tools = {t["name"]: t["inputSchema"]["properties"] for t in s.rpc("tools/list", {})["tools"]}
    controls = {"source", "stills", "project", "holdout", "assess", "camera", "matchmove",
                "exposures", "dry_run", "stride", "sdr_expansion", "diffhdr_result"}
    for tool in ("hdri", "submit_hdri"):
        require(controls <= set(tools[tool]) and not {"stage", "grade_python", "roto"} & set(tools[tool]),
                "Missing HDRI controls or leaked private startup fields")
    require("solve_status" in tools, "Missing MCP status tool")

    exchange(s, root)
    first = "plate.1001.exr"
    s.call("hdri", stills=[first, "../outside.exr"], dry_run=True, expect_error="outside")
    s.call("hdri", source=first, camera="../outside.json", dry_run=True, expect_error="outside")
    s.call("hdri", source=first, exclude="../outside.exr", dry_run=True, expect_error="outside")
    s.call("hdri", source=first, output="../media/escaped", expect_error="outside")
    require(s.call("hdri", source="../media/allowed.exr", dry_run=True)["ready"]
            and not (root.parent / "media/escaped").exists(), "Read-only media boundary failed")

    shot = s.call("init", project=PROJECT, source="plate.####.exr", first=FRAMES[0], last=FRAMES[-1])
    require(Path(shot["manifest"]).is_file(), "Managed project missing manifest")
    points = [{"p": xy} for xy in ((96, 48), (160, 48), (160, 80), (96, 80))]
    shape = dict(id="actor", channel="actor", keys={"1001": dict(points=points)})
    edit = s.call("apply", project=PROJECT, revision=shot["revision"], edits=[dict(op="put", shape=shape)])
    s.call("hdri", project=PROJECT, revision=shot["revision"], dry_run=True, expect_error="revision")
    before = (root / PROJECT).read_bytes()
    options = dict(project=PROJECT, revision=edit["revision"], projection="latlong", width=W,
                   assess=True, stride=2, holdout="actor", fill="black", output="lighting")
    dry = s.call("hdri", **options, dry_run=True)
    output = root / options["output"]
    require(dry["ready"] and dry["frames"] == 2 and dry["source"]["mapped_original"]
            and not output.exists(), "Preflight missed the source mapping or published files")

    ticket = s.call("submit_hdri", **options)
    require(ticket["state"] == "running", "No background HDRI job")
    live = s.call("inspect", project=PROJECT)
    require(live["revision"] == edit["revision"], "Unexpected edit while lighting")
    polls = 0
    while True:
        job = s.call("solve_status", job=ticket["job"])
        polls += 1
        if job["state"] != "running":
            break
        time.sleep(.1)
    require(job["state"] == "completed", job.get("error", "Lighting job incomplete"))
    result = job["result"]
    rgb = read_delivery(result, output, FRAMES[::2])
    require(0 < result["coverage"] < 1 and result["source"]["mapped_original"],
            "Expected a partially held-out original plate")
    np.testing.assert_array_equal(rgb[0, 0], BACKGROUND)
    np.testing.assert_array_equal(rgb[52:76, 100:156], 0)
    require(rgb.max() == BACKGROUND[0], "Foreground leaked into lighting")
    mask = oiio.ImageInput.open(str(output / result["coverage_mask"]))
    require(mask, "Cannot reopen lighting coverage")
    try:
        coverage = mask.read_image(oiio.UINT8)
        require(coverage.shape == (H, W, 1) and coverage[0, 0, 0] == 255
                and not coverage[52:76, 100:156].any(), "Coverage includes excluded pixels")
    finally:
        mask.close()
    scan = result["roto_assessment"]
    require(scan["frames_scanned"] == len(FRAMES) and scan["revision"] == result["revision"]
            and Path(scan["assessment"]) == output / "assessment", "Assessment missed the full shot")
    page = s.call("assess_page", assessment=scan["assessment"], page=1)
    require([f["frame"] for f in page["frames"]] == FRAMES, "Assessment frame mapping changed")

    saved = (output / "report.json").read_bytes()
    s.call("hdri", **options, expect_error="new hdri output")
    require((output / "report.json").read_bytes() == saved, "A repeat job replaced a delivery")
    # The second source has a different display window. No partial output may survive.
    s.call("hdri", stills=[first, "bad.exr"], projection="latlong", width=W, output="failed",
           expect_error="geometry")
    require(not (root / "failed").exists() and not list(root.glob(".hdri-*"))
            and before == (root / PROJECT).read_bytes(), "Staging leak or mutated source project")
    return dict(background_polls=polls, source_frames=result["frames"], assessed=scan["frames_scanned"],
                coverage=result["coverage"], holdout_verified=True, root_checks=True,
                diffhdr_exchange=True, cleanup=True)


def check(args, root):
    root.mkdir()
    media = fixture(root)
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    command = [str(Path(binary).resolve()), "--grade-python", sys.executable]

    def cli(*args_):
        return json.loads(subprocess.check_output(command + ["hdri", *args_, "--width", str(W)],
                                                  cwd=root, timeout=args.timeout))

    stills = cli("--still", "plate.1001.exr", "--still", "plate.1002.exr",
                 "--camera", "camera.json", "--camera-first", "20", "--output", "solved")
    rgb = read_delivery(stills, root / "solved", [0, 1])
    require(stills["alignment"] == "matchmove" and rgb.max() == 64, "Solved stills lost highlights")
    movie = "skipped (FFmpeg unavailable)"
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        frames = np.full((3, H, W, 3), 128, np.uint8)
        frames[0] = 0
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", "24", "-i", "pipe:0", "-c:v", "png", "clip.mov"],
                       cwd=root, input=frames.tobytes(), timeout=args.timeout, check=True)
        result = cli("--source", "clip.mov", "--first", "1", "--last", "2",
                     "--projection", "latlong", "--input-space", "srgb", "--output", "movie")
        rgb = read_delivery(result, root / "movie", [1, 2])
        np.testing.assert_allclose(rgb, ((128 / 255 + .055) / 1.055)**2.4, atol=3e-5)
        movie = result["frames"]

    command.extend(["--grade-media", str(media), "mcp", "--root", str(root)])
    with subprocess.Popen(command, cwd=root.parent, text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        try:
            result = exercise(Session(proc), root)
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not stop cleanly")
            return dict(camera_frames=stills["frames"], movie_frames=movie, **result)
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
    with tempfile.TemporaryDirectory(prefix="rotoisfun-hdri-") as directory:
        print(json.dumps(check(args, Path(directory).resolve() / "shot")))
