#!/usr/bin/env python3
"""Exercise the local OCIO CLI and real stdio MCP from floating EXRs to verified matte splits."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

try:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio
except ImportError as exc:
    raise SystemExit(f"Run in the plate environment with numpy, OpenImageIO and opencolorio: {exc}")

FIRST = 1001
LAST = 1003
WIDTH, HEIGHT = 128, 96
DISPLAY = [-20, 7, WIDTH, HEIGHT]
PIXEL_ASPECT = 1.2
BOX = (64, 40)
ALPHA = .375


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def fixture(root):
    # Associated, scene-linear highlights and negative values. The data window
    # moves within a fixed display window with a nonzero, signed origin.
    rgb = np.empty((BOX[1], BOX[0], 3), np.float32)
    rgb[:, :32] = (2.5, .15, -.02)
    rgb[:, 32:] = (.05, .18, .24)
    rgba = np.empty((*rgb.shape[:2], 4), np.float32)
    rgba[:, :, :3] = rgb * ALPHA
    rgba[:, :, 3] = ALPHA
    keys = {}
    for frame in range(FIRST, LAST + 1):
        x, y = 16 + 4 * (frame - FIRST), 24
        path = str(root / f"scene.{frame}.exr")
        spec = oiio.ImageSpec(*BOX, 4, oiio.FLOAT)
        spec.channelnames = ["beauty." + c for c in "RGBA"]
        spec.x, spec.y = DISPLAY[0] + x, DISPLAY[1] + y
        spec.full_x, spec.full_y, spec.full_width, spec.full_height = DISPLAY
        spec.attribute("PixelAspectRatio", PIXEL_ASPECT)
        writer = oiio.ImageOutput.create(path)
        require(writer and writer.open(path, spec), "Cannot create OpenEXR fixture")
        require(writer.write_image(rgba) and writer.close(), "Cannot write OpenEXR fixture")
        points = [(x, y), (x + BOX[0], y), (x + BOX[0], y + BOX[1]), (x, y + BOX[1])]
        keys[str(frame)] = {"opacity": ALPHA, "points": [{"p": p} for p in points]}
    return rgb, keys


def read(path, depth):
    image = oiio.ImageInput.open(str(path))
    require(image, f"Cannot reopen {path}")
    try:
        spec = image.spec()
        require(spec.format == depth, f"Unexpected sample precision at {path}")
        if path.suffix == ".exr":
            require([spec.x, spec.y, spec.width, spec.height] == DISPLAY,
                    f"Unexpected EXR data window at {path}")
            require([spec.full_x, spec.full_y, spec.full_width, spec.full_height] == DISPLAY,
                    f"Unexpected EXR display window at {path}")
            require(abs(spec.get_float_attribute("PixelAspectRatio") - PIXEL_ASPECT) < 1e-6,
                    f"Unexpected EXR pixel aspect at {path}")
        return spec.channelnames, image.read_image(depth)
    finally:
        image.close()


def check_movie(call, root):
    """Verify a trimmed, tagged HDR movie with a nonzero project origin."""
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return "skipped (FFmpeg unavailable)"
    tags = ["-color_range", "tv", "-colorspace", "bt2020nc", "-color_trc", "smpte2084",
            "-color_primaries", "bt2020"]
    data = np.full((4, 3, 32, 64), 512, dtype="<u2")
    for i in range(len(data)):
        data[i, 0] = np.roll(np.linspace(0, 1023, 64), 4 * i)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv444p10le",
                    "-s", "64x32", "-r", "24", *tags, "-i", "pipe:0", "-c:v", "ffv1",
                    "-strict", "-2", *tags, "pq.mkv"], input=data.tobytes(), cwd=root,
                   timeout=30, check=True)
    auto = call("init", project="auto-pq.roto", source="pq.mkv", first=FIRST, last=LAST + 1)
    require(auto["model_view"]["kind"] == "pq2020" and auto["fps"] == 24,
            "Automatic PQ movie preparation lost the display or frame rate")
    proxy = call("ocio", action="prepare", source="pq.mkv", first=FIRST, last=LAST,
                 movie_start=1, output="pq-view")
    require(proxy["model_view"]["kind"] == "pq2020", "PQ metadata ignored")
    _, a = read(root / "auto-pq.model" / "plate.1002.png", oiio.UINT16)
    _, b = read(root / "pq-view" / "plate.1001.png", oiio.UINT16)
    np.testing.assert_array_equal(a, b)
    call("init", project="pq.roto", **proxy["init"])
    result = call("render", project="pq.roto", output="pq-out", format="exr",
                  source_rgba=True, exr_float=True, first=FIRST + 1, last=LAST)
    for frame in range(FIRST + 1, LAST + 1):
        image = oiio.ImageInput.open(str(root / "pq-out" / f"matte.{frame}.exr"))
        require(image, "Cannot reopen HDR master")
        try:
            names = list(image.spec().channelnames)
            samples = image.read_image(oiio.FLOAT)
        finally:
            image.close()
        y = (data[frame - FIRST + 1, 0].astype(np.float32) - 64) / 876
        for k in "RGB":
            np.testing.assert_array_equal(samples[:, :, names.index(k)], y)
        np.testing.assert_array_equal(samples[:, :, names.index("A")], 1)
        np.testing.assert_array_equal(samples[:, :, names.index("alpha.A")], 0)
    return result["verified_files"]


def run_checks(rpc, root, config, inspection, rgb, keys, cmd):
    def call(tool, **kwargs):
        reply = rpc("tools/call", {"name": tool, "arguments": kwargs})
        require(not reply.get("isError"), f"MCP {tool}: {reply.get('structuredContent')}")
        return reply["content"] if tool == "preview" else reply["structuredContent"]

    tools = {t["name"]: t for t in rpc("tools/list", {})["tools"]}
    props = tools["ocio"]["inputSchema"]["properties"]
    require({"source", "first", "last", "input_space", "display", "view"} <= set(props),
            "OCIO discovery is missing input properties")
    require({"exr_origin", "pixel_aspect"} <= set(tools["render"]["inputSchema"]["properties"]),
            "Render discovery is missing EXR geometry properties")
    escaped = rpc("tools/call", {"name": "ocio", "arguments": {
        "action": "inspect", "source": "../outside.exr"}})
    require(escaped.get("isError") and "outside" in escaped["structuredContent"]["error"].lower(),
            "MCP failed to reject the external plate")
    show = call("ocio", action="inspect", config="show")
    require(show["config"] == str(root.parent / "show.ocio"), "Trusted show config missing")
    args = dict(config=inspection["config"], source="scene.####.exr", first=FIRST)
    details = call("ocio", action="inspect", **args)
    require(details["config_cache_id"] == inspection["config_cache_id"],
            "MCP and CLI disagree about the OCIO config")
    part, = details["subimages"]
    require(part["display_window"] == DISPLAY and part["data_window"] == [-4, 31, *BOX]
            and part["layers"] == ["beauty"], "Unexpected EXR part or window")
    display, view = (details["recommended_sdr"][k] for k in ("display", "view"))
    require(display == "Rec.1886 Rec.709 - Display" and "SDR" in view, "Incorrect model display")
    original_rgb = rgb.copy()
    auto = call("init", project="auto.roto", **args, layer="beauty", input_space="ACEScg")
    require(auto["model_view"]["display"] == display and auto["model_view"]["view"] == view
            and auto["last"] == LAST, "Automatic model proxy lost its display or range")
    require("scene." not in (root / "auto.roto").read_text(), "Original filename exposed to model project")
    proxy = call("ocio", action="prepare", **args, last=LAST, output="prepared", layer="beauty",
                 input_space="ACEScg", alpha="associated")
    geometry = proxy["render"]
    require(geometry["exr_origin"] == DISPLAY[:2]
            and abs(geometry["pixel_aspect"] - PIXEL_ASPECT) < 1e-6,
            "Prepared plate lost EXR origin or pixel aspect")
    project = "managed.roto"
    shot = call("init", project=project, fps=24, **proxy["init"])
    require((shot["width"], shot["height"], shot["first"], shot["last"]) ==
            (WIDTH, HEIGHT, FIRST, LAST), "Display bounds or range lost during init")
    scan = call("assess", project=project, output="scan")
    require(scan["frames_scanned"] == len(keys), "Incomplete assessment")
    page = call("assess_page", assessment="scan", page=1)
    require([f["frame"] for f in page["frames"]] == list(range(FIRST, LAST + 1)),
            "Incorrect assessment frame mapping")

    # Independent reference, unassociated RGB provided by the synthetic fixture.
    cpu = config.getProcessor("ACEScg", display, view, ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
    cpu.applyRGB(rgb)
    rgb = np.clip(rgb, 0, 1)
    manifest = json.loads(Path(proxy["manifest"]).read_text())
    require(len(manifest["mapping"]) == len(keys), "Incomplete source manifest")
    max_error = 0.0
    for frame, rec in enumerate(manifest["mapping"], FIRST):
        png = root / "prepared" / rec["file"]
        require(rec["frame"] == frame and rec["sha256"] == hashlib.sha256(png.read_bytes()).hexdigest(),
                f"Incorrect digest or frame number at {frame}")
        expected = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        x, y = keys[str(frame)]["points"][0]["p"]
        expected[y:y + BOX[1], x:x + BOX[0]] = rgb
        _, prepared = read(png, oiio.UINT16)
        np.testing.assert_allclose(prepared, expected * 65535, atol=2, rtol=0)
        _, init_pixels = read(root / "auto.model" / rec["file"], oiio.UINT16)
        np.testing.assert_array_equal(prepared, init_pixels)
        content = call("preview", project=project, frame=frame, view="plate", max=0)
        block = next(b for b in content if b.get("mimeType") == "image/png")
        image = root / "preview.png"
        image.write_bytes(base64.b64decode(block["data"], validate=True))
        _, pixels = read(image, oiio.UINT8)
        error = float(np.abs(pixels - expected * 255).max())
        require(error <= 1, f"Preview differs by {error} code values at {frame}")
        max_error = max(max_error, error)

    shape = dict(id="panel", channel="panel", keys=keys)
    call("apply", project=project, revision=shot["revision"], edits=[dict(op="put", shape=shape)])
    exported = call("render", project=project, output="matte", format="exr", exr_float=True,
                    verify=True, check_temporal=True, shutter=0, **geometry)
    cli = json.loads(subprocess.check_output(
        cmd + ["render", project, "--output", "cli-matte", "--format", "exr", "--exr-float",
               "--verify", "--shutter", "0", "--exr-origin", *map(str, geometry["exr_origin"]),
               "--pixel-aspect", str(geometry["pixel_aspect"])], cwd=root, timeout=60))
    require(exported["verified_files"] == cli["verified_files"] == len(keys), "Unverified EXR output")
    picture = call("render", project=project, output="picture", format="exr", exr_float=True,
                   source_rgba=True, check_temporal=True, shutter=0)
    require(picture["verified_files"] == len(keys) and picture["exr"]["source_rgba"], "Missing source RGBA")
    for frame, key in keys.items():
        x, y = key["points"][0]["p"]
        expected = np.zeros((HEIGHT, WIDTH), np.float32)
        expected[y:y + BOX[1], x:x + BOX[0]] = ALPHA
        names, pixels = read(root / "picture" / f"matte.{frame}.exr", oiio.FLOAT)
        for k in ("alpha.A", "panel.A", "A"):
            np.testing.assert_array_equal(pixels[:, :, names.index(k)], expected)
        for i, k in enumerate("RGB"):
            original = np.zeros_like(expected)
            original[y:y + BOX[1], x:x + BOX[0]] = original_rgb[:, :, i] * ALPHA
            np.testing.assert_array_equal(pixels[:, :, names.index(k)], original)
        for folder in ("matte", "cli-matte"):
            names, pixels = read(root / folder / f"matte.{frame}.exr", oiio.FLOAT)
            for name in ("R", "G", "B", "A", "panel.A"):
                np.testing.assert_array_equal(pixels[:, :, names.index(name)], expected)
    # Stale and missing provenance must never promote an SDR proxy to picture master.
    def rejected(name, message):
        opts = dict(project=project, format="exr", output=name, source_rgba=True)
        bad = rpc("tools/call", {"name": "render", "arguments": opts})
        require(bad.get("isError") and message in bad["structuredContent"]["error"]
                and not (root / name).exists(), f"Did not block {name}")

    png = root / "prepared" / manifest["mapping"][0]["file"]
    original = png.read_bytes()
    png.write_bytes(original + b"changed")
    rejected("proxy-replaced", "Model proxy changed")
    png.write_bytes(original)
    with (root / "scene.1001.exr").open("ab") as stream:
        stream.write(b"changed")
    rejected("source-replaced", "Original changed")
    Path(proxy["manifest"]).unlink()
    rejected("manifest-lost", "Missing color manifest")
    return dict(source_rgba_verified=picture["verified_files"], movie_verified=check_movie(call, root),
                config=details["config"], display=display, view=view, frames=scan["frames_scanned"],
                outside_root_rejected=True, max_preview_error_8bit=max_error,
                verified_files=exported["verified_files"], cli_verified_files=cli["verified_files"],
                linear_alpha=ALPHA, **geometry)


def check(args, root):
    root.mkdir()
    rgb, keys = fixture(root)
    shutil.copyfile(root / "scene.1001.exr", root.parent / "outside.exr")
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    config = ocio.Config.CreateFromFile(args.config)
    show = root.parent / "show.ocio"
    show.write_text(config.serialize(), encoding="utf-8")
    cmd = [str(Path(binary).resolve()), "--ocio-python", sys.executable, "--ocio-config", str(show)]
    inspection = json.loads(subprocess.check_output(
        cmd + ["ocio", "inspect", "--config", args.config], cwd=root, timeout=args.timeout))
    with subprocess.Popen(cmd + ["mcp", "--root", str(root)], cwd=root, text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        request_id = 0

        def rpc(method, params, notify=False):
            nonlocal request_id
            msg = {"jsonrpc": "2.0", "method": method, "params": params}
            if not notify:
                request_id += 1
                msg["id"] = request_id
            print(json.dumps(msg), file=proc.stdin, flush=True)
            if notify:
                return
            line = proc.stdout.readline()
            require(line, f"MCP stopped or timed out during {method}")
            response = json.loads(line)
            require(response.get("id") == request_id and "result" in response,
                    f"Unexpected MCP response to {method}: {response.get('error')}")
            return response["result"]

        try:
            rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                               "clientInfo": {"name": "rotoisfun-ocio-smoke", "version": "1"}})
            rpc("notifications/initialized", {}, notify=True)
            result = run_checks(rpc, root, config, inspection, rgb, keys, cmd)
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not shut down cleanly")
            return result
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=os.environ.get("ROTOISFUN_BIN", "rotoisfun"))
    parser.add_argument("--config", default="ocio://default", help="Built-in OCIO config URI")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.timeout <= 0 or not args.config.startswith("ocio://"):
        parser.error("Use a positive timeout and built-in ocio:// config")
    with tempfile.TemporaryDirectory(prefix="rotoisfun-ocio-") as directory:
        print(json.dumps(check(args, Path(directory).resolve() / "shot")))
