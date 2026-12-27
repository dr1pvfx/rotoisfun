#!/usr/bin/env python3
"""Exercise the RGB-D solve, moving matte, projection and scene exports over stdio MCP."""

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

import cv2 as cv
import numpy as np
import OpenImageIO as oiio

from smoke_grading import Session, require

FIRST, COUNT = 1001, 10
W, H, FOCAL = 512, 320, 480
STEP_M = 0.05


def fixture(root):
    """Three front-facing surfaces at metric depths, each with exact parallax."""
    rng = np.random.default_rng(42)
    # BGR image layers. The camera travels 5 cm right per exposure. Extend
    # each plane beyond the frame so the entering edge has valid texture.
    layers = []
    for z, skyline, base in [(8, 40, (101, 60, 55)), (6, 112, (70, 43, 35)), (4, 225, (40, 28, 21))]:
        layer = np.zeros((H, W + 64, 3), np.uint8)
        if z == 8:
            layer[:] = np.linspace((104, 56, 53), (64, 165, 251), 180).clip(0, 255)[
                np.minimum(np.arange(H), 179), None, :
            ]
            cv.circle(layer, (360, 68), 36, (124, 212, 255), -1)
        if z > 4:
            for x in range(-9, W + 64, 47):
                top = skyline + int(rng.integers(0, 76))
                cv.rectangle(layer, (x, top), (x + 42, H), base, -1)
                for y in range(top + 6, 230, 10):
                    for left in range(x + 4, x + 40, 8):
                        light = (100, 188, 255) if rng.random() < 0.36 else (125, 89, 54)
                        cv.rectangle(layer, (left, y), (left + 3, y + 5), light, -1)
        else:
            layer[skyline:] = base
            layer[skyline : skyline + 8] = (142, 103, 87)
            for x in range(0, W + 64, 69):
                cv.rectangle(layer, (x, 305), (x + 40, 309), (130, 199, 254), -1)
        active = layer.any(axis=2)
        grain = cv.GaussianBlur(rng.normal(0, 22, (H, W + 64)).astype(np.float32), (3, 3), 0.65)
        layer = np.clip(layer.astype(np.float32) + grain[:, :, None], 0, 255).astype(np.uint8)
        layers.append((z, layer, active))
    # A separately moving car. Its mask is never available to feature tracking.
    car = np.zeros((H, W, 3), np.uint8)
    body = [[0, 279], [5, 256], [22, 252], [37, 232], [76, 232], [98, 254], [122, 258], [126, 279]]
    cv.fillPoly(car, [np.array(body, np.int32)], (41, 63, 246))
    cv.fillPoly(car, [np.array([[32, 251], [42, 237], [73, 237], [89, 251]], np.int32)], (99, 55, 33))
    cv.line(car, (61, 236), (61, 252), (47, 94, 248), 3)
    cv.line(car, (5, 260), (121, 260), (100, 187, 255), 2)
    for x in (24, 100):
        cv.circle(car, (x, 278), 13, (23, 17, 14), -1)
        cv.circle(car, (x, 278), 6, (202, 178, 158), -1)

    for i in range(COUNT):
        frame = FIRST + i
        image = np.empty((H, W, 3), np.uint8)
        depth = np.empty((H, W, 1), np.float32)
        for z, layer, active in layers:
            left = round(FOCAL * STEP_M * i / z)
            valid = active[:, left : left + W]
            image[valid] = layer[:, left : left + W][valid]
            depth[valid] = z
        foreground = np.roll(car, 134 + 11 * i, axis=1)
        mask = foreground.any(axis=2)
        image[mask], depth[mask] = foreground[mask], 3.0
        require(cv.imwrite(str(root / f"plate.{frame}.png"), image), "Failed to write RGB plate")
        require(
            cv.imwrite(str(root / f"car.{frame}.png"), mask.astype(np.uint8) * 255),
            "Failed to write mask",
        )
        path = str(root / f"depth.{frame}.exr")
        spec = oiio.ImageSpec(W, H, 1, oiio.FLOAT)
        spec.channelnames = ["Z"]
        writer = oiio.ImageOutput.create(path)
        require(
            writer and writer.open(path, spec) and writer.write_image(depth) and writer.close(),
            "Failed to write metric EXR",
        )


def squeezed_fixture(root):
    """Independently simulate two-axis distortion, 2x squeeze and focus breathing."""
    yy, xx = np.mgrid[:H, : W // 2]
    d = np.hypot(W, H) / 2
    a, b = (2 * xx + 1 - W / 2) / d, (yy + 0.5 - H / 2) / d
    u, v = a, b
    for _ in range(10):
        p, q = u * u, v * v
        u, v = a / (1 - 0.042 * p + 0.014 * q), b / (1 - 0.025 * p - 0.021 * q)
    lens = dict(
        squeeze=2.0,
        optics="anamorphic",
        x=[-0.042, 0.014],
        y=[-0.025, -0.021],
        keys=[dict(frame=FIRST, focal_px=475.0), dict(frame=FIRST + COUNT - 1, focal_px=484.0)],
    )
    (root / "squeezed.json").write_text(json.dumps(lens))
    for j in range(COUNT):
        f = FIRST + j
        factor = d * FOCAL / (475 + j)
        remap = np.dstack((u * factor + (W - 1) / 2, v * factor + (H - 1) / 2)).astype(np.float32)
        # Fill the border with coverage so its movement cannot bias camera tracking.
        for prefix, kind, mode, fill in (
            ("plate", cv.IMREAD_COLOR, cv.INTER_LINEAR, 0),
            ("car", 0, cv.INTER_NEAREST, 255),
        ):
            plate = cv.imread(str(root / f"{prefix}.{f}.png"), kind)
            raw = cv.remap(plate, remap, None, mode, borderMode=cv.BORDER_CONSTANT, borderValue=fill)
            require(cv.imwrite(str(root / f"s_{prefix}.{f}.png"), raw), "Cannot write squeezed plate")
        z = oiio.ImageInput.open(str(root / f"depth.{f}.exr"))
        try:
            plane = z.read_image(oiio.FLOAT)[:, :, 0]
        finally:
            z.close()
        raw = cv.remap(plane, remap, None, cv.INTER_NEAREST)
        path = str(root / f"s_depth.{f}.exr")
        spec = oiio.ImageSpec(W // 2, H, 1, oiio.FLOAT)
        spec.channelnames = ["Z"]
        writer = oiio.ImageOutput.create(path)
        require(
            writer
            and writer.open(path, spec)
            and writer.write_image(raw[:, :, None])
            and writer.close(),
            "Cannot write squeezed Z",
        )


def exercise(s, root, native):
    s.rpc(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "rotoisfun-matchmove-smoke", "version": "1"},
        },
    )
    s.rpc("notifications/initialized", {}, notify=True)
    names = {t["name"] for t in s.rpc("tools/list", {})["tools"]}
    require({"matchmove", "submit_matchmove", "solve_status"} <= names, "Missing matchmove tools")
    formats = ["usd", "materialx", "obj", "nk", "houdini", "blender"] + (["blend", "abc"] if native else [])
    args = dict(
        source="plate.####.png",
        first=FIRST,
        last=FIRST + COUNT - 1,
        fps=24,
        output="output",
        project="holdout.roto",
        actors=["car=@vehicle"],
        rigid=["car"],
        plates=True,
        depth_source="depth.####.exr",
        depth_channel="Z",
        focal_px=FOCAL,
        no_auto_lens=True,
        clean=True,
        mesh_step=4,
        display_ready=True,
        formats=formats,
    )
    out = root / args["output"]
    dry = s.call("matchmove", dry_run=True, **args)
    require(dry["ready"] and not out.exists(), "Expected a ready, non-writing dry run")
    direct = dict(args, actors=["car=car.####.png"])
    del direct["project"]
    require(s.call("matchmove", dry_run=True, **direct)["ready"], "External matte preflight failed")
    s.call("matchmove", dry_run=True, expect_error="materialx", **dict(
        direct, camera_only=True, formats=["materialx"], clean=False, rigid=[]))

    s.call("matchmove", expect_error="outside", dry_run=True, **dict(direct, output="../escape"))
    # Standalone lens solve on a squeezed gate with animated focus.
    profile = dict(
        squeeze=2.0,
        x=[-0.04, 0.01],
        y=[-0.02, 0.02],
        axis_deg=3.5,
        keys=[dict(frame=1001, focal_px=915), dict(frame=1003, focal_px=925)],
    )
    (root / "anamorphic.json").write_text(json.dumps(profile))
    lens = s.call(
        "matchmove",
        source=args["source"],
        first=FIRST,
        last=FIRST + 2,
        output="maps",
        display_ready=True,
        lens_only=True,
        lens="anamorphic.json",
        overscan=0.03,
    )
    require(
        lens["gate"]["width"] > 2 * W and lens["gate"]["roundtrip_max_px"] < 0.001,
        "Anamorphic gate failure",
    )
    require(len(list((root / "maps").glob("*.exr"))) == 6, "Missing animated ST maps")
    squeezed_fixture(root)
    anamorphic = s.call(
        "matchmove",
        source="s_plate.####.png",
        depth_source="s_depth.####.exr",
        exclude="s_car.####.png",
        lens="squeezed.json",
        overscan=0.02,
        first=FIRST,
        last=FIRST + COUNT - 1,
        display_ready=True,
        camera_only=True,
        formats=["usd"],
        output="squeezed",
    )
    normalized = json.loads((root / "squeezed/solution.json").read_text())
    centers = np.array(normalized["poses"])[:, :3, 3].copy()
    centers[:, 0] -= np.arange(COUNT) * STEP_M
    drift = float(np.linalg.norm(centers, axis=1).max() * 1000)
    require(drift < 20 and anamorphic["rmse_px"] < 0.65, "Poor desqueezed camera or image registration")
    require(
        normalized["K"][0][0] == FOCAL and normalized["width"] > W, "Missing shared reference intrinsics"
    )
    ticket = s.call("submit_matchmove", **args)
    while True:
        job = s.call("solve_status", job=ticket["job"])
        if job["state"] != "running":
            break
        time.sleep(0.1)
    require(job["state"] == "completed", job.get("error", "Incomplete matchmove"))
    solution = json.loads((out / "solution.json").read_text())
    report = json.loads((out / "report.json").read_text())
    poses = np.asarray(solution["poses"])
    expected = np.tile(np.eye(4), (COUNT, 1, 1))
    expected[:, 0, 3] = np.arange(COUNT) * STEP_M
    require(solution["first"] == FIRST and solution["fps"] == 24, "Incorrect timebase")
    np.testing.assert_allclose(poses[:, :3, 3], expected[:, :3, 3], atol=0.015)
    np.testing.assert_allclose(poses[:, :3, :3], expected[:, :3, :3], atol=0.004)
    # For this pinhole fixture both ST maps must preserve each pixel center.
    y, x = np.indices((H, W), dtype=np.float32)
    identity = np.stack(((x + 0.5) / W, 1 - (y + 0.5) / H), axis=-1)
    for name in ("redistort.exr", "undistort.exr"):
        image = oiio.ImageInput.open(str(out / name))
        require(image, f"Missing {name}")
        try:
            require(image.spec().format == oiio.FLOAT, "ST maps must retain float precision")
            np.testing.assert_allclose(image.read_image(oiio.FLOAT)[:, :, :2], identity, atol=1e-6)
        finally:
            image.close()
    camera, scene, exports = report["camera"], report["scene"], report["exports"]
    require(camera["mode"] == "rgbd" and camera["rmse_px"] < 0.8, "Poor camera recovery")
    require(
        scene["static_triangles"] > 100
        and scene["clean"]["revealed_pixels"] > 100
        and not scene["clean"]["holes_pixels"],
        "Missing reconstruction or clean plate",
    )
    require(
        exports["animated_meshes"] == 1 and not scene["actors"]["car"]["hidden_frames"],
        "Expected one fully tracked car",
    )
    require(
        (out / "review.png").is_file() and (out / "projections" / "clean.exr").is_file(),
        "Missing review or floating-point plate",
    )
    require(scene["actors"]["car"]["status"] == "rigid_surface_proxy", "Expected rigid solve")
    require(report["roto"]["revision"] == 1, "Unexpected holdout revision")
    s.call("matchmove", expect_error="new matchmove output", **args)
    for fmt in formats:
        path = out / exports["files"][fmt]
        require(path.is_file() and path.stat().st_size > 64, f"Missing output for {fmt}")
    return dict(
        frames=COUNT,
        baseline_m=STEP_M * (COUNT - 1),
        rmse_px=camera["rmse_px"],
        max_camera_error_mm=1000
        * np.linalg.norm(poses[:, :3, 3] - expected[:, :3, 3], axis=1).max().item(),
        clean_pixels=scene["clean"]["revealed_pixels"],
        anamorphic=dict(max_camera_error_mm=drift, rmse_px=anamorphic["rmse_px"]),
        formats=formats,
    )


def rendered_check(blender, root, timeout):
    """Check the actual Blender raster, including narrow background reveals."""
    program = """
import bpy
from pathlib import Path
scene=bpy.context.scene
scene.render.engine="CYCLES"
scene.cycles.samples=2
scene.cycles.use_denoising=False
scene.render.film_transparent=True
for i in range(scene.frame_start,scene.frame_end+1):
    scene.frame_set(i)
    scene.render.filepath=str(Path(bpy.data.filepath).parent.parent / ("render.%d.png"%i))
    bpy.ops.render.render(write_still=True)
"""
    subprocess.run(
        [
            str(blender.resolve()),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            str(root / "output/scene.blend"),
            "--python-exit-code",
            "1",
            "--python-expr",
            program,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=timeout,
    )
    missing = []
    delta = []
    for i in range(FIRST, FIRST + COUNT):
        render = cv.imread(str(root / f"render.{i}.png"), cv.IMREAD_UNCHANGED)
        require(render is not None and render.shape == (H, W, 4), "Invalid Cycles output")
        missing.append(int((render[:, :, 3] < 128).sum()))
        source = cv.imread(str(root / f"plate.{i}.png"))

        def center(image):
            y, x = np.nonzero(image[:, :, 2].astype(float) - image[:, :, 1] > 100)
            require(len(x) > 2400, "Rendered car silhouette was lost")
            return np.array([x.mean(), y.mean()])

        delta.append(float(np.linalg.norm(center(render) - center(source))))
    require(
        max(missing) < W * H * 0.001 and max(delta) < 2,
        "Check foreground drift or holes in rendered geometry",
    )
    return dict(max_uncovered_pixels=max(missing), max_car_center_error_px=max(delta))


def check(args, root):
    binary = shutil.which(args.bin)
    require(binary, f"Executable not found: {args.bin}")
    root.mkdir(parents=True)
    fixture(root)
    exe = str(Path(binary).resolve())
    subprocess.run(
        [
            exe,
            "init",
            "holdout.roto",
            "--width",
            str(W),
            "--height",
            str(H),
            "--first",
            str(FIRST),
            "--last",
            str(FIRST + COUNT - 1),
            "--fps",
            "24",
        ],
        cwd=root,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    edit = dict(
        op="raster",
        raster=dict(
            id="body",
            channel="vehicle",
            first=FIRST,
            last=FIRST + COUNT - 1,
            source="car.####.png",
            component="luma",
        ),
    )
    subprocess.run(
        [exe, "apply", "holdout.roto", "--revision", "0", "--json", json.dumps([edit])],
        cwd=root,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    cmd = [str(Path(binary).resolve()), "--grade-python", sys.executable]
    if args.blender:
        cmd.extend(["--blender", str(args.blender.resolve(strict=True))])
    cmd.extend(["mcp", "--root", str(root)])
    with subprocess.Popen(
        cmd, cwd=root, text=True, encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        try:
            result = exercise(Session(proc), root, bool(args.blender))
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not stop cleanly")
            if args.render:
                result["cycles"] = rendered_check(args.blender, root, args.timeout)
            if args.keep:
                result["output"] = str(root / "output")
            return result
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=os.environ.get("ROTOISFUN_BIN", "rotoisfun"))
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--render", action="store_true", help="Reopen the .blend and check all frames in Cycles"
    )
    parser.add_argument("--blender", type=Path, help="Local executable for native .blend and .abc")
    parser.add_argument(
        "--keep", type=Path, metavar="DIR", help="Retain fixtures and results in a new directory"
    )
    args = parser.parse_args()
    if args.render and not args.blender:
        parser.error("--render requires --blender")
    if args.timeout <= 0:
        parser.error("Use a positive timeout")
    with tempfile.TemporaryDirectory(prefix="rotoisfun-matchmove-") as directory:
        root = args.keep.resolve() if args.keep else Path(directory).resolve() / "shot"
        print(json.dumps(check(args, root)))
