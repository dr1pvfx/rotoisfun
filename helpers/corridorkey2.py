#!/usr/bin/env python3
"""Local CorridorKey 2.0 CLI adapter. One JSON request in, one mask spec out."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


MOVIES = {".mov", ".mp4", ".avi", ".mkv", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".mts"}
IMAGES = {".png", ".jpg", ".jpeg", ".exr"}
FLAGS = {"linear", "low_vram", "no_carry_hint"}
HINTS = {"hint_first_frame", "hint_video"}


def checked_path(path):
    resolved = path.resolve(strict=True)
    root = os.environ.get("ROTOISFUN_ROOT")
    if root and not resolved.is_relative_to(Path(root).resolve(strict=True)):
        raise ValueError(f"Outside the MCP root: {path}")
    return resolved


def existing_file(value):
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Expected an existing absolute file path, got {path}")
    return checked_path(path)


def python_for(home):
    for env in ("venv", ".venv"):
        for exe in ("bin/python", "Scripts/python.exe"):
            candidate = home / env / exe
            if candidate.is_file():
                return candidate
    return Path(sys.executable)


def input_args(project, scratch, linear):
    if not project.get("source"):
        raise ValueError("CorridorKey needs a plate source")
    source = Path(project["source"])
    ext = source.suffix.lower()
    if ext in MOVIES:
        if linear:
            raise ValueError("Use linear only with scene-linear frame sequences")
        return ["--input", str(existing_file(source))]
    if ext not in IMAGES:
        raise ValueError("CorridorKey expects EXR, PNG, JPG or video. Convert the plate first.")
    # Pass a directory containing exactly the requested frames in lexical order.
    # This avoids unrelated versions, thumbnails, or holdouts next to the plate.
    frames = scratch / "frames"
    frames.mkdir()
    token = re.search(r"#+|%(\d*)d", source.name)
    if token:
        width = len(token[0]) if token[0][0] == "#" else int(token[1] or "0")
        if width > 12:
            raise ValueError("Frame padding must be <= 12")
    for index, frame in enumerate(range(project["first"], project["last"] + 1)):
        original = source
        if token:
            number = f"{frame:0{width}d}"
            filename = source.name[:token.start()] + number + source.name[token.end():]
            original = source.with_name(filename)
        original = existing_file(original)
        target = frames / f"{index:08}{ext}"
        try:
            target.symlink_to(original)
        except OSError:  # Windows accounts without symlink privileges.
            shutil.copyfile(original, target)
    args = ["--input", str(frames), "--frame_dir_fps", str(project["fps"])]
    if linear:
        args.append("--frame_dir_linear")
    return args


def options_args(options):
    if not isinstance(options, dict) or set(options) - FLAGS - HINTS - {"hint_quality"}:
        raise ValueError("Unknown CorridorKey options. See docs/corridorkey.md.")
    if any(type(options[k]) is not bool for k in FLAGS.intersection(options)):
        raise ValueError("linear, low_vram and no_carry_hint must be booleans")
    hints = HINTS.intersection(options)
    if len(hints) > 1:
        raise ValueError("Choose either hint_first_frame or hint_video")
    args = []
    for key in hints:
        args.extend([f"--{key}", str(existing_file(options[key]))])
    if "hint_quality" in options:
        quality = options["hint_quality"]
        if not hints or type(quality) not in (int, float) or not 0 <= quality <= 1:
            raise ValueError("hint_quality requires a hint and a number between 0 and 1")
        args.extend(["--hint_quality", str(quality)])
    for key in ("low_vram", "no_carry_hint"):
        if options.get(key):
            args.append(f"--{key}")
    return args


def run(request):
    if not os.environ.get("CORRIDORKEY_HOME"):
        raise ValueError("Set CORRIDORKEY_HOME to your CorridorKey 2.0 checkout")
    home = Path(os.environ["CORRIDORKEY_HOME"]).expanduser().resolve()
    entry = home / "infer.py"
    if not entry.is_file():
        raise ValueError(f"Missing CorridorKey 2.0 entry point: {entry}")
    project = request["project"]
    options = request.get("options")
    if options is None:
        options = {}
    flags = options_args(options)
    output = Path(request["output"])
    if not output.is_absolute() or not output.is_dir() or any(checked_path(output).iterdir()):
        raise ValueError("Output must be an empty absolute directory")
    count = project["last"] - project["first"] + 1
    if not 1 <= count <= 1_000_001:
        raise ValueError("Invalid project duration")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp)
        render = scratch / "inference"
        render.mkdir()
        args = [
            str(python_for(home)), str(entry),
            *input_args(project, scratch, options.get("linear", False)),
            "--output_dir", str(render), "--output_format", "exr", "--outputs", "cutout",
            "--start_mode", "begin", "--num_frames", str(count),
            *flags,
        ]
        subprocess.run(
            args, cwd=home, stdout=sys.stderr, stdin=subprocess.DEVNULL, check=True
        )
        # The upstream CLI starts at zero. A missing frame must never silently
        # slide the remaining mattes one frame earlier.
        files = {}
        for file in render.rglob("cutout_*.exr"):
            match = re.fullmatch(r"cutout_(\d+)\.exr", file.name)
            if not match:
                continue
            index = int(match[1])
            if index in files or file.is_symlink() or not file.is_file() or file.stat().st_size == 0:
                raise ValueError(f"Duplicate or invalid CorridorKey EXR: {file}")
            files[index] = file
        if len(files) != count or any(i not in files for i in range(count)):
            raise ValueError(f"Expected {count} consecutive zero-based cutout EXRs, found {len(files)}")
        for index, file in files.items():
            file.rename(output / f"mask.{project['first'] + index:04}.exr")
    return {"source": str(output / "mask.####.exr"), "component": "alpha"}


if __name__ == "__main__":
    try:
        print(json.dumps(run(json.load(sys.stdin))))
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"CorridorKey 2: {exc}")
