"""Common local media and JSON transport for the optional SAM adapters."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


MOVIES = {
    ".mov": "mov", ".mp4": "mov", ".m4v": "mov", ".mkv": "matroska",
    ".webm": "matroska", ".avi": "avi", ".mxf": "mxf", ".mpg": "mpeg",
    ".mpeg": "mpeg", ".mts": "mpegts",
}


def checked(path):
    if not path.is_absolute():
        raise ValueError(f"Expected an absolute path, got {path}")
    resolved = path.resolve(strict=True)
    root = os.getenv("ROTOISFUN_ROOT")
    if root and not resolved.is_relative_to(Path(root).resolve(strict=True)):
        raise ValueError(f"Outside the MCP root: {path}")
    return resolved


def checkpoint(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Set {name} to the local model file. See docs/sam.md")
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"{name} must point to a checkpoint file")
    return str(path)


def decode(source, dest, demuxer, count):
    # Force a known local input format. The numbered output is internal and
    # zero-based regardless of the artist's original frame numbers or timecode.
    input_args = ["-f", demuxer]
    if demuxer == "image2":
        input_args += ["-pattern_type", "none"]
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-noautorotate",
            "-protocol_whitelist", "file,pipe", *input_args, "-i", str(source),
            "-map", "0:v:0", "-fps_mode", "passthrough", "-frames:v", str(count),
            "-threads", "2", "-q:v", "1", "-pix_fmt", "yuvj444p",
            "-start_number", "0", str(dest),
        ],
        stdin=subprocess.DEVNULL, stdout=sys.stderr, check=True,
    )


def stage(project, frames, count):
    from PIL import Image

    if not project.get("source"):
        raise ValueError("A SAM video helper requires a plate")
    src = Path(project["source"])
    demuxer = MOVIES.get(src.suffix.lower())
    if demuxer:
        path = checked(src)
        if not path.is_file():
            raise ValueError("Expected a movie file")
        decode(path, frames / "%08d.jpg", demuxer, count)
    else:
        token = re.search(r"#+", src.name) or re.search(r"%(\d*)d", src.name)
        if token:
            pad = len(token[0]) if token[0][0] == "#" else int(token[1] or "0")
            if pad > 12:
                raise ValueError("Frame padding must be <= 12")
        for idx in range(count):
            member = src
            if token:
                number = f"{project['first'] + idx:0{pad}d}"
                member = src.with_name(src.name[:token.start()] + number + src.name[token.end():])
            path = checked(member)
            if not path.is_file():
                raise ValueError(f"Expected a plate file at {path}")
            dest = frames / f"{idx:08d}.jpg"
            if src.suffix.lower() in {".exr", ".dpx"}:
                decode(path, dest, "image2", 1)
            else:
                with Image.open(path) as image:
                    if image.mode.startswith("I;16"):
                        image = image.convert("I").point(lambda v: v * (1 / 257)).convert("L")
                    image.convert("RGB").save(dest, quality=98, subsampling=0)
    for idx in range(count):
        with Image.open(frames / f"{idx:08d}.jpg") as frame:
            if frame.size != (project["width"], project["height"]):
                raise ValueError(f"Plate dimensions changed at frame {project['first'] + idx}")


def run(request, prepare):
    import numpy as np
    from PIL import Image

    project = request["project"]
    output = checked(Path(request["output"]))
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError("Helper output must be an empty directory")
    count = project["last"] - project["first"] + 1
    if not 1 <= count <= 1_000_001:
        raise ValueError("Invalid project duration")
    predict = prepare(project, request["options"])
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        frames = Path(tmp)
        stage(project, frames, count)
        seen = set()
        found = False
        for index, masks in predict(frames):
            if index in seen or not 0 <= index < count:
                raise ValueError(f"Unexpected or duplicate SAM frame index {index}")
            seen.add(index)
            if hasattr(masks, "detach"):
                masks = masks.detach().cpu().numpy()
            masks = np.asarray(masks)
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            if masks.ndim != 3 or masks.shape[1:] != (project["height"], project["width"]):
                raise ValueError(f"Invalid SAM mask dimensions at index {index}: {masks.shape}")
            union = np.any(masks, axis=0)
            found |= bool(union.any())
            image = Image.fromarray(union.astype(np.uint8) * 255)
            image.save(output / f"mask.{project['first'] + index:04d}.png")
        if len(seen) != count:
            raise ValueError(f"SAM returned {len(seen)} of {count} frames")
        if not found:
            raise ValueError("SAM found no foreground. Review the prompt and plate.")
    return {"source": str(output / "mask.####.png"), "component": "luma"}


def main(prepare):
    # An adapter named sam2.py or sam3.py must not shadow the upstream package.
    scripts = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != scripts]
    # Route even native libraries' progress to stderr. Keep one clean JSON stream.
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)
        try:
            result = run(json.load(sys.stdin), prepare)
        except (ValueError, KeyError, TypeError, OSError, ImportError, RuntimeError,
                subprocess.CalledProcessError) as error:
            sys.exit(f"SAM adapter: {error}")
        print(json.dumps(result), file=reply)
