#!/usr/bin/env python3
"""Track one face with a local MediaPipe model and write a surface v1 sidecar."""

import argparse
from contextlib import closing
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cv2 as cv
import numpy as np

from _roto_sam import MOVIES, checked


def topology(path):
    """Read the canonical OBJ. Vertex IDs and texture IDs have different order."""
    vertices, uv, faces, textures = 0, [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("#")[0].split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices += 1
        elif fields[0] == "vt":
            uv.append([float(v) for v in fields[1:3]])
        elif fields[0] == "f":
            if len(fields) != 4 or any("/" not in p for p in fields[1:]):
                raise ValueError("Expected triangular v/vt faces in canonical OBJ")
            corners = [p.split("/") for p in fields[1:]]
            faces.append([int(p[0]) - 1 for p in corners])
            textures.append([int(p[1]) - 1 for p in corners])
    if (vertices != 468 or len(uv) != 468 or len(faces) != 898
            or any(len(pair) != 2 or not all(0 <= v <= 1 for v in pair) for pair in uv)
            or any(len(set(t)) != 3 for t in faces + textures)
            or {i for face in faces for i in face} != set(range(vertices))
            or {i for face in textures for i in face} != set(range(len(uv)))):
        raise ValueError("Expected MediaPipe's 468-point canonical OBJ and its UVs")
    return {"triangles": faces, "uv": uv, "uv_triangles": textures}


def sequence(source, first, last):
    token = re.search(r"#+|%(\d*)d", source.name)
    if token and last is None:
        raise ValueError("Specify --last for a numbered sequence")
    pad = 0
    if token:
        pad = len(token[0]) if token[0][0] == "#" else int(token[1] or "0")
    if pad > 12:
        raise ValueError("Sequence padding must be <= 12")
    for n in range(first, (last if last is not None else first) + 1):
        member = source
        if token:
            member = source.with_name(
                source.name[:token.start()] + f"{n:0{pad}d}" + source.name[token.end():]
            )
        path = checked(member)
        if not path.is_file():
            raise ValueError(f"Missing image at frame {n}")
        bgr = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Cannot decode image at frame {n}")
        yield cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def movie(args):
    """Decode by ordinal like the native reader. Restrict FFmpeg to local media."""
    path = checked(args.input)
    if not path.is_file():
        raise ValueError("Expected a local movie")
    flags = ["-v", "error", "-protocol_whitelist", "file,pipe",
             "-f", MOVIES[path.suffix.lower()]]
    probe = subprocess.check_output([
        "ffprobe", *flags, "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate", "-of", "json", "-i", str(path),
    ])
    stream = json.loads(probe)["streams"][0]
    if args.fps is None:
        try:
            args.fps = float(Fraction(stream["avg_frame_rate"]))
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError("No movie frame rate. Supply --fps.") from exc
    w, h = stream["width"], stream["height"]
    if min(w, h) <= 0 or w * h > 100_000_000:
        raise ValueError("Unsupported movie dimensions")
    count = args.last - args.first + 1 if args.last is not None else None
    cmd = ["ffmpeg", *flags, "-nostdin", "-noautorotate", "-threads", "2",
           "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough"]
    if count is not None:
        cmd.extend(["-frames:v", str(count)])
    with subprocess.Popen(cmd + ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                          stdout=subprocess.PIPE) as proc:
        try:
            while data := proc.stdout.read(w * h * 3):
                if len(data) != w * h * 3:
                    raise ValueError("Partial movie frame")
                yield np.frombuffer(data, np.uint8).reshape(h, w, 3)
            if proc.wait():
                raise ValueError("Movie decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def detect(model, rgb, stamp, roll, number):
    import mediapipe as mp

    h, w = rgb.shape[:2]
    # A square input keeps the scale of relative Z independent of image aspect
    # and head roll. Work in OpenCV's pixel centers until returning plate XY.
    side = min(2048, max(w, h))
    scale = side / max(w, h)
    t = cv.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), roll, scale)
    t[:, 2] += [(side - w) / 2, (side - h) / 2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv.warpAffine(rgb, t, (side, side)))
    result = model.detect_for_video(image, stamp)
    if not result.face_landmarks or len(result.face_landmarks[0]) < 468:
        raise ValueError(f"Lost face on frame {number}. Split the shot or adjust --roll.")
    xyz = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0][:468]]) * side
    xyz[:, :2] = cv.transform((xyz[:, :2] - 0.5)[None], cv.invertAffineTransform(t))[0] + 0.5
    xyz[:, 2] /= scale
    if not np.isfinite(xyz).all() or np.ptp(xyz[:, :2], axis=0).min() < 4:
        raise ValueError(f"Invalid face on frame {number}")
    return xyz


def propagate(source, center):
    """Predict current XY from one neighbor, rejecting failed round trips."""
    a, gray_a = source
    b, gray_b = center
    start, target = [np.ascontiguousarray(p[:, :2] - 0.5, np.float32) for p in (a, b)]
    win = int(np.clip(np.ptp(start, axis=0).max() * 0.05, 9, 37)) | 1
    options = dict(winSize=(win, win), maxLevel=1, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    hit, ok, error = cv.calcOpticalFlowPyrLK(gray_a, gray_b, start, target.copy(), **options)
    back, valid, err = cv.calcOpticalFlowPyrLK(gray_b, gray_a, hit, start.copy(), **options)
    good = (ok & valid).ravel().astype(bool) & (np.maximum(error, err).ravel() < 12)
    good &= np.linalg.norm(back - start, axis=1) < 0.75
    return hit - target, good


def stabilize(left, center, right):
    """Correct small residuals only when both warped neighbors agree."""
    a, ok_a = propagate(left, center)
    b, ok_b = propagate(right, center)
    out = center[0].copy()
    limit = float(np.clip(np.ptp(out[:, :2], axis=0).max() * 0.004, 0.5, 2.5))
    delta = (a + b) / 4
    agree = ok_a & ok_b & (np.linalg.norm(a - b, axis=1) < limit)
    agree &= np.linalg.norm(delta, axis=1) <= limit
    out[agree, :2] += delta[agree]
    # There is no depth measurement from flow. Suppress only small single-frame
    # reversals in the regressed depth when the 2D tracks also agree.
    l = left[0][:, 2] - out[:, 2]
    r = right[0][:, 2] - out[:, 2]
    depth = agree & (l * r > 0) & (np.maximum(abs(l), abs(r)) < limit * 2)
    out[depth, 2] += (l[depth] + r[depth]) / 4
    return out


def track(args, model, frames):
    values = []
    left = center = None
    for i, rgb in enumerate(frames):
        n = args.first + i
        if i == 0:
            h, w = rgb.shape[:2]
            if args.fps is None:
                args.fps = 24.0
            if not 0 < args.fps <= 1000:
                raise ValueError("Expected 0 < fps <= 1000")
        elif rgb.shape[:2] != (h, w):
            raise ValueError(f"Plate dimensions changed on frame {n}")
        xyz = detect(model, rgb, round(i * 1000 / args.fps), args.roll, n)
        if center is not None:
            span = np.ptp(center[0][:, :2], axis=0).max()
            movement = np.linalg.norm(xyz[:, :2] - center[0][:, :2], axis=1)
            if np.median(movement) > span / 2:
                raise ValueError(f"Possible cut or subject switch at frame {n}. Split the shot.")
        right = (xyz, None if args.raw else cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))
        if i >= 2 and not args.raw:
            values[-1] = stabilize(left, center, right)
        values.append(xyz)
        left, center = center, right
    if not values or (args.last is not None and len(values) != args.last - args.first + 1):
        raise ValueError(f"Missing plate at frame {args.first + len(values)}")
    camera = dict(projection="orthographic", fx=1, fy=1, cx=w / 2, cy=h / 2)
    return dict(
        version=1, width=w, height=h, provider="mediapipe",
        metadata=dict(fps=args.fps, roll=args.roll, flow_refinement=not args.raw,
                      units="plate_pixels", depth="relative"),
        frames=[dict(frame=args.first + i, camera=camera,
                     vertices=np.round(v - [w / 2, h / 2, 0], 5).tolist())
                for i, v in enumerate(values)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--first", type=int, default=1001)
    parser.add_argument("--last", type=int, help="inclusive, required for numbered sequences")
    parser.add_argument("--fps", type=float, help="defaults to movie rate or 24 for images")
    parser.add_argument("--model", type=Path, required=True, help="face_landmarker.task")
    parser.add_argument("--canonical", type=Path, required=True, help="canonical_face_model.obj")
    parser.add_argument("--roll", type=float, default=0, help="CCW degrees to rotate before detection")
    parser.add_argument("--raw", action="store_true", help="skip extra bidirectional flow refinement")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.input = args.input.absolute()
    if args.last is not None and args.last < args.first:
        parser.error("--last must be >= --first")
    if not math.isfinite(args.roll):
        parser.error("--roll must be finite")
    if args.output.exists():
        parser.error("Choose a new --output path")
    data = topology(args.canonical)
    from mediapipe.tasks.python import vision, BaseOptions
    cv.setNumThreads(3)
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model.resolve(strict=True))),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
    )
    frames = movie(args) if args.input.suffix.lower() in MOVIES else sequence(
        args.input, args.first, args.last
    )
    with closing(frames), vision.FaceLandmarker.create_from_options(options) as model:
        data.update(track(args, model, frames))
    # Publish a complete sidecar only. A concurrent solver cannot overwrite it.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / "surface.json"
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, allow_nan=False, separators=(",", ":"))
        os.link(path, args.output)


if __name__ == "__main__":
    main()
