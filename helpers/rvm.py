#!/usr/bin/env python3
"""Recurrent human alpha from an operator-configured RVM ONNX model."""

from contextlib import closing
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from _roto_sam import MOVIES, checked


def settings(project, options):
    allowed = {"warmup", "downsample_ratio", "cuts"}
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError("RVM takes only warmup, downsample_ratio and cuts")
    first, last = project["first"], project["last"]
    width, height = project["width"], project["height"]
    if not (1 <= last - first + 1 <= 1_000_001 and min(width, height) >= 1):
        raise ValueError("Invalid project dimensions or range")
    warmup = options.get("warmup", 3)
    if type(warmup) is not int or not 0 <= warmup <= 16:
        raise ValueError("warmup must be an integer from 0 to 16")
    longest = max(width, height)
    ratio = options.get("downsample_ratio", 1.0 if longest <= 512 else 480 / longest)
    if (type(ratio) not in (int, float) or not 0 < ratio <= 1
            or min(width, height) * ratio < 1):
        raise ValueError("downsample_ratio must be in (0, 1] and keep both dimensions positive")
    cuts = options.get("cuts", [])
    if (not isinstance(cuts, list)
            or any(type(n) is not int or not first < n <= last for n in cuts)
            or cuts != sorted(set(cuts))):
        raise ValueError("cuts must be increasing frame numbers after first and through last")
    return warmup, ratio, {first, *cuts}


def session():
    model = os.getenv("ROTOISFUN_RVM_MODEL")
    if not model or not Path(model).expanduser().is_file():
        raise ValueError("Set ROTOISFUN_RVM_MODEL to a trusted local RVM FP32 ONNX checkpoint")
    provider = os.getenv("ROTOISFUN_RVM_DEVICE", "cpu")
    if provider not in ("cpu", "cuda"):
        raise ValueError("ROTOISFUN_RVM_DEVICE must be cpu or cuda")
    threads = int(os.getenv("ROTOISFUN_RVM_THREADS", "2"))
    if not 1 <= threads <= 128:
        raise ValueError("ROTOISFUN_RVM_THREADS must be between 1 and 128")
    import onnxruntime as ort

    backend = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(Path(model).expanduser().resolve(strict=True)),
                                   options, providers=[backend])
    if backend not in runtime.get_providers():
        raise ValueError(f"{backend} unavailable in this ONNX Runtime installation")
    return runtime


def run(request):
    import cv2 as cv
    import numpy as np
    from face_mesh import movie, sequence

    p = request["project"]
    warmup, ratio, starts = settings(p, request["options"])
    if not p.get("source"):
        raise ValueError("RVM requires a linked plate")
    output = checked(Path(request["output"]))
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError("Expected an empty helper output directory")
    src = Path(p["source"])
    first, last = p["first"], p["last"]
    h, w = p["height"], p["width"]
    cv.setNumThreads(1)
    model = session()
    if src.suffix.lower() in MOVIES:
        frames = movie(SimpleNamespace(input=src, first=first, last=last, fps=p["fps"]))
    else:
        frames = sequence(src, first, last)
    # Keep one model and four state planes per call. Reuse state only between
    # adjacent frames in one continuous shot. Never emit the warmup frames.
    inputs = {"downsample_ratio": np.array([ratio], dtype=np.float32)}
    with closing(frames), tempfile.TemporaryDirectory(dir=output) as temp:
        for n in range(first, last + 1):
            rgb = next(frames, None)
            if rgb is None or rgb.shape != (h, w, 3):
                raise ValueError(f"Missing or mismatched plate at frame {n}")
            inputs["src"] = cv.dnn.blobFromImage(rgb, scalefactor=1/255)
            if n in starts:
                for i in range(1, 5):
                    inputs[f"r{i}i"] = np.zeros((1, 1, 1, 1), dtype=np.float32)
            for _ in range(1 + (warmup if n in starts else 0)):
                alpha, *states = model.run(["pha", "r1o", "r2o", "r3o", "r4o"], inputs)
                if alpha.shape != (1, 1, h, w) or not np.isfinite(alpha).all():
                    raise ValueError(f"Invalid RVM alpha at frame {n}")
                for i, state in enumerate(states, 1):
                    if state.ndim != 4 or state.shape[0] != 1 or not np.isfinite(state).all():
                        raise ValueError(f"Invalid RVM state {i} at frame {n}")
                    inputs[f"r{i}i"] = state
            plane = np.uint16(np.clip(alpha[0, 0], 0, 1) * 65535 + 0.5)
            path = Path(temp) / f"alpha.{n:04d}.png"
            if not cv.imwrite(str(path), plane, [cv.IMWRITE_PNG_COMPRESSION, 2]):
                raise OSError(f"Cannot save alpha at frame {n}")
        if next(frames, None) is not None:
            raise ValueError("Plate produced extra frames")
        for n in range(first, last + 1):
            path = Path(temp) / f"alpha.{n:04d}.png"
            path.rename(output / path.name)
    return {"source": str(output / "alpha.####.png"), "component": "luma"}


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)
        print(json.dumps(run(json.load(sys.stdin))), file=reply)
