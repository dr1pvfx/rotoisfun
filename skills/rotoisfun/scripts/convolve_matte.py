#!/usr/bin/env python3
"""Convolve linear grayscale PNG16 mattes with one measured lens impulse.

The kernel is a JSON array of rows in observed image orientation. Its center
pixel is the origin. Positive offsets move coverage right and down. Replicated
borders assume coverage continues past the frame. Use overscan and crop after
filtering if off-frame detail can affect the visible edge.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(f"Use a Python environment with NumPy and OpenCV installed. {exc}")


def load_kernel(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, list) or len(row) != len(rows[0])
        or any(type(value) not in (int, float) for value in row)
        for row in rows
    ):
        raise ValueError("Expected a rectangular JSON array of numeric rows")
    psf = np.asarray(rows, dtype=np.float64)
    height, width = psf.shape
    if height % 2 == 0 or width % 2 == 0:
        raise ValueError("Kernel width and height must be odd")
    with np.errstate(over="ignore"):
        total = psf.sum()
    if not np.isfinite(total) or total <= 0 or (psf < 0).any():
        raise ValueError("Kernel weights must be finite and nonnegative with a finite positive sum")
    psf /= total
    dx = psf.sum(axis=0) @ (np.arange(width) - width // 2)
    dy = psf.sum(axis=1) @ (np.arange(height) - height // 2)
    # filter2D computes correlation. Flip both axes for true convolution.
    return np.flip(psf).copy(), [float(dx), float(dy)]


def read_matte(path):
    with path.open("rb") as stream:
        header = stream.read(26)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != b"\x10\x00":
        raise ValueError(f"Expected a 16-bit grayscale PNG at {path}")
    matte = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if matte is None or matte.ndim != 2 or matte.dtype != np.uint16:
        raise ValueError(f"Cannot decode a 16-bit grayscale matte at {path}")
    return matte


def require_fresh(path):
    if os.path.lexists(path):
        raise FileExistsError(f"Choose a fresh output directory. {path} already exists")


def run(args):
    if args.first > args.last:
        raise ValueError("First frame must be at or before last frame")
    name = args.source.name
    if "####" not in name or name.count("#") != 4 or args.source.suffix.lower() != ".png":
        raise ValueError("Source filename must contain one #### token and end in .png")
    require_fresh(args.output)
    kernel, centroid = load_kernel(args.kernel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shape = None
    verified = 0
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".convolve-") as staging:
        for frame in range(args.first, args.last + 1):
            source = args.source.with_name(name.replace("####", f"{frame:04d}"))
            matte = read_matte(source)
            if shape is not None and matte.shape != shape:
                raise ValueError(f"Matte dimensions changed at {source}")
            shape = matte.shape
            filtered = cv2.filter2D(matte.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REPLICATE)
            np.clip(filtered, 0, 65535, out=filtered)
            result = np.rint(filtered, out=filtered).astype(np.uint16)
            dest = Path(staging) / f"matte.{frame:04d}.png"
            if not cv2.imwrite(str(dest), result) or not np.array_equal(read_matte(dest), result):
                raise OSError(f"PNG16 readback failed at frame {frame}")
            verified += 1
        require_fresh(args.output)
        Path(staging).rename(args.output)
    return dict(
        input=str(args.source), source=str(args.output / "matte.####.png"), component="luma",
        first=args.first, last=args.last, frames=verified, verified_files=verified,
        width=shape[1], height=shape[0], kernel=str(args.kernel),
        kernel_centroid_offset_px=centroid, border="replicate",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="PNG16 pattern such as matte.####.png")
    parser.add_argument("--first", required=True, type=int)
    parser.add_argument("--last", required=True, type=int)
    parser.add_argument("--kernel", required=True, type=Path, help="Odd-sized nonnegative JSON weight matrix")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the verified sequence")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), allow_nan=False))
    except (OSError, ValueError, OverflowError, cv2.error) as exc:
        parser.error(str(exc))
