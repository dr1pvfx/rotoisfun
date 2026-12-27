#!/usr/bin/env python3
"""Compare positive, camera-aligned video Z predictions against RGB and reference mattes.

Usage: python3 depth_video_scores.py ROOT METHOD [METHOD ...]
ROOT/plates/CLIP.npz contains rgb (THW3 uint8) and alpha (THW float in [0,1]).
ROOT/METHOD/CLIP.npy contains positive depth (THW float). No rescaling per frame.

Flicker (%) = 100 * mean(abs(log Z_t - (warp(log Z_prev) + warp(log Z_next))/2)).
This is half the absolute second difference along a motion track, in log-percent.
Both neighbor tracks must pass DIS round-trip <=1 px, mean absolute RGB error
<=12/255, alpha change <=0.15 and a 2 px border margin. Lower is steadier.
True acceleration, changing optics and flow errors can still contribute.

Edge recall (%) = 100 * fraction of eligible reference silhouette pixels with
log Z_out - log Z_in > log 1.05. Take inner four-connected boundary pixels at
alpha >=0.5, estimate the inward normal on a Gaussian-smoothed matte, then
sample 3 px each way. Require alpha >=0.9 inside and <=0.1 outside. Higher
means more local depth separation for a nearer subject. This does not measure
false edges, metric accuracy or fine strands excluded by the eligibility test.

All warps sample bilinearly. Each score pools samples across the clip using
the same support for all methods. A null score indicates no eligible samples.
"""

import argparse
import json
import os
from pathlib import Path

for backend in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[backend] = "2"

import cv2
import numpy as np


def warp(array, xy):
    return cv2.remap(array, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def inside(xy, shape, margin=0):
    h, w = shape
    return (
        (xy[..., 0] >= margin)
        & (xy[..., 0] <= w - 1 - margin)
        & (xy[..., 1] >= margin)
        & (xy[..., 1] <= h - 1 - margin)
    )


def tracks(grid, rgb, alpha, t, neighbor, forward, reverse):
    xy = grid + forward
    valid = inside(xy, alpha.shape[1:], 2)
    valid &= np.sum((forward + warp(reverse, xy)) ** 2, axis=2) <= 1
    valid &= cv2.absdiff(rgb[t], warp(rgb[neighbor], xy)).mean(axis=2) <= 12
    valid &= np.abs(alpha[t] - warp(alpha[neighbor], xy)) <= 0.15
    return xy, valid


def silhouette(alpha):
    mask = (alpha >= 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    y, x = np.nonzero(mask - cv2.erode(mask, kernel))
    smooth = cv2.GaussianBlur(alpha, (7, 7), 1)
    normal = np.stack(
        [cv2.Sobel(smooth, cv2.CV_32F, dx, dy)[y, x] for dx, dy in [(1, 0), (0, 1)]], axis=1
    )
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-5
    center = np.stack((x, y), axis=1)[keep].astype(np.float32)
    offset = normal[keep] * (3.0 / length[keep, None])
    # Pack sparse samples into rows for remap, keeping both dimensions below 32767.
    fg, bg = center + offset, center - offset
    valid = inside(fg, alpha.shape) & inside(bg, alpha.shape)
    for start in range(0, len(fg), 16000):
        part = slice(start, start + 16000)
        a, b = fg[part, None], bg[part, None]
        good = valid[part] & (warp(alpha, a)[:, 0] >= 0.9) & (warp(alpha, b)[:, 0] <= 0.1)
        if good.any():
            yield a[good], b[good]


def score(rgb, alpha, depths):
    if (
        rgb.ndim != 4
        or rgb.shape[3] != 3
        or rgb.dtype != np.uint8
        or rgb.shape[:3] != alpha.shape
        or len(rgb) < 3
        or not np.isfinite(alpha).all()
        or alpha.min() < 0
        or alpha.max() > 1
    ):
        raise ValueError("Expected 3+ RGB8 frames with aligned reference coverage in [0,1]")
    alpha = np.ascontiguousarray(alpha, dtype=np.float32)
    logs = {}
    for method, z in depths.items():
        if z.shape != alpha.shape or not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError(f"{method} requires finite positive Z aligned to the reference")
        logs[method] = np.log(z, dtype=np.float32)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid = np.indices(alpha.shape[1:], dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    center = inside(grid, alpha.shape[1:], 2)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    jitter = dict.fromkeys(logs, 0.0)
    hits = dict.fromkeys(logs, 0)
    samples = edges = 0
    for t, matte in enumerate(alpha):
        for fg, bg in silhouette(matte):
            edges += len(fg)
            for name, z in logs.items():
                hits[name] += int(np.count_nonzero(warp(z[t], bg) - warp(z[t], fg) > np.log(1.05)))
        if t == len(rgb) - 1:
            break
        fwd = flow.calc(gray[t], gray[t + 1], None)
        rev = flow.calc(gray[t + 1], gray[t], None)
        if t > 0:
            nxt, good = tracks(grid, rgb, alpha, t, t + 1, fwd, rev)
            valid = center & prior_good & good
            samples += int(valid.sum())
            for name, z in logs.items():
                prediction = 0.5 * (warp(z[t - 1], prev) + warp(z[t + 1], nxt))
                jitter[name] += float(np.abs(z[t] - prediction).sum(where=valid, dtype=np.float64))
        prev, prior_good = tracks(grid, rgb, alpha, t + 1, t, rev, fwd)
    return {
        name: dict(
            flicker=100 * jitter[name] / samples if samples else None,
            edge_recall=100 * hits[name] / edges if edges else None,
            motion_samples=samples,
            edge_samples=edges,
        )
        for name in logs
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--clips", nargs="+", help="Selected clip basenames, default all plate files")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    plates = args.root / "plates"
    clips = args.clips or sorted(file.stem for file in plates.glob("*.npz"))
    if not clips:
        parser.error("No clips in ROOT/plates")
    results = {name: {} for name in args.methods}
    for clip in clips:
        with np.load(plates / f"{clip}.npz", allow_pickle=False) as data:
            depths = {
                name: np.load(args.root / name / f"{clip}.npy", mmap_mode="r", allow_pickle=False)
                for name in results
            }
            for name, metrics in score(data["rgb"], data["alpha"], depths).items():
                results[name][clip] = metrics
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
