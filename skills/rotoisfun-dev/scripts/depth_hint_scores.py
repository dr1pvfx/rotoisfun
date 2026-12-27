#!/usr/bin/env python3
"""Evaluate depth hints offline using NumPy, OpenCV and the source checkout.

Usage: python3 depth_hint_scores.py ROOT METHOD [METHOD ...] [--clips sun studio]
ROOT/gt/manifest.json lists stills with id and z (HW meters .npy relative to gt).
ROOT/plates/CLIP.npz contains reference alpha (THW). ROOT/sam/ID.npy holds an
independently estimated matte in [0,1] and ROOT/METHOD/ID.npy holds positive
metric Z. Both use the reference shape. Stills also accept a leading singleton.

Scores are percentages. For valid sensor Z in [0.5,5] meters, AbsRel averages
|prediction / truth - 1|, delta1 counts ratios strictly within a factor of 1.25.
Aligned AbsRel rescales by median(truth) / median(prediction) per still.
Compare the median predicted Z in the tight box vs the selection itself
against the median valid sensor Z of that same selected object. Compare
raw and experimentally matte-guided depth on the same six-pixel edge band.
Trusted coverage is the share of that valid band passing local consistency.

Videos test the opposite direction independently on original masks and on a
four-pixel elliptical dilation. IoU and boundary F1 (inner eight-connected
contours, two-pixel tolerance) use threshold 0.5 before and after the hint.
Average eligible frames per clip, then average clips or stills equally.
Empty reference foregrounds or contours have no IoU or F1 support respectively.
For eligible references a missing predicted object scores zero. Nulls mean no
support. Missing files are listed separately. Compare the same IDs across runs.
"""

import argparse
import json
import os
from pathlib import Path
import sys

for backend in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[backend] = "2"

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "helpers"))
from depth_hints import candidate, fields


def mean(values):
    valid = [x for x in values if x is not None]
    return sum(valid) / len(valid) if valid else None


def coverage(mask, shape):
    if (
        mask.shape != shape
        or not mask.size
        or not np.isfinite(mask).all()
        or mask.min() < 0
        or mask.max() > 1
    ):
        raise ValueError(f"Expected registered coverage in [0,1] with shape {shape}")
    return (mask >= 0.5).astype(np.uint8)


def matte_to_depth(z, mask, radius=6):
    """Experimental reverse direction for evaluation only. Never feed this back."""
    hard, inside, outside, log_z, fg, bg, band, trusted, p = fields(z, mask, radius)
    target = np.where(hard, fg, bg)
    weight = np.where(trusted & (p > -0.1) & (p < 1.1), (radius + 1 - inside - outside) / radius, 0)
    refined = np.where(weight > 0, np.exp(log_z + weight * (target - log_z)), z)
    return refined, band, trusted


STILL_KEYS = (
    "abs_rel",
    "delta1",
    "aligned_abs_rel",
    "box_abs_rel",
    "mask_abs_rel",
    "edge_abs_rel",
    "refined_edge_abs_rel",
    "trusted_coverage",
)


def still(gt, z, mask):
    if gt.ndim != 2 or not gt.size or z.shape != gt.shape or not np.isfinite(z).all() or z.min() <= 0:
        raise ValueError("Expected registered HW arrays with positive finite predicted Z")
    valid = np.isfinite(gt) & (gt >= 0.5) & (gt <= 5)
    out = dict.fromkeys(STILL_KEYS)
    out.update(samples=int(valid.sum()), edge_samples=0)

    def abs_rel(truth, pred):
        return float(np.mean(np.abs(pred - truth) / truth, dtype=np.float64) * 100)

    if valid.any():
        truth, pred = gt[valid], z[valid]
        out.update(
            abs_rel=abs_rel(truth, pred),
            delta1=float(100 * np.mean(np.maximum(truth / pred, pred / truth) < 1.25)),
            aligned_abs_rel=abs_rel(truth, pred * np.median(truth) / np.median(pred)),
        )
    if mask is not None:
        hard = coverage(mask, gt.shape)
        selected = valid & (hard > 0)
        if selected.any():
            x, y, w, h = cv2.boundingRect(hard)
            distance = np.median(gt[selected])
            out["box_abs_rel"] = abs_rel(distance, np.median(z[y : y + h, x : x + w]))
            out["mask_abs_rel"] = abs_rel(distance, np.median(z[hard > 0]))
        refined, band, trusted = matte_to_depth(z, hard)
        edge = valid & band
        out["edge_samples"] = int(edge.sum())
        if edge.any():
            out.update(
                edge_abs_rel=abs_rel(gt[edge], z[edge]),
                refined_edge_abs_rel=abs_rel(gt[edge], refined[edge]),
                trusted_coverage=float(100 * trusted[edge].mean()),
            )
    return out


def contour(mask):
    return mask - cv2.erode(mask, np.ones((3, 3), np.uint8))


def boundary_f(mask, reference):
    if not reference.any():
        return None
    predicted = contour(mask)
    if not predicted.any():
        return 0.0

    def rate(a, b):
        return float(np.mean(cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)[a > 0] <= 2.0))

    p, r = rate(predicted, reference), rate(reference, predicted)
    return 200 * p * r / (p + r) if p + r else 0.0


VIDEO_KEYS = tuple(
    prefix + key
    for prefix in ("", "dilated_")
    for key in ("iou", "hinted_iou", "boundary_f", "hinted_boundary_f")
)


def video(alpha, depths, masks):
    if depths.ndim != 3:
        raise ValueError("Expected THW video depth")
    refs = coverage(alpha, depths.shape)
    masks = coverage(masks, depths.shape)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    rows = []
    for z, mask, ref in zip(depths, masks, refs):
        row = {}
        boundary = contour(ref)
        for prefix, original in (("", mask), ("dilated_", cv2.dilate(mask, kernel))):
            hard, *_, trusted, p = fields(z, original)
            for name, m in (("", hard), ("hinted_", candidate(hard, trusted, p))):
                row[prefix + name + "iou"] = (
                    100 * np.count_nonzero(m & ref) / np.count_nonzero(m | ref) if ref.any() else None
                )
                row[prefix + name + "boundary_f"] = boundary_f(m, boundary)
        rows.append(row)
    return dict(
        {k: mean(r[k] for r in rows) for k in VIDEO_KEYS},
        frames=len(rows),
        iou_frames=sum(r["iou"] is not None for r in rows),
        boundary_frames=sum(r["boundary_f"] is not None for r in rows),
    )


def evaluate(root, method, manifest, clips):
    missing, stills, videos = [], {}, {}

    def load(path, single=False):
        if not path.is_file():
            missing.append(str(path.relative_to(root)))
            return None
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if path.suffix == ".npz":
            with a:
                return a["alpha"]
        return a[0] if single and a.ndim == 3 and len(a) == 1 else a

    for row in manifest:
        name = row["id"]
        gt = load(root / "gt" / row["z"], True)
        z = load(root / method / f"{name}.npy", True)
        mask = load(root / "sam" / f"{name}.npy", True)
        if gt is not None and z is not None:
            stills[name] = still(gt, z, mask)
    for name in clips:
        alpha = load(root / "plates" / f"{name}.npz")
        z = load(root / method / f"{name}.npy")
        mask = load(root / "sam" / f"{name}.npy")
        if alpha is not None and z is not None and mask is not None:
            videos[name] = video(alpha, z, mask)
    s = {k: mean(r[k] for r in stills.values()) for k in STILL_KEYS}
    edges = [r for r in stills.values() if r["edge_samples"]]
    s.update(
        scenes=sum(r["samples"] > 0 for r in stills.values()),
        edge_scenes=len(edges),
        improved=sum(r["refined_edge_abs_rel"] < r["edge_abs_rel"] for r in edges),
    )
    v = {k: mean(r[k] for r in videos.values()) for k in VIDEO_KEYS}
    v.update(
        iou_clips=sum(r["iou_frames"] > 0 for r in videos.values()),
        boundary_clips=sum(r["boundary_frames"] > 0 for r in videos.values()),
    )
    return dict(stills=stills, stills_mean=s, video=videos, video_mean=v, missing=missing)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--no-stills", action="store_true", help="Skip the RGB-D manifest")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clips", nargs="+", help="Clip basenames, default all plate files")
    group.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    manifest = [] if args.no_stills else json.loads((args.root / "gt/manifest.json").read_text())
    clips = (
        []
        if args.no_video
        else args.clips or sorted(f.stem for f in (args.root / "plates").glob("*.npz"))
    )
    if not manifest and not clips:
        parser.error("No stills or clips selected")
    results = {m: evaluate(args.root, m, manifest, clips) for m in args.methods}
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
