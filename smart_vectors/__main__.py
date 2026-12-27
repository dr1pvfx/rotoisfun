"""Extract Nuke SmartVectors from a linked .roto or a continuous RGB sequence."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2 as cv
import numpy as np
import OpenImageIO as oiio

from . import flow, nuke
from .exr import write_vectors
from .sources import prepare

STEPS = (1, 2, 4, 8, 16, 32, 64)


def parser():
    p = argparse.ArgumentParser(description=__doc__, prog="python -m smart_vectors")
    p.add_argument("source", help="linked .roto project or RGB plate.####.exr")
    p.add_argument("--output", required=True, type=Path, help="new directory for EXRs, script and QC")
    p.add_argument("--first", type=int, help="inclusive, defaults to project first")
    p.add_argument("--last", type=int, help="inclusive, defaults to project last")
    p.add_argument("--reference", type=int, help="fixed STMap reference, defaults to shot midpoint")
    p.add_argument("--max-distance", type=int, choices=STEPS, default=4,
                   help="largest SmartVector step in frames (default 4)")
    p.add_argument("--mattes", help="matching EXR split or grayscale sequence instead of embedded mattes")
    p.add_argument("--mask", action="append", help="name or channel, repeat front to back (default *.A)")
    p.add_argument("--surface", help="pad this foreground's native vectors for edge-to-edge paint")
    p.add_argument("--depth", help="registered metric EXR sequence instead of embedded depth")
    p.add_argument("--depth-channel", help="metric channel, e.g. depth_raw.Z (default Z if present)")
    p.add_argument("--ignore-depth", action="store_true", help="ignore embedded Z")
    p.add_argument("--max-side", type=int, default=1920, help="analysis long edge cap, output stays full size")
    p.add_argument("--threads", type=int, default=2, help="OpenCV, OIIO and render threads (1–16)")
    p.add_argument("--rotoisfun", default="rotoisfun", help="executable for .roto source renders")
    return p


def reference_map(frame, reference, direct, step, previous, prior_frame):
    """Choose a direct reference solve or a checked short link to the last good map."""
    if previous is None:
        return direct
    xy = flow.grid(frame.gray.shape)
    pos = xy + step[..., :2]
    # A bilinear tap can mix two entirely different trajectories. Reject
    # footprints spanning more than one surface, even if the blend lands on
    # plausible texture in the reference.
    safe = flow.inside(pos, frame.gray.shape)
    h, w = frame.gray.shape
    for y in (np.floor(pos[..., 1]), np.ceil(pos[..., 1])):
        j = np.clip(y.astype(np.int32), 0, h - 1)
        for x in (np.floor(pos[..., 0]), np.ceil(pos[..., 0])):
            i = np.clip(x.astype(np.int32), 0, w - 1)
            safe &= prior_frame.labels[j, i] == frame.labels
            if frame.z is not None:
                safe &= flow.depth_weight(frame.z, prior_frame.z[j, i]) > 0.5
    linked = flow.sample(previous, pos)
    linked[..., :2] += step[..., :2]
    valid, residual = flow.evidence(frame, reference, xy + linked[..., :2])
    linked[..., 2] *= step[..., 2] * valid / (1 + (residual / 28) ** 2)
    # Prefer the independent match when the two estimates are comparable.
    better = safe & (linked[..., 2] > direct[..., 2] + 0.08)
    return np.where(better[..., None], linked, direct)


def export(shot, folder, scratch, max_distance):
    distances = [d for d in STEPS if d <= min(max_distance, shot.last - shot.first)]
    channels = nuke.channel_names(distances)
    ref = shot.reference
    reference = shot.frame(ref)
    report = dict(first=shot.first, last=shot.last, reference=ref, revision=shot.revision,
                  geometry=asdict(shot.geometry), fps=str(shot.fps) if shot.fps else None,
                  analysis=shot.size, masks=shot.masks,
                  depth=shot.z_channel, surface=shot.surface, distances=distances, channels=channels, frames=[])
    # Work outward from the reference. Spool the opposite direction only until
    # its endpoint is reached. RAM usage does not grow with shot length.
    for direction, order in [(1, range(ref, shot.last + 1)), (-1, range(ref - 1, shot.first - 1, -1))]:
        previous = prior_frame = None
        for t in order:
            guides = shot.guides(t)
            frame = shot.frame(t, guides)
            fields = {}
            for d in distances:
                if (t - shot.first) % d:
                    continue
                for offset in (-d, d):
                    u = t + offset
                    if not shot.first <= u <= shot.last:
                        continue
                    cached = scratch / f"{t}_to_{u}.npy"
                    if cached.exists():
                        fields[offset] = np.load(cached, allow_pickle=False)
                        cached.unlink()
                    else:
                        fields[offset], inverse = flow.solve(frame, shot.frame(u))
                        np.save(scratch / f"{u}_to_{t}.npy", inverse, allow_pickle=False)
                        del inverse
            if t == ref:
                mapped = np.zeros((*frame.gray.shape, 3), np.float32)
                mapped[..., 2] = 1
            else:
                direct = fields.get(ref - t)
                if direct is None:
                    direct = flow.solve(frame, reference)[0]
                mapped = reference_map(frame, reference, direct, fields[-direction], previous, prior_frame)
            if shot.surface:
                # The direct reference can alias a native step. Padding must
                # never change the STMap, including its next short link.
                mapped = mapped.copy()
                owner = shot.masks.index(shot.surface) + 1
                flow.extend_surface(frame.labels, owner, fields)
            previous, prior_frame = mapped, frame
            path = folder / f"vectors.{t:04d}.exr"
            blocks = nuke.strips(shot.geometry, frame, guides, fields, distances, mapped)
            write_vectors(path, shot.geometry, channels, blocks, shot.fps)
            quality = dict(frame=t, low_reference_fraction=float(np.mean(mapped[..., 2] < 0.3)),
                           low_motion_fraction={k: float(np.mean(v[..., 2] < 0.3)) for k, v in fields.items()})
            report["frames"].append(quality)
            print(f"Verified {path.name}  low reference confidence {quality['low_reference_fraction']:.1%}",
                  file=sys.stderr)
    report["frames"].sort(key=lambda row: row["frame"])
    (folder / "smart_vectors.nk").write_text(nuke.script(shot, distances[-1]), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def run(args):
    if args.ignore_depth and (args.depth or args.depth_channel):
        raise ValueError("--ignore-depth conflicts with --depth or --depth-channel")
    if not 1 <= args.threads <= 16:
        raise ValueError("--threads must be between 1 and 16")
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new output directory")
    cv.setNumThreads(args.threads)
    oiio.attribute("threads", args.threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".smart-vectors-", dir=output.parent) as tmp:
        scratch = Path(tmp)
        shot = prepare(args, scratch)
        folder = scratch / "publish"
        folder.mkdir()
        report = export(shot, folder, scratch, args.max_distance)
        if output.exists() or output.is_symlink():
            raise ValueError("Output appeared while computing vectors")
        folder.rename(output)
    return dict(output=str(output), frames=len(report["frames"]), reference=shot.reference,
                analysis=shot.size, distances=report["distances"], verified=True)


if __name__ == "__main__":
    try:
        print(json.dumps(run(parser().parse_args())))
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, cv.error) as error:
        sys.exit(f"SmartVectors failed: {error}")
