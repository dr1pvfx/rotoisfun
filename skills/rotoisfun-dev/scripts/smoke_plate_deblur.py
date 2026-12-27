"""Measure recovery of known extra blur and exercise the real CLI and PNG handoff."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None or data.dtype != np.uint16 or data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"Expected a Rec.709 RGB16 PNG at {path}")
    return data.astype(np.float32) / 65535


def score(a, b):
    return float(-10 * np.log10(max(1e-12, ((a - b)[12:-12, 12:-12] ** 2).mean())))


def invoke(*args):
    result = subprocess.run(args, cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["motion", "defocus", "both", "video"], required=True)
    parser.add_argument("--reference", type=Path, nargs="+", help="Consecutive RGB16 PNGs in order")
    args = parser.parse_args()
    if args.reference:
        ref = [read(frame) for frame in args.reference]
    else:
        rng = np.random.default_rng(42)
        image = np.zeros((129, 193, 3), np.float32)
        for _ in range(120):
            center = tuple(rng.integers([0, 0], [193, 129]))
            cv2.circle(image, center, int(rng.integers(1, 16)), tuple(rng.random(3)), -1)
        ref = [np.roll(image, 2 * t, axis=1) for t in range(5)]
    if min(ref[0].shape[:2]) < 32 or any(x.shape != ref[0].shape for x in ref):
        raise ValueError("Provide matching images at least 32 pixels across")
    y, x = np.mgrid[-4:5, -4:5]
    disk = np.float32(x * x + y * y <= 3.5**2)
    kernels = []
    if args.mode != "defocus":
        kernels.append(np.ones((1, 9), np.float32) / 9)
    if args.mode in ("defocus", "both"):
        kernels.append(disk / disk.sum())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for n, image in enumerate(ref, 1001):
            for kernel in kernels:
                image = cv2.filter2D(image, -1, kernel)
            path = folder / f"in.{n}.png"
            if not cv2.imwrite(str(path), np.rint(image * 65535).astype(np.uint16)):
                raise OSError("Could not write blur fixture")
        last = 1000 + len(ref)
        dest = folder / "result"
        report = invoke(
            sys.executable,
            "-m",
            "plate_deblur",
            "run",
            "--models",
            args.models.resolve(),
            "--device",
            args.device,
            "--mode",
            args.mode,
            "--source",
            folder / "in.####.png",
            "--first",
            "1001",
            "--last",
            str(last),
            "--input-space",
            "rec709",
            "--max-side",
            "0",
            "--fps",
            "25",
            "--output",
            dest,
        )
        before, after = [], []
        for n, image in enumerate(ref, 1001):
            src = read(folder / f"in.{n}.png")
            dst = read(dest / f"plate.{n}.png")
            if dst.shape != image.shape or np.array_equal(src, dst):
                raise ValueError("No restored RGB at the original size")
            before.append(score(src, image))
            after.append(score(dst, image))
        project = folder / "test.roto"
        binary = args.bin.resolve()
        invoke(
            binary,
            "init",
            project,
            "--source",
            report["output"],
            "--first",
            "1001",
            "--last",
            str(last),
            "--fps",
            "25",
        )
        info = invoke(binary, "inspect", project)
        if (info["first"], info["last"], info["fps"], info["height"], info["width"]) != (
            1001,
            last,
            25,
            *ref[0].shape[:2],
        ):
            raise ValueError("RotoIsFun project geometry or timing mismatch")
        # Working RGB must never stand in for the camera master.
        master = folder / "picture"
        blocked = subprocess.run(
            [
                binary,
                "render",
                project,
                "--output",
                master,
                "--format",
                "exr",
                "--source-rgba",
                "--ocio-python",
                sys.executable,
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if blocked.returncode == 0 or master.exists() or "Missing color manifest" not in blocked.stderr:
            raise ValueError(f"Expected unmapped proxy rejection, got {blocked.stderr}")
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "device": report["device"],
                    "frames": len(ref),
                    "psnr_input_db": float(np.mean(before)),
                    "psnr_output_db": float(np.mean(after)),
                }
            )
        )


if __name__ == "__main__":
    main()
