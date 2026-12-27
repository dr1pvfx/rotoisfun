#!/usr/bin/env python3
"""Pilot technical denoise on two synthetic HALF EXR sequences. No camera or Filmbox calibration.

python3 denoise_benchmark.py --bin target/release/rotoisfun --output pilot
python3 denoise_benchmark.py --score pilot/linear --clean 'neat/clean.####.exr'

For an external control process src.####.exr at source resolution and encoding,
with no display transform, scaling or frame renumbering. Keep ref.####.exr out
of inference. The same masks score all methods against the on-disk clean HALF.
Use the flat noise sample at 8,8,48,48. Compare --auto-profile for texture loss.

RGB RMSE is in source units, lower is better. Edge covers ±2 pixels of both
moving borders. Trail covers the next 5 revealed pixels behind the object.
Detail contrast is the regression slope on the centered reference texture
(1 preserves contrast, <1 attenuates, >1 boosts). Inspect motion separately.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import OpenImageIO as oiio

W, H = 256, 160
FRAMES = range(1001, 1013)
Y, X = np.indices((H, W), dtype=np.float32)
SPACES = {"linear": "ACEScg", "graded": "rec709"}


def geometry(frame):
    # Slanted card moving right by a fractional number of pixels per frame.
    u = X - (78 + 2.375 * (frame - FRAMES.start) + .11 * (Y - H / 2))
    body = (Y >= 12) & (Y < H - 12)
    masks = {
        "flat": (X >= 8) & (X < 56) & (Y >= 8) & (Y < 56),
        "edge": body & ((abs(u) <= 2) | (abs(u - 92) <= 2)),
        "trail": body & (u >= -7) & (u < -2) & (frame > FRAMES.start),
        "detail": body & (u >= 8) & (u < 84),
    }
    return u, masks


def fixture(folder, domain):
    folder.mkdir()
    rng = np.random.default_rng(411)
    for frame in FRAMES:
        u, _ = geometry(frame)
        coverage = .5 + .5 * np.tanh(np.minimum(u, 92 - u) / .86)
        detail = .029 * np.sin(2 * np.pi * u / 3.8) + .018 * np.sin(2 * np.pi * (Y + u) / 7)
        rgb = np.array([.18, .24, .12]) + coverage[..., None] * (
            np.array([.38, .08, .27]) + detail[..., None])
        rgb[12:60, 220:248] = (-.03, .04, 3.75 if domain == "linear" else 1.04)
        z = rng.standard_normal(rgb.shape)
        if domain == "linear":
            # Signal-dependent variance plus a read-noise floor.
            noise = z * np.sqrt(.0035**2 + .00046 * np.maximum(rgb, 0))
        else:
            # Fresh, colored grain with a common component and a midtone peak.
            z = .8 * rng.standard_normal((H, W, 1)) + .6 * z
            k = cv2.getGaussianKernel(5, .82)
            z = cv2.sepFilter2D(z, -1, k, k) / np.sum(k**2)
            noise = z * (.009 + .016 * np.sin(np.pi * np.clip(rgb, 0, 1)))
        for name, pixels in (("ref", rgb), ("src", rgb + noise)):
            path = str(folder / f"{name}.{frame}.exr")
            spec = oiio.ImageSpec(W, H, 3, oiio.HALF)
            spec.attribute("compression", "zip")
            spec.attribute("ocio:colorspace", SPACES[domain])
            out = oiio.ImageOutput.create(path)
            if not (out and out.open(path, spec) and out.write_image(pixels.astype("f")) and out.close()):
                raise OSError(f"Cannot create {path}")


def read(path):
    image = oiio.ImageInput.open(str(path))
    if not image:
        raise OSError(f"Cannot read {path}")
    try:
        s = image.spec()
        if ((s.x, s.y, s.width, s.height) != (0, 0, W, H) or
                (s.full_x, s.full_y, s.full_width, s.full_height) != (0, 0, W, H)):
            raise ValueError(f"Misaligned image at {path}")
        pixels = image.read_image(oiio.FLOAT)
        if pixels is None or pixels.ndim != 3 or not set("RGB") <= set(s.channelnames):
            raise ValueError(f"Expected RGB image at {path}")
        rgb = pixels[..., [s.channelnames.index(c) for c in "RGB"]].astype(np.float64)
        if not np.isfinite(rgb).all():
            raise ValueError(f"Nonfinite samples at {path}")
        return rgb
    finally:
        image.close()


def score(folder, pattern):
    sums, counts = {}, {}
    numerator = denominator = 0.
    for frame in FRAMES:
        ref = read(folder / f"ref.{frame}.exr")
        clean = read(str(pattern).replace("####", str(frame)))
        _, masks = geometry(frame)
        error = (clean - ref)**2
        for key, mask in dict(masks, overall=slice(None)).items():
            values = error[mask]
            sums[key] = sums.get(key, 0.) + values.sum()
            counts[key] = counts.get(key, 0) + values.size
        target, actual = ref[masks["detail"]], clean[masks["detail"]]
        target -= target.mean(axis=0)
        numerator += np.sum(target * (actual - actual.mean(axis=0)))
        denominator += np.sum(target**2)
    result = {k + "_rmse": float(np.sqrt(sums[k] / counts[k])) for k in sums}
    return dict(result, detail_contrast=float(numerator / denominator))


def benchmark(root, args):
    results = {}
    for domain, space in SPACES.items():
        folder = root / domain
        fixture(folder, domain)
        source = folder / "src.####.exr"
        results[domain] = {"noisy": score(folder, source)}
        if args.fixtures_only:
            continue
        for method in ["spatial", "temporal"] + ([] if args.skip_neural else ["neural"]):
            output = folder / method
            cmd = [args.bin, "--grade-python", sys.executable, "denoise", "--method", method,
                   "--source", str(source), "--domain", domain, "--input-space", space,
                   "--first", str(FRAMES.start), "--last", str(FRAMES.stop - 1),
                   "--strength", "0.75", "--output", str(output)]
            if not args.auto_profile:
                cmd.extend(["--patch", "8,8,48,48"])
            if method == "neural":
                cmd.extend(["--device", args.device, "--steps", str(args.steps)])
            start = time.monotonic()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            elapsed = time.monotonic() - start
            result = score(folder, output / "clean/clean.####.exr")
            result["cli_seconds"] = round(elapsed, 3)
            result["profile"] = "auto" if args.auto_profile else "8,8,48,48"
            if method == "neural":
                result.update(device=args.device, steps=args.steps)
            results[domain][method] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", default=os.environ.get("ROTOISFUN_BIN", "rotoisfun"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--auto-profile", action="store_true", help="Estimate noise without the flat patch")
    parser.add_argument("--skip-neural", action="store_true", help="Run without Torch")
    parser.add_argument("--fixtures-only", action="store_true", help="Generate clips without running the CLI")
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--output", type=Path, help="Keep fixtures and renders in a fresh directory")
    paths.add_argument("--score", type=Path, help="Existing linear or graded fixture folder")
    parser.add_argument("--clean", help="External clean.####.exr pattern for --score")
    args = parser.parse_args()
    if args.fixtures_only and not args.output:
        parser.error("--fixtures-only requires --output")
    if args.score:
        if not args.clean or args.clean.count("####") != 1:
            parser.error("--score requires --clean with one #### placeholder")
        return {"noisy": score(args.score, args.score / "src.####.exr"),
                "external": score(args.score, args.clean)}
    if args.clean:
        parser.error("--clean requires --score")
    if args.output:
        args.output.mkdir(parents=True)
        return benchmark(args.output.resolve(), args)
    with tempfile.TemporaryDirectory(prefix="rotoisfun-denoise-pilot-") as tmp:
        return benchmark(Path(tmp).resolve(), args)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
