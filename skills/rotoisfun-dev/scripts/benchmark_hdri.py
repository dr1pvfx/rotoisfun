"""Degrade complete linear Rec.709 EXRs, then score lighting recovered by the CLI.

Runs locally in a temporary directory. Add --diffhdr only on a configured GPU
host. Use --keep with a fresh path for side-by-side inspection in a renderer.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import cv2 as cv
import numpy as np
import OpenImageIO as oiio


def load(path):
    inp = oiio.ImageInput.open(str(path))
    if not inp:
        raise ValueError(f"Cannot read {path}")
    try:
        spec = inp.spec()
        if spec.width != spec.height * 2 or tuple(spec.channelnames[:3]) != tuple("RGB"):
            raise ValueError("Supply a 2:1 linear Rec.709 RGB environment")
        rgb = inp.read_image(oiio.FLOAT)[:, :, :3]
        if not np.isfinite(rgb).all():
            raise ValueError("Nonfinite reference")
        return rgb
    finally:
        inp.close()


def capture(path, rgb, ev):
    signal = np.clip(rgb * 2.**ev, 0, 1)
    srgb = np.where(signal < .0031308, 12.92 * signal, 1.055 * signal**(1/2.4) - .055)
    if not cv.imwrite(str(path), np.rint(srgb[:, :, ::-1] * 255).astype('uint8')):
        raise RuntimeError("Cannot write simulated exposure")
    return str(path)


class Score:
    """Compare integrated luminance and cosine-weighted irradiance at six normals."""

    def __init__(self, truth):
        h, w = truth.shape[:2]
        lat = np.pi * ((np.arange(h) + .5) / h - .5)
        lon = 2*np.pi * ((np.arange(w) + .5) / w - .5)
        area = self.area = np.cos(lat)[:, None]
        rays = [area * np.sin(lon), np.sin(lat)[:, None], area * np.cos(lon)]
        y, x = np.unravel_index(self.luma(truth).argmax(), (h, w))
        toward = sum(axis * axis[y, x % axis.shape[1]] for axis in rays)
        self.key = toward > np.cos(np.radians(5))
        self.diffuse = [np.maximum(axis * sign, 0) for axis in rays for sign in (-1, 1)]
        self.reference = self.energy(truth)

    @staticmethod
    def luma(rgb):
        return rgb @ np.array([.2126, .7152, .0722], 'f')

    def energy(self, rgb):
        weighted = self.luma(rgb) * self.area
        return np.array([weighted.sum(), weighted[self.key].sum(),
                         *((weighted * kernel).sum() for kernel in self.diffuse)])

    def measure(self, rgb):
        stops = np.log2(np.maximum(self.energy(rgb), 1e-12) / np.maximum(self.reference, 1e-12))
        return dict(total_ev=round(float(stops[0]), 4), key_ev=round(float(stops[1]), 4),
                    worst_diffuse_ev=round(float(np.max(np.abs(stops[2:]))), 4))


def benchmark(args, source, root):
    root.mkdir()

    def run(name, *options):
        dest = root / name
        command = [args.bin, "hdri", "--projection", "latlong", "--output", str(dest), *options]
        report = json.loads(subprocess.check_output(command))
        if not report["verified"] or report["coverage"] < .99999:
            raise RuntimeError("Incomplete map")
        return load(dest / report["environment"])

    truth = run("reference", "--source", str(source), "--input-space", "linear")
    score = Score(truth)
    # Simulate different sensor exposures BEFORE hard clipping and quantization.
    original = load(source)
    offsets = [-18, -14, -10, -6, -2, 0, 2]
    frames = {ev: capture(root / f"capture_{ev}.png", original, ev) for ev in offsets}
    still = ["--source", frames[0], "--input-space", "srgb"]
    stack = [arg for path in frames.values() for arg in ("--still", path)]
    result = dict(source=source.name)
    result["sdr"] = score.measure(run("sdr", *still))
    result["plus_two"] = score.measure(run("manual", *still, "--highlight-stops", "2"))
    result["bracket"] = score.measure(run("bracket", *stack, "--input-space", "srgb",
                                         "--exposures=" + ",".join(map(str, offsets))))
    if args.diffhdr:
        result["diffhdr"] = score.measure(run("diffhdr", *still, "--sdr-expansion", "diffhdr"))
        folder = root / "diffhdr"
        gain = json.loads((folder / "report.json").read_text())["diffhdr_gain"]
        if gain is not None:
            result["prediction_at_matched_ev"] = score.measure(
                load(folder / "diffhdr" / "predicted.exr") * gain)
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default="rotoisfun")
    parser.add_argument("--diffhdr", action="store_true")
    parser.add_argument("--keep", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    if args.keep:
        args.keep.mkdir(parents=True)
    for i, source in enumerate(args.sources):
        with tempfile.TemporaryDirectory() as temp:
            benchmark(args, source, (args.keep or Path(temp)) / f"{i}-{source.stem}")


if __name__ == "__main__":
    main()
