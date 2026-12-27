"""Make a local A/B movie from trusted run directories and their original plate."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import plates
from .__main__ import path_for, stamp

LABELS = {
    "motion": "LAformer   /   Motion",
    "defocus": "LAformer   /   Defocus",
    "both": "LAformer   /   Motion + defocus",
    "video": "RealVDeblur   /   Video",
}


def checked_view(folder, n, digest):
    data = (folder / f"plate.{n:04d}.png").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Restored view changed at frame {n}")
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def compare(dirs, output, label, slow):
    runs = [json.loads((d / "run.json").read_text()) for d in dirs]
    base = runs[0]
    opts = argparse.Namespace(**base["options"])
    for run in runs[1:]:
        if any(run[k] != base[k] for k in ("geometry", "transform", "view_size")) or any(
            run["options"][k] != getattr(opts, k) for k in ("source", "first", "last", "fps", "straight")
        ):
            raise ValueError("Compare only matching plates, ranges, geometry and views")
    if len(dirs) > 3 or output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise ValueError("Supply 1–3 local runs and a new .mp4 output")
    cpu, transform = plates.processor(opts)
    if transform != base["transform"]:
        raise ValueError("Viewing transform changed since inference")
    par = base["geometry"]["pixel_aspect"]
    w, h = base["view_size"]
    pw = min(640, 2 * round(w * par / 2))
    ph = 2 * round(pw * h / w / par / 2)
    if not (160 <= pw <= 640 and 64 <= ph <= 1280):
        raise ValueError("Unsupported review aspect or view too small")
    panels = ["Source"] + [LABELS[r["options"]["mode"]] for r in runs]
    width, height = (pw + 10) * len(panels) + 30, ph + 116
    heading, small = ImageFont.load_default(size=20), ImageFont.load_default(size=15)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "comparison.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(opts.fps / slow),
            "-i",
            "-",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "13",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            str(target),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for n in range(opts.first, opts.last + 1):
                source = path_for(opts.source, n)
                if any(
                    str(source) != row["source"] or stamp(source) != row["source_stamp"]
                    for row in (r["frames"][str(n)] for r in runs)
                ):
                    raise ValueError("Source changed since inference")
                rgb = plates.read(source, cpu, opts.max_side, opts.straight)[0]
                pictures = [np.rint(rgb * 255).astype(np.uint8)]
                for d, run in zip(dirs, runs):
                    pic = checked_view(d, n, run["frames"][str(n)]["sha256"])
                    if pic is None or pic.shape != (h, w, 3) or pic.dtype != np.uint16:
                        raise ValueError(f"Missing or invalid RGB16 frame {n}")
                    pictures.append(np.rint(pic[:, :, ::-1] / 257).astype(np.uint8))
                canvas = Image.new("RGB", (width, height), "#101316")
                draw = ImageDraw.Draw(canvas)
                draw.text((20, 14), label, font=heading, fill="#ffffff")
                draw.text(
                    (width - 20, 17),
                    f"FRAME  {n:04d}     /     {opts.fps:g} fps     /     {1 / slow:g}x",
                    anchor="ra",
                    font=small,
                    fill="#b5bfca",
                )
                for i, (name, image) in enumerate(zip(panels, pictures)):
                    x = 20 + i * (pw + 10)
                    draw.text((x, 54), name, font=small, fill="#89e0cc" if i else "#c1c9ce")
                    if i:
                        mix = runs[i - 1]["options"]["strength"]
                        draw.text((x + pw, 54), f"{mix:.0%}", anchor="ra", font=small, fill="#b5bfca")
                    canvas.paste(Image.fromarray(image).resize((pw, ph), Image.Resampling.LANCZOS), (x, 80))
                fraction = (n - opts.first + 1) / (opts.last - opts.first + 1)
                draw.line((20, height - 18, width - 20, height - 18), fill="#40464e", width=2)
                draw.line(
                    (20, height - 18, 20 + fraction * (width - 40), height - 18), fill="#89e0cc", width=2
                )
                encoder.stdin.write(canvas.tobytes())
        if encoder.returncode:
            raise RuntimeError("FFmpeg review failed")
        output.hardlink_to(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path, nargs="+")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--label", default="Plate restoration")
    cli.add_argument("--slow", type=int, choices=[1, 2, 4, 8], default=1)
    args = cli.parse_args()
    compare(args.runs, args.output, args.label, args.slow)
