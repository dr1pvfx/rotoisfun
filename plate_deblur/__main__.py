"""Run from the checkout with python -m plate_deblur."""

import argparse
import json
import os
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from . import assets


def parser():
    cli = argparse.ArgumentParser(description="Restore a plate locally. Run once per continuous shot.")
    commands = cli.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("fetch", help="Download and verify pinned public model files only")
    run = commands.add_parser("run", help="Offline inference on numbered EXR or RGB PNG plates")
    for p in (fetch, run):
        p.add_argument(
            "--models",
            type=Path,
            default=os.getenv("ROTOISFUN_DEBLUR_MODELS"),
            required=not os.getenv("ROTOISFUN_DEBLUR_MODELS"),
        )
        modes = list(assets.MODES) + (["all"] if p is fetch else [])
        p.add_argument("--mode", choices=modes, required=True)
    run.add_argument("--source", required=True, help="Single file, #### or %%04d sequence")
    run.add_argument(
        "--output", required=True, type=Path, help="New directory for plate.####.png and run.json"
    )
    run.add_argument("--first", type=int, default=1)
    run.add_argument("--last", type=int, help="Inclusive, defaults to first")
    run.add_argument("--fps", type=float, default=24)
    run.add_argument(
        "--input-space", required=True, help="rec709 for finished PNGs or exact scene-linear EXR space"
    )
    run.add_argument("--config", help="Trusted local OCIO config or versioned ocio:// URI")
    run.add_argument("--display")
    run.add_argument("--view")
    run.add_argument("--straight", action="store_true", help="Treat EXR alpha as unassociated")
    run.add_argument(
        "--max-side", type=int, default=512, help="Draft long edge in stored pixels, 0 for native"
    )
    run.add_argument(
        "--linear-output", action="store_true", help="Also write float EXR detail pass at native size"
    )
    run.add_argument("--mask", help="Native grayscale PNG coverage file or sequence")
    run.add_argument("--strength", type=float, default=0.75)
    run.add_argument("--tile", type=int, default=512)
    run.add_argument("--overlap", type=int, default=96)
    run.add_argument("--window", type=int, default=7, help="Frames per video window")
    run.add_argument("--stabilize", action="store_true", help="Align and average neighboring corrections")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="auto")
    return cli


def path_for(pattern, n, require_pattern=False):
    markers = list(re.finditer(r"#+|%0([1-9][0-9]?)d", pattern))
    if len(markers) > 1 or (not markers and require_pattern):
        raise ValueError("Provide one #### or %04d sequence marker")
    if markers:
        m = markers[0]
        width = int(m[1]) if m[1] else len(m[0])
        pattern = pattern[: m.start()] + str(n).zfill(width) + pattern[m.end() :]
    path = Path(pattern).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected local file: {path}")
    return path


def stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def validate(a):
    if a.last is None:
        a.last = a.first
    if (
        not -10_000_000 <= a.first <= a.last <= 10_000_000
        or a.last - a.first > 1_000_000
        or not 0 < a.fps <= 10000
    ):
        raise ValueError("Invalid frame range or fps")
    if not 0 <= a.strength <= 1 or not 0 <= a.max_side <= 32768:
        raise ValueError("Use strength in [0,1] and max-side in [0,32768]")
    if not 32 <= a.tile <= 32768 or not 0 <= a.overlap < a.tile:
        raise ValueError("Use tile >= 32 and 0 <= overlap < tile")
    if not 0 <= a.seed < 2**63 or not 2 <= a.window <= 1024:
        raise ValueError("Invalid seed or video window")
    if a.mode == "video" and a.first == a.last:
        raise ValueError("Video requires at least two consecutive frames")
    if a.linear_output and (a.max_side or a.input_space == "rec709"):
        raise ValueError("Linear output requires native scene-linear EXRs and --max-side 0")
    if a.output.exists() or a.output.is_symlink():
        raise ValueError("Use a new output directory")


def provenance(folder, manifest):
    # The Rust renderer must never mistake an inference image for original RGBA.
    (folder / ".rotoisfun-proxy").write_text("1\n", encoding="ascii")
    geom = manifest["geometry"]
    opts = manifest["options"]
    if opts["input_space"] == "rec709" or manifest["view_size"] != geom["display_window"][2:]:
        return
    mapping = []
    for n, frame in manifest["frames"].items():
        size, mtime = frame["source_stamp"]
        mapping.append(
            {
                **geom,
                "frame": n,
                "input": frame["source"],
                "input_size": size,
                "input_mtime_ns": mtime,
                "subimage": 0,
                "file": f"plate.{n:04d}.png",
                "sha256": frame["sha256"],
            }
        )
    # Match helpers/ocio_plate.py and helpers/source_render.py. Always point to
    # the untouched input, including when a separate detail pass was requested.
    width, height = manifest["view_size"]
    doc = {
        **geom,
        "schema": 1,
        "format": "RGB16 PNG",
        "width": width,
        "height": height,
        "first": opts["first"],
        "last": opts["last"],
        "frames": len(mapping),
        "mapping": mapping,
        "model_view": {**manifest["transform"], "kind": "scene", "resolved_by": "explicit input_space"},
    }
    (folder / "manifest.json").write_text(json.dumps(doc, allow_nan=False) + "\n", encoding="utf-8")


def run(a):
    validate(a)
    import cv2
    import numpy as np
    import torch

    from . import plates, restore

    if a.device == "auto":
        a.device = (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    cv2.setNumThreads(2)
    plates.oiio.attribute("threads", 4)
    plates.oiio.attribute("exr_threads", 4)
    a.source = str(Path(a.source).absolute())
    if a.mask:
        a.mask = str(Path(a.mask).absolute())
    if a.config and not a.config.startswith("ocio://"):
        a.config = str(Path(a.config).resolve(strict=True))
    cpu, transform = plates.processor(a)
    frame_info = {}
    geometry = None
    stamps = {}

    def read(n):
        nonlocal geometry
        path = path_for(a.source, n, a.first != a.last)
        stamps[n] = (path, stamp(path))
        view, spec, _ = plates.read(path, cpu, a.max_side, a.straight)
        geo = dict(
            plates.ocio_plate.windows(spec),
            channels=list(spec.channelnames),
            tags=plates.model_color.image_tags(spec, path),
            associated=spec.nchannels == 4
            and not a.straight
            and not spec.get_int_attribute("oiio:UnassociatedAlpha"),
        )
        if geometry is not None and geo != geometry:
            raise ValueError(f"Geometry, color metadata or channel layout changed at frame {n}")
        geometry = geo
        if stamps[n] != (path, stamp(path)):
            raise ValueError("Plate changed during decode")
        return view

    # Permit the models to report timings without corrupting CLI JSON.
    with redirect_stdout(sys.stderr):
        predict = restore.load(a.models, a.mode, a.device, a.seed)
        dest = a.output.resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".deblur-") as stage:
            folder = Path(stage)
            if a.linear_output:
                (folder / "linear").mkdir()
            window = a.window if a.mode == "video" else 1
            frames = restore.sequence(read, predict, a.first, a.last, a.tile, a.overlap, window)
            if a.stabilize:
                frames = restore.stabilize(frames)
            for n, before, proposal in frames:
                strength = np.float32(a.strength)
                if a.mask:
                    width, height = geometry["data_window"][2:]
                    shape = (height, width)
                    strength = strength * plates.mask(path_for(a.mask, n), shape, a.max_side)
                if a.linear_output:
                    path = path_for(a.source, n)
                    original, spec, data = plates.read(path, cpu, 0, a.straight)
                    if stamps[n] != (path, stamp(path)) or not np.array_equal(before, original):
                        raise ValueError("Source changed during inference")
                    gain = plates.detail_gain(before, proposal, strength)
                    plates.write_linear(folder / "linear" / f"plate.{n:04d}.exr", spec, data, gain)
                    after, _ = plates.model_color.view_rgb(data, cpu, geometry["associated"])
                    del data, original, gain
                else:
                    after = np.clip(before + (proposal - before) * strength[..., None], 0, 1)
                png = folder / f"plate.{n:04d}.png"
                plates.write_view(png, after)
                source, source_stamp = stamps.pop(n)
                frame_info[n] = {
                    "source": str(source),
                    "source_stamp": source_stamp,
                    "sha256": assets.sha256(png),
                    "mean_abs_change": float(np.abs(after - before).mean()),
                }
                print(f"Verified frame {n}", file=sys.stderr, flush=True)

            manifest = {
                "version": 1,
                "options": vars(a),
                "geometry": geometry,
                "transform": transform,
                "view_size": [after.shape[1], after.shape[0]],
                "frames": frame_info,
                "assets": {k: assets.SOURCES[k][1] for k in assets.MODES[a.mode]},
                "torch": torch.__version__,
                "output": "plate.####.png",
            }
            provenance(folder, manifest)
            (folder / "run.json").write_text(
                json.dumps(manifest, indent=2, default=str, allow_nan=False) + "\n"
            )
            if dest.exists() or dest.is_symlink():
                raise ValueError("Output directory appeared during inference")
            folder.rename(dest)
    return {
        "output": str(dest / "plate.####.png"),
        "first": a.first,
        "last": a.last,
        "fps": a.fps,
        "mode": a.mode,
        "device": a.device,
        "size": manifest["view_size"],
    }


def main():
    args = parser().parse_args()
    try:
        if args.action == "fetch":
            assets.fetch(args.models, args.mode)
        else:
            print(json.dumps(run(args)))
    except (OSError, ValueError, RuntimeError, ImportError) as err:
        sys.exit(f"plate_deblur: {err}")


if __name__ == "__main__":
    main()
