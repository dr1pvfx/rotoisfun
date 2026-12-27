#!/usr/bin/env python3
"""Offline capacity arithmetic for independent frames and spatial tiles."""

import argparse
import json
import math


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def axis_tiles(length, tile, overlap):
    """Count regular strides plus the final edge-aligned tile."""
    step = tile - overlap
    last_start = max(0, length - tile)
    return 1 + (last_start + step - 1) // step


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Without tile options, each frame counts as one tile. "
            "Temporal windows, batching and peak memory are outside this calculation."
        ),
    )
    parser.add_argument("--width", type=positive_int, required=True)
    parser.add_argument("--height", type=positive_int, required=True)
    parser.add_argument("--frames", type=positive_int, required=True)
    parser.add_argument("--tile", type=positive_int, help="square tile size in pixels")
    parser.add_argument("--overlap", type=int, help="tile overlap in pixels")
    parser.add_argument("--stages", type=positive_int, default=1, help="sequential model stages per tile")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument(
        "--seconds-per-tile", type=positive_seconds,
        help="warmed seconds per spatial tile for all stages together",
    )
    timing.add_argument(
        "--seconds-per-frame", type=positive_seconds,
        help="end-to-end seconds per complete frame",
    )
    parser.add_argument(
        "--bytes-per-frame", type=positive_int,
        help="actual combined output bytes of all files per frame",
    )
    args = parser.parse_args()

    if (args.tile is None) != (args.overlap is None):
        parser.error("--tile and --overlap must be supplied together")
    tiles_per_frame = 1
    if args.tile is not None:
        if not 0 <= args.overlap < args.tile:
            parser.error("--overlap must be nonnegative and smaller than --tile")
        tiles_per_frame = (
            axis_tiles(args.width, args.tile, args.overlap)
            * axis_tiles(args.height, args.tile, args.overlap)
        )

    total_tiles = args.frames * tiles_per_frame
    report = dict(
        width=args.width, height=args.height, frames=args.frames, stages=args.stages,
        tiles_per_frame=tiles_per_frame, total_tiles=total_tiles,
        model_calls=total_tiles * args.stages,
    )
    if args.tile is not None:
        report.update(tile=args.tile, overlap=args.overlap)

    try:
        if args.seconds_per_tile is not None:
            report["single_worker_seconds"] = total_tiles * args.seconds_per_tile
            report["timing_basis"] = "tile"
        elif args.seconds_per_frame is not None:
            report["single_worker_seconds"] = args.frames * args.seconds_per_frame
            report["timing_basis"] = "frame"
    except OverflowError:
        parser.error("calculated seconds exceed the numeric range")
    if "single_worker_seconds" in report and not math.isfinite(report["single_worker_seconds"]):
        parser.error("calculated seconds exceed the numeric range")
    if args.bytes_per_frame is not None:
        report["total_bytes"] = args.frames * args.bytes_per_frame

    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
