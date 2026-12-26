#!/usr/bin/env python3
"""Starter helper for RGB stills and numbered image sequences. Requires NumPy and Pillow."""
import json
import os
from pathlib import Path
import re
import sys


def prepare(options):
    """Load a model once here. Keep sequence state in the returned function."""
    if options:
        raise ValueError("This example accepts no options")

    def predict(rgb):
        # Replace this example with source-sized float alpha in [0, 1].
        return rgb[:, :, 0] / 255.0

    return predict


def checked(path):
    if not path.is_absolute():
        raise ValueError("Absolute path required")
    real = path.resolve(strict=True)
    root = os.environ.get("ROTOISFUN_ROOT")
    if root and not real.is_relative_to(Path(root).resolve(strict=True)):
        raise ValueError("Path outside MCP root")
    return real


def frame_path(source, number):
    token = re.search(r"#+|%(\d*)d", source.name)
    if token:
        width = len(token[0]) if token[0][0] == "#" else int(token[1] or "0")
        if width > 12:
            raise ValueError("Unsupported frame padding")
        filename = source.name[:token.start()] + f"{number:0{width}d}" + source.name[token.end():]
        source = source.with_name(filename)
    return checked(source)


def run(request):
    import numpy as np
    from PIL import Image

    project = request["project"]
    source = Path(project["source"])
    dest = checked(Path(request["output"]))
    if any(dest.iterdir()):
        raise ValueError("Expected empty output directory")
    size = (project["width"], project["height"])
    predict = prepare(request["options"])
    for f in range(project["first"], project["last"] + 1):
        with Image.open(frame_path(source, f), formats=["PNG", "JPEG"]) as image:
            if image.size != size:
                raise ValueError(f"Plate dimensions changed at {f}")
            alpha = np.asarray(predict(np.asarray(image.convert("RGB"))), dtype=np.float32)
        if alpha.shape != size[::-1] or not np.isfinite(alpha).all():
            raise ValueError(f"Invalid coverage at {f}")
        if alpha.min() < 0 or alpha.max() > 1:
            raise ValueError(f"Expected normalized alpha at {f}")
        Image.fromarray(np.rint(alpha * 65535).astype("uint16")).save(dest / f"mask.{f:04d}.png")
    return {"source": str(dest / "mask.####.png"), "component": "luma"}


if __name__ == "__main__":
    # Keep model and library progress off the helper's JSON output stream.
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)
        print(json.dumps(run(json.load(sys.stdin))), file=reply)
