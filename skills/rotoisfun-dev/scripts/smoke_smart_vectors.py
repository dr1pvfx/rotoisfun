"""Exercise the CLI, actual .roto renderer, master input, EXR fields and an accelerating warp."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from smart_vectors.exr import Geometry, frame_rate, inspect_image, read_planes, write_vectors

GEOMETRY = Geometry(192, 112)
# Full resolution offsets in top-left plate coordinates. Acceleration exposes
# reversed channels and fields that are one frame out of phase.
MOTION = [(0, 0), (2, -1), (6, -3), (12, -6), (20, -10)]


def fixture(root):
    h, w = GEOMETRY.height, GEOMETRY.width
    rng = np.random.default_rng(42)
    background = rng.uniform(0, 0.5, (h, w)).astype(np.float32)
    card = rng.uniform(0.25, 1, (50, 80)).astype(np.float32)
    keys = {}
    for frame, (tx, ty) in enumerate(MOTION, 1001):
        x, y = 36 + tx, 34 + ty
        mask = np.zeros_like(background)
        mask[y:y+50, x:x+80] = 1
        g = background.copy()
        g[y:y+50, x:x+80] = card
        depth = np.where(mask, 1, 6).astype(np.float32)
        write_vectors(root / f"master.{frame}.exr", GEOMETRY,
                      ["R", "G", "B", "hero.A", "Z", "depth_near.A", "depth_disagree.A"],
                      [np.dstack((g, g, g, mask, depth, mask, 1 - mask))], fps=Fraction(25))
        assert cv.imwrite(str(root / f"plate.{frame}.png"), np.uint8(np.dstack((g, g, g)) * 255))
        keys[str(frame)] = dict(points=[dict(p=[x+dx, y+dy]) for dx, dy in
                                        [(0, 0), (80, 0), (80, 50), (0, 50)]])
    project = dict(version=1, revision=0, width=w, height=h, first=1001, last=1005,
                   fps=25, source="plate.####.png",
                   shapes=[dict(id="card", channel="hero", mode="add", keys=keys)])
    (root / "hero.roto").write_text(json.dumps(project, indent=2))


def check(folder, tolerance):
    report = json.loads((folder / "report.json").read_text())
    assert report["distances"] == [1, 2, 4] and report["reference"] == 1003
    assert report["masks"] == ["hero.A"] and report["depth"] == "Z"
    assert (folder / "smart_vectors.nk").is_file()
    worst = 0
    for i, (x, y) in enumerate(MOTION):
        path = folder / f"vectors.{i+1001}.exr"
        geometry, names = inspect_image(path)
        assert GEOMETRY.compatible(geometry)
        assert frame_rate(path) == 25
        rgba = read_planes(path, tuple("RGBA"), geometry)
        yy, xx = np.indices(rgba.shape[:2])
        hero = rgba[..., 3] > 0.5
        assert hero.sum() == 4000
        # Absolute UV gather from the reference should undo the movement.
        distance = np.hypot(rgba[..., 0] * 192 - 0.5 - xx - (6 - x),
                            (1 - rgba[..., 1]) * 112 - 0.5 - yy - (-3 - y))
        worst = max(worst, float(np.percentile(distance[hero], 95)))
        assert np.mean(rgba[hero, 2]) > 0.75
        for d in report["distances"]:
            for sign, key in ((-1, "n"), (1, "p")):
                layer = f"smartvector_f{d:02}_v01.{key}_"
                uv = read_planes(path, [layer + "u", layer + "v"], geometry)
                j = i + sign * d
                if i % d or not 0 <= j < len(MOTION):
                    assert not uv.any(), (i, d, sign)
                else:
                    tx, ty = MOTION[j]
                    error = np.linalg.norm(uv[hero] - [x - tx, ty - y], axis=1)
                    worst = max(worst, float(np.percentile(error, 95)))
        if i == 0:
            lost = read_planes(path, ["svConfidence_f04.G"], geometry)
            assert np.max(lost[40:70, 120:130]) == 0
    assert worst < tolerance, worst
    print(folder.name, "worst foreground p95 error in pixels", worst)


def smoke(root, binary):
    fixture(root)
    for name in ("project", "master"):
        args = [sys.executable, "-B", "-m", "smart_vectors", "--output", str(root / name),
                "--surface", "hero"]
        if name == "project":
            args += [str(root / "hero.roto"), "--rotoisfun", binary, "--depth", str(root / "master.####.exr")]
        else:
            args += [str(root / "master.####.exr"), "--first", "1001", "--last", "1005"]
        subprocess.run(args, cwd=ROOT, check=True)
        check(root / name, 0.05 if name == "project" else 0.5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", default="rotoisfun")
    p.add_argument("--keep", type=Path, help="new directory to retain the sample for Nuke")
    args = p.parse_args()
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
        smoke(args.keep.resolve(), args.bin)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            smoke(Path(temporary), args.bin)
