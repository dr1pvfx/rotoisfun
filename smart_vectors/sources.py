"""One continuous shot, supplied as a RotoIsFun project or an image sequence."""

from collections import OrderedDict
from bisect import bisect_right
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2 as cv
import numpy as np

from .exr import frame_rate, inspect_image, read_planes
from .flow import Frame

# These grade-prep diagnostics are evidence for review, not surface IDs.
AUTO_EXCLUDE = {"alpha.A", "depth_near.A", "depth_mid.A", "depth_far.A",
                "depth_candidate.A", "depth_disagree.A"}


def sequence(pattern, number):
    path = Path(pattern)
    tokens = list(re.finditer(r"#+|%0([1-9][0-9]?)d|%d", path.name))
    if len(tokens) != 1:
        raise ValueError(f"Expected one #### or %04d frame token in {path.name}")
    token = tokens[0]
    width = len(token[0]) if token[0].startswith("#") else int(token[1] or 1)
    return path.with_name(path.name[:token.start()] + str(number).zfill(width) + path.name[token.end():])


def prepare(args, scratch):
    """Use the native renderer for all spline interpolation and managed plate mappings."""
    plate = Path(args.source)
    first, last = args.first, args.last
    revision = None
    shapes = []
    if plate.suffix.lower() == ".roto":
        doc = json.loads(plate.read_text(encoding="utf-8"))
        first = doc["first"] if first is None else first
        last = doc["last"] if last is None else last
        revision = doc["revision"]
        if not args.mattes:
            shapes = doc.get("shapes", [])
    if first is None or last is None or not 1 <= last - first < 100000:
        raise ValueError("Provide a continuous range of 2–100000 frames with --first and --last")
    reference = args.reference if args.reference is not None else (first + last) // 2
    if not first <= reference <= last:
        raise ValueError("--reference must be inside the shot")
    if revision is not None:
        dest = scratch / "render"
        command = [args.rotoisfun, "render", str(plate.resolve()), "--format", "exr",
                   "--source-rgba", "--verify", "--exr-float", "--threads", str(args.threads),
                   "--grade-python", sys.executable, "--output", str(dest),
                   f"--first={first}", f"--last={last}"]
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
        if json.loads(result.stdout)["revision"] != revision:
            raise ValueError("Project changed during render")
        plate = dest / "matte.####.exr"
    return Shot(plate, args, first, last, reference, revision, shapes)


def shape_points(shape, t, scale):
    """Interpolate matching vertices at integer frames using the .roto hold rule."""
    keys = shape["keys"]
    times = sorted(map(int, keys))
    right = bisect_right(times, t)
    lo, hi = times[max(0, right - 1)], times[min(right, len(times) - 1)]
    left = keys[str(lo)]
    points = np.float32([pt["p"] for pt in left["points"]])
    if hi > lo and not left.get("hold", False):
        end = np.float32([pt["p"] for pt in keys[str(hi)]["points"]])
        points += (end - points) * ((t - lo) / (hi - lo))
    # Spline coordinates place the first pixel centre at 0.5. OpenCV uses 0.
    return points * scale - 0.5


class Shot:
    def __init__(self, plate, args, first, last, reference, revision, shapes):
        self.first, self.last, self.reference, self.revision = first, last, reference, revision
        self.plate = plate
        self.shapes = shapes
        self.mattes = args.mattes or plate
        self.depth = args.depth or plate
        self.geometry, _ = inspect_image(sequence(plate, first))
        self.fps = frame_rate(sequence(plate, first))
        g = self.geometry
        if g.width * g.height > 128_000_000 or max(g.width, g.height) >= 32767:
            raise ValueError("Image exceeds the SmartVectors geometry limit")
        ratio = min(1.0, args.max_side / max(g.width, g.height))
        self.size = round(g.width * ratio), round(g.height * ratio)
        if min(self.size) < 32 or self.size[0] * self.size[1] > 16_777_216:
            raise ValueError("Use an analysis grid at least 32 pixels per side and at most 16 MP")
        _, available = inspect_image(sequence(self.mattes, first))
        if args.mask:
            self.masks = tuple(x + ".A" if x + ".A" in available else x for x in args.mask)
        else:
            self.masks = tuple(x for x in available if x.endswith(".A") and x not in AUTO_EXCLUDE)
            if not self.masks and args.mattes:
                self.masks = ("A",) if "A" in available else (available[0],) if len(available) == 1 else ()
                if not self.masks:
                    raise ValueError("Select the coverage plane with --mask")
        if len(set(self.masks)) != len(self.masks) or len(self.masks) > 64:
            raise ValueError("Use up to 64 distinct mask channels")
        self.surface = args.surface
        if self.surface:
            if self.surface + ".A" in self.masks:
                self.surface += ".A"
            if self.surface not in self.masks:
                raise ValueError("--surface must name one of the selected mask planes")
            if not args.mask:
                self.masks = (self.surface,) + tuple(name for name in self.masks if name != self.surface)
        _, z_names = inspect_image(sequence(self.depth, first))
        self.z_channel = args.depth_channel
        if not self.z_channel and not args.ignore_depth and (args.depth or "Z" in z_names):
            self.z_channel = "Z"
        self.cache = OrderedDict()
        # Preflight every input before computing even one vector.
        for t in range(first, last + 1):
            required = {}
            for pattern, planes in [(self.plate, "RGB"), (self.mattes, self.masks),
                                    (self.depth, [self.z_channel] if self.z_channel else [])]:
                required.setdefault(sequence(pattern, t), set()).update(planes)
            for path, planes in required.items():
                geom, names = inspect_image(path)
                if not g.compatible(geom) or planes.difference(names):
                    raise ValueError(f"Missing channels or misaligned input at frame {t}: {path}")

    def guides(self, t):
        g = self.geometry
        labels = np.zeros((g.height, g.width), np.uint8)
        coverage = np.zeros(labels.shape, np.float32)
        for index, name in enumerate(self.masks, 1):
            plane = read_planes(sequence(self.mattes, t), [name], g)[:, :, 0]
            if plane.min() < 0 or plane.max() > 1:
                raise ValueError(f"Expected linear coverage in [0,1] for {name} at {t}")
            labels[(plane >= 0.5) & (labels == 0)] = index
            if not self.surface or self.surface == name:
                np.maximum(coverage, plane, out=coverage)
        if not self.masks:
            coverage.fill(1)
        z = None
        if self.z_channel:
            z = read_planes(sequence(self.depth, t), [self.z_channel], g)[:, :, 0]
            if z.min() < 0:
                raise ValueError(f"Negative metric depth at {t}")
        return labels, z, coverage

    def anchors(self, t):
        groups = {}
        for shape in self.shapes:
            plane = shape.get("channel", "main") + ".A"
            if (plane not in self.masks or not shape.get("enabled", True)
                    or shape.get("mode", "add") != "add"
                    or (shape.get("start") is not None and t < shape["start"])
                    or (shape.get("end") is not None and t > shape["end"])):
                continue
            groups.setdefault(self.masks.index(plane) + 1, []).append(shape)
        scale = np.float32(self.size) / np.float32([self.geometry.width, self.geometry.height])
        return {owner: (items[0]["id"], shape_points(items[0], t, scale))
                for owner, items in groups.items() if len(items) == 1}

    def frame(self, t, guides=None):
        if t in self.cache:
            self.cache.move_to_end(t)
            return self.cache[t]
        if len(self.cache) >= 3:
            self.cache.popitem(last=False)
        rgb = read_planes(sequence(self.plate, t), tuple("RGB"), self.geometry)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        del rgb
        gray = cv.resize(gray, self.size, interpolation=cv.INTER_AREA)
        # Normalize the matching signal only. Never apply this to coverage, Z or output.
        low, high = np.percentile(gray, [0.2, 99.8])
        if high - low < 1e-6:
            low, high = 0, 1
        gray = np.uint8(np.clip((gray - float(low)) * float(255 / (high - low)), 0, 255))
        labels, z, _ = self.guides(t) if guides is None else guides
        nearest = cv.INTER_NEAREST_EXACT
        self.cache[t] = Frame(gray, cv.resize(labels, self.size, interpolation=nearest),
                              None if z is None else cv.resize(z, self.size, interpolation=nearest),
                              self.anchors(t))
        return self.cache[t]
