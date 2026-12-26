"""Reconstruct native GMask Tracer geometry from CLI output without Flame."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ROTOISFUN_BIN", ROOT / "target/debug/rotoisfun")).resolve()


def field(block, name):
    match = re.search(rf"(?m)^[ \t]*{re.escape(name)}[ \t]+(\S+)", block)
    if not match:
        raise AssertionError(f"Missing field {name}")
    return match[1]


def nodes(text, kind):
    return re.findall(rf"(?ms)^Node {kind}\s+(.*?)^End$", text)


def channel(block, name):
    match = re.search(
        rf"(?ms)^[ \t]*Channel {re.escape(name)}[ \t]*\n(.*?)(?=^[ \t]*Channel|\Z)",
        block,
    )
    if not match:
        raise AssertionError(f"Missing channel {name}")
    return match[1]


def key_values(block):
    keys = re.findall(r"(?ms)^[ \t]*Key \d+\s+(.*?)^[ \t]*End$", block)
    return [(float(field(k, "Frame")), float(field(k, "Value"))) for k in keys]


def handle(angle, length):
    theta = math.radians(angle)
    return length * math.cos(theta), -length * math.sin(theta)


@unittest.skipUnless(BIN.is_file(), "build with cargo build or set ROTOISFUN_BIN")
class GMaskSetup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.shot = self.folder / "asymmetric.roto"
        self.control = [
            {"p": [75.25, 52.75], "i": [-13, 5], "o": [11, -9]},
            {"p": [199, 101], "i": [-10, -5], "o": [0, 17]},
            {"p": [147, 215], "i": [3, 5], "o": [-19, -1]},
            {"p": [-8, 151], "i": [0, 0], "o": [3, -13]},
        ]
        self.moved = [
            dict(point, p=[point["p"][0] + 37, point["p"][1] - 23])
            for point in self.control
        ]
        self.moved[1] = {"p": [249, 77], "i": [-7, -13], "o": [11, 12]}
        triangle = {"1001": {"points": [{"p": [12, 4]}, {"p": [40, 4]}, {"p": [18, 30]}],
                             "opacity": 0.75, "feather": 2}}
        self.shot.write_text(json.dumps({
            "version": 1, "revision": 0, "width": 640, "height": 360,
            "first": 1001, "last": 1009, "fps": 24,
            "shapes": [
                {"id": "ignoreMe", "enabled": False, "channel": "hero", "keys": triangle},
                {"id": "main", "channel": "hero", "keys": {
                    "1001": {"points": self.control}, "1009": {"points": self.moved},
                }},
                {"id": "badge", "channel": "detail", "keys": triangle,
                 "start": 1003, "end": 1007},
            ],
        }))

    def export(self, split):
        target = self.folder / f"{split}.mask"
        subprocess.run(
            [BIN, "export", self.shot, "--channel", split, "--output", target],
            check=True, stdout=subprocess.PIPE,
        )
        return target.read_text()

    def test_native_shape_and_axis(self):
        setup = self.export("hero")
        self.assertEqual(field(setup, "Module"), "Mask")
        for label, expected in (("FrameWidth", 640), ("FrameHeight", 360),
                                ("MinFrame", 1001), ("MaxFrames", 9)):
            self.assertEqual(int(field(setup, label)), expected)
        self.assertNotIn("ignoreMe", setup)
        mask, = nodes(setup, "GMask")
        self.assertEqual(field(mask, "VertexTupleSize"), "6")
        self.assertEqual(field(mask, "Closure"), "1")
        axis, = [a for a in nodes(setup, "Axis") if field(a, "Child") == field(mask, "Number")]
        offsets = [float(field(channel(axis, "position/" + dim), "Value")) for dim in "xy"]
        self.assertEqual(field(mask, "ShapeAnimation"), "yes")
        self.assertEqual(key_values(channel(mask, "shape")), [(1001, 0), (1009, 1)])

        geometry = mask.split("CurrentShape", 2)[1]
        current, keys = geometry.split("Shapes ", 1)
        self.assertEqual(keys.split()[0], "2")
        reference = self.check_vertices(current, self.control, offsets)
        poses = re.split(r"(?m)^[ \t]*Shape (\d+)[ \t]*$", keys)[1:]
        self.assertEqual(len(poses), 4)
        for index, (frame, points) in enumerate(((1001, self.control), (1009, self.moved))):
            number, pose = poses[2 * index:2 * index + 2]
            self.assertEqual(int(number), index)
            self.assertEqual(float(field(pose, "Frame")), frame)
            self.assertEqual(int(field(pose, "Index")), index)
            self.assertEqual(self.check_vertices(pose, points, offsets), reference)

    def check_vertices(self, current, expected_points, offsets):
        # Decode Flame's polar handles and centered, Y-up coordinates back to
        # top-left plate pixels. A shared wrong origin cannot pass this check.
        self.assertEqual(int(field(current, "VertexCount")), len(expected_points))
        indices = re.findall(r"Indexes (\d+)", current)
        self.assertEqual(len(indices), len(set(indices)))
        self.assertEqual(len(indices), len(expected_points))
        data = [float(v) for v in re.findall(r"PointData (\S+)", current)]
        self.assertEqual(len(data), len(expected_points) * 6)
        for index, point in enumerate(expected_points):
            ai, li, x, y, ao, lo = data[index * 6:index * 6 + 6]
            restored = [x + offsets[0] + 320, 180 - y - offsets[1]]
            for value, expected in ((restored, point["p"]), (handle(ai, li), point["i"]),
                                    (handle(ao, lo), point["o"])):
                self.assertLess(math.dist(value, expected), 0.0001)
        return indices

    def test_channel_selection_and_unknown_channel(self):
        mask, = nodes(self.export("detail"), "GMask")
        self.assertEqual(field(mask, "VertexCount"), "3")
        self.assertEqual(float(field(channel(mask, "blur"), "Value")), 2)
        self.assertEqual(key_values(channel(mask, "transparency")), [
            (1002, 100), (1003, 25), (1007, 25), (1008, 100),
        ])
        target = self.folder / "missing.mask"
        failure = subprocess.run(
            [BIN, "export", self.shot, "--channel", "unknown", "--output", target],
            capture_output=True,
        )
        self.assertNotEqual(failure.returncode, 0)
        self.assertFalse(target.exists())

    def test_complete_stack_and_existing_destination(self):
        target = self.folder / "whole.mask"
        cmd = [BIN, "export", self.shot, "--output", target]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
        original = target.read_text()
        masks = nodes(original, "GMask")
        self.assertEqual(sorted(int(field(m, "VertexCount")) for m in masks), [3, 4])
        self.assertEqual(len({field(m, "Number") for m in masks}), 2)
        ids = [set(re.findall(r"Indexes (\d+)", m)) for m in masks]
        self.assertTrue(ids[0].isdisjoint(ids[1]))
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.assertEqual(target.read_text(), original)


if __name__ == "__main__":
    unittest.main()
