"""MediaPipe adapter contract with generated topology, stub landmarks and real LK."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HELPERS = Path(__file__).resolve().parents[1] / "helpers"


@unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "requires numpy and OpenCV")
class FaceMesh(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.shot = self.work / "shot"
        self.shot.mkdir()
        self.output = self.shot / "mesh.json"
        self.model = self.work / "model.task"
        self.model.touch()
        self.canonical = self.work / "canonical.obj"
        # Deliberately keep UV indices different from position indices.
        uv = ["vt 0.1 0.8\n", "vt 0.2 0.3\n", "vt 0.4 0.7\n"]
        self.canonical.write_text(
            "v 0 0 1\n" * 468 + "".join(uv) * 156
            + "".join(f"f {i}/{i+2} {i+1}/{i} {i+2}/{i+1}\n"
                      for i in [3 * (j % 156) + 1 for j in range(898)])
        )
        for n in range(601, 604):
            cv2.imwrite(str(self.shot / f"plate.{n:04}.png"), np.zeros((40, 64, 3), np.uint8))
        stub = self.work / "mediapipe"
        (stub / "tasks/python").mkdir(parents=True)
        (stub / "__init__.py").write_text("""
from types import SimpleNamespace
ImageFormat = SimpleNamespace(SRGB=1)
Image = SimpleNamespace
""")
        (stub / "tasks/python/__init__.py").write_text("""
from types import SimpleNamespace as Record
import os

class Detector:
    def __init__(self, options):
        assert options.running_mode == 'video' and options.num_faces == 1
        self.i = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    @classmethod
    def create_from_options(cls, options):
        return cls(options)

    def detect_for_video(self, image, timestamp):
        assert image.data.shape == (64, 64, 3)
        assert timestamp == [0, 40, 80][self.i]
        self.i += 1
        if self.i == 2 and os.environ.get("TEST_NO_FACE"):
            return Record(face_landmarks=[])
        points = [Record(x=x, y=y, z=-0.1) for x, y in (
            (0.5, 0.5), (0.75, 0.5), (0.5, 0.25)
        )] * 156 + [Record(x=1, y=1, z=0)] * 10
        return Record(face_landmarks=[points])

BaseOptions = Record
vision = Record(FaceLandmarkerOptions=Record, FaceLandmarker=Detector, RunningMode=Record(VIDEO='video'))
""")

    def solve(self, name="plate.####.png", **env):
        return subprocess.run([
            sys.executable, "-B", str(HELPERS / "face_mesh.py"), "--input", str(self.shot / name),
            "--first", "601", "--last", "603", "--fps", "25", "--roll", "90",
            "--canonical", str(self.canonical), "--model", str(self.model),
            "--output", str(self.output),
        ], env={**os.environ, "PYTHONPATH": str(self.work), "ROTOISFUN_ROOT": str(self.shot),
                **env}, capture_output=True, text=True)

    def test_video_timing_roll_and_uv_indices(self):
        result = self.solve("plate.%04d.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(self.output.read_text())
        self.assertEqual(payload["version"], 1)
        self.assertEqual([payload["width"], payload["height"]], [64, 40])
        self.assertEqual(payload["triangles"][0], [0, 1, 2])
        self.assertEqual(payload["uv_triangles"][0], [2, 0, 1])
        self.assertEqual(payload["uv"][2], [0.4, 0.7])
        self.assertEqual([p["frame"] for p in payload["frames"]], [601, 602, 603])
        for pose in payload["frames"]:
            self.assertEqual(pose["camera"], dict(projection="orthographic", fx=1, fy=1, cx=32, cy=20))
            self.assertEqual(len(pose["vertices"]), 468)
            self.assertEqual(pose["vertices"][0], [0, 0, -6.4])
            self.assertEqual(pose["vertices"][1], [0, 16, -6.4])

    def test_lost_face_leaves_no_output(self):
        result = self.solve(TEST_NO_FACE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Lost face on frame 602", result.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_bad_topology_or_existing_target(self):
        self.canonical.write_text("f 1/1 2/2 3/3\n")
        result = self.solve()
        self.assertIn("468-point canonical OBJ", result.stderr)
        self.assertFalse(self.output.exists())
        self.output.write_text("original")
        result = self.solve()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(), "original")

    def test_rejects_symlink_outside_mcp_root(self):
        frame = self.shot / "plate.0602.png"
        external = frame.rename(self.work / "external.png")
        frame.symlink_to(external)
        result = self.solve()
        self.assertIn("Outside the MCP root", result.stderr)
        self.assertFalse(self.output.exists())

    def test_flow_follows_real_motion_and_reduces_injected_error(self):
        import numpy as np

        sys.path.insert(0, str(HELPERS))
        try:
            from face_mesh import stabilize
        finally:
            sys.path.pop(0)
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (256, 256), dtype=np.uint8)
        xyz = np.array([[x + 0.5, y + 0.5, 0] for x in range(40, 220, 20)
                        for y in range(40, 220, 20)])
        # Intentional reversal. Neighboring frames are both 3 pixels to the left.
        adjacent = (xyz - [3, 0, 0], np.roll(image, -3, axis=1))
        clean = stabilize(adjacent, (xyz, image), adjacent)
        self.assertLess(float(np.max(abs(clean - xyz))), 0.05)
        observed = xyz + [0.8, 0, 0.6]
        corrected = stabilize(adjacent, (observed, image), adjacent)
        self.assertLess(float(np.mean(abs(corrected - xyz))), 0.3)
        np.testing.assert_array_equal(observed, xyz + [0.8, 0, 0.6])


if __name__ == "__main__":
    unittest.main()
