"""Verify lens convolution on linear PNG16 coverage without model weights."""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/rotoisfun/scripts/convolve_matte.py"
AVAILABLE = find_spec("cv2") and find_spec("numpy")
if AVAILABLE:
    import cv2
    import numpy as np


@unittest.skipUnless(AVAILABLE, "needs NumPy and OpenCV")
class ConvolveMatte(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "focus"

    def invoke(self, weights):
        (self.root / "psf.json").write_text(json.dumps(weights))
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--source", "in.####.png", "--first", "7",
             "--last", "8", "--kernel", "psf.json", "--output", "focus"],
            cwd=self.root, text=True, capture_output=True,
        )

    def test_asymmetric_impulse_and_constant_field(self):
        impulse = np.zeros((7, 9), np.uint16)
        impulse[3, 4] = 65535
        field = np.full_like(impulse, 12345)
        self.assertTrue(cv2.imwrite(str(self.root / "in.0007.png"), impulse))
        self.assertTrue(cv2.imwrite(str(self.root / "in.0008.png"), field))
        psf = [[0, 0, 0], [0, 2, 1], [0, 2, 0]]
        result = self.invoke(psf)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["verified_files"], 2)
        np.testing.assert_allclose(report["kernel_centroid_offset_px"], [.2, .4])
        expected = np.zeros_like(impulse)
        expected[2:5, 3:6] = np.array(psf) * (65535 // 5)
        for frame, plane in [(7, expected), (8, field)]:
            path = self.out / f"matte.{frame:04d}.png"
            actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertEqual(actual.dtype, np.uint16)
            np.testing.assert_array_equal(actual, plane)

    def test_invalid_kernel_gap_and_existing_destination(self):
        for frame in [7, 8]:
            path = self.root / f"in.{frame:04d}.png"
            self.assertTrue(cv2.imwrite(str(path), np.full((3, 5), 49151, np.uint16)))
        for weights in ([[0]], [[1, 1]], [[2, -1, 2]], [[float("inf")]]):
            with self.subTest(weights=weights):
                self.assertNotEqual(self.invoke(weights).returncode, 0)
                self.assertFalse(self.out.exists())
        (self.root / "in.0008.png").unlink()
        self.assertNotEqual(self.invoke([[1]]).returncode, 0)
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        self.assertIn("already exists", self.invoke([[1]]).stderr)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
