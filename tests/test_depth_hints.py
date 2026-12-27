"""Sensor disagreement is a separate proposal, never a replacement alpha."""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "needs NumPy and OpenCV")
class Hints(unittest.TestCase):
    def setUp(self):
        import numpy as np

        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        ):
            import depth_hints

        self.h = depth_hints
        self.np = np
        y, x = np.indices((537, 129))
        self.alpha = (x <= 64).astype(np.float32)
        self.z = np.where(x < 62, 1, 3).astype(np.float32)

    def test_overshoot_and_reverse_order(self):
        for z in (self.z, 3 / self.z):
            before = z.copy()
            planes, stats = self.h.review(z, self.alpha)
            self.np.testing.assert_array_equal(planes["depth_candidate"], self.z == 1)
            self.assertEqual(stats["changed_pixels"], 3 * len(z))
            self.np.testing.assert_array_equal(z, before)

    def test_abstain_on_flat_empty_and_unrelated_layer(self):
        for z, m in (
            (self.z * 0 + 1, self.alpha),
            (self.z, self.alpha * 0),
            (self.z, 1 + self.alpha * 0),
        ):
            planes, stats = self.h.review(z, m)
            self.assertFalse(planes["depth_disagree"].any())
            self.assertEqual(stats["supported_pixels"], 0)
        self.z[:, 62:65] = 9
        self.assertFalse(self.h.review(self.z, self.alpha)[0]["depth_disagree"].any())

    def test_distance_percentiles_measure_original_mask_and_exclude_sky(self):
        self.z[:, :10] = 1_000_000
        _, stats = self.h.review(self.z, self.alpha)
        self.assertEqual(stats["samples"], 55 * len(self.z))
        self.assertEqual(stats["median_m"], 1.0)
        _, empty = self.h.review(self.z, self.alpha * 0)
        self.assertEqual(empty["samples"], 0)
        self.assertIsNone(empty["median_m"])

    def test_stripes_equal_full_frame_across_diagonal(self):
        y, x = self.np.indices(self.z.shape)
        alpha = (x + y // 6 < 108).astype(self.np.float32)
        z = self.np.where(x + y // 6 < 104, 1, 3).astype(self.np.float32)
        hard, *_, trusted, p = self.h.fields(z, alpha)
        planes, stats = self.h.review(z, alpha)
        self.np.testing.assert_array_equal(planes["depth_candidate"], self.h.candidate(hard, trusted, p))
        self.assertEqual(stats["supported_pixels"], int(trusted.sum()))
