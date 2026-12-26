"""Model-independent checks in metres for the depth filter and grading bands."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


if find_spec("numpy"):
    import numpy as np

    spec = spec_from_file_location("depth_temporal", Path(__file__).resolve().parents[1]
                                   / "helpers" / "depth_temporal.py")
    temporal = module_from_spec(spec)
    spec.loader.exec_module(temporal)


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class DepthBands(unittest.TestCase):
    def test_partition_and_fixed_metric_thresholds(self):
        z = np.array([[.25, 1, 1.5, 2, 2.5, 4, 5, 5.5, 6, 200]], np.float32)
        bands = temporal.masks(z, 2., 5., 1.)
        self.assertEqual(list(bands), ["depth_near", "depth_mid", "depth_far"])
        for plane in bands.values():
            self.assertEqual(plane.dtype, np.float32)
            self.assertFalse(np.shares_memory(plane, z))
        np.testing.assert_array_equal(bands["depth_near"], [[1, 1, .75, .5, .25, 0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(bands["depth_far"], [[0, 0, 0, 0, 0, 0, .5, .75, 1, 1]])
        np.testing.assert_array_equal(sum(bands.values()), np.ones_like(z))
        for feather in (0., .2, 6.):
            bands = temporal.masks(z, 2., 5., feather)
            cropped = temporal.masks(z[:, :-1], 2., 5., feather)
            for k, plane in bands.items():
                self.assertTrue((plane >= 0).all() and (plane <= 1).all())
                np.testing.assert_array_equal(plane[:, :-1], cropped[k])
            np.testing.assert_allclose(sum(bands.values()), 1., atol=1e-7)
        hard = temporal.masks(z, 2., 5., 0)
        np.testing.assert_array_equal(hard["depth_near"], z < 2.)
        np.testing.assert_array_equal(hard["depth_mid"], (2. <= z) & (z < 5.))
        np.testing.assert_array_equal(hard["depth_far"], z >= 5.)

    def test_no_flow_dependency_or_memory_alias_at_zero(self):
        rgb = np.zeros((3, 5, 3), np.uint8)
        z = np.arange(1, 16, dtype=np.float32).reshape(3, 5)
        with patch.dict(sys.modules, {"cv2": None}):
            f = temporal.Temporal(0)
            for _ in range(3):
                result, stats = f.process(rgb, z)
                self.assertFalse(np.shares_memory(z, result))
                self.assertEqual(stats["reason"], "disabled")
                np.testing.assert_array_equal(result, z)
            with self.assertRaisesRegex(ValueError, "OpenCV"):
                temporal.Temporal(.4)

    def test_invalid_depth_thresholds_and_alignment(self):
        rgb = np.zeros((2, 2, 3), np.uint8)
        z = np.full((2, 2), 4, np.float32)
        for args in ((1, 1, .2), (0, 1, 0), (4, 2, 0), (1, 2, -1), (1, np.inf, .2),
                     (1, 2, 1e-60), (1, 1e60, .01)):
            with self.assertRaises(ValueError):
                temporal.masks(z, *args)
        for bad in (-1, 1.1, np.inf, np.nan, True, "1"):
            with self.assertRaises(ValueError):
                temporal.Temporal(bad)
        f = temporal.Temporal(0)
        for bad in (z * 0, -z, z * np.inf, z * np.nan, z.astype(np.float64), z.ravel()):
            with self.assertRaises(ValueError):
                f.process(rgb, bad)
        for bad in (rgb[1:], rgb[:, :, :1], rgb.astype(np.float32)):
            with self.assertRaises(ValueError):
                f.process(bad, z)


@unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "requires NumPy and OpenCV")
class Reprojection(unittest.TestCase):
    def test_static_depth_jitter_step_edges_and_buffer_reuse(self):
        f = temporal.Temporal(.6)
        image = np.full((32, 32, 3), 80, np.uint8)
        z = np.full((32, 32), 12, np.float32)
        z[:, :16] = 2.
        start, stats = f.process(image, z)
        self.assertTrue(stats["reset"])
        self.assertEqual(stats["reason"], "first")
        start.fill(99.)
        target = z.copy()
        residuals = []
        for i in range(20):
            z[:] = target * (.993 if i % 2 == 0 else 1.007)
            filtered, stats = f.process(image, z)
            residuals.append(float(filtered[12, 12]) - 2)
            self.assertAlmostEqual(stats["history_weight"], .6, places=5)
            self.assertEqual(stats["reason"], "static")
            self.assertLess(float(filtered[:, :16].max()), 2.02)
            self.assertGreater(float(filtered[:, 16:].min()), 11.9)
            json.dumps(stats, allow_nan=False)
        self.assertLess(np.std(residuals), np.std([.014, -.014]) / 3)
        # Match the colours exactly but reveal an occluded background.
        z[:, :16] = 12.
        filtered, _ = f.process(image, z)
        np.testing.assert_array_equal(filtered[:, :16], z[:, :16])

    def test_cut_equal_luma_cut_and_explicit_reset(self):
        f = temporal.Temporal()
        a = np.zeros((128, 136, 3), np.uint8)
        b = a.copy()
        a[:, :, 0] = 255
        b[:, :, 1] = 130
        z = np.full(a.shape[:2], 2., np.float32)
        f.process(a, z)
        for frame, tag in ((b, "weak_flow"), (255 - b, "cut")):
            z += .02
            result, stats = f.process(frame, z)
            self.assertTrue(stats["cut_candidate"] and stats["reset"])
            self.assertEqual(stats["reason"], tag)
            np.testing.assert_array_equal(result, z)
        z += .02
        result, stats = f.process(255 - b, z, reset=True)
        self.assertEqual(stats["reason"], "explicit")
        np.testing.assert_array_equal(result, z)
        _, stats = f.process(b[:96], z[:96])
        self.assertEqual(stats["reason"], "geometry")

    def test_moving_textured_subject_and_disocclusion(self):
        g = np.random.default_rng(16)
        h, w = 256, 384
        background = g.integers(40, 100, size=(h, w, 3), dtype=np.uint8)
        texture = g.integers(135, 245, size=(128, 128, 3), dtype=np.uint8)
        z = np.full((h, w), 14, np.float32)
        z[64:192, 64:192] = 2.
        rgb = background.copy()
        rgb[64:192, 64:192] = texture
        f = temporal.Temporal()
        f.process(rgb, z)
        rgb[:] = background
        rgb[64:192, 72:200] = texture
        z.fill(14.)
        z[64:192, 72:200] = 2.025
        result, stats = f.process(rgb, z)
        self.assertEqual(stats["reason"], "motion")
        self.assertGreater(stats["flow_support"], .7)
        self.assertLess(result[90:166, 100:168].mean(), 2.018)
        np.testing.assert_array_equal(result[z == 14], 14)
        self.assertTrue((result[z < 14] <= 2.025).all())
        self.assertTrue((result[z < 14] >= 2).all())

    def test_wide_plates_and_tiny_flow_pyramids(self):
        for h, w in ((18, 100), (32, 192), (9, 107), (204, 832)):
            image = np.random.default_rng(5).integers(0, 120, (h, w, 3), np.uint8)
            z = np.full((h, w), 3., np.float32)
            f = temporal.Temporal()
            f.process(image, z)
            result, stats = f.process(np.roll(image, 3, axis=1), z)
            json.dumps(stats, allow_nan=False)
            np.testing.assert_array_equal(z, result)
            if w > 640:
                self.assertGreater(stats["flow_support"], .5)


if __name__ == "__main__":
    unittest.main()
