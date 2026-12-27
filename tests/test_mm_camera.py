"""Numerical camera recovery on textured surfaces with known intrinsics and motion."""

from importlib.util import find_spec
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

AVAILABLE = all(find_spec(name) for name in ("numpy", "cv2", "scipy"))
if AVAILABLE:
    import cv2 as cv
    import numpy as np


def scene(count=9, *, mode="parallax", foreground=True, width=448, height=300):
    """Render fixed 3D planes and an independently moving foreground matte."""
    w, h = width, height
    K = np.array([[0.90 * w, 0, 0.47 * w], [0, 1.18 * w, 0.53 * h], [0, 0, 1.0]])
    rng = np.random.default_rng(42)
    yy, xx = np.indices((h, w))
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=2) @ np.linalg.inv(K).T
    white = np.full((h, w), 255, np.uint8)
    base = cv.GaussianBlur(rng.integers(0, 256, (h, w), np.uint8), (3, 3), 0.7)
    layers = [(base, 7.0, white)]
    if mode == "parallax":
        for z, x, y, sw, sh in [(3.2, 0.10, 0.05, 0.28, 0.68), (4.8, 0.48, 0.42, 0.45, 0.52)]:
            surface = np.zeros_like(white)
            cv.rectangle(
                surface, (int(x * w), int(y * h)), (int((x + sw) * w), int((y + sh) * h)), 255, -1
            )
            layers.append((np.roll(base, 97, axis=1), z, surface))

    images, masks, depths, poses = [], [], [], []
    for i in range(count):
        r = 0 if mode in ("planar", "still") else i * 0.003
        R = cv.Rodrigues(np.array([r * 0.3, r, r * 0.5]))[0]
        C = np.zeros(3) if mode in ("rotation", "still") else np.array([i * 0.047, i * 0.009, 0.0])
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R.T, C
        gray = np.zeros((h, w), np.uint8)
        depth = np.zeros((h, w), np.float32)
        rayz = (rays @ R)[:, :, 2]
        for texture, z, active in layers:
            H = K @ R @ (np.eye(3) - np.outer(C, [0.0, 0.0, 1.0]) / z) @ np.linalg.inv(K)
            surf = cv.warpPerspective(active, H, (w, h), flags=cv.INTER_NEAREST) == 255
            gray[surf] = cv.warpPerspective(texture, H, (w, h))[surf]
            depth[surf] = (z - C[2]) / rayz[surf]
        mask = depth == 0
        if foreground:
            left = int(0.35 * w) + i * 4
            roi = np.s_[h // 8 : 7 * h // 8, left : left + w // 4]
            gray[roi] = np.roll(base, i * 4, axis=1)[roi]
            mask[roi] = True
            depth[roi] = 0.75
        images.append(cv.cvtColor(gray, cv.COLOR_GRAY2RGB))
        masks.append(mask)
        depths.append(depth)
        poses.append(pose)
    return images, masks, depths, K, np.stack(poses)


@unittest.skipUnless(AVAILABLE, "needs OpenCV, NumPy and scipy")
class Matchmove(unittest.TestCase):
    def setUp(self):
        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        ):
            import mm_camera
        self.solve = mm_camera.solve
        self.camera = mm_camera

    def test_metric_camera_with_moving_foreground(self):
        rgb, masks, z, K, expected = scene()
        result = self.solve(rgb, masks, z, K)
        np.testing.assert_allclose(result["poses"][0], np.eye(4), atol=1e-10)
        np.testing.assert_allclose(result["poses"][:, :3, 3], expected[:, :3, 3], atol=0.012)
        np.testing.assert_allclose(result["poses"][:, :3, :3], expected[:, :3, :3], atol=0.003)
        self.assertGreater(len(result["points"]), 120)
        self.assertGreater(result["points"][:, 2].min(), 2.8)
        qc = result["qc"]
        self.assertEqual((qc["mode"], qc["scale"], qc["bundle"]), ("rgbd", "depth", "applied"))
        self.assertEqual(len(qc["frames"]), len(rgb))
        self.assertLess(qc["rmse_px"], 0.7)
        json.dumps(qc, allow_nan=False)

    def test_missing_depth_frames_still_anchor_frame_zero(self):
        rgb, masks, z, K, expected = scene()
        z[0][:] = 0
        z[1][:] = np.nan
        z[2][::3] = 0
        z[-1][:] = 0
        result = self.solve(rgb, masks, z, K)
        self.assertEqual(result["qc"]["seed_indices"], [2, 2])
        np.testing.assert_allclose(result["poses"][0], np.eye(4), atol=1e-10)
        np.testing.assert_allclose(result["poses"], expected, atol=0.012)
        self.assertTrue(np.isfinite(result["points"]).all())
        json.dumps(result["qc"], allow_nan=False)

    def test_matches_are_in_native_input_pixels(self):
        rgb, masks, z, K, _ = scene(count=3, width=2160, height=540, foreground=False)
        result = self.solve(rgb, masks, z, K, refine=False)
        qc = result["qc"]
        self.assertEqual(len(result["matches"]), len(rgb))
        self.assertLess(qc["tracking_size"][0], rgb[0].shape[1])
        for (observed, projected), row in zip(result["matches"], qc["frames"]):
            self.assertEqual(len(observed), row["inliers"])
            self.assertGreater(observed[:, 0].max(), qc["tracking_size"][0])
            errors = np.linalg.norm(observed - projected, axis=1)
            self.assertAlmostEqual(np.sqrt(np.mean(errors**2)), row["rmse_px"], places=8)

    def test_locked_camera_with_moving_foreground(self):
        rgb, masks, _, K, expected = scene(mode="still")
        result = self.solve(rgb, masks, None, K)
        self.assertEqual(result["qc"]["mode"], "rotation_only")
        self.assertEqual(len(result["points"]), 0)
        np.testing.assert_allclose(result["poses"], expected, atol=0.0005)

    def test_windowed_bundle_preserves_global_gauge(self):
        rgb, masks, z, K, expected = scene(count=15)
        limit = 6000
        for depth in (z, None):
            with self.subTest(depth=depth is not None), patch.object(
                self.camera, "_BUNDLE_LIMIT", limit
            ):
                result = self.solve(rgb, masks, depth, K)
                qc = result["qc"]
                self.assertEqual(qc["bundle"], "windowed")
                periods = qc["bundle_windows"]
                self.assertGreater(len(periods), 1)
                first = 0
                for block in periods:
                    self.assertEqual(block["first"], first)
                    self.assertEqual(block["status"], "applied")
                    self.assertLessEqual(block["observations"], limit)
                    self.assertIn(max(0, first - 1), block["fixed_indices"])
                    first = block["last"] + 1
                self.assertEqual(first, len(rgb))
                poses = result["poses"]
                if depth is None:
                    a, b = qc["seed_indices"]
                    self.assertAlmostEqual(
                        np.linalg.norm(poses[b, :3, 3] - poses[a, :3, 3]), 1.0, places=5
                    )
                    poses[:, :3, 3] *= np.linalg.norm(expected[b, :3, 3] - expected[a, :3, 3])
                np.testing.assert_allclose(poses, expected, atol=0.025)
                self.assertLess(qc["rmse_px"], 0.7)
                json.dumps(qc, allow_nan=False)

    def test_calibrated_relative_camera_has_no_invented_metric_scale(self):
        rgb, masks, _, K, expected = scene()
        result = self.solve(rgb, masks, None, K)
        qc, poses = result["qc"], result["poses"]
        self.assertEqual((qc["mode"], qc["scale"]), ("sfm", "relative"))
        self.assertGreater(len(result["points"]), 80)
        a, b = qc["seed_indices"]
        self.assertAlmostEqual(np.linalg.norm(poses[b, :3, 3] - poses[a, :3, 3]), 1.0, places=5)
        factor = np.linalg.norm(expected[b, :3, 3] - expected[a, :3, 3])
        np.testing.assert_allclose(poses[:, :3, 3] * factor, expected[:, :3, 3], atol=0.026)
        np.testing.assert_allclose(poses[:, :3, :3], expected[:, :3, :3], atol=0.008)
        self.assertLess(qc["rmse_px"], 0.7)
        json.dumps(qc, allow_nan=False)

    def test_pure_rotation_does_not_invent_translations(self):
        rgb, masks, _, K, expected = scene(mode="rotation")
        result = self.solve(rgb, masks, None, K)
        self.assertEqual(result["qc"]["scale"], "unobservable")
        self.assertEqual(result["qc"]["mode"], "rotation_only")
        self.assertEqual(result["points"].shape, (0, 3))
        np.testing.assert_allclose(result["poses"], expected, atol=0.001)
        json.dumps(result["qc"], allow_nan=False)

    def test_planar_move_requires_depth(self):
        rgb, masks, z, K, expected = scene(mode="planar", foreground=False)
        with self.assertRaisesRegex(ValueError, "planar"):
            self.solve(rgb, masks, None, K)
        result = self.solve(rgb, masks, z, K, refine=False)
        np.testing.assert_allclose(result["poses"], expected, atol=0.025)
        self.assertEqual(result["qc"]["bundle"], "disabled")

    def test_cut_and_invalid_support_stop_the_solve(self):
        rgb, masks, z, K, _ = scene(count=4)
        with self.assertRaisesRegex(ValueError, "unmasked"):
            self.solve(rgb, [np.ones_like(mask) for mask in masks], z, K)
        with self.assertRaisesRegex(ValueError, "valid metric Z"):
            self.solve(rgb, masks, [np.zeros_like(v) for v in z], K)
        with self.assertRaisesRegex(ValueError, "intrinsics"):
            self.solve(rgb, masks, z, np.zeros_like(K))
        rgb[-1][:] = 0
        with self.assertRaisesRegex(ValueError, "tracks into frame 3"):
            self.solve(rgb, masks, z, K)


if __name__ == "__main__":
    unittest.main()
