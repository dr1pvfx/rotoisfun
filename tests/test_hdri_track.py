"""Known pinhole spins, camera cuts and holdouts for environment registration."""

from importlib.util import find_spec
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "needs NumPy and OpenCV")
class Rotation(unittest.TestCase):
    def setUp(self):
        import cv2 as cv
        import numpy as np

        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        ):
            from hdri_track import RotationTracker

        self.cv, self.np = cv, np
        self.K = np.array([[345, 0, 249.5], [0, 345, 175.5], [0, 0, 1]])
        self.tracker = RotationTracker(self.K)
        self.valid = np.ones((352, 500), bool)
        self.rng = np.random.default_rng(128)
        self.plate = self.texture()

    def texture(self):
        texture = self.rng.random((352, 500), dtype=self.np.float32)
        blurred = self.cv.GaussianBlur(texture, (5, 5), .9)
        return self.np.repeat(blurred[:, :, None], 3, axis=2) ** 3

    def test_sweep(self):
        np, cv = self.np, self.cv
        # Render rotations against a larger textured virtual image so there's
        # no border shared between frames that could help registration.
        scene = np.tile(self.plate, (3, 3, 1))
        camera = self.K.copy()
        camera[:2, 2] += [500, 352]
        for i in range(6):
            expected = cv.Rodrigues(np.deg2rad([1.2 * i, 5 * i, -1.7 * i]))[0]
            transform = self.K @ expected.T @ np.linalg.inv(camera)
            frame = cv.warpPerspective(scene, transform, (500, 352))
            frame *= (0.25, 1, 8)[i % 3]
            valid = self.valid.copy()
            valid[55:255, 60 + 35 * i:200 + 35 * i] = False
            frame[~valid] = self.texture()[~valid] * 100
            actual, qc = self.tracker.add(frame, valid, i)
            json.dumps(qc, allow_nan=False)
            angle = np.arccos(np.clip((np.trace(actual.T @ expected) - 1) / 2, -1, 1))
            self.assertLess(np.rad2deg(angle), .15)
            if i:
                self.assertGreaterEqual(qc["inliers"], 10)

    def test_full_turn(self):
        # A spherical background revisited after eight 45-degree pans.
        np, cv = self.np, self.cv
        K = np.array([[187, 0, 156.5], [0, 187, 104], [0, 0, 1]])
        tracker = type(self.tracker)(K)
        valid = np.ones((209, 314), bool)
        texture = self.rng.random((640, 1280), dtype=np.float32)
        scene = cv.GaussianBlur(texture, (5, 5), .7)
        y, x = np.indices(valid.shape)
        yaw = np.arctan2(x - K[0, 2], K[0, 0])
        pitch = np.arctan2((y - K[1, 2]) * np.cos(yaw), K[1, 1])
        for i in range(9):
            angle = i * np.pi / 4
            u = (yaw + angle + np.pi) * (640 / np.pi)
            v = (pitch + np.pi / 2) * (640 / np.pi)
            gray = cv.remap(scene, u.astype('f'), v.astype('f'), cv.INTER_LINEAR,
                            borderMode=cv.BORDER_WRAP)
            actual, _ = tracker.add(np.repeat(gray[..., None], 3, axis=2), valid, i)
            expected = cv.Rodrigues(np.array([0., angle, 0.]))[0]
            np.testing.assert_allclose(actual, expected, atol=.005)

    def test_cut_and_translation(self):
        self.tracker.add(self.plate, self.valid, 1)
        for frame in (self.texture(), self.np.roll(self.plate, 42, axis=1)):
            with self.assertRaisesRegex(ValueError, "rotation into frame 2"):
                self.tracker.add(frame, self.valid, 2)

    def test_repeat_and_missing_coverage(self):
        flat = self.np.ones_like(self.plate)
        for index in range(2):
            rotation, qc = self.tracker.add(flat, self.valid, index)
            self.np.testing.assert_array_equal(rotation, self.np.eye(3))
        self.assertEqual(qc["method"], "repeat")
        with self.assertRaisesRegex(ValueError, "background"):
            self.tracker.add(flat, ~self.valid, 2)
        with self.assertRaisesRegex(ValueError, "rotation"):
            self.tracker.add(self.plate, self.valid, 3)


if __name__ == "__main__":
    unittest.main()
