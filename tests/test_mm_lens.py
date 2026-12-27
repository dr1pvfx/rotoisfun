"""Numerical checks in raw, squeezed and pinhole spaces."""

import sys
import tempfile
import unittest
from pathlib import Path

from importlib.util import find_spec
from unittest.mock import patch

AVAILABLE = all(find_spec(k) for k in ("cv2", "numpy", "OpenImageIO", "scipy"))
if AVAILABLE:
    import cv2
    import numpy as np
    import OpenImageIO as oiio

    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]):
        import mm_lens as mm

W, H = 400, 280


def solve(doc, **kwargs):
    return mm.calibrate(doc, {}, W, H, 1.0, 1001, 1003, **kwargs)


def read(path):
    f = oiio.ImageInput.open(str(path))
    try:
        assert f.spec().format == oiio.FLOAT
        return f.read_image()[:, :, :2].astype(float)
    finally:
        f.close()


@unittest.skipUnless(AVAILABLE, "needs NumPy, OpenCV, SciPy and OpenImageIO")
class LensTests(unittest.TestCase):
    def test_identity_centers(self):
        lens = solve(dict(focal_px=510))[0]
        w, h, K, _ = mm.gate(W, H, lens, 0, 0.0)
        self.assertEqual((w, h), (W, H))
        y, x = np.mgrid[:H, :W]
        with tempfile.TemporaryDirectory() as d:
            xy, valid = mm.maps(lens[0], W, H, w, h, K, Path(d), "")
            self.assertTrue(valid.all())
            np.testing.assert_array_equal(xy, np.dstack((x, y)))
            for name in ["undistort", "redistort"]:
                np.testing.assert_allclose(
                    read(Path(d) / (name + ".exr")),
                    np.dstack(((x + 0.5) / w, 1 - (y + 0.5) / h)),
                    atol=1.0e-7,
                )

    def test_anamorphic_animated(self):
        doc = dict(
            optics="anamorphic",
            focal_px=550,
            cx=191.5,
            cy=143.0,
            squeeze=2.0,
            axis_deg=12.0,
            x=[-0.06, 0.04, 0.013, 0.002, -0.004, 0.003],
            y=[-0.018, -0.024],
            tangent=[0.001, -0.002],
            keys=[
                dict(frame=1001, focal_px=520),
                dict(frame=1003, focal_px=580, cx=207.5, squeeze=1.96),
            ],
        )
        lenses, saved, _, _ = solve(doc)
        np.testing.assert_allclose([l.f for l in lenses], [520, 550, 580])
        np.testing.assert_allclose([l.cx for l in lenses], [191.5, 199.5, 207.5])
        self.assertEqual(solve(saved)[1], saved)
        w, h, K, info = mm.gate(W, H, lenses, 1, 0.05)
        self.assertGreater(w, W * 2.15)
        self.assertGreater(h, H * 1.1)
        self.assertEqual(K[0, 0], 550)
        self.assertLess(info["roundtrip_max_px"], 0.001)
        with tempfile.TemporaryDirectory() as d:
            for i, lens in enumerate(lenses):
                _, valid = mm.maps(lens, W, H, w, h, K, Path(d), f".{1001+i}")
                self.assertFalse(valid[0].any())
                uv = read(Path(d) / f"redistort.{1001+i}.exr")
                self.assertTrue((uv > 0).all() and (uv < 1).all())
                a, b = (uv * [w, -h] + [-0.5, h - 0.5]).transpose(2, 0, 1)
                u = (a - K[0, 2]) * (lens.f / (lens.s * K[0, 0])) + lens.cx
                v = (b - K[1, 2]) * lens.f / K[1, 1] + lens.cy
                y, x = np.mgrid[:H, :W]
                np.testing.assert_allclose(lens.direct(u, v), [x, y], atol=0.0001)

    def test_axis_and_pair_fit(self):
        doc = dict(
            squeeze=1.5,
            focal_px=440,
            x=[-0.045, 0.01, 0.004, -0.003, 0.002],
            y=[-0.025, 0.02, 0.004, 0.006, -0.003],
            axis_deg=7.1,
            tangent=[0.0005, -0.0012],
        )
        lens = solve(doc)[0][0]
        y, x = np.mgrid[0:H:12j, 0:W:16j].reshape(2, -1)
        u, v = lens.direct(x, y)
        pairs = np.stack([x, y, u, v], axis=1).tolist()
        _, profile, qc, _ = solve(dict(squeeze=1.5, focal_px=440, pairs=pairs, solve_axis=True))
        self.assertLess(qc["rms_px"], 0.0001)
        self.assertAlmostEqual(profile["axis_deg"], doc["axis_deg"], places=3)
        for k in ["x", "y", "tangent"]:
            np.testing.assert_allclose(profile[k][: len(doc[k])], doc[k], atol=1.0e-5)

    def test_center_from_measured_pairs(self):
        lens = solve(dict(cx=183.4, cy=150.0, radial=[-0.08, 0.05], tangent=[0.003, 0.001]))[0][0]
        y, x = np.mgrid[0:H:15j, 0:W:17j].reshape(2, -1)
        u, v = lens.direct(x, y)
        pairs = np.stack([x, y, u, v], axis=1).tolist()
        _, profile, qc, _ = solve(dict(pairs=pairs, solve_center=True))
        self.assertLess(qc["rms_px"], 0.001)
        np.testing.assert_allclose([profile["cx"], profile["cy"]], [lens.cx, lens.cy], atol=0.01)

    def test_tilted_checkerboard_focal_and_distortion(self):
        # 3D boards projected using known intrinsics and separate radial formula.
        j, i = np.mgrid[-4:5, -6:7].reshape(2, -1)
        grids = []
        for r in ([0.15, 0.3, -0.24], [-0.3, -0.11, 0.04], [0.18, -0.21, 0.06]):
            x, y, z = cv2.Rodrigues(np.array(r))[0] @ np.array([i, j, i * 0])
            u, v = 420 * x / (z + 19), 420 * y / (z + 19)
            radius = 4 * (u * u + v * v) / (W * W + H * H)
            gain = 1 - 0.08 * radius + 0.03 * radius**2
            grids.append(
                np.stack((u * gain + (W - 1) / 2, v * gain + (H - 1) / 2), axis=-1).reshape(9, 13, 2)
            )
        _, p, qc, _ = solve({}, grids=grids)
        np.testing.assert_allclose(p["radial"], [-0.08, 0.03, 0], atol=1.0e-4)
        self.assertAlmostEqual(qc["grid_focal_px"], 420, places=2)

    def test_automatic_radial_estimate_reduces_held_out_bend(self):
        h, w = 700, 1100
        img = np.zeros((h, w, 3), np.uint8)
        for y in range(25, h, 55):
            x = np.arange(20, w - 19, dtype=float)
            u, v = x - 549.5, y - 349.5
            k = 1 - 0.078 * (u * u + v * v) / ((w * w + h * h) / 4)
            points = np.column_stack((u * k + 549.5, v * k + 349.5)).round().astype(np.int32)
            cv2.polylines(img, [points], False, (255, 255, 255), 3, cv2.LINE_AA)
        _, p, qc, notes = mm.calibrate({}, dict(focal_px=1020), w, h, 1.0, 1, 1, samples=[img])
        self.assertEqual(qc["method"], "auto_radial")
        self.assertAlmostEqual(p["radial"][0], -0.078, delta=0.005)
        self.assertLess(qc["holdout_px"], qc["holdout_before_px"] * 0.5)
        self.assertTrue(notes)

    def test_motion_focal_with_uncalibrated_rotation_and_translation(self):
        yy, xx = np.mgrid[-130:130:17j, -180:180:22j].reshape(2, -1)
        K = np.array([[400.0, 0.0, 200.0], [0.0, 400.0, 140.0], [0.0, 0.0, 1.0]])
        a = np.array([xx, yy]).T + K[:2, 2]
        xyz = np.stack([xx / 530, yy / 530, np.ones_like(yy)], axis=1) * np.random.default_rng(
            42
        ).uniform(3, 10, (len(xx), 1))
        for t in (np.zeros(3), np.array([0.5, 0.1, 0.4])):
            b = xyz @ cv2.Rodrigues(np.array([0.12, -0.2, 0.03]))[0].T + t
            b = b[:, :2] / b[:, 2:] * 530 + K[:2, 2]
            self.assertAlmostEqual(mm._pair_focal(a, b, K), 530.0, delta=1.0)
        self.assertIsNone(mm._pair_focal(a, a + [3, 0], K))

    def test_checkerboard_detection(self):
        y, x = np.mgrid[:H, :W]
        rgb = np.full((H, W, 3), 255, np.uint8)
        rgb[
            (x >= 50) & (x < 350) & (y >= 35) & (y < 245) & (((x - 50) // 30 + (y - 35) // 30) % 2 == 0)
        ] = 0
        self.assertEqual(mm.checkerboard(rgb, "9x6").shape, (6, 9, 2))

    def test_rejections(self):
        for bad in [
            dict(squeeze=0),
            dict(width=512),
            dict(keys=[dict(frame=4), dict(frame=4)]),
            dict(optics="spherical", x=[0.4]),
            dict(pairs=[[0, 0, 1, 1]]),
        ]:
            with self.assertRaises(ValueError):
                solve(bad)
        with self.assertRaisesRegex(ValueError, "folds|invertible"):
            mm.gate(W, H, solve(dict(radial=[-0.44]))[0], 0, 0)
        _, _, qc, warnings = solve({}, samples=[np.zeros((H, W, 3), np.uint8)])
        self.assertEqual(qc["method"], "unobserved")
        self.assertGreaterEqual(len(warnings), 2)
