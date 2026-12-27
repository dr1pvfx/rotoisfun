"""Measure the generated environment against known lighting and camera directions."""

from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

READY = all(find_spec(name) for name in ("numpy", "cv2", "OpenImageIO", "PyOpenColorIO"))
if READY:
    import cv2 as cv
    import numpy as np
    import OpenImageIO as oiio
    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]):
        import hdri
        from hdri_projection import Environment


@unittest.skipUnless(READY, "needs NumPy, OpenCV, OpenImageIO and OpenColorIO")
class Lighting(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.w = 512
        self.K = np.array([[128, 0, 127.5], [0, 128, 127.5], [0, 0, 1]])
        self.white = np.ones((256, 256, 3), 'f')

    def test_solid_angle_orientation_and_holdouts(self):
        # A square 90 degree frustum subtends exactly a sixth of the sphere.
        e = Environment(self.w, "perspective", 0, self.K, False, False)
        plate = self.white * [8, .25, -1]
        one = np.ones((256, 256), 'f')
        e.add(plate, one, plate, 0, np.eye(3))
        result, seen, coverage, _ = e.finish("black", 0)
        self.assertAlmostEqual(coverage, 1 / 6, delta=.002)
        self.assertTrue(seen[128, 256])
        np.testing.assert_array_equal(result[128, 256], [8, .25, -1])
        np.testing.assert_array_equal(result[~seen], 0)
        # A 90° turn to the right, with a bright moving subject masked out.
        plate[80:176, 80:176] = 10000.
        one[80:176, 80:176] = 0
        e.add(plate, one, plate, 0, np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
        filled, mask, more, _ = e.finish("diffuse", 0)
        self.assertGreater(more, coverage)
        self.assertTrue(mask[128, 336])
        self.assertFalse(mask[128, 384])
        np.testing.assert_allclose(filled[:, :, 0], 8, atol=.0001)
        np.testing.assert_array_equal(result[seen], filled[seen])

    def test_no_support_and_white_expansion(self):
        e = Environment(256, "perspective", 180, self.K, True, False)
        image = self.white.copy()
        e.add(image, np.zeros_like(image[:, :, 0]), image, 0, np.eye(3))
        with self.assertRaisesRegex(ValueError, "No observed"):
            e.finish("diffuse", 2)
        image[:128] *= .18
        e.add(image, self.white[:, :, 0], image, 0, np.eye(3))
        plain = e.finish("black", 0)[0]
        lifted, valid, _, _ = e.finish("black", 2)
        self.assertEqual(plain[68, 0, 0], 1)
        self.assertEqual(lifted[68, -1, 0], 4)
        self.assertTrue(valid[60, 0] and valid[60, -1])
        self.assertAlmostEqual(lifted[60, 0, 0], .18, places=5)
        self.assertFalse(valid[60, 128])

    def test_hdr_resampling_uses_energy_not_exposure_confidence(self):
        # A small area light covering 1/16 of every output texel contributes 1/16.
        image = np.zeros((256, 512, 3), 'f')
        image[::4, ::4] = 1
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                e = Environment(128, "latlong", -90, None, True, True, fixed)
                for ev in (0, -2):
                    levels = image * (2. ** ev)
                    e.add(levels, np.ones(image.shape[:2], 'f'), levels, ev, np.eye(3))
                rgb, _, coverage, fallback = e.finish("diffuse", 0)
                np.testing.assert_allclose(rgb, 1/16, atol=1e-6)
                self.assertEqual(coverage, 1.)
                self.assertEqual(fallback, 0.)

    def test_measured_brackets_and_all_clipped_lower_bound(self):
        for space in ("linear", "srgb"):
            for name, value in (("normal", 255), ("dark", 128)):
                frame = np.full((64, 128, 3), value, np.uint8)
                frame[:, 64:] = 255
                self.assertTrue(cv.imwrite(str(self.root / f"{name}.png"), frame))
            stage = self.root / space
            stage.mkdir()
            result = hdri.run(dict(stills=[str(self.root / f"{n}.png") for n in ("normal", "dark")],
                                   stage=str(stage), projection="latlong", input_space=space,
                                   exposures=[0, -2], width=128), lambda _: None)
            self.assertEqual(result["kind"], "exposure_merge")
            self.assertEqual(result["highlight_stops"], 0)
            self.assertAlmostEqual(result["clipped_fallback_coverage"], .5)
            self.assertEqual(result["coverage"], 1.)
            self.assertIn("@./environment.exr@", (stage / result["usd"]).read_text())
            with hdri.open_image(stage / "environment.exr") as inp:
                rgb = inp.read_image(oiio.FLOAT)
            half = 128 / 255 if space == "linear" else ((128 / 255 + .055) / 1.055)**2.4
            np.testing.assert_allclose(rgb[:, :64], 4 * half, atol=.00015)
            np.testing.assert_allclose(rgb[:, 64:], 4, atol=.00015)

    def test_float_bracket_above_one_and_latlong_wrap(self):
        image = np.full((64, 128, 3), .125, 'f')
        image[:, 32:64] = [8, .25, -.25]
        e = Environment(128, "latlong", -180, None, False, True, True)
        for ev in (-1, 1):
            view = image * (2.0**ev)
            e.add(view, np.ones((64, 128), 'f'), view, ev, np.eye(3))
        rgb, _, fraction, fallback = e.finish("black", 0)
        np.testing.assert_array_equal(rgb, np.roll(image, 64, axis=1))
        self.assertEqual((fraction, fallback), (1., 0.))

    def test_mirror_ball_center_rim_and_small_light(self):
        size = 1024
        image = np.zeros((size, size, 3), 'f')
        image[size//2, size//2] = 10000
        e = Environment(256, "mirror_ball", 0, None, False, False)
        e.add(image, np.ones((size, size), 'f'), image, 0, np.eye(3))
        rgb, mask, fraction, _ = e.finish("black", 0)
        self.assertFalse(mask[64, 128])
        self.assertTrue(mask[64, 0])
        self.assertGreater(fraction, .95)
        self.assertGreater(rgb[:, :2].max() + rgb[:, -2:].max(), 1)

    def test_matchmove_wait_and_identity_check(self):
        src = self.root / "image.png"
        self.assertTrue(cv.imwrite(str(src), (self.white * 128).astype('uint8')))
        directory = self.root / "publish"
        captured = []

        def publish(_):
            directory.mkdir()
            (directory / "report.json").write_text(json.dumps(dict(
                first=0, last=0, source_stamp="different shot")))
        args = dict(source=str(src), matchmove=str(directory), wait_for_matchmove=5)
        with patch.object(hdri.time, "sleep", publish), patch.object(hdri, "Matchmove") as cls:
            cls.return_value.info = dict(camera_first=0, camera_last=0)
            with self.assertRaisesRegex(ValueError, "differs from the matchmove source"):
                hdri.run(args, captured.append)
        self.assertIn("waiting for matchmove publication", captured)

    def test_validation_precedes_render(self):
        path = str(self.root / "image.png")
        cv.imwrite(path, (self.white * 128).astype('uint8'))
        for opts, reason in [
            (dict(projection="latlong"), "2:1"),
            (dict(fov=0), "fov"),
            (dict(exposures=[0, 1]), "one exposure"),
            (dict(camera_first=1), "requires camera"),
            (dict(fov=40, camera="other"), "Choose only"),
            (dict(width=179), "even width"),
            (dict(highlight_stops=10), "highlight"),
            (dict(wait_for_matchmove=3601), "wait_for_matchmove"),
        ]:
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, reason):
                hdri.run(dict(source=path, dry_run=True, **opts), lambda _: None)


if __name__ == "__main__":
    unittest.main()
