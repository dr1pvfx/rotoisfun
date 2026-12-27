"""Offline behavior checks. Model-independent tests use deterministic predictors."""

import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import OpenImageIO as oiio

from plate_deblur import plates, restore, review
from plate_deblur.__main__ import parser, path_for, run


class WindowsTest(unittest.TestCase):
    def test_irregular_tiles_and_overlapping_video_keep_frames_and_borders(self):
        for length in (2, 7, 8, 12, 14):
            with self.subTest(length=length):
                inputs = np.random.default_rng(42).random((length, 55, 87, 3), dtype=np.float32)
                reads = []

                def read(n, reads=reads, inputs=inputs):
                    reads.append(n)
                    return inputs[n - 991]

                def predict(batch, n):
                    self.assertLessEqual(max(batch.shape[1:3]), 40)
                    self.assertLessEqual(len(batch), 7)
                    return batch * 0.5

                frames = list(restore.sequence(read, predict, 991, 990 + length, 40, 13, 7))
                self.assertEqual(reads, list(range(991, 991 + length)))
                self.assertEqual([n for n, _, _ in frames], reads)
                np.testing.assert_allclose(np.stack([v for _, _, v in frames]), inputs / 2, atol=2e-7)

    def test_temporal_blending_is_not_last_window_wins(self):
        source = lambda n: np.zeros((2, 3, 3), np.float32)
        predict = lambda images, first: images + (0 if first == 1 else 1)
        out = list(restore.sequence(source, predict, 1, 8, 64, 12, 7))
        values = [float(im[0, 0, 0]) for _, _, im in out]
        self.assertEqual((values[0], values[-1]), (0, 1))
        self.assertTrue(all(b > a for a, b in itertools.pairwise(values)))

    def test_stabilize_suppresses_shimmer_without_leaking_across_photometric_jump(self):
        image = np.random.default_rng(42).uniform(0.1, 0.3, (64, 80, 3)).astype(np.float32)
        frames = [(1, image, image + 0.09), (2, image, image - 0.09), (3, image + 0.6, image + 0.6)]
        result = list(restore.stabilize(frames))
        self.assertEqual([x[0] for x in result], [1, 2, 3])
        self.assertLess(float(np.abs(result[1][2] - image).mean()), 0.01)
        np.testing.assert_array_equal(result[2][2], image + 0.6)

    def test_rejects_bad_inference(self):
        images = np.zeros((2, 4, 5, 3), np.float32)
        for result in (images[:, :3], images * np.nan):
            with self.assertRaises(ValueError):
                restore.tiled(lambda *args, result=result: result, images, 12, 16, 4)


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "result"
        self.src = self.root / "src.####.png"
        self.data = np.random.default_rng(4).integers(0, 65536, (47, 53, 3), np.uint16)
        cv2.imwrite(str(self.root / "src.0991.png"), self.data)

    def args(self, *extra):
        return parser().parse_args(
            [
                "run",
                "--source",
                str(self.src),
                "--output",
                str(self.folder),
                "--models",
                str(self.root),
                "--mode",
                "motion",
                "--first",
                "991",
                "--input-space",
                "rec709",
                *extra,
            ]
        )

    def test_offline_tamper_fails_before_model_execute(self):
        (self.root / "gopro.pth").write_bytes(b"bad")
        with (
            patch("urllib.request.urlopen", side_effect=AssertionError("network")),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            run(self.args())
        self.assertFalse(self.folder.exists())

    def test_frame_pattern(self):
        self.assertEqual(path_for(str(self.src), 991), path_for(str(self.root / "src.%04d.png"), 991))
        for pattern in ("no_marker.png", "shot.####.%04d.png"):
            with self.assertRaises(ValueError):
                path_for(pattern, 991, True)

    @patch("plate_deblur.restore.load", return_value=lambda batch, n: np.ones_like(batch))
    def test_masked_png_round_trip_and_collision(self, load):
        mask = self.root / "matte.png"
        coverage = np.zeros(self.data.shape[:2], np.uint16)
        coverage[:, 21:] = 65535
        cv2.imwrite(str(mask), coverage)
        args = self.args("--mask", str(mask), "--strength", "1")
        run(args)
        result = cv2.imread(str(self.folder / "plate.0991.png"), -1)
        np.testing.assert_array_equal(result[:, :21], self.data[:, :21])
        self.assertTrue(np.all(result[:, 21:] == 65535))
        info = json.loads((self.folder / "run.json").read_text())
        self.assertTrue((self.folder / ".rotoisfun-proxy").is_file())
        self.assertFalse((self.folder / "manifest.json").exists())
        self.assertEqual(list(info["frames"]), ["991"])
        digest = info["frames"]["991"]["sha256"]
        np.testing.assert_array_equal(review.checked_view(self.folder, 991, digest), result)
        cv2.imwrite(str(self.folder / "plate.0991.png"), self.data)
        with self.assertRaisesRegex(ValueError, "changed"):
            review.checked_view(self.folder, 991, digest)
        self.assertEqual(info["view_size"], [53, 47])
        with self.assertRaises(ValueError):
            run(args)
        self.assertEqual(load.call_count, 1)

    @patch("plate_deblur.restore.load", return_value=lambda batch, n: batch)
    def test_missing_frame_or_changed_geometry_publishes_nothing(self, _load):
        args = self.args("--last", "992")
        with self.assertRaises(FileNotFoundError):
            run(args)
        self.assertFalse(self.folder.exists())
        cv2.imwrite(str(self.root / "src.0992.png"), self.data[1:])
        with self.assertRaisesRegex(ValueError, "Geometry"):
            run(args)
        self.assertFalse(self.folder.exists())
        self.assertFalse(list(self.root.glob(".deblur-*")))

    @patch("plate_deblur.restore.load", return_value=lambda batch, n: batch)
    def test_changed_chromaticities_do_not_publish(self, _load):
        data = np.ones((32, 48, 3), np.float32)
        for frame, red in ((991, 0.64), (992, 0.68)):
            spec = oiio.ImageSpec(48, 32, 3, oiio.FLOAT)
            spec.attribute(
                "chromaticities", oiio.TypeDesc("float[8]"), (red, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329)
            )
            plates.write_linear(self.root / f"src.{frame:04d}.exr", spec, data, np.ones((32, 48), np.float32))
        with self.assertRaisesRegex(ValueError, "color metadata"):
            run(
                self.args(
                    "--source", str(self.root / "src.####.exr"), "--last", "992", "--input-space", "ACEScg"
                )
            )
        self.assertFalse(self.folder.exists())

    def test_rejects_ambiguous_jobs(self):
        for flags in (
            ["--strength", "nan"],
            ["--last", "990"],
            ["--first", "10000001"],
            ["--last", "1000992"],
            ["--mode", "video"],
            ["--linear-output"],
            ["--tile", "64"],
            ["--fps", "0"],
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                run(self.args(*flags))
        self.assertFalse(self.folder.exists())

    @unittest.skipUnless(os.getenv("ROTOISFUN_BIN"), "set ROTOISFUN_BIN")
    @patch("plate_deblur.restore.load", return_value=lambda batch, n: 1 - batch)
    def test_source_render_uses_camera_pixels_and_refuses_a_resized_draft(self, _load):
        source = self.root / "camera.exr"
        raw = np.random.default_rng(42).uniform(-0.1, 2, (53, 65, 4)).astype(np.float32)
        raw[:, :, 3] = 0.75
        spec = oiio.ImageSpec(65, 53, 4, oiio.FLOAT)
        spec.x = spec.full_x = -5
        spec.attribute("PixelAspectRatio", 1.3)
        plates.write_linear(source, spec, raw.copy(), np.ones((53, 65), np.float32))
        binary = os.environ["ROTOISFUN_BIN"]
        for limit in (0, 40):
            work = self.root / f"proxy-{limit}"
            args = self.args(
                "--source",
                str(source),
                "--max-side",
                str(limit),
                "--input-space",
                "ACEScg",
                "--output",
                str(work),
            )
            proxy = run(args)
            project = self.root / f"shot-{limit}.roto"
            subprocess.run(
                [binary, "init", project, "--source", proxy["output"], "--first", "991", "--last", "991"],
                capture_output=True,
                check=True,
            )
            dest = self.root / f"master-{limit}"
            result = subprocess.run(
                [
                    binary,
                    "render",
                    project,
                    "--output",
                    dest,
                    "--format",
                    "exr",
                    "--exr-float",
                    "--source-rgba",
                    "--ocio-python",
                    sys.executable,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if limit:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Missing color manifest", result.stderr)
                self.assertFalse(dest.exists())
                continue
            self.assertEqual(result.returncode, 0, result.stderr)
            with plates.ocio_plate.open_image(dest / "matte.0991.exr") as inp:
                self.assertEqual(inp.spec().full_x, -5)
                self.assertAlmostEqual(inp.spec().get_float_attribute("PixelAspectRatio"), 1.3)
                original = plates.ocio_plate.read_selected(inp, 0, inp.spec(), list("RGBA"))
                np.testing.assert_array_equal(original, raw)

    @patch("plate_deblur.restore.load", return_value=lambda batch, n: 1 - batch)
    def test_float_pass_preserves_hdr_alpha_and_geometry(self, _load):
        path = self.root / "source.exr"
        raw = np.full((23, 41, 4), 0.18, np.float32)
        raw[:, :, 3] = 0.5
        raw[:2, :, 3] = 0
        raw[:, 10:17, 0] = 8
        raw[:, 17:20, 1] = -0.5
        spec = oiio.ImageSpec(41, 23, 4, oiio.FLOAT)
        spec.x = spec.full_x = -7
        spec.y = spec.full_y = 32
        spec.attribute("PixelAspectRatio", 1.3)
        plates.write_linear(path, spec, raw.copy(), np.ones((23, 41), np.float32))
        original = path.read_bytes()
        args = self.args(
            "--source",
            str(path),
            "--max-side",
            "0",
            "--input-space",
            "ACEScg",
            "--linear-output",
            "--strength",
            "1",
        )
        run(args)
        self.assertEqual(path.read_bytes(), original)
        doc = json.loads((self.folder / "manifest.json").read_text())
        self.assertEqual(doc["mapping"][0]["input"], str(path.resolve()))
        self.assertEqual(doc["display_window"], [-7, 32, 41, 23])
        with plates.ocio_plate.open_image(self.folder / "linear" / "plate.0991.exr") as inp:
            restored = inp.read_image(format=oiio.FLOAT)
            self.assertEqual(plates.ocio_plate.windows(spec), plates.ocio_plate.windows(inp.spec()))
        np.testing.assert_array_equal(restored[:, :, 3], raw[:, :, 3])
        np.testing.assert_array_equal(restored[:2], raw[:2])
        self.assertFalse(np.array_equal(restored[:, :, :3], raw[:, :, :3]))
        self.assertTrue(np.all(restored[:, 10:17, 0] > 1))
        self.assertTrue(np.all(restored[:, 17:20, 1] < 0))
        gain = restored[:, :, :3] / raw[:, :, :3]
        self.assertGreaterEqual(float(gain.min()), 0.5)
        self.assertLessEqual(float(gain.max()), 2)


if __name__ == "__main__":
    unittest.main()
