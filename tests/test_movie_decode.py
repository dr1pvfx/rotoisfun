"""Lossless fixtures test RGB passthrough before any model or OCIO transform."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if find_spec("numpy"):
    import numpy as np

spec = spec_from_file_location(
    "grade_prep", Path(__file__).resolve().parents[1] / "helpers/grade_prep.py"
)
worker = module_from_spec(spec)
spec.loader.exec_module(worker)


@unittest.skipUnless(
    find_spec("numpy") and shutil.which("ffmpeg") and shutil.which("ffprobe"),
    "requires numpy, ffmpeg and ffprobe",
)
class MovieDecode(unittest.TestCase):
    def make(self, fmt, data, *, tags=(), size=(16, 16), png=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / ("clip.mov" if png else "clip.mkv")
        width, height = size
        # Apply matching input/output tags. Tagging only the output can
        # silently remap full-range samples while creating the test fixture.
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                fmt,
                "-s",
                f"{width}x{height}",
                "-r",
                "24",
                *tags,
                "-i",
                "pipe:0",
                "-c:v",
                "png" if png else "ffv1",
                "-strict",
                "-2",
                *tags,
                str(path),
            ],
            input=data.tobytes(),
            check=True,
        )
        return path, worker.probe_movie(path)

    def decode(self, *args, **kwargs):
        path, meta = self.make(*args, **kwargs)
        (frame,) = worker.movie_frames(path, meta, 0, 0)
        self.assertEqual(frame.dtype, np.float32)
        self.assertEqual(frame.shape, (meta["height"], meta["width"], 4))
        return frame, meta

    def test_packed_rgba8_and_rgba16_keep_straight_alpha_and_transparent_rgb(self):
        for fmt, dtype, maximum in (("rgba", "u1", 255), ("rgba64be", ">u2", 65535)):
            with self.subTest(fmt=fmt):
                data = np.random.default_rng(42).integers(0, maximum + 1, (16, 16, 4)).astype(dtype)
                data[0, 0] = [maximum, 0, maximum, 0]
                data[0, 1] = [0, maximum, 0, maximum]
                rgba, meta = self.decode(fmt, data, png=True)
                self.assertTrue(meta["has_alpha"] and meta["unassociated"])
                self.assertEqual(meta["decode_range"], "pc")
                self.assertEqual(meta["decode_matrix"], "gbr")
                np.testing.assert_array_equal(rgba, data.astype(np.float32) / maximum)

    def test_bt709_range_and_matrix_preserve_footroom_and_headroom(self):
        data = np.full((3, 16, 16), 128, dtype=np.uint8)
        data[0, :, :5] = [0, 16, 128, 235, 255]
        data[:, 0, 5] = [128, 123, 136]
        for levels, offset, span, chroma in (("tv", 16, 219, 224), ("pc", 0, 255, 255)):
            with self.subTest(levels=levels):
                tags = [
                    "-color_range",
                    levels,
                    "-colorspace",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                ]
                rgba, meta = self.decode("yuv444p", data, tags=tags)
                self.assertEqual(meta["range"], levels)
                self.assertEqual(meta["decode_assumptions"], [])
                expected = (data[0, 0, :5].astype(np.float32) - offset) / span
                np.testing.assert_array_equal(rgba[0, :5, :3], np.tile(expected[:, None], (1, 3)))
                y, cb, cr = (128 - offset) / span, -5 / chroma, 8 / chroma
                np.testing.assert_allclose(
                    rgba[0, 5, :3],
                    [y + 1.5748 * cr, y - 0.1873243 * cb - 0.4681243 * cr, y + 1.8556 * cb],
                    atol=2e-7,
                )
                np.testing.assert_array_equal(rgba[:, :, 3], 1)

    def test_hdr_yuva10_matrix_sends_encoded_rgb_and_full_range_alpha(self):
        data = np.full((4, 16, 16), 512, dtype="<u2")
        data[:, 0, 0] = [512, 544, 448, 512]
        data[:, 0, 1] = [940, 512, 512, 1023]
        data[:, 0, 2] = [64, 512, 512, 0]
        for trc in ("smpte2084", "arib-std-b67"):
            with self.subTest(trc=trc):
                tags = [
                    "-color_range",
                    "tv",
                    "-colorspace",
                    "bt2020nc",
                    "-color_trc",
                    trc,
                    "-color_primaries",
                    "bt2020",
                ]
                rgba, meta = self.decode("yuva444p10le", data, tags=tags)
                self.assertEqual(
                    [meta[k] for k in ("matrix", "primaries", "transfer", "bit_depth", "pix_fmt")],
                    ["bt2020nc", "bt2020", trc, 10, "yuva444p10le"],
                )
                y, cb, cr = (512 - 64) / 876, 32 / 896, -64 / 896
                np.testing.assert_allclose(
                    rgba[0, 0, :3],
                    [y + 1.4746 * cr, y - 0.1645531 * cb - 0.5713531 * cr, y + 1.8814 * cb],
                    atol=2e-7,
                )
                np.testing.assert_array_equal(rgba[0, 1:3], [[1, 1, 1, 1], [0, 0, 0, 0]])
                np.testing.assert_array_equal(rgba[:, :, 3], data[3].astype(np.float32) / 1023)

    def test_untagged_hd_and_sd_chroma_fallbacks(self):
        for width, matrix in ((1280, "bt709"), (32, "smpte170m")):
            with self.subTest(width=width):
                data = np.full(width * 16 * 3 // 2, 128, dtype=np.uint8)
                data[: width * 16] = np.tile([16, 235], width * 8)
                rgba, meta = self.decode("yuv420p", data, size=(width, 16))
                self.assertIsNone(meta["matrix"])
                self.assertEqual(meta["decode_matrix"], matrix)
                self.assertEqual(meta["decode_range"], "tv")
                self.assertTrue(meta["decode_assumptions"])
                np.testing.assert_array_equal(rgba[0, :2], [[0, 0, 0, 1], [1, 1, 1, 1]])

    def test_subsampled_hdr_interpolates_chroma_without_rescaling_luma(self):
        data = np.full(16 * 16 * 3 // 2, 512, dtype="<u2")
        data[:256] = np.arange(256, dtype="<u2") * 4
        tags = [
            "-color_range",
            "tv",
            "-colorspace",
            "bt2020nc",
            "-color_trc",
            "smpte2084",
            "-color_primaries",
            "bt2020",
        ]
        rgba, meta = self.decode("yuv420p10le", data, tags=tags)
        self.assertEqual(meta["bit_depth"], 10)
        y = (data[:256].astype(np.float32).reshape(16, 16) - 64) / 876
        for c in range(3):
            np.testing.assert_array_equal(rgba[:, :, c], y)

    def test_float_rgb_preserves_negative_and_hdr_samples(self):
        formats = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "encoder=ffv1"], text=True)
        if "gbrpf32le" not in formats:
            self.skipTest("FFV1 float encoding unavailable")
        rgb = np.random.default_rng(42).standard_normal((16, 16, 3)).astype("<f4")
        rgba, meta = self.decode("gbrpf32le", rgb.transpose(2, 0, 1)[[1, 2, 0]])
        self.assertEqual(meta["bit_depth"], 32)
        np.testing.assert_array_equal(rgba[:, :, :3], rgb)
        np.testing.assert_array_equal(rgba[:, :, 3], 1)

    def test_unknown_yuv_equation_cannot_silently_use_709(self):
        with self.assertRaisesRegex(ValueError, "Unsupported YUV matrix"):
            self.make(
                "yuv444p", np.full((3, 16, 16), 128, dtype=np.uint8), tags=["-colorspace", "bt2020c"]
            )


if __name__ == "__main__":
    unittest.main()
