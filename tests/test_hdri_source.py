"""Numerical checks on the original lighting plate, including managed project mappings."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


AVAILABLE = all(find_spec(p) for p in ("OpenImageIO", "PyOpenColorIO", "numpy"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio
    helpers = Path(__file__).resolve().parents[1] / "helpers"
    with patch.object(sys, "path", [str(helpers), *sys.path]):
        import hdri_source as hdri
        import ocio_plate


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class HdriSource(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "shot"
        self.root.mkdir()
        env = patch.dict(os.environ, ROTOISFUN_ROOT=str(self.root), ROTOISFUN_GRADE_MEDIA="[]")
        env.start()
        self.addCleanup(env.stop)

    def write(self, name, data, channels=None, cropped=False):
        path = str(self.root / name)
        pixels = np.asarray(data, np.float32)
        h, w, c = pixels.shape
        spec = oiio.ImageSpec(w, h, c, oiio.FLOAT if name.endswith(".exr") else oiio.UINT8)
        if channels:
            spec.channelnames = channels
        if cropped:
            spec.x, spec.y = -1, 3
            spec.full_x, spec.full_y, spec.full_width, spec.full_height = -2, 2, w + 2, h + 2
        out = oiio.ImageOutput.create(path)
        self.assertTrue(out.open(path, spec), out.geterror())
        self.assertTrue(out.write_image(pixels), out.geterror())
        self.assertTrue(out.close(), out.geterror())
        return path

    def managed(self, files, count, **opts):
        summary = ocio_plate.run(dict(
            action="prepare", config="ocio://studio-config-latest", first=1001, last=1000 + count,
            files=files, output=str(self.root / "proxy"), **opts,
        ))
        return dict(source=summary["source"], first=1001, last=1000 + count,
                    roto=dict(width=summary["width"], height=summary["height"], project_first=1001,
                              manifest=summary["manifest"]))

    def test_signed_straight_exr_and_missing_window(self):
        path = self.write("plate.exr", [[[4, .25, -2, .5], [1, 1, 1, 0]]], cropped=True)
        with self.assertRaisesRegex(ValueError, "Ambiguous EXR"):
            hdri.Source(dict(source=path))
        src = hdri.Source(dict(source=path, input_space="linear", config=None))
        self.assertFalse(src.sdr)
        self.assertEqual(src.info["signal"], "scene")
        json.dumps(src.info, allow_nan=False)
        (n, rgb, a, levels), = src.frames()
        self.assertEqual(n, 0)
        self.assertEqual(rgb.dtype, np.float32)
        self.assertEqual(rgb.shape, (3, 4, 3))
        np.testing.assert_array_equal(rgb[1, 1], [8, .5, -4])
        np.testing.assert_array_equal(levels[1, 1], rgb[1, 1])
        np.testing.assert_array_equal(rgb[a == 0], 0)
        self.assertEqual(a.sum(), .5)

    def test_still_list_order_srgb_and_sequence_paths(self):
        self.write("img.0001.png", [[[0., .2, .4]]])
        self.write("img.0002.png", [[[1., .6, .8]]])
        src = hdri.Source(dict(source=None, stills=["img.0002.png", "img.0001.png"], input_space="srgb"))
        self.assertTrue(src.sdr)
        self.assertEqual(src.info["signal"], "sdr_display")
        for i, (n, rgb, alpha, levels) in enumerate(src.frames()):
            self.assertEqual(n, i)
            np.testing.assert_array_equal(alpha, 1)
            self.assertEqual(levels[0, 0, 0], 1 - i)
            expected = np.where(levels < .04045, levels / 12.92, ((levels + .055) / 1.055) ** 2.4)
            np.testing.assert_allclose(rgb, expected, atol=3e-5)
        for token in ("####", "%04d"):
            src = hdri.Source(dict(source=f"img.{token}.png", first=1, last=2))
            self.assertEqual([frame[0] for frame in src.frames()], [1, 2])
            self.assertEqual([frame[0] for frame in src.frames(2)], [1])
        with self.assertRaisesRegex(ValueError, "numbered sequence"):
            hdri.Source(dict(source="img.####.png", first=1))
        with self.assertRaisesRegex(ValueError, "source or ordered"):
            hdri.Source(dict(source="img.0001.png", stills=["img.0002.png"]))

    def test_display_light_preserves_hdr_and_wide_gamut(self):
        path = self.write("hdr.exr", [[[1., 1., 1.], [1., 0., 0.]]])
        for space, white in (("pq2020", 100), ("hlg2020", 10)):
            src = hdri.Source(dict(source=path, input_space=space))
            self.assertFalse(src.sdr)
            self.assertEqual(src.info["signal"], "hdr_display")
            self.assertEqual(src.info["nits_per_unit"], 100)
            (_, rgb, _, levels), = src.frames()
            np.testing.assert_allclose(rgb[0, 0], white, atol=.001)
            self.assertLess(rgb[0, 1, 1], 0.)
            np.testing.assert_array_equal(levels[0, 1], [1, 0, 0])
        with self.assertRaisesRegex(ValueError, "never both"):
            hdri.Source(dict(source=path, display_ready=True, input_space="pq2020"))

    def test_project_hold_on_one_display_image(self):
        image = self.write("still.png", [[[.2, .4, .6]]])
        request = dict(source=image, first=-1, last=1, display_ready=True)
        with self.assertRaisesRegex(ValueError, "numbered sequence"):
            hdri.Source(request)
        src = hdri.Source(dict(request, roto=dict(project_first=-1, width=1, height=1)))
        self.assertEqual(src.info["kind"], "rec709")
        self.assertEqual(src.info["resolved_by"], "explicit display_ready")
        frames = list(src.frames())
        self.assertEqual([frame[0] for frame in frames], [-1, 0, 1])
        for _, rgb, _, levels in frames:
            np.testing.assert_allclose(rgb, levels**2.4, atol=3e-5)
        self.assertEqual(hdri.Source(dict(source=image, input_space="sRGB")).info["kind"], "srgb")

    def test_managed_layer_original_and_manifest_validation(self):
        channels = ["beauty." + c for c in "RGBA"]
        files = [self.write(f"beauty{i}.exr", [[[i, .5, .2, .5]]], channels) for i in [0., 1.]]
        req = self.managed(files, 2, input_space="ARRI LogC4", layer="beauty", alpha="straight")
        req["first"] = 1002
        src = hdri.Source(req)
        self.assertTrue(src.info["mapped_original"])
        self.assertEqual(src.info["input_space"], "ARRI LogC4")
        (n, rgb, a, levels), = src.frames()
        self.assertEqual(n, 1002)
        np.testing.assert_array_equal(a, .5)
        expected = np.array([[[1, .5, .2]]], np.float32)
        np.testing.assert_array_equal(levels, expected)
        cfg = ocio.Config.CreateFromFile(src.info["config"])
        cfg.getProcessor("ARRI LogC4", hdri.LINEAR).getDefaultCPUProcessor().applyRGB(expected)
        np.testing.assert_allclose(rgb, expected, atol=.0001)
        self.assertGreater(rgb.max(), 1)
        with self.assertRaisesRegex(ValueError, "model proxy"):
            hdri.Source(dict(source=req["source"], first=1002, last=1002))
        with self.assertRaisesRegex(ValueError, "Missing color manifest"):
            hdri.Source(dict(req, roto=dict(req["roto"], manifest=None)))
        (self.root / "proxy/plate.1002.png").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "Model proxy changed"):
            hdri.Source(req)

    def test_secondary_paths_scoped_to_workspace_or_media(self):
        self.write("1.png", [[[1., .2, .4]]])
        other = self.write("../other.png", [[[.2, .3, .4]]])
        (self.root / "2.png").symlink_to(other)
        for req in (dict(stills=["1.png", "2.png"]), dict(source="#.png", first=1, last=2)):
            with self.assertRaisesRegex(ValueError, "Outside the MCP root"):
                hdri.Source(req)
            with patch.dict(os.environ, ROTOISFUN_GRADE_MEDIA=json.dumps([str(self.root.parent)])):
                self.assertEqual(len(list(hdri.Source(req).frames())), 2)
        with self.assertRaisesRegex(ValueError, "built-in config"):
            hdri.Source(dict(source="1.png", config="/unknown/config.ocio"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_movie_decode_indices_project_and_manifest_offsets(self):
        path = str(self.root / "clip.mov")
        data = np.broadcast_to(np.array([0, 51, 102, 153], np.uint8)[:, None, None, None],
                               (4, 16, 16, 3))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "16x16", "-r", "24", "-i", "pipe:0", "-c:v", "png", path],
                       input=data.tobytes(), check=True)
        plain = dict(source=path, first=2, last=3, input_space="rec709")
        linked = dict(plain, first=1003, last=1004,
                      roto=dict(project_first=1001, width=16, height=16))
        proxy = self.managed([path], 3, input_space="rec709", movie=True, movie_start=1)
        samples = list(hdri.Source(proxy).frames(2))
        self.assertEqual([sample[0] for sample in samples], [1001, 1003])
        np.testing.assert_allclose(samples[1][-1], .6)
        proxy["first"] = 1002
        for req in (plain, linked, proxy):
            src = hdri.Source(req)
            self.assertEqual(src.info["decode_start"], 2)
            observed = list(src.frames())
            self.assertEqual(len(observed), 2)
            for i, (n, rgb, _, levels) in enumerate(observed):
                self.assertEqual(n, req["first"] + i)
                np.testing.assert_allclose(levels, (2 + i) * .2)
                np.testing.assert_allclose(rgb, levels**2.4, atol=3e-5)
        with self.assertRaisesRegex(ValueError, "Invalid movie frame range"):
            hdri.Source(dict(plain, last=4))


if __name__ == "__main__":
    unittest.main()
