"""Integration with real OpenEXR I/O and OCIO processors, using synthetic scene values."""

import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HELPER = Path(__file__).resolve().parents[1] / "helpers/ocio_plate.py"
AVAILABLE = all(find_spec(p) for p in ("OpenImageIO", "PyOpenColorIO", "numpy"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class OcioPlate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.shot = self.root / "shot"
        self.shot.mkdir()
        self.out = self.shot / "proxy"

    def request(self, error=None, trusted="", **req):
        proc = subprocess.run(
            [sys.executable, "-B", str(HELPER)], input=json.dumps(req), text=True,
            env={**os.environ, "ROTOISFUN_ROOT": str(self.shot),
                 "ROTOISFUN_OCIO_CONFIG": trusted}, capture_output=True,
        )
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            self.assertFalse(proc.stdout)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def prepare(self, files, **options):
        request = dict(action="prepare", files=files, output=str(self.out),
                       input_space="ACEScg", target_space="ACEScg")
        request.update(options)
        return self.request(**request)

    def plate(self, name, data, channels="RGBA", origin=(0, 0), full=None, half=False):
        data = np.asarray(data, dtype=np.float32)
        h, w, c = data.shape
        spec = oiio.ImageSpec(w, h, c, oiio.HALF if half else oiio.FLOAT)
        spec.channelnames = list(channels)
        spec.x, spec.y = origin
        spec.full_x, spec.full_y, spec.full_width, spec.full_height = full or (*origin, w, h)
        spec.attribute("chromaticities", "float[8]", (.713, .293, .165, .830, .128, .044, .32168, .33767))
        path = str(self.shot / name)
        out = oiio.ImageOutput.create(path)
        self.assertTrue(out.open(path, spec))
        self.assertTrue(out.write_image(data))
        self.assertTrue(out.close())
        return path

    def pixels(self, name):
        image = oiio.ImageInput.open(str(name))
        self.assertEqual(image.spec().format, oiio.UINT16)
        self.assertEqual(image.spec().channelnames, ("R", "G", "B"))
        rgb = image.read_image(oiio.UINT16)
        image.close()
        return rgb

    def test_inspect_pins_aces_and_lists_parts_and_channels(self):
        file = self.plate("beauty.exr", np.ones((3, 5, 4)),
                          ["cg.beauty." + c for c in "RGBA"], (-2, 1), (-5, -2, 10, 7), half=True)
        info = self.request(action="inspect", config="ocio://default", files=[file])
        self.assertIn(info["config"], info["builtins"])
        self.assertNotEqual(info["config"], "ocio://default")
        self.assertIn("ACEScg", info["color_spaces"])
        self.assertIn(info["default_view"], info["displays"][info["default_display"]])
        part, = info["subimages"]
        self.assertEqual(part["format"], "half")
        self.assertEqual(part["layers"], ["cg.beauty"])
        self.assertEqual(part["data_window"], [-2, 1, 5, 3])
        self.assertEqual(part["display_window"], [-5, -2, 10, 7])
        self.assertAlmostEqual(part["metadata"]["chromaticities"][0], .713, places=5)

    def test_moving_crop_negative_origin_overscan_and_sha256(self):
        full = (-2, -3, 4, 3)
        layer = ["beauty." + c for c in "RGBA"]
        red = [[[1, 0, 0, 1]] * 2]
        files = [self.plate(f"{i}.exr", red, layer, origin, full, half=True)
                 for i, origin in enumerate([(-3, -3), (0, -1)])]
        result = self.prepare(files, layer="beauty", first=9999)
        self.assertEqual((result["width"], result["height"]), (4, 3))
        self.assertTrue(result["processor_cache_id"] and result["config_cache_id"])
        self.assertEqual(result["source"], str(self.out / "plate.####.png"))
        manifest = json.loads(Path(result["manifest"]).read_text())
        self.assertEqual([m["input"] for m in manifest["mapping"]], files)
        for i, rec in enumerate(manifest["mapping"]):
            self.assertEqual(rec["frame"], i + 9999)
            png = self.out / f"plate.{i + 9999}.png"
            self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(), rec["sha256"])
            expected = np.zeros((3, 4, 3), dtype=np.uint16)
            if i:
                expected[2, 2:, 0] = 65535
            else:
                expected[0, 0, 0] = 65535
            np.testing.assert_array_equal(self.pixels(png), expected)

    def test_aces_display_matches_ocio_with_signed_hdr_and_associated_alpha(self):
        rgba = np.array([[[1.5, .15, -.02, .25], [.25, .6, .39, 1], [.3, .9, .8, 0]]], np.float32)
        file = self.plate("signed.exr", rgba)
        original = Path(file).read_bytes()
        config = ocio.Config.CreateFromFile("ocio://default")
        display = config.getDefaultDisplay()
        view = config.getDefaultView(display)
        result = self.prepare([file], first=-2, display=display, view=view, target_space=None,
                              exposure=-1)
        self.assertEqual(Path(file).read_bytes(), original)
        # Compare directly with OCIO's display processor on independently unassociated
        # and exposed pixels. A zero-alpha pixel must not carry hidden RGB.
        expected = np.array([[[3., .3, -.04], [.125, .3, .195]]], np.float32)
        cpu = config.getProcessor("ACEScg", display, view, ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
        cpu.applyRGB(expected)
        actual = self.pixels(self.out / "plate.-002.png")
        np.testing.assert_allclose(actual[:, :2], np.clip(expected, 0, 1) * 65535, atol=2)
        np.testing.assert_array_equal(actual[:, 2], 0)
        record, = json.loads(Path(result["manifest"]).read_text())["mapping"]
        self.assertTrue(record["unpremultiplied"])
        self.assertLess(record["input_range"][0], 0)
        self.assertEqual(record["input_range"][1], 6)

    def test_explicit_channels_straight_alpha_and_post_transform_clipping(self):
        file = self.plate("exr.exr", [[[1.2, .5, -.5, .25, 4]]], "RGBAZ")
        info = self.prepare([file], channels=["B", "G", "R", "A"], alpha="straight")
        np.testing.assert_array_equal(self.pixels(self.out / "plate.1001.png"),
                                      [[[0, 32768, 65535]]])
        self.assertEqual((info["below_zero"], info["above_one"]), (1, 1))

    def test_straight_png_and_tiff_never_multiply_or_divide_twice(self):
        data = np.array([[[103, 14052, 55555, 37], [128, 65534, 12832, 0]]], np.uint16)
        paths = []
        for extension in ("png", "tiff"):
            path = str(self.shot / ("flat." + extension))
            spec = oiio.ImageSpec(2, 1, 4, oiio.UINT16)
            spec.attribute("oiio:UnassociatedAlpha", 1)
            out = oiio.ImageOutput.create(path)
            self.assertTrue(out.open(path, spec))
            self.assertTrue(out.write_image(data))
            self.assertTrue(out.close())
            paths.append(path)
        result = self.prepare(paths)
        for record in json.loads(Path(result["manifest"]).read_text())["mapping"]:
            self.assertFalse(record["unpremultiplied"])
            np.testing.assert_array_equal(self.pixels(self.out / record["file"]), data[:, :, :3])

    def test_local_ocio_config_log_exposure_in_scene_linear(self):
        config = ocio.Config.CreateFromFile("ocio://default")
        document = self.shot / "show.ocio"
        document.write_text(config.serialize())
        values = np.array([[[.02, .03, .04], [.3, .4, .45]]], dtype=np.float32)
        log = values.copy()
        config.getProcessor("ACEScg", "ACEScct").getDefaultCPUProcessor().applyRGB(log)
        file = self.plate("log.exr", log, "RGB")
        result = self.prepare([file], config=str(document), input_space="ACEScct", exposure=1)
        self.assertEqual(result["exposure_space"], "ACEScg")
        np.testing.assert_allclose(self.pixels(self.out / "plate.1001.png"),
                                   values * 2 * 65535, atol=3)

    def test_external_config_requires_exact_startup_path_and_cannot_open_plates(self):
        config = self.root / "show.ocio"
        other = self.root / "other.ocio"
        config.write_text(ocio.Config.CreateFromFile("ocio://default").serialize())
        other.write_text(config.read_text())
        self.request(action="inspect", config=str(config), error="Outside the MCP root")
        self.request(action="inspect", config=str(other), trusted=str(config),
                     error="Outside the MCP root")
        result = self.request(action="inspect", config=str(config), trusted=str(config))
        self.assertEqual(result["config"], str(config))
        self.request(action="inspect", files=[str(config)], trusted=str(config),
                     error="Outside the MCP root")

    def test_every_registered_aces_generation_matches_reference_display(self):
        pixel = np.array([[[1.25, .143, .008]]], dtype=np.float32)
        path = self.plate("highlight.exr", pixel, "RGB")
        registry = ocio.BuiltinConfigRegistry()
        configs = {name.split("_aces-")[1].split("_")[0]: name
                   for name, *_ in registry.getBuiltinConfigs() if name.startswith("cg-config-")}
        self.assertTrue(configs)
        for generation, name in configs.items():
            with self.subTest(generation=generation):
                uri = "ocio://" + name
                config = ocio.Config.CreateFromFile(uri)
                display = config.getDefaultDisplay()
                view = config.getDefaultView(display)
                output = self.shot / generation
                response = self.prepare([path], config=uri, target_space=None, output=str(output),
                                        input_space="ACES2065-1", display=display, view=view)
                self.assertEqual(response["config"], uri)
                cpu = config.getProcessor("ACES2065-1", display, view,
                                          ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
                expected = pixel.copy()
                cpu.applyRGB(expected)
                np.testing.assert_allclose(self.pixels(output / "plate.1001.png"),
                                           np.clip(expected, 0, 1) * 65535, atol=2)

    def test_multipart_and_sparse_channel_selection(self):
        path = str(self.shot / "views.exr")
        left = oiio.ImageSpec(2, 2, 3, oiio.FLOAT)
        right = oiio.ImageSpec(2, 2, 5, oiio.FLOAT)
        left.attribute("oiio:subimagename", "left")
        right.attribute("oiio:subimagename", "right")
        right.channelnames = list("RGBAZ")
        out = oiio.ImageOutput.create(path)
        self.assertTrue(out.open(path, [left, right]))
        self.assertTrue(out.write_image(np.zeros((2, 2, 3), np.float32)))
        self.assertTrue(out.open(path, right, "AppendSubimage"))
        data = np.tile(np.array([.25, .75, .125, 1, .5], np.float32), (2, 2, 1))
        self.assertTrue(out.write_image(data))
        self.assertTrue(out.close())
        parts = self.request(action="inspect", files=[path])["subimages"]
        self.assertEqual([p["part"] for p in parts], ["left", "right"])
        self.prepare([path], subimage=1, channels=["Z", "G", "R"])
        np.testing.assert_array_equal(self.pixels(self.out / "plate.1001.png")[0, 0],
                                      [32768, 49151, 16384])

    def test_failed_sequence_rolls_back_and_rejects_bad_requests(self):
        frame = self.plate("good.exr", np.ones((2, 3, 4)))
        shifted = self.plate("shifted.exr", np.ones((2, 3, 4)), origin=(1, 1))
        corrupt = self.plate("broken.exr", [[[.2, float("nan"), .1, 1]]])
        self.prepare([frame, shifted], error="Frame 1002")
        self.prepare([frame, corrupt], error="Non-finite RGB")
        self.prepare([frame], input_space="Raw", error="non-data color space")
        self.prepare([frame], layer="unknown", error="channels")
        self.prepare([frame], exposure=100, error="exposure")
        self.prepare([frame], display="also", error="either")
        self.prepare([frame], output=str(self.root / "escape"), error="Outside the MCP root")
        self.assertEqual(len(list(self.shot.iterdir())), 3)
        self.out.mkdir()
        self.prepare([frame], error="new output")
        self.assertFalse(list(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
