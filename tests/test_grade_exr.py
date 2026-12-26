"""Numerical checks using real OpenImageIO readers and color processors."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


AVAILABLE = all(find_spec(p) for p in ("OpenImageIO", "PyOpenColorIO", "numpy"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio
    spec = spec_from_file_location("grade_exr", Path(__file__).resolve().parents[1] / "helpers/grade_exr.py")
    grade = module_from_spec(spec)
    spec.loader.exec_module(grade)


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class GradeEXR(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = patch.dict(os.environ, ROTOISFUN_ROOT=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        self.path = self.root / "master.exr"
        self.mask = np.linspace(0, 1, 24, dtype=np.float32).reshape(4, 6)
        self.studio = dict(config="ocio://studio-config-latest", input_space="ARRI LogC4",
                           target_space="ACEScg", precision="float")

    def read(self, path):
        reader = oiio.ImageInput.open(str(path))
        self.assertIsNotNone(reader, oiio.geterror())
        data = reader.read_image(oiio.FLOAT)
        spec = reader.spec()
        self.assertTrue(reader.close())
        return spec, data

    def write(self, name, data, names="RGBA", xy=(0, 0), full=None, deep=False):
        path = self.root / name
        h, w, c = data.shape
        spec = oiio.ImageSpec(w, h, c, oiio.FLOAT)
        spec.channelnames = list(names)
        spec.x, spec.y = xy
        spec.full_x, spec.full_y, spec.full_width, spec.full_height = full or (*xy, w, h)
        spec.attribute("PixelAspectRatio", 1.25)
        spec.attribute("framesPerSecond", "rational", (24000, 1001))
        spec.attribute("smpte:TimeCode", "timecode", (123, 456))
        spec.attribute("ImageDescription", "do not copy")
        spec.deep = deep
        writer = oiio.ImageOutput.create(str(path))
        self.assertTrue(writer.open(str(path), spec))
        if deep:
            samples = oiio.DeepData()
            samples.init(spec)
            self.assertTrue(writer.write_deep_image(samples))
        else:
            self.assertTrue(writer.write_image(data))
        self.assertTrue(writer.close())
        return path

    def test_mask_master_named_planes_and_independent_rgb_packs(self):
        # Multiple strips, uncommon channel ordering and an empty final slot.
        a = np.tile(self.mask, (70, 1))
        planes = {n: a * (j+1) / 5 for j, n in enumerate(["wire", "coat", "feet", "car", "wheel"])}
        pack1, pack2 = self.root / "p1.exr", self.root / "p2.exr"
        names = list(planes)
        result = grade.write_frame(self.path, planes, packs=[(pack1, names[:3]), (pack2, names[3:])],
                                   origin=(-10, -20), pixel_aspect=1.5, fps=24000/1001)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["rgba"], names[:4])
        self.assertEqual(result["verified_files"], 3)
        self.assertEqual(result["packs"][1]["rgb"], ["car", "wheel", None])
        spec, saved = self.read(self.path)
        self.assertEqual(spec.format, oiio.HALF)
        self.assertEqual(spec.getattribute("framesPerSecond"), (24000, 1001))
        self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "Raw")
        self.assertEqual((spec.x, spec.y, spec.full_x, spec.full_y), (-10, -20, -10, -20))
        self.assertEqual(result["channels"], list(spec.channelnames))
        for j, (name, plane) in enumerate(planes.items()):
            want = plane.astype(np.float16)
            np.testing.assert_array_equal(saved[:, :, spec.channelnames.index(name + ".A")], want)
            if j < 4:
                np.testing.assert_array_equal(saved[:, :, j], want)
        for group, pack in [(names[:3], pack1), (names[3:], pack2)]:
            spec, saved = self.read(pack)
            self.assertEqual(spec.channelnames, ("R", "G", "B", "A"))
            self.assertEqual(spec.get_float_attribute("PixelAspectRatio"), 1.5)
            np.testing.assert_array_equal(saved[:, :, 3], 1)
            for i, name in enumerate(group):
                np.testing.assert_array_equal(saved[:, :, i], planes[name].astype(np.float16))
        np.testing.assert_array_equal(saved[:, :, 2], 0)

    def test_single_mask_padding_and_no_verify(self):
        result = grade.write_frame(self.path, {"hero": self.mask}, verify=False, precision="float")
        self.assertEqual(result["verified_files"], 0)
        self.assertEqual(result["rgba"], ["hero", None, None, None])
        _, pixels = self.read(self.path)
        np.testing.assert_array_equal(pixels[:, :, 0], self.mask)
        np.testing.assert_array_equal(pixels[:, :, 1:4], 0)

    def test_depth_keeps_float_precision_and_stays_out_of_rgba_and_packs(self):
        # Cross strip boundaries and include both sub-half and above-half values.
        mask = np.tile(self.mask, (70, 1))
        depth = {"Z": mask * np.float32(3.1415927), "depth_raw.Z": mask * np.float32(100213.37)}
        depth["Z"][0, 1] = 1.e-10
        pack = self.root / "pack.exr"
        result = grade.write_frame(self.path, {"hair": mask}, depth=depth,
                                   packs=[(pack, ["hair"])], origin=(-7, 45))
        self.assertEqual(result["depth_channels"], ["Z", "depth_raw.Z"])
        self.assertEqual(result["depth_precision"], "float")
        self.assertEqual(result["depth_units"], "meters")
        self.assertEqual(result["verified_files"], 2)
        self.assertEqual(result["masks"], ["hair"])
        self.assertEqual(result["rgba"], ["hair", None, None, None])
        spec, saved = self.read(self.path)
        self.assertEqual(spec.get_string_attribute("rotoisfun:depth_units"), "meters")
        self.assertEqual(spec.getattribute("rotoisfun:depth_invalid"), 0.)
        self.assertEqual(spec.channelnames[spec.z_channel], "Z")
        self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "Raw")
        for i, name in enumerate(spec.channelnames):
            self.assertEqual(spec.channelformat(i), oiio.FLOAT if name in depth else oiio.HALF)
            if name in depth:
                np.testing.assert_array_equal(saved[:, :, i], depth[name])
            elif name in ("R", "hair.A"):
                np.testing.assert_array_equal(saved[:, :, i], mask.astype(np.float16))
            else:
                np.testing.assert_array_equal(saved[:, :, i], 0)
        spec, saved = self.read(pack)
        self.assertEqual(spec.channelnames, ("R", "G", "B", "A"))
        self.assertEqual(spec.format, oiio.HALF)
        self.assertIsNone(spec.getattribute("rotoisfun:depth_units"))
        np.testing.assert_array_equal(saved[:, :, 0], mask.astype(np.float16))
        np.testing.assert_array_equal(saved[:, :, 1:3], 0.)
        np.testing.assert_array_equal(saved[:, :, 3], 1.)

    def test_depth_aligns_with_display_and_bypasses_ocio(self):
        # Extra source samples at left and below have no estimated depth.
        rgba = np.full((5, 8, 4), .25, dtype=np.float32)
        rgba[:, :, 3] = 1.
        source = self.write("plate.exr", rgba, xy=(-4, 5), full=(-2, 5, 6, 4))
        depth = {"Z": self.mask * 4.2 + .75, "depth_raw.Z": self.mask * 12.123}
        for precision in ("half", "float"):
            path = self.root / f"{precision}.exr"
            grade.write_frame(path, {"skin": self.mask}, source=source, depth=depth,
                              **dict(self.studio, precision=precision))
            spec, saved = self.read(path)
            self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "ACEScg")
            self.assertEqual((spec.x, spec.y, spec.full_x, spec.full_y), (-4, 5, -2, 5))
            self.assertEqual(spec.get_float_attribute("PixelAspectRatio"), 1.25)
            for name, plane in depth.items():
                want = np.zeros((5, 8), np.float32)
                want[:4, 2:] = plane
                idx = spec.channelnames.index(name)
                self.assertEqual(spec.channelformat(idx), oiio.FLOAT)
                np.testing.assert_array_equal(saved[:, :, idx], want)
            np.testing.assert_array_equal(saved[:, :, spec.channelnames.index("A")], 1.)
            self.assertFalse(np.allclose(saved[:, :, 0], rgba[:, :, 0]))

    def test_rejects_bad_depth_before_publication(self):
        depth = {"Z": self.mask, "depth_raw.Z": self.mask}
        for wrong in ({}, {"Z": self.mask}, dict(depth, extra=self.mask), self.mask,
                      dict(depth, Z=self.mask - 1), dict(depth, Z=self.mask[:1]),
                      dict(depth, Z=self.mask.astype(np.float16)),
                      dict(depth, Z=self.mask * np.nan),
                      dict(depth, **{"depth_raw.Z": np.full_like(self.mask, np.inf)})):
            with self.assertRaisesRegex(ValueError, "[Dd]epth"):
                grade.write_frame(self.path, {"hair": self.mask}, depth=wrong)
            self.assertFalse(self.path.exists())

    def test_crop_and_overscan_follow_moving_data_across_negative_display_origin(self):
        full = (-2, -1, 6, 4)
        channels = ["beauty." + c for c in "RGBA"] + ["depth.Z"]
        data = np.array([[[1.5, -.8, 2, .5, 90], [0, 0, 1, 0, 70]]], np.float32)
        for i, (x, y) in enumerate([(-3, 0), (-1, 1), (3, -1)]):
            source = self.write(f"in-{i}.exr", data, channels, (x, y), full)
            dest = self.root / f"out-{i}.exr"
            result = grade.write_frame(dest, {"hair": self.mask}, source=source,
                                       layer="beauty", precision="float", compression="piz")
            spec, pixels = self.read(dest)
            self.assertIsNone(result["transform"])
            self.assertEqual(result["display_window"], list(full))
            self.assertEqual(result["source"]["data_window"], [x, y, 2, 1])
            self.assertEqual(spec.x, min(x, -2))
            self.assertEqual(spec.get_float_attribute("PixelAspectRatio"), 1.25)
            self.assertEqual(spec.getattribute("smpte:TimeCode"), (123, 456))
            self.assertEqual(spec.getattribute("framesPerSecond"), (24000, 1001))
            self.assertIsNone(spec.getattribute("ImageDescription"))
            expected = np.zeros_like(pixels)
            expected[y+1, x-spec.x:x-spec.x+2, :4] = data[0, :, :4]
            expected[:, -2-spec.x:4-spec.x, 4] = self.mask
            np.testing.assert_array_equal(pixels, expected)

    def test_logc4_to_acescg_direct_no_display_or_clipping(self):
        grade._processor.cache_clear()
        values = np.array([0., 95/1023, .27839583655, .5, 1., .7], np.float32)
        rgb = np.broadcast_to(values[None, :, None], (4, 6, 3)).copy()
        rgb[:, 5] = [.54, .4, .24]
        original = rgb.copy()
        for i in range(2):
            out = self.root / f"converted-{i}.exr"
            result = grade.write_frame(out, {"hair": self.mask}, source=rgb, **self.studio)
        self.assertEqual(grade._processor.cache_info().hits, 1)
        self.assertTrue(result["transform"]["processor_cache_id"])
        self.assertNotEqual(result["transform"]["config"], "ocio://studio-config-latest")
        np.testing.assert_array_equal(rgb, original)
        spec, saved = self.read(out)
        self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "ACEScg")
        self.assertAlmostEqual(spec.getattribute("chromaticities")[0], .713, places=5)
        self.assertIsNone(spec.getattribute("acesImageContainerFlag"))
        self.assertLess(float(saved[0, 0, 0]), 0)
        np.testing.assert_allclose(saved[0, 1, :3], 0, atol=1e-6)
        np.testing.assert_allclose(saved[0, 2, :3], .18, atol=2e-6)
        self.assertGreater(float(saved[0, 4, 0]), 460)
        cfg = ocio.Config.CreateFromFile(self.studio["config"])
        direct = cfg.getProcessor("ARRI LogC4", "ACEScg").getDefaultCPUProcessor()
        direct.applyRGB(original)
        np.testing.assert_allclose(saved[:, :, :3], original, rtol=2e-6)
        np.testing.assert_array_equal(saved[:, :, 3], 1.)
        np.testing.assert_array_equal(saved[:, :, 4], self.mask)

    def test_selects_second_exr_part_and_preserves_signed_float_samples(self):
        source = str(self.root / "stereo.exr")
        specs = []
        for name in ("left", "right"):
            part = oiio.ImageSpec(6, 4, 3, oiio.FLOAT)
            part.attribute("oiio:subimagename", name)
            specs.append(part)
        desired = np.stack([self.mask * 8, self.mask - 1, self.mask], axis=2)
        out = oiio.ImageOutput.create(source)
        self.assertTrue(out.open(source, specs))
        self.assertTrue(out.write_image(np.zeros_like(desired)))
        self.assertTrue(out.open(source, specs[1], "AppendSubimage"))
        self.assertTrue(out.write_image(desired))
        self.assertTrue(out.close())
        result = grade.write_frame(self.path, {"eye": self.mask}, source=source,
                                   subimage=1, precision="float")
        self.assertEqual(result["source"]["part"], "right")
        _, pixels = self.read(self.path)
        np.testing.assert_array_equal(pixels[:, :, :3], desired)
        np.testing.assert_array_equal(pixels[:, :, 3], 1)
        with self.assertRaisesRegex(ValueError, "subimage"):
            grade.read_source(source, subimage=2)

    def test_associated_alpha_transforms_straight_rgb_then_reassociates(self):
        source = np.empty((4, 6, 4), np.float32)
        source[:] = [.2, .15, .12, .5]
        source[0, 0] = 0
        source[0, 1] = [.4, .3, .24, 0]
        path = self.write("plate.exr", source)
        result = grade.write_frame(self.path, {"test": self.mask}, source=path,
                                   channels=["B", "G", "R", "A"], **self.studio)
        self.assertTrue(result["transform"]["associated"])
        _, image = self.read(self.path)
        cpu = ocio.Config.CreateFromFile(self.studio["config"]).getProcessor(
            "ARRI LogC4", "ACEScg").getDefaultCPUProcessor()
        expected = np.array(cpu.applyRGB([.24, .3, .4]))
        np.testing.assert_allclose(image[3, 3, :3], expected*.5, atol=1e-6)
        np.testing.assert_allclose(image[0, 1, :3], expected, atol=1e-6)
        np.testing.assert_array_equal(image[0, 0, :3], 0)
        np.testing.assert_array_equal(image[:, :, 3], source[:, :, 3])
        np.testing.assert_array_equal(image[:, :, 4], self.mask)

    def test_external_read_only_plate_reuses_decode_without_changing_cached_data(self):
        source = np.full((2, 4, 4), .5, np.float32)
        path = self.write("original.exr", source, xy=(-3, -1), full=(-4, -2, 6, 4))
        with tempfile.TemporaryDirectory() as external:
            asset = path.replace(Path(external).resolve() / "asset.exr")
            with self.assertRaisesRegex(ValueError, "root"):
                grade.read_source(asset)
            with patch.dict(os.environ, ROTOISFUN_GRADE_MEDIA=json.dumps([str(asset.parent)])):
                decoded = grade.read_source(asset)
                with self.assertRaisesRegex(ValueError, "root"):
                    grade.write_frame(asset.with_name("out.exr"), {"hero": self.mask}, source=decoded)
            # Reuse the tuple after the source has gone offline.
        info = grade.write_frame(self.path, {"hero": self.mask}, source=decoded, **self.studio)
        np.testing.assert_array_equal(decoded[0], source)
        self.assertEqual(info["origin"], [-4, -2])
        self.assertEqual(info["pixel_aspect"], 1.25)
        self.assertEqual(info["source"]["data_window"], [-3, -1, 4, 2])
        dest = self.root / "pass-through.exr"
        grade.write_frame(dest, {"hero": self.mask}, source=decoded, precision="float")
        spec, saved = self.read(dest)
        self.assertIsNone(spec.getattribute("ocio:colorspace"))
        np.testing.assert_array_equal(saved[1:3, 1:5, :4], source)
        np.testing.assert_array_equal(saved[:, :, 4], self.mask)
        with self.assertRaisesRegex(ValueError, "display window"):
            grade.write_frame(self.root / "bad.exr", {"hero": self.mask[:2]}, source=decoded)

    def test_rejects_bad_geometry_ranges_deep_and_lossy_outputs(self):
        rgba = np.ones((4, 6, 4), np.float32)
        deep = self.write("deep.exr", rgba, deep=True)
        for opts, msg in [
            (dict(source=deep), "deep"), (dict(source=rgba[:2]), "dimensions"),
            (dict(source=rgba*np.inf), "Non-finite"), (dict(source=rgba*70000), "half range"),
            (dict(source=rgba, target_space="ACEScg"), "input_space"),
            (dict(source=rgba, input_space="Raw", target_space="ACEScg"), "non-data"),
            (dict(pixel_aspect=0.), "aspect"), (dict(compression="dwaa"), "lossless"),
            (dict(packs=[(self.root / "missing.exr", ["other"])]), "pack"),
        ]:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                grade.write_frame(self.path, {"hero": self.mask}, **opts)
            self.assertFalse(self.path.exists())
        for plane in [self.mask+1, self.mask-1, self.mask*np.nan, self.mask[:, :, None]]:
            with self.assertRaises(ValueError):
                grade.write_frame(self.path, {"invalid": plane})

    def test_no_overwrites_or_partial_packs(self):
        pack = self.root / "pack.exr"
        with self.assertRaises(FileExistsError):
            grade.write_frame(self.path, {"hero": self.mask},
                              packs=[(pack, ["hero"]), (pack, ["hero"])])
        self.assertFalse(pack.exists())
        self.assertFalse(self.path.exists())
        pack.write_bytes(b"untouched")
        with self.assertRaises(ValueError):
            grade.write_frame(self.path, {"hero": self.mask}, packs=[(pack, ["hero"])])
        self.assertEqual(pack.read_bytes(), b"untouched")
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "root"):
            grade.write_frame(self.root.parent / "outside.exr", {"hero": self.mask})


if __name__ == "__main__":
    unittest.main()
