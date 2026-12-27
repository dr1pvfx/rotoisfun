"""Check real image round trips, channel selection and geometry validation."""

from contextlib import closing
from pathlib import Path
import tempfile
import unittest

import numpy as np
import OpenImageIO as oiio

from smart_vectors.exr import Geometry, inspect_image, read_planes, write_vectors


class ImageIOTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write_source(self, filename, pixels, names, origin=(0, 0), full=None, aspect=1.0):
        path = self.root / filename
        height, width, count = pixels.shape
        kind = oiio.UINT8 if pixels.dtype == np.uint8 else oiio.FLOAT
        spec = oiio.ImageSpec(width, height, count, kind)
        spec.channelnames = list(names)
        spec.x, spec.y = origin
        spec.full_x, spec.full_y, spec.full_width, spec.full_height = full or (*origin, width, height)
        spec.attribute("PixelAspectRatio", aspect)
        if kind == oiio.UINT8:
            spec.attribute("oiio:UnassociatedAlpha", 1)
            spec.attribute("oiio:ColorSpace", "sRGB")
        writer = oiio.ImageOutput.create(str(path))
        self.assertTrue(writer.open(str(path), spec), writer.geterror())
        self.assertTrue(writer.write_image(pixels), writer.geterror())
        self.assertTrue(writer.close(), writer.geterror())
        return path

    def test_geometry_compatibility(self):
        geometry = Geometry(7, 5, -12, 4, 1.123456)
        self.assertTrue(geometry.compatible(Geometry(7, 5, -12, 4, float(np.float32(1.123456)))))
        for other in (Geometry(5, 7, -12, 4, 1.123456), Geometry(7, 5, -11, 4, 1.123456),
                      Geometry(7, 5, -12, 3, 1.123456), Geometry(7, 5, -12, 4, 1.125)):
            self.assertFalse(geometry.compatible(other))
        for args in ((0, 4), (3, -1), (2, 4, 0.1), (3, 5, 0, 0, 0), (3, 5, 0, 0, float("nan"))):
            with self.assertRaises(ValueError):
                Geometry(*args)

    def test_stream_float_exr_channel_identity_and_orientation(self):
        geometry = Geometry(5, 137, -17, 8, 1.234567)
        names = ("smartvector_f02_v01.p_v", "B", "A", "R", "smartvector_f01_v01.n_u", "G",
                 "smartvector_f01_v01.n_v")
        count = len(names)
        pixels = np.arange(geometry.height * geometry.width * count, dtype=np.float32)
        pixels = pixels.reshape(geometry.height, geometry.width, count)[:, ::-1, :] * np.float32(-0.12345678)
        pixels[0, 0, :] = [1e-10, 102318.123, 0, 1.2345678, -99999.34, -0.0, -1e-12]
        path = self.root / "vectors.exr"
        expected = pixels.copy()

        def strips():
            # Reuse a strip buffer to ensure verification retained only its digest.
            buffer = np.empty((21, geometry.width, count), dtype=np.float32)
            for start in range(0, geometry.height, len(buffer)):
                source = pixels[start:start + len(buffer)]
                buffer[:len(source)] = source
                yield buffer[:len(source)]
            buffer[:] = 0

        write_vectors(path, geometry, names, strips())
        actual, available = inspect_image(path)
        self.assertTrue(actual.compatible(geometry))
        self.assertCountEqual(available, names)
        self.assertNotEqual(available, names)
        with closing(oiio.ImageInput.open(str(path))) as reader:
            spec = reader.spec()
            self.assertEqual(spec.get_string_attribute("compression"), "zip")
            self.assertTrue(all(spec.channelformat(i) == oiio.FLOAT for i in range(count)))
            self.assertEqual((spec.x, spec.y, spec.full_x, spec.full_y), (-17, 8, -17, 8))
        loaded = read_planes(path, names, geometry)
        self.assertEqual(loaded.shape, expected.shape)
        self.assertEqual(loaded.dtype, np.float32)
        np.testing.assert_array_equal(loaded.view(np.uint32), expected.view(np.uint32))
        single = read_planes(path, (names[4],), geometry)
        self.assertEqual(single.shape, (geometry.height, geometry.width, 1))
        np.testing.assert_array_equal(single[:, :, 0], expected[:, :, 4])

    def test_read_only_requested_finite_planes(self):
        names = ("R", "G", "B", "A", "vectors.u", "vectors.v", "other.bad")
        data = np.arange(2 * 3 * len(names), dtype=np.float32).reshape(2, 3, len(names))
        data[:, :, -1] = np.nan
        path = self.write_source("many.exr", data, names)
        geometry, available = inspect_image(path)
        self.assertEqual(geometry, Geometry(3, 2))
        self.assertCountEqual(available, names)
        np.testing.assert_array_equal(read_planes(path, ("vectors.v", "G", "R"), geometry),
                                      data[:, :, [5, 1, 0]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            read_planes(path, ("other.bad",), geometry)
        for request in (("missing",), ("R", "R"), (), "R", None):
            with self.subTest(request=request), self.assertRaises(ValueError):
                read_planes(path, request, geometry)
        for mismatch in (Geometry(2, 3), Geometry(3, 2, 1), Geometry(3, 2, aspect=1.1)):
            with self.assertRaisesRegex(ValueError, "geometry mismatch"):
                read_planes(path, ("R",), mismatch)

    def test_png_rgb_is_unassociated_and_not_color_transformed(self):
        data = np.array([[[255, 127, 33, 0], [12, 44, 77, 64]]], dtype=np.uint8)
        path = self.write_source("raw.png", data, "RGBA")
        geometry, names = inspect_image(path)
        self.assertEqual(geometry, Geometry(2, 1))
        self.assertEqual(names, tuple("RGBA"))
        np.testing.assert_allclose(read_planes(path, names, geometry), data / 255, rtol=1e-7, atol=1e-8)

    def test_reject_cropped_overscan_and_multipart(self):
        data = np.ones((3, 5, 3), dtype=np.float32)
        for filename, origin, full in (("crop.exr", (1, 2), (0, 0, 5, 6)),
                                       ("overscan.exr", (-2, -1), (0, 0, 3, 2))):
            path = self.write_source(filename, data, "RGB", origin, full)
            with self.assertRaisesRegex(ValueError, "Cropped or overscan"):
                inspect_image(path)
            with self.assertRaisesRegex(ValueError, "Cropped or overscan"):
                read_planes(path, ("R",), Geometry(5, 3, *origin))

        path = str(self.root / "multi.exr")
        specs = [oiio.ImageSpec(5, 3, 3, oiio.FLOAT) for _ in range(2)]
        for i, spec in enumerate(specs):
            spec.attribute("oiio:subimagename", f"part{i}")
        writer = oiio.ImageOutput.create(path)
        self.assertTrue(writer.open(path, specs), writer.geterror())
        self.assertTrue(writer.write_image(data), writer.geterror())
        self.assertTrue(writer.open(path, specs[1], "AppendSubimage"), writer.geterror())
        self.assertTrue(writer.write_image(data), writer.geterror())
        self.assertTrue(writer.close(), writer.geterror())
        with self.assertRaisesRegex(ValueError, "Multipart"):
            inspect_image(path)

    def test_reject_malformed_strips(self):
        geometry = Geometry(3, 2)
        pixels = np.zeros((2, 3, 4), np.float32)
        malformed = ([], [pixels[:1]], [pixels, pixels], [pixels[:0]], [pixels[:, :1]],
                     [pixels.astype(np.float64)], [pixels.astype(np.float16)], [pixels[:, :, 0]],
                     [np.full_like(pixels, np.inf)], [np.full_like(pixels, np.nan)])
        for i, strips in enumerate(malformed):
            with self.subTest(case=i), self.assertRaises(ValueError):
                write_vectors(self.root / f"bad{i}.exr", geometry, list("RGBA"), iter(strips))
        for names in ((), ("R", "R"), ("R", ""), ("R", "\0"), "RGBA"):
            with self.subTest(names=names), self.assertRaises(ValueError):
                write_vectors(self.root / "bad-names.exr", geometry, names, [pixels])


if __name__ == "__main__":
    unittest.main()
