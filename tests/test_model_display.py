"""Numerical checks for the model-only, display-referred Rec.709 route."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
from pathlib import Path
import unittest

AVAILABLE = all(find_spec(p) for p in ("PyOpenColorIO", "numpy"))
if AVAILABLE:
    import numpy as np
    spec = spec_from_file_location("model_display", Path(__file__).resolve().parents[1]
                                   / "helpers/model_display.py")
    display = module_from_spec(spec)
    spec.loader.exec_module(display)


def neutral(values):
    return np.repeat(np.array(values, np.float32)[None, :, None], 3, axis=2)


def pq(nits):
    # ST 2084 inverse EOTF. Use an independent calculation rather than
    # encoding a reference patch through the processor under test.
    t = (np.array(nits, dtype=np.float64) / 10000.) ** (2610 / 16384)
    return ((3424/4096 + 2413/128*t) / (1 + 2392/128*t)) ** (2523/32)


@unittest.skipUnless(AVAILABLE, "needs OpenColorIO and NumPy")
class ModelDisplay(unittest.TestCase):
    def convert(self, kind, pixels):
        processor, info = display.processor(kind)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["display"], "Rec.1886 Rec.709 - Display")
        self.assertEqual(info["target_peak_nits"], 100)
        self.assertTrue(info["processor_cache_id"])
        proxy = pixels.copy()
        if processor:
            processor.applyRGB(proxy)
        self.assertTrue(np.all(np.isfinite(proxy)))
        self.assertGreaterEqual(proxy.min(), 0.)
        self.assertLessEqual(proxy.max(), 1.)
        return proxy

    def test_existing_rec709_is_an_exact_noop(self):
        image = np.random.default_rng(42).random((17, 91, 3), dtype=np.float32)
        self.assertIsNone(display.processor("rec709")[0])
        np.testing.assert_array_equal(self.convert("rec709", image), image)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            display.processor("ACEScg")

    def test_sdr_display_conversion_without_a_scene_view(self):
        x = neutral([0., .012, .04045, .18, .5, .99, 1.])
        x[0, 3, :] = (.02, .25, .6)
        decoded = np.where(x < .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
        np.testing.assert_allclose(self.convert("srgb", x), decoded ** (1./2.4), atol=3e-5)
        np.testing.assert_allclose(self.convert("g22", x), x ** (2.2/2.4), atol=3e-5)
        # A true display transform keeps endpoints and does not filmically
        # compress white or send primary colors through a second ACES ODT.
        primaries = np.eye(3, dtype=np.float32)[None]
        np.testing.assert_allclose(self.convert("srgb", primaries), primaries, atol=3e-5)

    def test_hdr_diffuse_white_matches_across_transfer_functions(self):
        # HLG at 75% is about 203 nits on the reference 1000 nit display.
        hlg = self.convert("hlg2020", neutral([0., .5, .75, 1.]))
        expected = self.convert("pq2020", neutral(pq([0., 1000 * (1/12)**1.2, 203., 1000.])))
        np.testing.assert_allclose(hlg, expected, atol=.0002)
        np.testing.assert_allclose(hlg[0, 2], .7 ** (1/2.4), atol=.0002)
        self.assertEqual(hlg[0, 0].max(), 0.)

    def test_hdr_highlights_stay_distinct_even_after_quantization(self):
        rgb = neutral(pq([0., 1., 18., 80., 100., 203., 400., 1000., 4000., 10000.]))
        proxy = self.convert("pq2020", rgb)
        np.testing.assert_allclose(proxy[0, 2], (18./203.)**(1/2.4), atol=3e-5)
        np.testing.assert_allclose(proxy[:, :, 0], proxy[:, :, 2], atol=3e-5)
        self.assertTrue(np.all(np.diff(np.rint(proxy[0, :, 0] * 255)) > 0))

    def test_wide_gamut_compression_preserves_linear_display_luminance(self):
        primary = np.eye(3, dtype=np.float32)[None]
        for kind, source_y in (("sdr2020", [.26270, .67800, .05930]),
                               ("displayp3", [.22897, .69174, .07929])):
            with self.subTest(kind=kind):
                rgb = self.convert(kind, primary)
                target_y = rgb[0] ** 2.4 @ [.212639, .715169, .072192]
                np.testing.assert_allclose(target_y, source_y, atol=.0001)
                np.testing.assert_array_equal(rgb[0].argmax(axis=1), [0, 1, 2])
        greys = neutral([0., .05, .18, .6, .9, 1.])
        np.testing.assert_allclose(self.convert("sdr2020", greys), greys, atol=3e-5)
        np.testing.assert_allclose(self.convert("displayp3", greys), self.convert("srgb", greys),
                                   atol=3e-5)

    def test_no_brightness_pumping_or_strip_seams(self):
        # One picture crosses a strip boundary. Surrounding content changes,
        # but the same pixel must be mapped identically across frames and strips.
        for kind in ("pq2020", "hlg2020", "sdr2020", "displayp3"):
            cpu, _ = display.processor(kind)
            image = np.zeros((2, 65536, 3), dtype=np.float32)
            image[1] = 1.
            image[:, :33] = (.57, .41, .32)
            cpu.applyRGB(image)
            np.testing.assert_allclose(image[0, :33], image[1, :33], atol=1e-6)
            patch = np.full((1, 33, 3), (.57, .41, .32), dtype=np.float32)
            cpu.applyRGB(patch)
            np.testing.assert_allclose(image[0, :33], patch[0], atol=1e-6)
            with self.assertRaisesRegex(ValueError, "RGB"):
                cpu.applyRGB(np.zeros((2, 9, 4), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
