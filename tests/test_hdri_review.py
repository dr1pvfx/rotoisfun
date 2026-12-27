"""Verify the material probes against analytic environment lighting."""

from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

READY = all(find_spec(name) for name in ("numpy", "cv2"))
if READY:
    import cv2 as cv
    import numpy as np
    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]):
        from hdri_review import _prefilter, write_review


@unittest.skipUnless(READY, "needs NumPy and OpenCV")
class Review(unittest.TestCase):
    def render(self, rgb, ev=0):
        with tempfile.TemporaryDirectory() as work:
            stage = Path(work)
            write_review(stage, rgb, ev)
            png = cv.imread(str(stage / "lighting.png"))
            self.assertEqual(png.shape, (600, 1200, 3))
            return png[:, :, ::-1]

    def test_constant_environment_exposure_and_sign(self):
        rgb = np.full((64, 128, 3), [-1, 1, 16], 'f')
        image = self.render(rgb, -1.)
        # Linear radiances after exposure are [0, .5, 8] times each reflectance.
        np.testing.assert_array_equal(image[300, [200, 600, 1000]],
                                      [[0, 81, 202], [0, 124, 231], [0, 156, 242]])
        np.testing.assert_array_equal(image[0, 0], [21, 22, 26])
        np.testing.assert_array_equal(rgb[0, 0], [-1, 1, 16])

    def test_coordinates_and_lobe_response(self):
        # Encode x-right, y-down, z-forward as RGB. A normalized cosine^p
        # convolution scales the linear directional term by (p+1)/(p+2).
        lat, lon = np.mgrid[-127.5:128., -255.5:256.] * (np.pi / 256)
        direction = np.dstack((np.cos(lat)*np.sin(lon), np.sin(lat), np.cos(lat)*np.cos(lon)))
        image = self.render((1 + direction).astype('f'))
        for dx, dy in ((0, 0), (124, 0), (0, -124)):
            x, y = (dx + .5)/176, (dy + .5)/176
            z = np.sqrt(1 - x*x - y*y)
            n = np.array([x, y, -z])
            r = np.array([0, 0, 1]) + 2*z*n
            light = np.array([.18 * (1 + n*2/3),
                              (.5 + .5*(1-z)**5) * (1 + r*65/66), 1 + r])
            encoded = image[300+dy, np.array([200, 600, 1000])+dx] / 255.
            mapped = np.where(encoded < .04045, encoded/12.92, ((encoded+.055)/1.055)**2.4)
            np.testing.assert_allclose(mapped / (1 - mapped), light, atol=.024)

    def test_small_light_energy_at_equator_and_pole(self):
        h = 512
        for row in (0, h//2):
            rgb = np.zeros((h, 2*h, 3), 'f')
            rgb[row, 0, 0] = 100000
            diffuse, gloss = _prefilter(rgb)
            # Solid angle of one texel from its exact latitude boundaries.
            omega = np.pi/h * (np.cos(np.pi*row/h) - np.cos(np.pi*(row+1)/h))
            expected = 100000 * omega / np.pi
            np.testing.assert_allclose(diffuse.max(), expected, rtol=.002)
            np.testing.assert_allclose(gloss.max(), expected * 65/2, rtol=.015)
            self.assertEqual(diffuse[:, :, 1:].max(), 0)


if __name__ == "__main__":
    unittest.main()
