"""Check the clean plate itself. Exact add-back alone can conceal a clipped clean."""

from contextlib import closing
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = all(find_spec(p) for p in ("numpy", "cv2", "OpenImageIO", "PyOpenColorIO"))
HELPERS = str(Path(__file__).resolve().parents[1] / "helpers")
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio
    with patch.object(sys, "path", [HELPERS, *sys.path]):
        import plate_prep as pp


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO, OpenCV and NumPy")
class PlateRange(unittest.TestCase):
    def write(self, path, pixels, space):
        kind = oiio.HALF if pixels.dtype == np.float16 else oiio.FLOAT
        spec = oiio.ImageSpec(*pixels.shape[1::-1], 3, kind)
        spec.attribute("ocio:colorspace", space)
        out = oiio.ImageOutput.create(str(path))
        self.assertTrue(out.open(str(path), spec) and out.write_image(pixels) and out.close())

    def read(self, pattern, n):
        # Read directly so a clamp shared by the worker's reader and writer
        # cannot accidentally make both sides of the comparison agree.
        with closing(oiio.ImageInput.open(pattern.replace("####", f"{n:04d}"))) as image:
            s = image.spec()
            self.assertEqual(list(s.channelnames), list("RGB"))
            self.assertTrue(all(s.channelformat(i) == oiio.FLOAT for i in range(3)))
            return image.read_image(oiio.FLOAT)

    def exercise(self, root, method, domain, dtype):
        rng = np.random.default_rng(59)
        space = "ACEScg" if domain == "linear" else "Rec.709"
        levels = np.array([-.125, 1.01, 2., 16., 1000., -8.], np.float32)
        # Each channel gets different plateaus. Lower rows carry real
        # super-white weaving detail, not just isolated bright pixels.
        stripes = np.repeat(levels, 24)
        ref = np.tile(np.stack([np.roll(stripes, i*24) for i in range(3)], axis=-1), (96, 1, 1))
        ref[64:] = 2. + .25 * np.sin(np.arange(ref.shape[1]) * np.pi/3)[:, None]
        sigma = .0015
        sources = {}
        for n in (1, 2, 3):
            noisy = ref + np.clip(rng.normal(0, sigma, ref.shape), -3*sigma, 3*sigma)
            sources[n] = noisy.astype(dtype)
            self.write(root / f"p.{n:04d}.exr", sources[n], space)
            if method == "paired":
                self.write(root / f"off.{n:04d}.exr", ref.astype(dtype), space)

        args = dict(first=1, last=3, dry_run=False, strength=1.)
        req = dict(args, action="denoise", method=method, domain=domain, input_space=space,
                   source="p.####.exr", output=str(root / "prep"), device="cpu", cuts=[],
                   radius=1, steps=3 if method == "neural" else 300)
        if method == "paired":
            req["clean_source"] = "off.####.exr"
        else:
            req["sigma"] = sigma
        prep = pp.run(req, lambda data: None)["sequences"]
        for n, src in sources.items():
            clean = self.read(prep["clean"], n)
            self.assertTrue(np.isfinite(clean).all())
            self.assertTrue((clean[:64][src[:64] > 1.] > 1.).all())
            self.assertTrue((clean[:64][src[:64] < 0.] < 0.).all())
            self.assertTrue((np.ptp(clean[72:], axis=1) > .4).all())
            if method == "paired":
                np.testing.assert_array_equal(clean, ref.astype(dtype).astype(np.float32))
            else:
                # Bound every estimated correction by three sigma plus rounding,
                # including the negative and high exposure bands.
                np.testing.assert_allclose(clean, src.astype(np.float32), rtol=0, atol=3*sigma + .0001)
                # The denoiser actually ran on the 1.01 and negative patches.
                for band in (slice(6, 18), slice(30, 42)):
                    region = np.s_[10:50, band, 0]
                    self.assertLess(clean[region].std(), src[region].astype(np.float32).std())

        result = pp.run(dict(args, action="regrain", source=prep["clean"],
                             residual=prep["residual"], output=str(root / "check")), lambda data: None)
        for n, src in sources.items():
            restored = self.read(result["sequences"]["regrain"], n)
            np.testing.assert_array_equal(restored, src.astype(np.float32))

    def cases(self, method):
        for domain in ("linear", "graded"):
            for dtype in (np.float16, np.float32):
                with self.subTest(method=method, domain=domain, dtype=dtype), tempfile.TemporaryDirectory() as d:
                    with patch.dict(os.environ, ROTOISFUN_ROOT=d, ROTOISFUN_GRADE_MEDIA="[]"), \
                            patch.object(sys, "path", [HELPERS, *sys.path]):
                        self.exercise(Path(d).resolve(), method, domain, dtype)

    def test_signed_hdr_clean_and_regrain(self):
        for method in ("spatial", "temporal", "paired"):
            self.cases(method)

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_signed_hdr_neural_clean_and_regrain(self):
        self.cases("neural")


if __name__ == "__main__":
    unittest.main()
