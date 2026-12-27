"""Focused tests for the pinned external LAformer models."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plate_deblur.assets import ARCH, verify
from plate_deblur.laformer import load


class LAformerTest(unittest.TestCase):
    def test_rejects_modified_architecture_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "untrusted.py"
            source.write_text("raise AssertionError('must never execute')\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load(source, Path(directory) / "missing.pth", "cpu")

    @unittest.skipUnless(os.getenv("ROTOISFUN_DEBLUR_MODELS"), "set ROTOISFUN_DEBLUR_MODELS")
    def test_real_weights_restore_odd_and_tiny_rgb_images(self):
        root = Path(os.environ["ROTOISFUN_DEBLUR_MODELS"])
        rng = np.random.default_rng(42)
        for name in ("dpdd_single", "gopro"):
            with self.subTest(checkpoint=name):
                weights = root / f"{name}.pth"
                verify(weights, weights.name)

                restore = load(root / ARCH, weights, "cpu")
                for shape in ((17, 19, 3), (1, 5, 3)):
                    image = rng.random(shape, dtype=np.float32)
                    result = restore(image)
                    self.assertEqual(result.shape, image.shape)
                    self.assertEqual(result.dtype, np.float32)
                    self.assertTrue(np.isfinite(result).all())
                    self.assertGreaterEqual(result.min(), 0)
                    self.assertLessEqual(result.max(), 1)
                    self.assertFalse(np.allclose(image, result))


if __name__ == "__main__":
    unittest.main()
