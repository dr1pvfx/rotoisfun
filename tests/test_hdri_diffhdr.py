"""Test the upstream DiffHDR_Pano file interface without weights or a GPU."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

READY = all(find_spec(name) for name in ("numpy", "cv2", "OpenImageIO", "PyOpenColorIO"))
if READY:
    import cv2 as cv
    import numpy as np
    import OpenImageIO as oiio
    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]):
        import hdri
        import hdri_diffhdr as adapter


# Stand in for infer_hdri.py. Simulate 1 EV of global drift and a recovered light.
STUB = '''
import argparse, os
from pathlib import Path
import cv2 as cv
import numpy as np
import OpenImageIO as oiio

parser = argparse.ArgumentParser()
for name in ("input_path", "output_dir", "lora_path", "seed", "num_inference_steps"):
    parser.add_argument("--" + name, required=True)
args = parser.parse_args()
assert args.seed == "42" and args.num_inference_steps == "50"
assert os.getenv("HF_HUB_OFFLINE") == "1"
assert Path(args.lora_path) == Path(os.environ["MODEL_BASE"]) / "DiffHDR_Pano.safetensors"
folder = Path(args.output_dir)
folder.mkdir()
image = cv.imread(args.input_path)
assert tuple(image[120, 120]) == (160, 128, 112)
assert cv.imwrite(str(folder / "input_ldr.png"), image)
mask = image[:, :, 0] > 245
assert cv.imwrite(str(folder / "mask.png"), np.repeat((mask * 255).astype("uint8")[:, :, None], 3, 2))
rgb = ((image[:, :, ::-1].astype("f") / 255 + .055) / 1.055)**2.4 * 2
rgb[mask] = [32, 16, 8]
exr = str(folder / "predicted.exr")
out = oiio.ImageOutput.create(exr)
assert out.open(exr, oiio.ImageSpec(2048, 1024, 3, oiio.FLOAT))
assert out.write_image(rgb) and out.close()
'''


@unittest.skipUnless(READY, "needs NumPy, OpenCV, OpenImageIO and OpenColorIO")
class DiffHdr(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        image = np.full((1024, 2048, 3), [160, 128, 112], np.uint8)
        image[500:524, 0:32] = 255
        src = self.root / "source.png"
        self.assertTrue(cv.imwrite(str(src), image))
        self.base = dict(source=str(src), input_space="srgb", projection="latlong")

    def render(self, name, **options):
        dest = self.root / name
        dest.mkdir()
        return hdri.run(dict(self.base, stage=str(dest), **options), lambda _: None)

    def test_selective_merge_and_import(self):
        root = self.root / "DiffHDR checkout"
        models = root / "models"
        wan = models / "Wan-AI" / "Wan2.1-VACE-14B"
        (wan / "google" / "umt5-xxl").mkdir(parents=True)
        for name in ["Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
                     *(f"diffusion_pytorch_model-{n}.safetensors" for n in range(7))]:
            (wan / name).touch()
        (models / "DiffHDR_Pano.safetensors").touch()
        (root / "infer_hdri.py").write_text(STUB)
        with patch.dict(os.environ, ROTOISFUN_DIFFHDR=str(root),
                        ROTOISFUN_DIFFHDR_PYTHON=sys.executable):
            report = self.render("direct", sdr_expansion="diffhdr")
        self.assertAlmostEqual(report["diffhdr_gain"], .5, delta=.0001)
        self.assertAlmostEqual(report["rgb_max"], 16, delta=.005)
        self.assertGreater(report["expansion_coverage"], 0)
        folder = self.root / "direct" / "diffhdr"
        self.render("returned", diffhdr_result=str(folder))
        self.render("prep", sdr_expansion="prepare")
        changed = cv.imread(str(self.root / "direct" / "expansion.png"), 0) > 0
        self.assertEqual(changed.sum(), 24 * 32)
        direct, imported, plain = [adapter._read(self.root / f / "environment.exr", True)
                                   for f in ("direct", "returned", "prep")]
        np.testing.assert_array_equal(imported, direct)
        np.testing.assert_array_equal(direct[~changed], plain[~changed])
        np.testing.assert_allclose(direct[510, 5], [16, 8, 4], atol=.005)
        with self.assertRaisesRegex(ValueError, "different panorama"):
            self.render("wrong", diffhdr_result=str(folder), yaw=90)
        with self.assertRaisesRegex(ValueError, "non-highlights"):
            cv.imwrite(str(folder / "mask.png"), np.full(direct.shape, 255, np.uint8))
            self.render("bad", diffhdr_result=str(folder))

    def test_mask_and_exposure_guardrails(self):
        rgb = np.ones((16, 32, 3), "f")
        predicted = rgb * 128
        observed = np.ones(rgb.shape[:2], bool)
        observed[1] = False
        mask = np.ones_like(observed)
        solid = np.ones((16, 1))
        with self.assertRaisesRegex(ValueError, "midtones"):
            adapter._merge(rgb, predicted, mask, observed, solid)
        mask[6:10] = False
        rgb[6:10] = predicted[6:10] = .25
        predicted[0] = .5
        changed, _ = adapter._merge(rgb, predicted, mask, observed, solid)
        np.testing.assert_array_equal(changed[:2], False)
        np.testing.assert_array_equal(rgb[:2], 1)
        np.testing.assert_array_equal(rgb[2], 128)

    def test_preflight_guards(self):
        for req, sdr, width, reason in [
            ({}, False, 2048, "unbracketed SDR"), (dict(exposures=[0]), True, 2048, "unbracketed"),
            (dict(highlight_stops=2), True, 2048, "manual"), ({}, True, 1024, "2048"),
            (dict(diffhdr_result="unused"), True, 2048, "result"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                adapter.preflight(dict(req, sdr_expansion="prepare"), sdr, width)
        with patch.dict(os.environ, ROTOISFUN_DIFFHDR=""):
            with self.assertRaisesRegex(ValueError, "ROTOISFUN_DIFFHDR"):
                adapter.preflight(dict(sdr_expansion="diffhdr"), True, 2048)
        self.assertEqual(adapter.preflight({}, True, 2048), "off")


if __name__ == "__main__":
    unittest.main()
