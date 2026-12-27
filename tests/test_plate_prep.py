"""Numerical, motion, tagging and failure semantics for native float plate prep."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import sys

AVAILABLE = all(find_spec(p) for p in ("numpy", "cv2", "OpenImageIO", "PyOpenColorIO"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
    import plate_filter as pf
    import plate_prep as pp
    sys.path.pop(0)


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO, OpenCV and NumPy")
class PlatePrep(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = patch.dict(os.environ, ROTOISFUN_ROOT=str(self.root), ROTOISFUN_GRADE_MEDIA="[]")
        env.start()
        self.addCleanup(env.stop)
        self.req = dict(action="denoise", method="temporal", domain="linear", input_space="ACEScg",
                        source="p.####.exr", first=1, last=3, dry_run=False, output=str(self.root / "prep"),
                        device="cpu", strength=.75, radius=2, cuts=[], steps=300, sigma=.01)
        self.rng = np.random.default_rng(42)
        self.src = self.rng.normal(.18, .01, (64, 80, 3)).astype(np.float32)

    def put(self, n, pixels, space="ACEScg", x=1, stem="p", half=False):
        path = self.root / f"{stem}.{n:04d}.exr"
        s = oiio.ImageSpec(*pixels.shape[1::-1], pixels.shape[2], oiio.HALF if half else oiio.FLOAT)
        s.x = x
        s.attribute("framesPerSecond", "rational", (24000, 1001))
        s.attribute("smpte:TimeCode", "timecode", (123, 456))
        s.attribute("ocio:colorspace", space)
        s.attribute("chromaticities", "float[8]", (.713, .293, .165, .830, .128, .044, .32168, .33767))
        out = oiio.ImageOutput.create(str(path))
        self.assertTrue(out.open(str(path), s) and out.write_image(pixels) and out.close())
        return path

    def job(self, **kw):
        return pp.run(dict(self.req, **kw), lambda data: None)

    def test_signed_cancellation_and_changed_comp(self):
        src = self.src
        src[:2] = [-2**-24, 2**-24, 65504.]
        clean = self.rng.normal(.2, 5, src.shape).astype(np.float32)
        clean[:2] = [65504., -65504., -.2]
        grain = pp.split(src, clean)
        self.assertFalse(np.array_equal(clean + grain[..., :3], src))
        np.testing.assert_array_equal(pp.add(clean, grain), src)
        comp = np.full_like(src, .11)
        mask = self.rng.random(src.shape[:2] + (1,), dtype=np.float32)
        expected = comp + .5 * mask * (src.astype(np.float64) - clean)
        np.testing.assert_array_equal(pp.add(comp, grain, .5, mask), expected.astype(np.float32))

    def test_every_finite_half_value_through_disk_and_addback(self):
        # Exercise all 63,488 finite binary16 encodings, including subnormals,
        # with different exponent gaps and signs in every RGB channel.
        codes = np.arange(65536, dtype=np.uint16).view(np.float16)
        finite = codes[np.isfinite(codes)].reshape(248, 256)
        src = np.dstack((finite, finite[::-1], -finite))
        ref = np.roll(src, 117, axis=0)
        self.put(1, src, half=True)
        self.put(1, ref, stem="off", half=True)
        job = self.job(method="paired", last=1, strength=1, sigma=None, clean_source="off.####.exr")
        self.assertTrue(job["exact_addback"])
        clean = self.root / "prep/clean/clean.0001.exr"
        np.testing.assert_array_equal(pp.read(clean, "source", 1)[0], ref.astype(np.float32))
        pp.run(dict(action="regrain", first=1, last=1, dry_run=False, strength=1,
                    source=str(clean), residual="prep/residual/residual.####.exr",
                    output=str(self.root / "roundtrip")), lambda data: None)
        out = self.root / "roundtrip/regrain/regrain.0001.exr"
        np.testing.assert_array_equal(pp.read(out, "source", 1)[0], src.astype(np.float32))

    def test_single_pair_metadata_readback_and_pair_mismatch(self):
        self.put(1, self.src)
        raw = self.put(1, self.src, stem="off")
        self.job(method="paired", last=1, strength=1, sigma=None, clean_source=raw.name)
        self.job(method="spatial", last=1, output=str(self.root / "other"))
        src = self.root / "prep/clean/clean.0001.exr"
        clean, meta, attrs = pp.read(src, "source", 1)
        np.testing.assert_array_equal(clean, self.src)
        self.assertEqual(meta["types"], ["float"] * 3)
        self.assertEqual(meta["compression"], "zip")
        self.assertEqual(attrs["framesPerSecond"][1], (24000, 1001))
        self.assertEqual(attrs["smpte:TimeCode"][1], (123, 456))
        self.assertEqual(attrs["chromaticities"][1], pp.read(raw, "source", 1)[2]["chromaticities"][1])
        with self.assertRaisesRegex(ValueError, "sync"):
            pp.read(src, "source", 2)
        with self.assertRaisesRegex(ValueError, "pair IDs"):
            pp.run(dict(action="regrain", first=1, last=1, dry_run=True, strength=1,
                        source=str(src), residual="other/residual/residual.0001.exr"), lambda data: None)

    def test_cut_stop_profiles_do_not_cross_and_frozen_noise_is_flagged(self):
        for n in range(1, 4):
            self.put(n, self.src if n == 1 else self.src + 2.)
        result = self.job(dry_run=True, sigma=None, patch="8,8,32,32")
        self.assertEqual(result["automatic_stops"], [2])
        self.assertEqual(len(result["segments"]), 2)
        self.assertFalse((self.root / "prep").exists())
        self.assertEqual(self.job()["qc_flags"]["inspect_repeating_residual"], 1)

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_neural_never_fits_across_a_cut(self):
        for n in range(1, 4):
            self.put(n, self.src)
        with patch.object(sys, "path", [str(Path(pp.__file__).parent), *sys.path]):
            with self.assertRaisesRegex(ValueError, r"3\+ frames"):
                self.job(method="neural", cuts=[2], dry_run=True)

    def test_motion_guide_tracks_both_tails(self):
        for domain in ("linear", "graded"):
            levels = [-65504, -100, -16, -2, -1, -.25, 0, .18, 1, 2, 4, 16, 100, 1000, 65504]
            codes = [int(pf.guide(np.full_like(self.src, v), domain)[32, 32]) for v in levels]
            self.assertTrue(all(b > a for a, b in zip(codes, codes[1:])), codes)

    @unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "needs torch and safetensors")
    def test_custom_checkpoints_and_signed_inference(self):
        from safetensors.torch import load_file, save_file
        with patch.object(sys, "path", [str(Path(pp.__file__).parent), *sys.path]):
            import plate_ai
        ref = np.full_like(self.src, [-.1, 2., 12.])
        for n in range(1, 7):
            self.put(n, ref + self.rng.normal(0, .01, ref.shape).astype(np.float32))
            self.put(n, ref, stem="off")
        opts = dict(method="neural", steps=2, save_checkpoint=True)
        for paired in (False, True):
            directory = "paired-fit" if paired else "local-fit"
            fit = self.job(**opts, output=str(self.root / directory), last=6, cuts=[4],
                           clean_source="off.####.exr" if paired else None)
            self.assertEqual(len(fit["checkpoints"]), 2)
            path = Path(fit["checkpoints"][0])
            self.assertEqual(path.parent, self.root / directory / "checkpoints")
            args = dict(method="neural", checkpoint=str(path), output=str(self.root / (directory+"-reuse")))
            with patch.object(plate_ai.Mixer, "fit", side_effect=AssertionError("unexpected training")):
                inference = self.job(**args)
            self.assertEqual(inference["steps"], 0)
            self.assertEqual(inference["neural"]["loaded"]["supervision"], "paired" if paired else "neighbor")
            for n in range(1, 4):
                name = f"clean/clean.{n:04d}.exr"
                clean = pp.read(self.root / directory / name, "source", n)[0]
                reused = pp.read(Path(inference["output"]) / name, "source", n)[0]
                np.testing.assert_array_equal(reused, clean)
                self.assertLess(float(clean[..., 0].max()), 0)
                self.assertGreater(float(clean[..., 2].min()), 11.9)
                self.assertFalse(np.array_equal(clean, ref))
            args.update(dry_run=True, output=None)
            for key, bad in [("radius", 1), ("input_space", "different"), ("domain", "graded")]:
                with self.assertRaisesRegex(ValueError, key):
                    self.job(**args, **{key: bad})
        state = load_file(str(path))
        next(iter(state.values())).fill_(float("nan"))
        invalid = self.root / "bad.safetensors"
        save_file(state, str(invalid), metadata=plate_ai._contract(self.req))
        with self.assertRaisesRegex(ValueError, "Invalid FP32"):
            self.job(method="neural", dry_run=True, checkpoint=str(invalid))
        with self.assertRaisesRegex(ValueError, "Checkpoints require"):
            self.job(method="spatial", checkpoint=str(path), dry_run=True)
        with self.assertRaisesRegex(ValueError, "without save_checkpoint"):
            self.job(**opts, checkpoint=str(path), dry_run=True)

    def test_auto_profile_and_periodic_detail(self):
        auto = pf.profile([self.src])
        np.testing.assert_allclose(np.median(pf.noise_map(self.src, auto), axis=(0, 1)), .01, atol=.002)
        checker = .18 + .04 * (np.indices((64, 80)).sum(axis=0) % 2)
        rgb = np.repeat(checker[..., None], 3, axis=-1).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "profiling"):
            pf.profile([rgb])
        out, _ = pf.estimate(rgb, [], pf.profile([], sigma=.02), "graded", .75)
        self.assertGreater(out.std(), .95 * rgb.std())

    def test_alpha_and_zero_strength(self):
        src = np.dstack((self.src, np.ones((64, 80), np.float32)))
        src[:, 8:16, 3] = .25
        src[:, 8, 3] = 0
        src[:, 8, 1] = -3.
        for strength in [0., 1.]:
            out, _ = pf.estimate(src, [], pf.profile([], sigma=.01), "linear", strength)
            np.testing.assert_array_equal(out[:, 4:20], src[:, 4:20, :3])
            if not strength:
                np.testing.assert_array_equal(out, src[..., :3])
            else:
                self.assertLess(out[:, 24:].std(), .009)

    def test_invalid_requests_never_publish(self):
        self.put(1, self.src)
        for kwargs in (dict(domain="auto"), dict(cuts=[1]), dict(cuts=[2, 2]), dict(device="cuda"),
                       dict(sigma=0.), dict(patch="0,0,20,20"), dict(method="paired"),
                       dict(patch="64,64,32,32", sigma=None), dict(radius=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.job(**kwargs)
        self.put(2, self.src, x=2)
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.job()
        self.put(2, self.src, space="other")
        with self.assertRaisesRegex(ValueError, "color metadata"):
            self.job()
        invalid = self.src.copy()
        invalid[0, 0, 0] = np.nan
        self.put(2, invalid)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.job()
        self.assertFalse((self.root / "prep").exists())

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_convex_mix_and_tile_overlap(self):
        with patch.object(sys, "path", [str(Path(pp.__file__).parent), *sys.path]):
            import plate_ai
        plate_ai.configure("cpu")
        model = plate_ai.Mixer("cpu")
        choices = [self.src * f for f in (-.03, .02, .07)]
        noise = np.array([[[.01, .01, .01]]], dtype=np.float32)
        support = np.ones((64, 80), np.float32)
        whole = model.predict(choices, support, noise, tile=100)
        tiled = model.predict(choices, support, noise, tile=19)
        np.testing.assert_allclose(tiled, whole, rtol=1e-5, atol=1e-8)
        self.assertTrue(((whole >= choices[0]) & (whole <= choices[2])).all())


if __name__ == "__main__":
    unittest.main()
