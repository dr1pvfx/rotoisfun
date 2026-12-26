"""Portable grading-mask tests plus an optional real model load and inference."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = spec_from_file_location("grade_beauty", Path(__file__).resolve().parents[1] /
                               "helpers" / "grade_beauty.py")
module = module_from_spec(spec)
spec.loader.exec_module(module)
Beauty = module.Beauty
HAVE_CV = find_spec("cv2") and find_spec("numpy")
if HAVE_CV:
    import cv2 as cv
    import numpy as np


class Discovery(unittest.TestCase):
    def test_requires_trusted_local_files_with_overrides(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {}, clear=True):
            self.assertFalse(any(Beauty.available().values()))
            root = Path(d).resolve()
            model = root / "selfie.tflite"
            model.write_bytes(b"fixture")
            os.environ["ROTOISFUN_GRADE_MODELS"] = str(root)
            self.assertEqual(Beauty._path("selfie"), model)
            self.assertIsNone(Beauty._path("face"))
            os.environ["ROTOISFUN_SELFIE_MODEL"] = "relative.tflite"
            self.assertIsNone(Beauty._path("selfie"))
            with self.assertRaisesRegex(ValueError, "Missing"):
                Beauty("people")
            with self.assertRaisesRegex(ValueError, "Choose"):
                Beauty("invalid")


@unittest.skipUnless(HAVE_CV, "requires NumPy and OpenCV")
class RasterControls(unittest.TestCase):
    def engine(self, preset="beauty"):
        engine = Beauty.__new__(Beauty)
        engine.np, engine.cv = np, cv
        engine.channels = Beauty.BEAUTY if preset == "beauty" else Beauty.PEOPLE
        engine.preset = preset
        engine._image = lambda image: image
        engine._observations = lambda image: []
        engine.output = np.zeros((384, 384, 6), np.float32)
        engine.output[:, :, 3] = 1

        def segment(image):
            return SimpleNamespace(confidence_masks=[
                SimpleNamespace(numpy_view=lambda i=i: engine.output[:, :, i:i+1])
                for i in range(6)
            ])

        engine.segmenter = SimpleNamespace(segment=segment, close=lambda: None)
        engine.detector = SimpleNamespace(close=lambda: None) if preset == "beauty" else None
        engine.rvm = None
        engine.reset()
        return engine

    def check_masks(self, masks, shape, preset):
        self.assertEqual(tuple(masks), Beauty.BEAUTY if preset == "beauty" else Beauty.PEOPLE)
        for channel, plane in masks.items():
            self.assertEqual(plane.dtype, np.float32, channel)
            self.assertEqual(plane.shape, shape)
            self.assertTrue(0 <= plane.min() <= plane.max() <= 1, channel)
        parts = sum(masks[n] for n in ("hair", "body_skin", "face", "clothing", "accessories"))
        np.testing.assert_allclose(parts, masks["person"], atol=1e-6)
        np.testing.assert_array_equal(masks["background"], 1 - masks["person"])
        face = masks.get("face_skin", masks["face"])
        np.testing.assert_allclose(masks["skin"], face + masks["body_skin"], atol=1e-6)
        self.assertTrue((masks["skin"] <= masks["person"]).all())
        if preset == "beauty":
            np.testing.assert_allclose(masks["eyes"], masks["irises"] + masks["eye_whites"], atol=1e-6)
            split = sum(masks[k] for k in ("face_skin", "eyes", "mouth", "lips", "brows"))
            self.assertTrue((split <= masks["face"] + 1e-6).all())

    def test_flow_cut_gap_resolution_and_reset(self):
        with self.engine("people") as engine:
            rgb = np.random.default_rng(42).integers(0, 80, (120, 144, 3), np.uint8)
            engine.output[:, :192] = [0, .2, .4, .1, .2, .1]
            engine.output[192:, 192:] = [1, 0, 0, 0, 0, 0]
            m = engine.process(rgb, 1001)
            self.check_masks(m, rgb.shape[:2], "people")
            self.assertIn("semantic_only", engine.qc["flags"])
            self.assertTrue(engine.qc["reset"])
            engine.process(rgb, 1002)
            self.assertFalse(engine.qc["reset"])
            self.assertGreater(engine.qc["flow_support"], .9)
            engine.process(255 - rgb, 1003)
            self.assertIn("cut_candidate", engine.qc["flags"])
            self.assertTrue(engine.qc["reset"])
            engine.process(255 - rgb, 1010)
            self.assertTrue(engine.qc["reset"])
            engine.process(rgb[:80], 1011)
            self.assertTrue(engine.qc["reset"])
            engine.reset()
            self.assertIsNone(engine.prev_probs)
            self.assertIsNone(engine.states)
        with self.assertRaisesRegex(ValueError, "closed"):
            engine.process(rgb, 1)

    def test_blink_open_lids_and_lost_face(self):
        # A synthetic face with one eye and a soft iris. No portrait fixture.
        xy = np.full((478, 2), 80, np.float32)
        xy[[234, 454, 10, 152]] = [(4, 80), (155, 80), (80, 5), (80, 155)]
        lids = [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7]
        angles = np.arange(16) * np.pi / 8
        xy[lids, 0] = 52 - np.cos(angles) * 22
        xy[lids, 1] = 62 - np.sin(angles) * 9
        xy[468:473] = [(52,62), (46,62), (52,68), (58,62), (52,56)]
        rgb = np.full((160, 160, 3), 110, np.uint8)
        with self.engine() as engine:
            engine._observations = lambda _: [(xy, {"eyeBlinkRight": 0.})]
            masks = engine.process(rgb, 1)
            self.check_masks(masks, rgb.shape[:2], "beauty")
            self.assertGreater(masks["irises"].sum(), 50)
            self.assertGreater(masks["eye_whites"].sum(), 100)
            self.assertLess(masks["face_skin"][62, 52], .01)
            shut_xy = xy.copy()
            shut_xy[lids, 1] = 62 - np.sin(angles) * 2.4
            # The detector fits a thin slit even on a closed lid. Combine this
            # observation with a moderate blink score before tracking.
            engine._observations = lambda _: [(shut_xy, {"eyeBlinkRight": .60})]
            shut = engine.process(rgb, 2)
            self.assertEqual(engine.qc["tracked_faces"], 1)
            self.assertEqual(shut["eyes"].sum(), 0)
            self.assertEqual(shut["irises"].sum(), 0)
            engine._observations = lambda _: []
            lost = engine.process(rgb, 3)
            self.assertIn("no_face", engine.qc["flags"])
            self.assertIn("face_count_changed", engine.qc["flags"])
            self.assertEqual(lost["face_skin"].sum(), 0)
            self.assertEqual(lost["eyes"].sum(), 0)

    def test_bad_image_or_model_output_fails_and_clears_state(self):
        with self.engine() as engine:
            for image in [np.zeros((16, 16, 3), np.float32), np.zeros((16, 16), np.uint8)]:
                with self.assertRaisesRegex(ValueError, "uint8 RGB"):
                    engine.process(image, 1)
            rgb = np.zeros((80, 80, 3), np.uint8)
            engine.process(rgb, 1001)
            engine.output[2, 1, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "Multiclass"):
                engine.process(rgb, 1002)
            self.assertIsNone(engine.prev_frame)
            self.assertFalse(engine.prev_faces)

    def test_rvm_warmup_and_reset(self):
        with self.engine("people") as engine:
            calls = []

            def infer(names, data):
                state = data["r1i"].item()
                calls.append(state)
                h, w = data["src"].shape[-2:]
                return [np.full((1, 1, h, w), .25, np.float32),
                        *[np.full((1, 1, 1, 1), state + 1, np.float32) for _ in range(4)]]

            engine.rvm = SimpleNamespace(run=infer)
            rgb = np.zeros((120, 144, 3), np.uint8)
            for i in (0, 1, 3):
                result = engine.process(rgb, i)
                self.assertIn("model_disagreement", engine.qc["flags"])
                self.assertEqual(result["person"].mean(), .25)
            self.assertEqual(calls, [0, 1, 2, 3, 4, 0, 1, 2, 3])

    @unittest.skipUnless(Beauty.available()["beauty"], "needs local MediaPipe models")
    def test_local_models(self):
        with Beauty("beauty") as model:
            rgb = np.full((192, 256, 3), 92, np.uint8)
            masks = model.process(rgb, 1001)
            self.check_masks(masks, rgb.shape[:2], "beauty")
            self.assertIn("no_face", model.qc["flags"])
            json.dumps(model.qc, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
