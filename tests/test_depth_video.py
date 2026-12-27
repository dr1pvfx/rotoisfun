"""Frame order and reference parity for the optional metric video adapter."""

from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TORCH = find_spec("torch") and find_spec("numpy")
VDA = TORCH and find_spec("video_depth_anything")
if TORCH:
    import numpy as np
    import torch


@unittest.skipUnless(TORCH, "needs Torch and NumPy")
class VideoDepth(unittest.TestCase):
    def setUp(self):
        helpers = Path(__file__).resolve().parents[1] / "helpers"
        context = patch.object(sys, "path", [str(helpers), *sys.path])
        context.start()
        self.addCleanup(context.stop)
        from depth_video import MetricVideo

        self.cls = MetricVideo
        self.plan = SimpleNamespace(name="metric-test", device="cpu", size=56, window=32, overlap=10)
        self.runner = MetricVideo.__new__(MetricVideo)
        self.runner.vda = SimpleNamespace(
            INFER_LEN=32, OVERLAP=10, INTERP_LEN=8, KEYFRAMES=[0, 12, *range(24, 32)]
        )
        self.runner.torch = torch
        self.runner.device = "cpu"
        self.runner._transform = lambda size, shape: lambda sample: {
            "image": np.ascontiguousarray(sample["image"].transpose(2, 0, 1))
        }
        self.calls = []

        def forward(batch):
            values = batch[:, :, 0] * 255
            self.calls.append(values[0, :, 0, 0].tolist())
            return values + 100 * (len(self.calls) - 1)

        self.runner.model = forward

    def predict(self, frames):
        stream = self.runner.stream(self.plan)
        results = []
        for i, frame in enumerate(frames):
            results.extend(self.runner.predictions(self.plan, stream, frame))
            self.assertLess(i + 1 - len(results), 32)
            self.assertLess(len(stream.inputs), 32)
        results.extend(self.runner.predictions(self.plan, stream))
        self.assertEqual(len(results), len(frames))
        self.assertEqual(stream.inputs, [])
        self.assertIsNone(stream.held)
        for z, meta in results:
            self.assertEqual(meta["units"], "m")
            self.assertEqual(meta["device"], "cpu")
            self.assertEqual(z.dtype, np.float32)
            self.assertEqual(z.shape, frames[0].shape[:2])
        return np.asarray([z for z, _ in results])

    def test_keyframes_blends_and_exact_padding_at_stride_boundaries(self):
        data = np.arange(1, 100, dtype=np.uint8)[:, None, None, None]
        frames = np.broadcast_to(data, (99, 2, 4, 3))
        for length in (0, 1, 21, 22, 23, 24, 25, 30, 31, 32, 33, 44, 45, 54, 55, 99):
            with self.subTest(length=length):
                self.calls.clear()
                result = self.predict(frames[:length])
                self.assertEqual(len(self.calls), (length + 21) // 22)
                if length:
                    expected = np.arange(length) + 1.0
                    for start in range(24, length, 22):
                        expected += 100 * np.clip((np.arange(length) - start) / 7, 0.0, 1.0)
                    np.testing.assert_allclose(result[:, 0, 0], expected, atol=0.0001)
                    self.assertAlmostEqual(self.calls[-1][-1], length, places=4)
        self.assertEqual(self.calls[1][:10], [1, 13, *range(25, 33)])
        self.assertEqual(self.calls[2][:10], [1, 35, *range(47, 55)])

    def test_cut_has_independent_state_and_closed_stream_cannot_leak(self):
        a, b = [self.runner.stream(self.plan) for _ in range(2)]
        for stream, code in ((a, 13), (b, 87)):
            frame = np.full((2, 3, 3), code, dtype=np.uint8)
            self.assertEqual(list(self.runner.predictions(self.plan, stream, frame)), [])
        (first,) = self.runner.predictions(self.plan, a)
        (second,) = self.runner.predictions(self.plan, b)
        np.testing.assert_allclose(first[0], 13.0)
        np.testing.assert_allclose(second[0], 187.0)
        with self.assertRaisesRegex(ValueError, "closed"):
            list(self.runner.predictions(self.plan, a, frame))

    def test_reject_invalid_geometry_inputs_and_predictions(self):
        stream = self.runner.stream(self.plan)
        with self.assertRaisesRegex(ValueError, "uint8"):
            list(self.runner.predictions(self.plan, stream, np.ones((8, 8, 3))))
        list(self.runner.predictions(self.plan, stream, np.zeros((2, 2, 3), np.uint8)))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            list(self.runner.predictions(self.plan, stream, np.zeros((4, 4, 3), np.uint8)))
        with self.assertRaisesRegex(ValueError, "Invalid metric"):
            list(self.runner.predictions(self.plan, stream))
        self.plan.overlap = 9
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.runner.stream(self.plan)

    @unittest.skipUnless(VDA, "needs the official Video Depth Anything package")
    def test_reference_schedule_and_transforms_against_batch_api(self):
        from video_depth_anything import video_depth as vda

        self.runner.vda = vda
        del self.runner._transform

        # Context-dependent outputs make replaced keyframes and blending observable.
        def forward(batch):
            x = batch[:, :, 0]
            return x + x.mean(1, keepdim=True) * 0.2 + 5

        self.runner.model = forward
        fake = SimpleNamespace(metric=True, forward=forward)
        frames = np.random.default_rng(16).integers(0, 256, (53, 38, 108, 3), dtype=np.uint8)
        with redirect_stderr(StringIO()):
            target, _ = vda.VideoDepthAnything.infer_video_depth(
                fake, frames, 24, input_size=self.plan.size, device="cpu", fp32=True
            )
        np.testing.assert_allclose(self.predict(frames), target, atol=1e-6)

    @unittest.skipUnless(VDA and os.environ.get("ROTOISFUN_TEST_VDA"), "optional local VDA checkpoint")
    def test_real_checkpoint_against_batch_api_cpu(self):
        self.plan.path = Path(os.environ["ROTOISFUN_TEST_VDA"])
        self.runner = self.cls(self.plan)
        frames = np.random.default_rng(16).integers(0, 256, (53, 54, 96, 3), dtype=np.uint8)
        with redirect_stderr(StringIO()):
            target, _ = self.runner.model.infer_video_depth(
                frames, 24, input_size=self.plan.size, device="cpu", fp32=True
            )
        np.testing.assert_allclose(self.predict(frames), target, atol=1e-5)
        self.plan.encoder_batch = 5
        np.testing.assert_allclose(self.predict(frames), target, rtol=2e-5, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
