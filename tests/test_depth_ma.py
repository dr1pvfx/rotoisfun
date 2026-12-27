"""MetricAnything contract tests. Optional local weights are only memory-mapped."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HELPERS = str(Path(__file__).resolve().parents[1] / "helpers")
with patch.object(sys, "path", [HELPERS, *sys.path]):
    import depth_ma


class Installation(unittest.TestCase):
    def test_local_weights_and_calibration_required(self):
        for path in (None, "https://example.invalid/student_depthmap.pt", __file__):
            with self.assertRaisesRegex(ValueError, "student_depthmap.pt"):
                depth_ma.validate(path)
        with patch.object(sys, "path", [HELPERS, *sys.path]):
            for value in (None, 0, -1, True, float("inf")):
                with self.assertRaisesRegex(ValueError, "focal_px"):
                    depth_ma.create(None, "cpu", value)
            with self.assertRaisesRegex(ValueError, "device"):
                depth_ma.create(None, "unknown", 400.0)

    def test_no_external_backbone_or_remote_weights(self):
        for repo, name, pretrained in (
            ("other", "dinov3_vith16plus", False),
            ("network", "unknown", False),
            ("network", "dinov3_vith16plus", True),
        ):
            with self.assertRaisesRegex(ValueError, "backbone"):
                depth_ma._local_backbone(
                    repo, name, source="local", pretrained=pretrained, weights=None, map_location="cpu"
                )
        with self.assertRaisesRegex(ValueError, "SHA256"):
            depth_ma._load(None, Path(__file__))


@unittest.skipUnless(find_spec("torch"), "needs torch")
class Predictor(unittest.TestCase):
    def test_patch_order_and_all_feature_hooks(self):
        import torch

        calls = []
        encoder = SimpleNamespace()

        def encode(x):
            calls.append(len(x))
            for i in range(4):
                feature = x + i
                setattr(encoder, f"backbone_highres_hook{i}", [feature] if i % 2 else feature)
            return x * 2

        encoder.patch_encoder = SimpleNamespace(forward=encode)
        depth_ma._batch_patches(torch, encoder)
        x = torch.arange(12)
        torch.testing.assert_close(encoder.patch_encoder.forward(x), x * 2)
        self.assertEqual(calls, [5, 5, 2])
        for i in range(4):
            torch.testing.assert_close(getattr(encoder, f"backbone_highres_hook{i}"), x + i)

    @unittest.skipUnless(find_spec("torchvision") and find_spec("numpy"), "needs torchvision")
    def test_rgb_focal_and_metric_output(self):
        import numpy as np
        import torch

        class Fake(torch.nn.Module):
            encoder = SimpleNamespace(patch_encoder=SimpleNamespace(forward=lambda x: x))

            def infer(self, x, f_px):
                assert x.dtype == torch.float32 and x.device.type == "cpu"
                assert not torch.is_grad_enabled() and x[0, 0].mean() > x[0, 2].mean()
                return {"depth": torch.full(x.shape[-2:], f_px / 100)}

        with patch.object(sys, "path", [HELPERS, *sys.path]), patch.object(
            depth_ma, "validate"
        ), patch.object(depth_ma, "_load", return_value=Fake()):
            predictor = depth_ma.create("fixture", "cpu", 225)
        rgb = np.zeros((8, 12, 3), np.uint8)
        rgb[:, :, 0] = 255
        z, info = predictor.predict(rgb)
        np.testing.assert_array_equal(z, 2.25)
        self.assertEqual(z.shape, (8, 12))
        self.assertEqual(z.dtype, np.float32)
        self.assertEqual(
            info,
            dict(
                model="metric-anything", device="cpu", units="m", focal_px=225, focal_source="supplied"
            ),
        )
        with self.assertRaisesRegex(ValueError, "RGB"):
            predictor.predict(rgb[:, :, 0])
        predictor.net.infer = lambda *a, **kw: {"depth": torch.zeros((8, 12))}
        with self.assertRaisesRegex(ValueError, "positive finite"):
            predictor.predict(rgb)

    @unittest.skipUnless(os.environ.get("ROTOISFUN_TEST_MA"), "optional local MA checkpoint")
    def test_real_checkpoint_and_all_buffers(self):
        import torch

        path = Path(os.environ["ROTOISFUN_TEST_MA"])
        depth_ma.validate(path)
        model = depth_ma._load(torch, path)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 876_664_001)
        self.assertTrue(all(b.device.type == "cpu" for b in model.buffers()))


if __name__ == "__main__":
    unittest.main()
