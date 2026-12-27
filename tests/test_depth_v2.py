"""V2 metric adapter tests use only temporary synthetic weights and frames."""

import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]):
    import depth_v2


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "depth_anything_v2_metric_hypersim_vits.pth"

    def test_requires_local_nonempty_checkpoint(self):
        for path in (None, self.file, self.file.parent, "https://example.invalid/metric.pth"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "hypersim_vits"):
                depth_v2.validate("v2-indoor", path)
        self.file.touch()
        with self.assertRaisesRegex(ValueError, "vkitti_vits"):
            depth_v2.validate("v2-outdoor", self.file)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            depth_v2.validate("relative", self.file)
        with self.assertRaisesRegex(ValueError, "device"):
            depth_v2.create("v2-indoor", self.file, device="unknown")

    def test_missing_modules_and_relative_package(self):
        self.file.write_bytes(b"fixture")
        with patch.object(depth_v2, "find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "torch.*depth_anything_v2"):
                depth_v2.validate("v2-indoor", self.file)
        module = SimpleNamespace(DepthAnythingV2=lambda encoder: None)
        with patch.object(depth_v2, "find_spec", return_value=True), patch.dict(
            sys.modules, {"depth_anything_v2.dpt": module}
        ):
            with self.assertRaisesRegex(ValueError, "relative.*metric_depth"):
                depth_v2.validate("v2-indoor", self.file)
            module.DepthAnythingV2 = lambda max_depth: None
            depth_v2.validate("v2-indoor", self.file)

    def test_rejects_mislabeled_weights_before_deserialization(self):
        self.file.write_bytes(b"relative weights, renamed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            depth_v2._weights(None, "v2-indoor", self.file)


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "torchvision", "numpy", "cv2")),
    "needs torch, torchvision, OpenCV and NumPy",
)
class Prediction(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        from torchvision.transforms import Compose  # Load before patching sys.modules.

        class Metric(torch.nn.Module):
            def __init__(self, encoder, features, out_channels, max_depth):
                super().__init__()
                assert (encoder, features, out_channels) == ("vits", 64, [48, 96, 192, 384])
                self.register_buffer("scale", torch.tensor(0.0))
                self.limit = max_depth

            def forward(self, batch):
                assert not self.training and not torch.is_grad_enabled()
                assert batch.device == self.scale.device == torch.device("cpu")
                return self.limit * self.scale * batch[:, 0]

        def resize(**options):
            assert options["width"] == options["height"] == 518
            assert options["ensure_multiple_of"] == 14 and options["keep_aspect_ratio"]
            return lambda sample: sample

        def prepare(sample):
            image = np.ascontiguousarray(sample["image"].transpose(2, 0, 1), dtype=np.float32)
            return {"image": image}

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "weights.pth"
        torch.save({"scale": torch.tensor(0.5)}, self.file)
        digest = hashlib.sha256(self.file.read_bytes()).hexdigest()
        presets = {k: (dataset, cap, digest) for k, (dataset, cap, _) in depth_v2._PRESETS.items()}
        modules = {
            "depth_anything_v2.dpt": SimpleNamespace(DepthAnythingV2=Metric),
            "depth_anything_v2.util.transform": SimpleNamespace(
                Resize=resize,
                NormalizeImage=lambda **kw: lambda sample: sample,
                PrepareForNet=lambda: prepare,
            ),
        }
        helpers = Path(depth_v2.__file__).parent
        for context in (
            patch.object(sys, "path", [str(helpers), *sys.path]),
            patch.dict(sys.modules, modules),
            patch.dict(depth_v2._PRESETS, presets),
            patch.object(depth_v2, "find_spec", return_value=True),
        ):
            context.start()
            self.addCleanup(context.stop)

    def test_meter_ranges_rgb_and_explicit_cpu(self):
        import numpy as np
        import torch

        rgb = np.zeros((3, 5, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        # Upstream infer_image automatically picks CUDA here, even for CPU jobs.
        with patch.object(torch.cuda, "is_available", return_value=True):
            for name, value in (("v2-indoor", 10), ("v2-outdoor", 40)):
                predictor = depth_v2.create(name, self.file, "cpu")
                z, info = predictor.predict(rgb[:, ::-1])
                self.assertEqual(info, dict(model=name, device="cpu", units="m", prediction_size=[5, 3]))
                self.assertEqual(z.dtype, np.float32)
                self.assertEqual(z.shape, (3, 5))
                np.testing.assert_array_equal(z, value)

    def test_unavailable_device_and_invalid_data(self):
        import numpy as np
        import torch

        with patch.object(torch.cuda, "is_available", return_value=False), patch.object(
            torch.backends.mps, "is_available", return_value=False
        ):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                depth_v2.create("v2-outdoor", self.file, "mps")
            predictor = depth_v2.create("v2-indoor", self.file, "auto")
            self.assertEqual(predictor.device, "cpu")
        for rgb in (np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 4), np.uint8)):
            with self.assertRaisesRegex(ValueError, "RGB"):
                predictor.predict(rgb)
        rgb = np.zeros((2, 3, 3), np.uint8)
        for invalid in (0, -1, float("nan"), float("inf")):
            predictor.net = lambda batch: torch.full((1, 2, 3), float(invalid))
            with self.assertRaisesRegex(ValueError, "positive finite"):
                predictor.predict(rgb)
        predictor.net = lambda batch: torch.ones(1, 1, 3)
        with self.assertRaisesRegex(ValueError, "geometry"):
            predictor.predict(rgb)


@unittest.skipUnless(os.environ.get("ROTOISFUN_TEST_V2"), "optional local V2 metric checkpoints")
class ReferenceParity(unittest.TestCase):
    def test_upstream_cpu_on_both_domains(self):
        import numpy as np
        import torch

        root = Path(os.environ["ROTOISFUN_TEST_V2"])
        rgb = np.random.default_rng(42).integers(0, 256, (83, 107, 3), dtype=np.uint8)
        with patch.object(sys, "path", [str(Path(depth_v2.__file__).parent), *sys.path]), patch.object(
            torch.cuda, "is_available", return_value=False
        ), patch.object(torch.backends.mps, "is_available", return_value=False):
            for name, (dataset, cap, _) in depth_v2._PRESETS.items():
                with self.subTest(model=name):
                    path = root / f"depth_anything_v2_metric_{dataset}_vits.pth"
                    predictor = depth_v2.create(name, path, "cpu")
                    z, _ = predictor.predict(rgb)
                    with torch.inference_mode():
                        reference = predictor.net.infer_image(rgb[:, :, ::-1].copy(), 518)
                    self.assertLessEqual(z.max(), cap)
                    np.testing.assert_allclose(z, reference, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
