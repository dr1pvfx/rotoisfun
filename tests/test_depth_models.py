"""Model adapters use temporary synthetic parameters. No trained models or downloads."""

from dataclasses import dataclass
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = spec_from_file_location(
    "depth_models", Path(__file__).resolve().parents[1] / "helpers/depth_models.py"
)
adapters = module_from_spec(spec)
spec.loader.exec_module(adapters)


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)

    def snapshot(self, **config):
        (self.root / "config.json").write_text(json.dumps(config))
        (self.root / "preprocessor_config.json").write_text("{}")
        (self.root / "model.safetensors").write_bytes(b"fixture")


class Preflight(Fixtures):
    def test_bad_options_do_not_load_any_model(self):
        for focal in (True, "100", 0, -1, float("nan"), float("inf")):
            with self.subTest(focal=focal), self.assertRaisesRegex(ValueError, "focal_px"):
                adapters.create("depth-pro", self.root, focal_px=focal)
        with self.assertRaisesRegex(ValueError, "device"):
            adapters.create("depth-pro", self.root, device="unknown")
        with self.assertRaisesRegex(ValueError, "Unknown depth model"):
            adapters.create("local.user.code", self.root)
        with self.assertRaisesRegex(ValueError, "focal_px"):
            adapters.create("da3-metric", self.root)

    def test_no_remote_or_missing_weights(self):
        with self.assertRaisesRegex(ValueError, "local"):
            adapters.create("depth-pro-hf", "https://example.invalid/snapshot")
        with self.assertRaisesRegex(ValueError, "depth_pro.pt"):
            adapters.create("depth-pro", self.root)
        ckpt = self.root / "depth_pro.pt"
        ckpt.write_bytes(b"fixture")
        with patch.object(adapters, "find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "depth_pro"):
                adapters.create("depth-pro", ckpt)

    def test_reject_relative_or_already_scaled_models(self):
        for family in ("da3mono-large", "da3nested-giant-large", "da3-large"):
            self.snapshot(model_name=family)
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "DA3METRIC-LARGE"):
                adapters.create("da3-metric", self.root, focal_px=240)
        with self.assertRaisesRegex(ValueError, "apple/DepthPro-hf"):
            adapters.create("depth-pro-hf", self.root)

    def test_missing_fov_requires_calibration(self):
        self.snapshot(model_type="depth_pro", use_fov_model=False)
        with self.assertRaisesRegex(ValueError, "focal_px"):
            adapters.validate("depth-pro-hf", self.root)
        with patch.object(adapters, "find_spec", return_value=True):
            adapters.validate("depth-pro-hf", self.root, focal_px=120)

    def test_unavailable_device_is_explicit(self):
        no = SimpleNamespace(is_available=lambda: False)
        torch = SimpleNamespace(cuda=no, backends=SimpleNamespace(mps=no))
        self.assertEqual(adapters._choose_device(torch, "auto"), "cpu")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            adapters._choose_device(torch, "cuda")


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "needs PyTorch and NumPy")
class ModelAdapters(Fixtures):
    def test_apple_patch_batches_keep_hooks_and_order(self):
        import torch

        enc = torch.nn.Module()
        enc.patch_encoder = torch.nn.Identity()
        enc.patch_encoder.patch_embed = "geometry"
        sizes = []

        def save_features(module, inputs, output):
            sizes.append(len(output))
            enc.backbone_highres_hook0 = output + 10
            enc.backbone_highres_hook1 = output + 20

        enc.patch_encoder.register_forward_hook(save_features)
        adapters._apple_patch_batches(enc, torch)
        tiles = torch.arange(24).reshape(12, 2)
        torch.testing.assert_close(enc.patch_encoder(tiles), tiles)
        self.assertEqual(sizes, [5, 5, 2])
        self.assertEqual(enc.patch_encoder.patch_embed, "geometry")
        torch.testing.assert_close(enc.backbone_highres_hook0, tiles + 10)
        torch.testing.assert_close(enc.backbone_highres_hook1, tiles + 20)

    def test_apple_checkpoint_and_focal_tensor(self):
        import numpy as np
        import torch

        @dataclass
        class Config:
            checkpoint_uri: str = "not-used.pt"

        class Apple(torch.nn.Module):
            def infer(self, frame, f_px):
                assert not self.training and not torch.is_grad_enabled()
                focal = torch.tensor(20.0) if f_px is None else f_px.squeeze()
                return {"depth": torch.ones(frame.shape[:2]) * focal, "focallength_px": focal}

        def load(config, device):
            self.assertIsNone(config.checkpoint_uri)
            self.assertEqual(device, torch.device("cpu"))
            return Apple(), torch.from_numpy

        dep = SimpleNamespace(DEFAULT_MONODEPTH_CONFIG_DICT=Config(), create_model_and_transforms=load)
        ckpt = self.root / "depth_pro.pt"
        torch.save(Apple().state_dict(), ckpt)
        with patch.dict(sys.modules, {"depth_pro.depth_pro": dep}), patch.object(
            adapters, "find_spec", return_value=True
        ):
            for focal in (None, 48):
                pred = adapters.create("depth-pro", ckpt, "cpu", focal_px=focal)
                z, info = pred.predict(np.zeros((8, 24, 3), np.uint8))
                np.testing.assert_array_equal(z, focal or 20)
                self.assertEqual(info["focal_px"], focal or 20)
                self.assertEqual(info["units"], "m")
                self.assertEqual(info["focal_source"], "supplied" if focal else "estimated")

    def test_bad_image_or_invalid_depth_aborts(self):
        import numpy as np

        pred = adapters._Predictor.__new__(adapters._Predictor)
        for img in (np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 4), np.uint8)):
            with self.assertRaisesRegex(ValueError, "RGB"):
                pred.predict(img)
        pred.focal_px = 32
        for field in (np.zeros((2, 3)), np.ones((2, 2)), np.full((2, 3), np.nan)):
            pred._predict = lambda *args: (field, 32, {})
            with self.assertRaisesRegex(ValueError, "positive finite"):
                pred.predict(np.zeros((2, 3, 3), np.uint8))

    def test_da3_sky_fill_uses_all_non_sky_pixels(self):
        import numpy as np
        import torch

        sky = torch.zeros((1, 1, 280, 504))
        sky[:, :, :60] = 0.3
        depth = np.linspace(1, 20, 280 * 504, dtype=np.float32).reshape(1, 280, 504)
        expected = np.quantile(depth[:, 60:], 0.99)
        for random_fill in (18.2, 19.8):
            frame = depth.copy()
            frame[:, :60] = random_fill
            adapters._da3_stabilize_sky(frame, sky)
            np.testing.assert_array_equal(frame[:, 60:], depth[:, 60:])
            np.testing.assert_allclose(frame[:, :60], expected)
        # Smaller non-sky sets use upstream's exact percentile already.
        small = depth[:, :, :350].copy()
        adapters._da3_stabilize_sky(small, sky[:, :, :, :350])
        np.testing.assert_array_equal(small, depth[:, :, :350])

    @unittest.skipUnless(find_spec("safetensors"), "needs safetensors")
    def test_da3_metric_scales_focal_to_resized_grid(self):
        import numpy as np
        import torch
        from safetensors.torch import save_model

        class Metric(torch.nn.Module):
            def __init__(self, model_name):
                super().__init__()
                assert model_name == "da3metric-large"
                self.register_buffer("constant", torch.tensor(3.0))

            def forward(self, image, export_feat_layers):
                assert image.shape == (1, 1, 3, 42, 98) and not export_feat_layers
                return dict(depth=np.full((1, 42, 98), self.constant.item()), is_metric=0)

        def prepare(image, process_res, process_res_method, num_workers):
            assert image[0].shape == (100, 200, 3) and process_res == 504
            assert process_res_method == "upper_bound_resize" and num_workers == 1
            return torch.zeros((1, 3, 42, 98)), None, None

        self.snapshot(model_name="da3metric-large")
        bundle = torch.nn.Module()
        bundle.model = Metric("da3metric-large")
        save_model(bundle, str(self.root / "model.safetensors"))
        mods = {
            "depth_anything_3.api": None,
            "depth_anything_3.cfg": SimpleNamespace(create_object=Metric, load_config=lambda name: name),
            "depth_anything_3.registry": SimpleNamespace(
                MODEL_REGISTRY={"da3metric-large": "da3metric-large"}
            ),
            "depth_anything_3.utils.io.input_processor": SimpleNamespace(InputProcessor=lambda: prepare),
            "depth_anything_3.utils.io.output_processor": SimpleNamespace(
                OutputProcessor=lambda: lambda out: SimpleNamespace(**out)
            ),
        }
        with patch.dict(sys.modules, mods), patch.object(adapters, "find_spec", return_value=True):
            pred = adapters.create("da3-metric", self.root, "cpu", focal_px=200)
            z, info = pred.predict(np.zeros((100, 200, 3), np.uint8))
            self.assertEqual(z.shape, (100, 200))
            self.assertEqual(z.dtype, np.float32)
            # mean(98 px, 84 px) = 91 px on the network grid.
            np.testing.assert_allclose(z, 0.91, atol=1e-6)
            self.assertAlmostEqual(info["prediction_focal_px"], 91)

    @unittest.skipUnless(
        all(find_spec(p) for p in ("transformers", "torchvision", "safetensors", "PIL")),
        "needs Transformers and torchvision",
    )
    def test_transformers_real_model_with_tiny_synthetic_state(self):
        import numpy as np
        import torch
        from transformers import DepthProConfig, DepthProForDepthEstimation, DepthProImageProcessor

        sub = dict(
            model_type="dinov2",
            image_size=32,
            patch_size=4,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            mlp_ratio=2,
        )
        cfg = DepthProConfig(
            fusion_hidden_size=16,
            patch_size=32,
            intermediate_hook_ids=[1, 0],
            intermediate_feature_dims=[16, 16],
            scaled_images_feature_dims=[16, 16, 16],
            image_model_config=dict(sub),
            patch_model_config=dict(sub),
            fov_model_config=dict(sub),
            merge_padding_value=1,
            use_fov_model=True,
        )
        model = DepthProForDepthEstimation(cfg)
        # Fix both heads so the real processor, network and inverse-depth
        # conversion have independently predictable results.
        with torch.no_grad():
            for branch, value in [(model.head, 0.5), (model.fov_model.head, 90.0)]:
                layer = [m for m in branch.modules() if isinstance(m, torch.nn.Conv2d)][-1]
                layer.weight.zero_()
                layer.bias.fill_(value)
        model.save_pretrained(self.root)
        DepthProImageProcessor(size={"height": 128, "width": 128}).save_pretrained(self.root)
        for focal, distance in ((None, 1.0), (96, 2.0)):
            pred = adapters.create("depth-pro-hf", self.root, "cpu", focal_px=focal)
            z, info = pred.predict(np.zeros((64, 96, 3), np.uint8))
            self.assertEqual(z.shape, (64, 96))
            self.assertEqual(z.dtype, np.float32)
            np.testing.assert_allclose(z, distance, atol=1e-5)
            self.assertAlmostEqual(info["focal_px"], focal or 48)
            json.dumps(info, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
