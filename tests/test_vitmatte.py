"""ViTMatte helper transport with a local stand-in for the optional model."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ADAPTER = Path(__file__).resolve().parents[1] / "helpers/vitmatte.py"


@unittest.skipUnless(all(find_spec(p) for p in ("cv2", "numpy", "PIL")), "needs OpenCV, NumPy and Pillow")
class VitMatte(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from PIL import Image

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.shot = self.work / "shot"
        self.shot.mkdir()
        self.out = self.shot / "output"
        self.out.mkdir()
        for n in range(1001, 1004):
            Image.new("RGB", (37, 21), (n - 1000, 0, 0)).save(self.shot / f"rgb.{n}.png")
            labels = np.zeros((21, 37), np.uint8)
            labels[:, 5:18] = 128
            labels[:, 18:] = 255
            Image.fromarray(labels).save(self.shot / f"tri.{n}.png")
        self.guide = dict(id="guide", first=1001, last=1003, component="luma", enabled=False,
                          source=str(self.shot / "tri.%04d.png"))
        project = dict(source=str(self.shot / "rgb.####.png"), width=37, height=21, fps=25,
                       rasters=[self.guide], first=1001, last=1003)
        self.request = dict(project=project, options={"trimap": "guide"}, output=str(self.out))
        (self.work / "torch.py").write_text("from contextlib import nullcontext as inference_mode")
        (self.work / "transformers.py").write_text("""
import numpy as np
import os
from types import SimpleNamespace
assert os.environ['HF_HUB_OFFLINE'] == '1'
class Tensor(np.ndarray):
    def to(self, device):
        assert device == 'cpu'
        return self
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)

class VitMatteImageProcessor:
    @classmethod
    def from_pretrained(cls, path, local_files_only):
        assert path == os.environ['ROTOISFUN_VITMATTE_MODEL'] and local_files_only
        return cls()

    def __call__(self, images, trimaps, return_tensors):
        assert images.mode == 'RGB' and trimaps.mode == 'L' and return_tensors == 'pt'
        assert trimaps.getpixel((8, 7)) == 128 and trimaps.size == images.size == (37, 21)
        x = np.zeros((1, 4, 32, 64), 'f').view(Tensor)
        x[0, 0] = images.getpixel((0, 0))[0] / 4.
        return {'pixel_values': x}

class VitMatteForImageMatting:
    loaded = False
    @classmethod
    def from_pretrained(cls, path, local_files_only, use_safetensors):
        assert path == os.environ['ROTOISFUN_VITMATTE_MODEL']
        assert local_files_only and use_safetensors and not cls.loaded
        cls.loaded = True
        print('Model diagnostics')
        return cls()

    def to(self, device):
        assert device == 'cpu'
        return self
    def eval(self): return self

    def __call__(self, pixel_values, return_dict):
        assert return_dict
        alpha = pixel_values[:, :1]
        alpha[:, :, 21:] = 1
        alpha[:, :, :, 37:] = 1
        if os.environ.get('BAD_MODEL'):
            alpha[0, 0, 0, 5] = np.nan
        return SimpleNamespace(alphas=alpha)
""")

    def solve(self, **env):
        inherited = {k: v for k, v in os.environ.items() if not k.startswith("ROTOISFUN_VITMATTE_")}
        return subprocess.run(
            [sys.executable, "-B", str(ADAPTER)], input=json.dumps(self.request), text=True,
            capture_output=True, env={
                **inherited, "PYTHONPATH": str(self.work), "ROTOISFUN_ROOT": str(self.shot),
                "ROTOISFUN_VITMATTE_DEVICE": "cpu", "ROTOISFUN_VITMATTE_MODEL": str(self.work),
                **env,
            }
        )

    def assert_rejected(self, reason, **env):
        result = self.solve(**env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(list(self.out.iterdir()))

    def test_padding_removal_and_exact_constraints(self):
        import numpy as np
        from PIL import Image

        result = self.solve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(source=str(self.out / "alpha.####.png"),
                                                       component="luma"))
        for n, value in enumerate((16384, 32768, 49151), 1001):
            with Image.open(self.out / f"alpha.{n}.png") as image:
                plane = np.asarray(image)
            self.assertEqual(plane.shape, (21, 37))
            self.assertTrue((plane[:, :5] == 0).all())
            self.assertTrue((plane[:, 5:18] == value).all())
            self.assertTrue((plane[:, 18:] == 65535).all())

    def test_model_and_file_paths_are_not_options(self):
        self.request["options"]["model"] = "elsewhere"
        self.assert_rejected("Supply only trimap")
        self.request["options"] = {"trimap": str(self.shot / "tri.1001.png")}
        self.assert_rejected("raster ID")

    def test_rejects_bad_range_or_numbering(self):
        self.guide["last"] = 1002
        self.assert_rejected("project range")
        self.guide.update(last=1003, source=str(self.shot / "tri.1001.png"))
        self.assert_rejected("numbered sequence")

    def test_rolls_back_bad_late_frame(self):
        from PIL import Image

        path = self.shot / "tri.1003.png"
        Image.new("L", (37, 21), 127).save(path)
        self.assert_rejected("0, 128 and 255")
        Image.new("L", (36, 21), 128).save(path)
        self.assert_rejected("source-sized")
        elsewhere = path.rename(self.work / "external.png")
        path.symlink_to(elsewhere)
        self.assert_rejected("Outside the MCP root")

    def test_invalid_prediction_fails_closed(self):
        self.assert_rejected("Invalid ViTMatte result", BAD_MODEL="1")

    def test_acceleration_is_opt_in_and_bounded(self):
        self.assert_rejected("HEADS_PER_CHUNK", ROTOISFUN_VITMATTE_HEADS_PER_CHUNK="-1")
        self.assert_rejected("DEVICE=mps", ROTOISFUN_VITMATTE_HEADS_PER_CHUNK="2")
        self.assert_rejected("MEMORY_FRACTION", ROTOISFUN_VITMATTE_DEVICE="mps",
                             ROTOISFUN_VITMATTE_MPS_MEMORY_FRACTION="0")


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "transformers")), "needs Torch and Transformers")
class ChunkedAttention(unittest.TestCase):
    def test_complete_heads_and_partial_rows_match_reference_on_cpu(self):
        # No model weights or Apple hardware required. Use a rectangular grid,
        # an odd head count and nonzero positional biases to catch axis errors.
        from types import SimpleNamespace
        import torch
        from transformers.models.vitdet.modeling_vitdet import VitDetAttention

        sys.path.insert(0, str(ADAPTER.parent))
        try:
            import _vitmatte_mps as mps
        finally:
            sys.path.pop(0)
        config = SimpleNamespace(hidden_size=12, num_attention_heads=3, qkv_bias=True,
                                 use_relative_position_embeddings=True)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(7)
            layer = VitDetAttention(config, input_size=(24, 24)).eval()
            layer.rel_pos_h.normal_()
            layer.rel_pos_w.normal_()
            grid = torch.randn(1, 32, 33, config.hidden_size)
            original = layer.forward
            expected = original(grid)[0]
            split = mps._attention(layer, original, 2, grid, max_scores=400_000)[0]
            torch.testing.assert_close(split, expected, atol=1e-5, rtol=1e-5)
            mps.enable(layer, 2)
            torch.testing.assert_close(layer(grid)[0], expected, atol=1e-5, rtol=1e-5)
            small = grid[:, :6, :5]
            torch.testing.assert_close(layer(small), original(small))
            torch.testing.assert_close(layer(grid, output_attentions=True), original(grid, True))


if __name__ == "__main__":
    unittest.main()
