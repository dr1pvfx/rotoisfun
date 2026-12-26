"""Offline MEMatte helper contract using tiny model and tensor doubles."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ADAPTER = Path(__file__).resolve().parents[1] / "helpers/mematte.py"


@unittest.skipUnless(all(find_spec(p) for p in ("cv2", "numpy", "PIL")), "needs OpenCV, NumPy and Pillow")
class MEMatte(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from PIL import Image

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        home = self.home = Path(directory.name).resolve()
        self.shot = home / "shot"
        self.output = self.shot / "output"
        self.output.mkdir(parents=True)
        self.model = home / "weights.pth"
        self.model.touch()
        for folder in ("configs", "modeling", "detectron2", "torchvision", "torchvision/transforms",
                       "safetensors"):
            (home / folder).mkdir()
            (home / folder / "__init__.py").touch()
        for variant in "SB":
            (home / "configs" / f"MEMatte_{variant}_topk0.25_win_global_long.py").touch()
        for n in range(1001, 1004):
            Image.new("RGB", (37, 21), (n - 1000, 2, 255)).save(self.shot / f"rgb.{n}.png")
            labels = np.zeros((21, 37), np.uint8)
            labels[:, 5:18] = 128
            labels[:, 18:] = 255
            Image.fromarray(labels).save(self.shot / f"tri.{n}.png")

        guide = dict(id="guide", first=1001, last=1003, component="luma", enabled=False,
                     source=str(self.shot / "tri.####.png"))
        project = dict(source=str(self.shot / "rgb.%04d.png"), width=37, height=21, fps=25,
                       rasters=[guide], first=1001, last=1003)
        self.request = dict(project=project, options={"trimap": "guide"}, output=str(self.output))

        (home / "torch.py").write_text("""
from contextlib import nullcontext as inference_mode
import os

def load(path, map_location, weights_only):
    assert path == os.environ["ROTOISFUN_MEMATTE_MODEL"]
    assert weights_only and map_location == "cpu"
    return {"model":{"module.teacher_backbone.param":123,"module.backbone.param":4}}
""")
        (home / "safetensors/torch.py").write_text("""
def load_file(path, device):
    assert path.endswith(".safetensors") and device == "cpu"
    return {"backbone.param":4}
""")
        (home / "torchvision/transforms/functional.py").write_text("""
import numpy as np

class Tensor(np.ndarray):
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)

def to_tensor(image):
    if image.ndim == 2:
        image = image[:, :, None]
    return (image.transpose(2, 0, 1).astype("f") / 255).view(Tensor)
""")
        (home / "detectron2/config.py").write_text("""
import os
from types import SimpleNamespace
import numpy as np

class LazyConfig:
    @staticmethod
    def load(path):
        variant = os.environ["ROTOISFUN_MEMATTE_VARIANT"]
        assert path.endswith(f"configs/MEMatte_{variant}_topk0.25_win_global_long.py")
        return SimpleNamespace(model=SimpleNamespace(backbone=SimpleNamespace()))

class Model:
    def load_state_dict(self, state, strict):
        assert strict and state == {"backbone.param":4}
        self.weight = state["backbone.param"]
        self.frame = 0

    def to(self, device):
        assert device == "cpu"
        return self

    def eval(self):
        self.ready = True
        return self

    def __call__(self, batch, patch_decoder):
        self.frame += 1
        assert patch_decoder and self.ready
        image, tri = batch["image"], batch["trimap"]
        assert image.shape == (1, 3, 21, 37) and tri.shape == (1, 1, 21, 37)
        assert np.allclose(image[0, :, 0, 0]*255, [self.frame, 2, 255])
        assert np.allclose(tri[0, 0, 0, [0,5,18]]*255, [0,128,255])
        alpha = (image[:, 0:1]*255) / self.weight
        print("Decoder diagnostics")
        if self.frame == 3:
            if os.environ.get("BAD_RESULT") == "nonfinite": alpha[0, 0, 0, 5] = np.nan
            if os.environ.get("BAD_RESULT") == "size": alpha = alpha[:, :, :, :-1]
        return {"phas":alpha}, None, None

def instantiate(cfg):
    assert cfg.teacher_backbone is None
    assert cfg.backbone.max_number_token == int(os.environ["ROTOISFUN_MEMATTE_MAX_TOKENS"])
    return Model()
""")

    def solve(self, **env):
        return subprocess.run(
            [sys.executable, "-B", str(ADAPTER)], input=json.dumps(self.request), text=True,
            capture_output=True, env={
                **os.environ, "ROTOISFUN_ROOT": str(self.shot),
                "ROTOISFUN_MEMATTE_HOME": str(self.home),
                "ROTOISFUN_MEMATTE_MODEL": str(self.model),
                "ROTOISFUN_MEMATTE_VARIANT": "S",
                "ROTOISFUN_MEMATTE_MAX_TOKENS": "4200",
                "ROTOISFUN_MEMATTE_DEVICE": "cpu",
                **env,
            }
        )

    def assert_rejected(self, reason, **env):
        result = self.solve(**env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(list(self.output.iterdir()))

    def test_strict_checkpoint_and_labeled_pixels(self):
        import numpy as np
        from PIL import Image

        result = self.solve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Decoder diagnostics", result.stderr)
        self.assertEqual(json.loads(result.stdout),
                         dict(source=str(self.output / "alpha.####.png"), component="luma"))
        for n, value in enumerate((16384, 32768, 49151), 1001):
            with Image.open(self.output / f"alpha.{n}.png") as image:
                plane = np.asarray(image)
            self.assertEqual(plane.shape, (21, 37))
            self.assertTrue((plane[:, :5] == 0).all())
            self.assertTrue((plane[:, 5:18] == value).all())
            self.assertTrue((plane[:, 18:] == 65535).all())

    def test_base_variant_and_flat_safetensors(self):
        path = self.model.rename(self.home / "base.safetensors")
        result = self.solve(ROTOISFUN_MEMATTE_MODEL=str(path), ROTOISFUN_MEMATTE_VARIANT="B")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fully_constrained_sequence_needs_no_runtime(self):
        from PIL import Image

        for n in range(1001, 1004):
            Image.new("L", (37, 21), 255).save(self.shot / f"tri.{n}.png")
        result = self.solve(ROTOISFUN_MEMATTE_HOME="", ROTOISFUN_MEMATTE_MODEL="")
        self.assertEqual(result.returncode, 0, result.stderr)
        with Image.open(self.output / "alpha.1003.png") as image:
            self.assertEqual(image.getextrema(), (65535, 65535))

    def test_operator_controls_and_trimaps(self):
        self.assert_rejected("must be S or B", ROTOISFUN_MEMATTE_VARIANT="../../config")
        self.assert_rejected("must be positive", ROTOISFUN_MEMATTE_MAX_TOKENS="0")
        self.request["options"]["model"] = "elsewhere"
        self.assert_rejected("Supply only trimap")
        self.request["options"] = {"trimap": "guide"}
        path = self.shot / "tri.1003.png"
        external = path.rename(self.home / "external.png")
        path.symlink_to(external)
        self.assert_rejected("Outside the MCP root")

    def test_late_failure_keeps_output_empty(self):
        self.assert_rejected("Unexpected MEMatte alpha dimensions", BAD_RESULT="size")
        self.assert_rejected("Invalid MEMatte result at frame 1003", BAD_RESULT="nonfinite")


if __name__ == "__main__":
    unittest.main()
