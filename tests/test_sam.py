"""Adapter contract tests using stand-in predictors and tiny local plates."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


HELPERS = Path(__file__).resolve().parents[1] / "helpers"


@unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires numpy and Pillow")
class SamAdapters(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name).resolve()
        self.root = self.scratch / "project"
        self.root.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()
        for f in (1001, 1002, 1003):
            Image.new("RGB", (24, 16), (f % 256, 10, 40)).save(self.root / f"a.{f}.png")
        self.request = {
            "output": str(self.output),
            "project": {
                "source": str(self.root / "a.####.png"), "first": 1001, "last": 1003,
                "width": 24, "height": 16,
            },
        }
        self.weights = self.scratch / "weights"
        self.weights.touch()
        for package in ("sam2", "sam3"):
            (self.scratch / package).mkdir()
            (self.scratch / package / "__init__.py").touch()
        (self.scratch / "torch.py").write_text("""
from contextlib import nullcontext as inference_mode

class cuda:
    @staticmethod
    def is_available():
        return True
""")
        (self.scratch / "sam2" / "build_sam.py").write_text("""
import numpy as np
from pathlib import Path

class Predictor:
    def init_state(self, video_path):
        assert len(list(Path(video_path).glob("*.jpg"))) == 3
        return 42

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, box):
        assert (inference_state, frame_idx, obj_id, box) == (42, 0, 1, [1, 2, 6, 7])

    def propagate_in_video(self, state, start_frame_idx):
        for index in range(3):
            values = np.full((1, 1, 16, 24), -1.0)
            values[0, 0, :, index] = 1.0
            yield index, [1], values

def build_sam2_video_predictor(config, weights, device):
    print("predictor diagnostics")
    assert config.endswith("hiera_l.yaml") and device == "cpu"
    return Predictor()
""")
        (self.scratch / "sam3" / "model_builder.py").write_text("""
from pathlib import Path
import numpy as np
import os

class Predictor:
    def handle_request(self, request):
        if request["type"] == "start_session":
            assert len(list(Path(request["resource_path"]).glob("*.jpg"))) == 3
            return {"session_id": "sess"}
        assert request["session_id"] == "sess"
        if request["type"] == "add_prompt":
            assert request["text"] == "red bicycle" and request["frame_index"] == 0
        else:
            assert request["type"] == "close_session"

    def handle_stream_request(self, request):
        assert request["propagation_direction"] == "forward"
        for index in (2, 0, 1):
            values = np.zeros((2, 16, 24), dtype=bool)
            values[0, :, index] = True
            values[1, 10, :] = True
            if index == 1:
                values = values[:0]
            yield {"frame_index": index, "outputs": {"out_binary_masks": values}}

    def shutdown(self):
        os.write(1, b"predictor diagnostics")

def build_sam3_video_predictor(checkpoint_path, gpus_to_use):
    assert gpus_to_use == [0]
    return Predictor()
""")

    def bridge(self, helper, options):
        return subprocess.run(
            [sys.executable, str(HELPERS / f"{helper}.py")],
            input=json.dumps({**self.request, "options": options}), text=True,
            capture_output=True, env={
                **os.environ, "PYTHONPATH": str(self.scratch),
                "ROTOISFUN_ROOT": str(self.root),
                "ROTOISFUN_SAM3_CHECKPOINT": str(self.weights),
                "ROTOISFUN_SAM2_CHECKPOINT": str(self.weights),
                "ROTOISFUN_SAM2_DEVICE": "cpu",
                "ROTOISFUN_SAM2_CONFIG": "configs/sam2.1/sam2.1_hiera_l.yaml",
            },
        )

    def assert_masks(self, helper, options):
        from PIL import Image

        result = self.bridge(helper, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("predictor diagnostics", result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "source": str(self.output / "mask.####.png"), "component": "luma",
        })
        self.assertEqual(len(list(self.output.iterdir())), 3)
        for i in range(3):
            with Image.open(self.output / f"mask.{1001+i}.png") as im:
                self.assertEqual(im.getpixel((i, 1)), 0 if helper == "sam3" and i == 1 else 255)
                self.assertEqual(im.getpixel((20, 10)), 255 if helper == "sam3" and i != 1 else 0)
                self.assertEqual(im.getpixel((20, 14)), 0)

    def test_box_threshold_and_frame_numbers(self):
        self.assert_masks("sam2", {"box": [1, 2, 6, 7]})

    def test_text_instance_union_and_empty_frame(self):
        self.request["project"]["source"] = str(self.root / "a.%04d.png")
        self.assert_masks("sam3", {"text": "red bicycle"})

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_movie(self):
        path = self.root / "plate.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-start_number", "1001", "-i", str(self.root / "a.%04d.png"),
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(path),
        ], check=True)
        self.request["project"]["source"] = str(path)
        self.assert_masks("sam3", {"text": "red bicycle"})

    def test_outside_root_symlink_in_middle_of_sequence(self):
        second = self.root / "a.1002.png"
        second.unlink()
        try:
            second.symlink_to(self.weights)
        except OSError:
            self.skipTest("symlinks unavailable")
        result = self.bridge("sam3", {"text": "red bicycle"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Outside the MCP root", result.stderr)
        self.assertFalse(result.stdout)
        self.assertFalse(list(self.output.iterdir()))

    def test_invalid_box_and_external_config_option_rejected(self):
        for options in ({"box": [1, 2, 5, 40]}, {"box": [1, 2, 5, 6], "config": "other"}):
            result = self.bridge("sam2", options)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertFalse(list(self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
