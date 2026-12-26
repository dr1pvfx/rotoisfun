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
        self.started = False
        self.keys = []
        return 42

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, box=None, points=None, labels=None):
        assert not self.started and (inference_state, obj_id) == (42, 1)
        if box is not None:
            assert box == [1, 2, 6, 7]
        if points is not None:
            assert points == [[3.5, 6], [0, 8]] and labels == [1, 0]
        assert points is not None or box is not None
        self.keys.append(frame_idx)

    def add_new_mask(self, inference_state, frame_idx, obj_id, mask):
        assert not self.started and (inference_state, obj_id) == (42, 1)
        assert mask.shape == (16,24) and mask.dtype == bool
        assert mask[:, 5:].all() and not mask[:, :5].any()
        self.keys.append(frame_idx)

    def propagate_in_video(self, state, start_frame_idx, reverse=False):
        assert state == 42 and start_frame_idx == min(self.keys)
        assert self.started == reverse and self.keys == sorted(self.keys)
        self.started = True
        print("keys", self.keys, "reverse", reverse)
        for index in (range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, 3)):
            values = np.full((1, 1, 16, 24), -1.0)
            values[0, 0, :, index] = 1.0
            yield index, [1], values

def build_sam2_video_predictor(config, weights, device):
    print("predictor diagnostics")
    assert config.endswith("hiera_l.yaml") and device == "cpu"
    return Predictor()

def build_sam2(config, weights, device):
    print("predictor diagnostics")
    assert config.endswith("hiera_l.yaml") and device == "cpu" and Path(weights).is_file()
    return "image model"
""")
        (self.scratch / "sam2" / "sam2_image_predictor.py").write_text("""
import json
import numpy as np

class SAM2ImagePredictor:
    def __init__(self, model):
        assert model == "image model"
        self.index = 0

    def set_image_batch(self, images):
        assert isinstance(images, list) and images
        assert all(im.dtype == np.uint8 and im.shape == (16, 24, 3) for im in images)
        self.count = len(images)
        print("batch", self.count)

    def predict_batch(self, *, point_coords_batch, point_labels_batch, box_batch, multimask_output):
        assert multimask_output is False
        assert (point_coords_batch is None) == (point_labels_batch is None)
        assert point_coords_batch is not None or box_batch is not None
        masks = []
        for i in range(self.count):
            prompt = {}
            for name, batch in (("points", point_coords_batch), ("labels", point_labels_batch),
                                ("box", box_batch)):
                if batch is not None:
                    assert isinstance(batch, list) and len(batch) == self.count
                    assert batch[i].dtype == (np.int32 if name == "labels" else np.float32)
                    prompt[name] = batch[i].tolist()
            print("manual", json.dumps(prompt))
            mask = np.zeros((1, 16, 24), dtype=np.float32)
            mask[0, :, self.index] = 1.
            masks.append(mask)
            self.index += 1
        return masks, [], []
""")
        (self.scratch / "sam3" / "model_builder.py").write_text("""
from pathlib import Path
import numpy as np
import os

def cyclists(index):
    tracks = [
        [(7, 11, 0.95), (90, 20, 0.95)],
        [(7, 12, 0.9), (42, 3, 0.5), (90, 21, 0.8)],
        [(90, 3, 0.2), (42, 20, 0.75), (7, 10, 0.9)],
    ][index]
    masks = np.zeros((len(tracks), 16, 24), dtype=bool)
    for i, (_, x, _) in enumerate(tracks):
        masks[i, :, x] = True
    return {"frame_index": index, "outputs": {
        "out_binary_masks": masks,
        "out_obj_ids": np.array([t[0] for t in tracks]),
        "out_boxes_xywh": np.array([[x / 24, 0., 1 / 24, 1.] for _, x, _ in tracks]),
        "out_probs": np.array([t[2] for t in tracks]),
    }}

class Predictor:
    def handle_request(self, request):
        if request["type"] == "start_session":
            assert len(list(Path(request["resource_path"]).glob("*.jpg"))) == 3
            return {"session_id": "sess"}
        assert request["session_id"] == "sess"
        if request["type"] == "add_prompt":
            self.start = request["frame_index"]
            self.text = request["text"]
            if self.text == "cyclist":
                return cyclists(self.start)
            assert request["text"] == "red bicycle" and request["frame_index"] == 0
        else:
            assert request["type"] == "close_session"
            print("session closed", flush=True)

    def handle_stream_request(self, request):
        assert request["start_frame_index"] == self.start
        if self.text == "cyclist":
            assert request["propagation_direction"] == ["forward", "both", "backward"][self.start]
            for index in [[0, 1, 2], [1, 2, 0], [1, 0]][self.start]:
                yield cyclists(index)
            return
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
        return result

    def test_box_threshold_and_frame_numbers(self):
        self.assert_masks("sam2", {"box": [1, 2, 6, 7]})

    def test_explicit_manual_false_keeps_video_propagation(self):
        result = self.assert_masks("sam2", {"manual": False, "box": [1, 2, 6, 7]})
        self.assertIn("keys [0] reverse False", result.stderr)

    def assert_manual(self, options, expected, batches):
        result = self.assert_masks("sam2", {"manual": True, **options})
        lines = result.stderr.splitlines()
        self.assertEqual([int(line[6:]) for line in lines if line.startswith("batch ")], batches)
        self.assertEqual([json.loads(line[7:]) for line in lines if line.startswith("manual ")], expected)
        self.assertNotIn("reverse", result.stderr)

    def test_manual_interpolates_boxes_and_clicks_across_batch_boundary(self):
        start = {"box": [1, 2, 6, 7], "points": [[3.5, 6], [0, 8]], "labels": [1, 0]}
        end = {"box": [4, 3, 10, 11], "points": [[6, 8], [2, 9]], "labels": [1, 0]}
        middle = {"box": [2.5, 2.5, 8, 9], "points": [[4.75, 7], [1, 8.5]], "labels": [1, 0]}
        self.assert_manual({"keyframes": [{"frame": 1003, **end}, {"frame": 1001, **start}]},
                           [start, middle, end], [2, 1])

    def test_manual_holds_single_click_key_on_both_sides(self):
        click = {"points": [[4, 2]], "labels": [1]}
        self.assert_manual({"keyframes": [{"frame": 1002, **click}], "batch_size": 1},
                           [click] * 3, [1, 1, 1])

    def test_manual_box_only_holds_last_key(self):
        first, second = {"box": [1, 2, 7, 9]}, {"box": [3, 4, 10, 12]}
        self.assert_manual({"keyframes": [{"frame": 1001, **first}, {"frame": 1002, **second}],
                            "batch_size": 8}, [first, second, second], [3])

    def test_midshot_points_track_both_directions(self):
        result = self.assert_masks("sam2", {
            "frame": 1002, "points": [[3.5, 6], [0, 8]], "labels": [1, 0],
        })
        self.assertIn("keys [1] reverse False", result.stderr)
        self.assertIn("keys [1] reverse True", result.stderr)

    def seed(self, depth):
        import numpy as np
        from PIL import Image

        pixels = np.full((16, 24), (1 << (depth - 1)) - 1, dtype="uint" + str(depth))
        pixels[:, 5:] += 1
        path = self.root / "seed.1002.png"
        Image.fromarray(pixels).save(path)
        self.request["project"]["rasters"] = [{
            "id": "seed", "component": "luma", "enabled": False, "first": 1002, "last": 1002,
            "source": str(self.root / "seed.%04d.png"),
        }]
        return path

    def test_multikey_conditioning_and_png16_seed(self):
        self.seed(16)
        result = self.assert_masks("sam2", {"keyframes": [
            {"frame": 1003, "box": [1, 2, 6, 7], "points": [[3.5, 6], [0, 8]], "labels": [1, 0]},
            {"frame": 1002, "mask": "seed"},
        ]})
        self.assertIn("keys [1, 2] reverse True", result.stderr)

    def test_luma_seed_png8(self):
        self.seed(8)
        self.assert_masks("sam2", {"frame": 1002, "mask": "seed"})

    def test_manual_rejects_masks_inconsistent_prompts_and_bad_batch_settings(self):
        self.seed(16)
        start = {"frame": 1001, "box": [1, 2, 7, 9], "points": [[4, 2]], "labels": [1]}
        end = {**start, "frame": 1003}
        for options in (
            {"manual": 1, "keyframes": [start]}, {"manual": None, "keyframes": [start]},
            {"manual": False, "batch_size": 2, "keyframes": [start]}, start, {"keyframes": []},
            {"keyframes": [{"frame": 1002, "mask": "seed"}]},
            {"keyframes": [start, {**end, "labels": [0]}]},
            {"keyframes": [start, {**end, "points": [[4, 2], [6, 5]], "labels": [1, 0]}]},
            {"keyframes": [start, {"frame": 1003, "points": [[5, 2]], "labels": [1]}]},
            {"keyframes": [start, {"frame": 1003, "box": [1, 2, 6, 7]}]},
            *({"keyframes": [start], "batch_size": size} for size in (True, 0, 1.5, 9)),
        ):
            with self.subTest(options=options):
                result = self.bridge("sam2", {"manual": True, **options})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn("predictor diagnostics", result.stderr)
                self.assertFalse(list(self.output.iterdir()))

    def test_reject_bad_mask_and_escape(self):
        from PIL import Image

        path = self.seed(16)
        options = {"frame": 1002, "mask": "seed"}
        Image.new("RGB", (24, 16)).save(path)
        self.assertIn("grayscale", self.bridge("sam2", options).stderr)
        Image.new("L", (23, 16)).save(path)
        self.assertIn("plate-sized", self.bridge("sam2", options).stderr)
        external = path.rename(self.scratch / "outside.png")
        path.symlink_to(external)
        self.assertIn("Outside the MCP root", self.bridge("sam2", options).stderr)
        self.assertFalse(list(self.output.iterdir()))

    def test_invalid_keyframes_and_clicks(self):
        self.seed(16)
        key = {"frame": 1002, "mask": "seed"}
        for options in (
            {"keyframes": []}, {"keyframes": [key, key]}, {"keyframes": [{"mask": "seed"}]},
            {"keyframes": [key], "frame": 1002}, {"mask": "seed"},
            {"frame": 1002, "mask": str(self.root / "seed.1002.png")},
            {**key, "box": [1, 2, 6, 7]}, {"frame": 1004, "box": [1, 2, 6, 7]},
            {"points": [[3, 5]]}, {"labels": [1]}, {"points": [], "labels": []},
            {"points": [[3, 5]], "labels": [2]}, {"points": [[3, 5]], "labels": [True]},
            {"points": [[3, 5]], "labels": [1, 0]}, {"points": [[24, 15]], "labels": [1]},
        ):
            with self.subTest(options=options):
                result = self.bridge("sam2", options)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertFalse(list(self.output.iterdir()))

    def test_text_instance_union_and_empty_frame(self):
        self.request["project"]["source"] = str(self.root / "a.%04d.png")
        self.assert_masks("sam3", {"text": "red bicycle"})

    def assert_cyclists(self, options, expected):
        from PIL import Image

        result = self.bridge("sam3", {"text": "cyclist", **options})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("session closed", result.stderr)
        for i, columns in enumerate(expected):
            with Image.open(self.output / f"mask.{1001+i}.png") as im:
                self.assertEqual([x for x in range(24) if im.getpixel((x, 0))], columns)

    def test_sam3_follow_reference_ids_through_crossing_and_absence(self):
        self.assert_cyclists({"frame": 1002, "indices": [0]}, [[], [3], [20]])

    def test_sam3_rank_before_threshold_and_union_selected_ids(self):
        self.assert_cyclists({"frame": 1002, "indices": [0, 2], "score_threshold": 0.75},
                             [[20], [21], [20]])

    def test_sam3_last_frame_prompt_and_backward_only(self):
        self.assert_cyclists({"frame": 1003, "indices": [0]}, [[20], [21], [3]])

    def test_sam3_threshold_without_selection(self):
        self.assert_cyclists({"score_threshold": 0.75}, [[11, 20], [12, 21], [10, 20]])

    def test_sam3_invalid_selection_options(self):
        for options in (
            {"frame": 1000}, {"frame": 1004}, {"frame": 1001.0}, {"indices": []},
            {"indices": [0, 0]}, {"indices": [True]}, {"indices": [-1]}, {"indices": None},
            {"score_threshold": -0.5}, {"score_threshold": 1.5}, {"score_threshold": True},
            {"score_threshold": None}, {"score_threshold": float("nan")}, {"checkpoint": "path"},
        ):
            with self.subTest(options=options):
                result = self.bridge("sam3", {"text": "cyclist", **options})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertFalse(list(self.output.iterdir()))

    def test_sam3_missing_detection_or_scores_closes_session(self):
        for options, message in (
            ({"text": "cyclist", "indices": [2]}, "2 reference instances"),
            ({"text": "red bicycle", "score_threshold": 0.5}, "out_probs"),
        ):
            with self.subTest(options=options):
                result = self.bridge("sam3", options)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertIn("session closed", result.stderr)
                self.assertIn("predictor diagnostics", result.stderr)
                self.assertFalse(result.stdout)
                self.assertFalse(list(self.output.iterdir()))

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
