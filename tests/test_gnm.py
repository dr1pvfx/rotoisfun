"""GNM skin export and failure handling. No checkpoints or network required."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

HELPERS = Path(__file__).resolve().parents[1] / "helpers"
if find_spec("numpy"):
    import numpy as np

    sys.path.insert(0, str(HELPERS))
    import gnm_head as gnm

    sys.path.pop(0)


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class GNMExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.output = self.root / "head.json"

    def test_skin_component_keeps_separate_uv_seam(self):
        # The second skin triangle shares two positions but only one UV.
        head = SimpleNamespace(
            num_vertices=7,
            triangle_udim_tiles=[1001, 1002, 1001],
            triangles=[[4, 0, 3], [1, 2, 6], [3, 0, 5]],
            triangle_uvs_udim=[
                [[0, 1], [0, 0], [1, 0]],
                [[1.1, 0], [1.2, 0.1], [1.3, 1]],
                [[1, 0], [0.2, 0.1], [1, 1]],
            ],
        )
        indices, data = gnm.skin_topology(head)
        np.testing.assert_array_equal(indices, [0, 3, 4, 5])
        self.assertEqual(data["triangles"], [[2, 0, 1], [1, 0, 3]])
        self.assertEqual(len(data["uv"]), 5)
        np.testing.assert_allclose(
            np.asarray(data["uv"])[data["uv_triangles"]],
            np.asarray(head.triangle_uvs_udim)[[0, 2]],
        )
        head.triangle_uvs_udim[0][0][0] = 1.1
        with self.assertRaisesRegex(ValueError, "UV"):
            gnm.skin_topology(head)

    def test_camera_transform_and_pixel_projection(self):
        view = np.array([[0, -1, 0, 0.5], [1, 0, 0, 1], [0, 0, 1, 2], [0, 0, 0, 1]])
        k = np.array([[125, 0, 64], [0, 120, 32], [0, 0, 1]])
        sample = gnm.camera_frame(1001, np.array([[0, 0, 3]]), view, k)
        self.assertEqual(sample["camera"]["projection"], "perspective")
        x, y, z = sample["vertices"][0]
        self.assertEqual((x, y, z), (0.5, 1, 5))
        self.assertEqual((125 * x / z + 64, 120 * y / z + 32), (76.5, 56))
        with self.assertRaisesRegex(ValueError, "1002"):
            gnm.camera_frame(1002, np.array([[0, 0, -5]]), view, k)
        k[0, 1] = 1
        with self.assertRaisesRegex(ValueError, "Unsupported camera"):
            gnm.camera_frame(1001, np.array([[0, 0, 1]]), view, k)

    def test_lost_tracks_and_large_residuals_fail_with_frame_number(self):
        obs = SimpleNamespace(
            mask=None,
            boxes=SimpleNamespace(mask=np.array([[[True], [False]]])),
            landmarks=SimpleNamespace(
                weights=np.ones((1, 2, 1, 5)), points=np.zeros((1, 2, 1, 5, 2))
            ),
        )
        with self.assertRaisesRegex(ValueError, "1011"):
            gnm.check_track(obs, 1010, 2)
        obs.boxes.mask[:] = True
        obs.landmarks.weights[0, 0, 0, 0] = 0
        gnm.check_track(obs, 1010, 2)
        predicted = obs.landmarks.points.copy()
        predicted[0, 0, 0, 0] = [np.nan, 0]
        predicted[0, 1, 0] = [3, 4]
        self.assertEqual(gnm.reprojection_errors(predicted, obs.landmarks, 1010, 6), [0, 5])
        with self.assertRaisesRegex(ValueError, "1011"):
            gnm.reprojection_errors(predicted, obs.landmarks, 1010, 4)

    def test_publish_is_atomic_and_refuses_existing_file(self):
        with self.assertRaises(ValueError):
            gnm.publish(self.output, {}, iter([{"frame": 1}, {"z": np.nan}]))
        self.assertEqual(list(self.root.iterdir()), [])
        gnm.publish(self.output, {"version": 1}, iter([{"frame": 1001}]))
        with self.assertRaises(FileExistsError):
            gnm.publish(self.output, {"version": 1}, iter([{"frame": 1002}]))
        self.assertEqual(json.loads(self.output.read_text())["frames"], [{"frame": 1001}])

    def test_cli_checks_scope_and_never_fetches_missing_models(self):
        shot = self.root / "shot"
        shot.mkdir()
        (shot / "input.mp4").touch()
        env = dict(os.environ, ROTOISFUN_ROOT=str(shot), ROTOISFUN_GNM_MODELS=str(self.root))
        for output, reason in [(self.output, "outside"), (shot / "head.json", "Missing head/")]:
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HELPERS / "gnm_head.py"),
                    "--input",
                    str(shot / "input.mp4"),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                env=env,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
