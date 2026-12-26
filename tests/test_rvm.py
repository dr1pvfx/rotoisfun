"""Local RVM protocol tests using an observable recurrent ONNX stand-in."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ADAPTER = Path(__file__).resolve().parents[1] / "helpers/rvm.py"


@unittest.skipUnless(all(find_spec(p) for p in ("cv2", "numpy")), "needs OpenCV and NumPy")
class Rvm(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.shot = self.work / "shot"
        self.shot.mkdir()
        self.out = self.shot / "output"
        self.out.mkdir()
        self.model = self.work / "net.onnx"
        self.model.touch()
        for n in range(7, 11):
            image = np.full((29, 47, 3), (0, n, 255), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(self.shot / f"rgb.{n:05d}.png"), image))
        self.project = dict(source=str(self.shot / "rgb.%05d.png"), width=47, height=29,
                            fps=25, first=7, last=10)
        (self.work / "onnxruntime.py").write_text("""
import numpy as np
import os
class SessionOptions:
    pass

class InferenceSession:
    def __init__(self, path, options, providers):
        assert path == os.environ["ROTOISFUN_RVM_MODEL"]
        assert options.intra_op_num_threads == 3 and options.inter_op_num_threads == 1
        self.calls = 0
        print("diagnostics")

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feed):
        assert names == ["pha", "r1o", "r2o", "r3o", "r4o"]
        src = feed["src"]
        assert src.shape == (1, 3, 29, 47) and src.dtype == np.float32
        assert np.all(src[:, 0] == 1) and np.all(src[:, 2] == 0)
        ratio = feed["downsample_ratio"]
        assert ratio.shape == (1,) and ratio.dtype == np.float32
        assert ratio[0] == float(os.getenv("RATIO", 1))
        self.calls += 1
        count = feed["r1i"].item()
        states = []
        for i in range(1, 5):
            state = feed[f"r{i}i"]
            assert state.shape == (1, 1, 1, 1) and state.dtype == np.float32
            assert state.item() == count * i
            states.append(state + i)
        alpha = np.full((1, 1, 29, 47), (count + 1)/8, dtype=np.float32)
        alpha[:, :, 0, 0] = src[0, 1, 0, 0]
        if self.calls == 5 and os.getenv("FAIL"):
            (alpha if os.environ["FAIL"] == "alpha" else states[1]).fill(np.nan)
        return [alpha, *states]
""")

    def solve(self, options, **env):
        request = dict(project=self.project, options=options, output=str(self.out))
        return subprocess.run(
            [sys.executable, "-B", str(ADAPTER)], input=json.dumps(request), text=True,
            capture_output=True, env={
                **os.environ, "PYTHONPATH": str(self.work), "ROTOISFUN_ROOT": str(self.shot),
                "ROTOISFUN_RVM_MODEL": str(self.model), "ROTOISFUN_RVM_DEVICE": "cpu",
                "ROTOISFUN_RVM_THREADS": "3", "FAIL": "", "RATIO": "1", **env,
            }
        )

    def assert_rejected(self, reason, options=None, **env):
        result = self.solve(options or {}, **env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(list(self.out.iterdir()))

    def check_alpha(self, options, counts):
        import cv2
        import numpy as np

        result = self.solve(options, RATIO=str(options.get("downsample_ratio", 1)))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"source": str(self.out / "alpha.####.png"),
                                                    "component": "luma"})
        self.assertEqual(len(list(self.out.iterdir())), len(counts))
        for n, count in enumerate(counts, 7):
            plane = cv2.imread(str(self.out / f"alpha.{n:04d}.png"), -1)
            self.assertEqual(plane.dtype, np.uint16)
            self.assertEqual(plane.shape, (29, 47))
            self.assertEqual(plane[0, 0], n * 257)
            self.assertTrue(np.all(plane[1:] == int(count / 8 * 65535 + 0.5)))

    def test_default_warmup_and_all_states(self):
        self.check_alpha({}, [4, 5, 6, 7])

    def test_cut_warms_the_new_segment_only(self):
        self.check_alpha(dict(warmup=2, cuts=[9], downsample_ratio=0.25), [3, 4, 3, 4])

    def test_zero_warmup_and_hash_sequence(self):
        self.project["source"] = str(self.shot / "rgb.#####.png")
        self.check_alpha(dict(warmup=0, cuts=[10]), [1, 2, 3, 1])

    def test_options_are_bounded_and_paths_are_operator_only(self):
        for key, value in [("warmup", -1), ("warmup", True), ("warmup", 17),
                           ("cuts", [7]), ("cuts", [9, 8]), ("cuts", [10, 10]),
                           ("downsample_ratio", 0), ("downsample_ratio", 2),
                           ("downsample_ratio", .001)]:
            with self.subTest(key=key, value=value):
                self.assert_rejected(key, {key: value})
        self.assert_rejected("takes only", {"model": "untrusted"})
        self.assert_rejected("ROTOISFUN_RVM_MODEL", ROTOISFUN_RVM_MODEL="")
        self.assert_rejected("CUDAExecutionProvider", ROTOISFUN_RVM_DEVICE="cuda")

    def test_bad_late_frame_does_not_publish(self):
        self.assert_rejected("Invalid RVM alpha at frame 8", FAIL="alpha")
        self.assert_rejected("Invalid RVM state 2 at frame 8", FAIL="state")
        last = self.shot / "rgb.00010.png"
        last.symlink_to(last.rename(self.work / "external.png"))
        self.assert_rejected("Outside the MCP root")


if __name__ == "__main__":
    unittest.main()
