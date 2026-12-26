"""Contract tests. No third-party model, GPU or video decoder required."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BRIDGE = Path(__file__).resolve().parents[1] / "helpers" / "corridorkey2.py"


class CorridorKeyBridge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        output = self.root / "output"
        output.mkdir()
        self.request = {
            "output": str(output),
            "project": {
                "first": 1001, "last": 1002, "fps": 23.976,
                "source": str(self.root / "plate v2.####.exr"),
            },
            "options": {"linear": True},
        }
        for f in (1000, 1001, 1002, 1003):
            (self.root / f"plate v2.{f}.exr").write_text(str(f))
        (self.root / "infer.py").write_text(
            """
from pathlib import Path
import json, sys

args = sys.argv[1:]
def arg(name):
    return args[args.index('--' + name) + 1]
print('model diagnostics')
Path('args.json').write_text(json.dumps(args))
assert arg('output_format') == 'exr' and arg('outputs') == 'cutout'
assert arg('num_frames') == '2' and arg('start_mode') == 'begin'
dst = Path(arg('output_dir')) / 'sample_cutout_exr'
dst.mkdir()
src = Path(arg('input'))
if src.is_dir():
    frames = [p.read_text() for p in sorted(src.iterdir())]
else:
    frames = [src.read_text(), 'second']
for n, data in enumerate(frames):
    if Path('gap').is_file() and n == 1:
        n = 2
    (dst / f'cutout_{n:06}.exr').write_text(data)
"""
        )

    def bridge(self):
        return subprocess.run(
            [sys.executable, str(BRIDGE)], input=json.dumps(self.request),
            text=True, capture_output=True,
            env={**os.environ, "CORRIDORKEY_HOME": str(self.root), "ROTOISFUN_ROOT": str(self.root)},
        )

    def test_linear_sequence(self):
        hint = self.root / "hint.png"
        hint.touch()
        self.request["options"].update(hint_first_frame=str(hint), hint_quality=0.8)
        result = self.bridge()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("model diagnostics", result.stderr)
        output = self.root / "output"
        self.assertEqual(json.loads(result.stdout), {
            "source": str(output / "mask.####.exr"), "component": "alpha"
        })
        self.assertEqual(len(list(output.iterdir())), 2)
        for f in (1001, 1002):
            self.assertEqual((output / f"mask.{f}.exr").read_text(), str(f))
        args = json.loads((self.root / "args.json").read_text())
        self.assertIn("--frame_dir_linear", args)
        self.assertIn("23.976", args)
        self.assertIn(str(hint), args)
        self.assertIn("0.8", args)

    def test_movie(self):
        movie = self.root / "shot.mov"
        movie.write_text("first")
        self.request["project"]["source"] = str(movie)
        self.request["options"] = {"low_vram": True}
        result = self.bridge()
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads((self.root / "args.json").read_text())
        self.assertIn(str(movie), args)
        self.assertIn("--low_vram", args)
        self.assertNotIn("--frame_dir_fps", args)

    def test_out_of_workspace_hint_rejected(self):
        self.request["options"]["hint_first_frame"] = str(BRIDGE)
        result = self.bridge()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Outside the MCP root", result.stderr)
        self.assertFalse((self.root / "args.json").exists())

    def test_gap_is_not_retimed(self):
        (self.root / "gap").touch()
        self.request["project"]["source"] = str(self.root / "plate v2.%04d.exr")
        result = self.bridge()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("consecutive", result.stderr)
        self.assertEqual(list((self.root / "output").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
