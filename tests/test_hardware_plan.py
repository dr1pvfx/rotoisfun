"""Verify offline capacity arithmetic using synthetic inputs."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/rotoisfun-dev/scripts/hardware_plan.py"


class HardwarePlan(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, args)],
            capture_output=True, text=True,
        )

    def plan(self, *args):
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_edge_aligned_tile_and_combined_stage_timing(self):
        report = self.plan(
            "--width", 10, "--height", 9, "--frames", 3, "--tile", 4,
            "--overlap", 1, "--stages", 2, "--seconds-per-tile", 0.5,
            "--bytes-per-frame", 256,
        )
        # X starts at 0, 3, 6. Y starts at 0, 3, 5.
        self.assertEqual(report["tiles_per_frame"], 9)
        self.assertEqual(report["total_tiles"], 27)
        self.assertEqual(report["model_calls"], 54)
        self.assertEqual(report["single_worker_seconds"], 13.5)
        self.assertEqual(report["timing_basis"], "tile")
        self.assertEqual(report["total_bytes"], 768)

    def test_end_to_end_seconds_are_per_frame(self):
        report = self.plan(
            "--width", 10, "--height", 9, "--frames", 3, "--tile", 4,
            "--overlap", 1, "--stages", 2, "--seconds-per-frame", 4,
        )
        self.assertEqual(report["model_calls"], 54)
        self.assertEqual(report["single_worker_seconds"], 12)
        self.assertEqual(report["timing_basis"], "frame")
        self.assertNotIn("total_bytes", report)

    def test_small_raster(self):
        report = self.plan(
            "--width", 2, "--height", 4, "--frames", 3, "--tile", 4,
            "--overlap", 0,
        )
        self.assertEqual(report["tiles_per_frame"], 1)
        self.assertEqual(report["model_calls"], 3)
        self.assertNotIn("single_worker_seconds", report)
        self.assertNotIn("total_bytes", report)

    def test_untiled(self):
        report = self.plan("--width", 10, "--height", 9, "--frames", 3, "--stages", 2)
        self.assertEqual(report["tiles_per_frame"], 1)
        self.assertEqual(report["model_calls"], 6)

    def test_large_counts(self):
        report = self.plan(
            "--width", 10**12, "--height", 10**12, "--frames", 10**6,
            "--tile", 1, "--overlap", 0,
        )
        self.assertEqual(report["model_calls"], 10**30)

    def test_invalid_inputs(self):
        base = ("--width", 10, "--height", 9, "--frames", 3)
        for options in (
            ("--width", 0), ("--height", -1), ("--frames", "1.5"),
            ("--tile", 4), ("--overlap", 0),
            ("--tile", 0, "--overlap", 0),
            ("--tile", 4, "--overlap", -1), ("--tile", 4, "--overlap", 4),
            ("--stages", 0), ("--bytes-per-frame", -1),
            ("--seconds-per-tile", 0), ("--seconds-per-frame", -1),
            ("--seconds-per-frame", "nan"), ("--seconds-per-tile", "inf"),
            ("--seconds-per-frame", "1e308"),
            ("--seconds-per-frame", 1, "--seconds-per-tile", 1),
        ):
            with self.subTest(options=options):
                result = self.invoke(*base, *options)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
        self.assertEqual(self.invoke().returncode, 2)


if __name__ == "__main__":
    unittest.main()
