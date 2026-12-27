"""Matchmove camera numbering, exported film coordinates and isolation."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


EXR = find_spec("OpenImageIO") and find_spec("PyOpenColorIO")


@unittest.skipUnless(find_spec("numpy"), "needs NumPy")
class CameraTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        modules = patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        )
        modules.start()
        self.addCleanup(modules.stop)
        import hdri_camera

        self.camera = hdri_camera
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "shot"
        self.root.mkdir()
        roots = patch.dict(os.environ, ROTOISFUN_ROOT=str(self.root), ROTOISFUN_GRADE_MEDIA="[]")
        roots.start()
        self.addCleanup(roots.stop)
        self.np = np
        self.source = SimpleNamespace(width=640, height=360, first=1001, last=1002)
        self.K = [[440, 0, 335.5], [0, 660, 169.5], [0, 0, 1]]
        self.poses = np.tile(np.eye(4), (3, 1, 1))
        self.poses[1, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.poses[2, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.solution = dict(width=640, height=360, first=1000, last=1002, K=self.K,
                             poses=self.poses.tolist(), fps=24, scale="relative")

    def read(self, document, **options):
        (self.root / "solution.json").write_text(json.dumps(document))
        return self.camera.Camera("solution.json", self.source, **options)

    def test_matchmove_subrange(self):
        camera = self.read(self.solution)
        self.np.testing.assert_allclose(camera.K, self.K)
        for f in (1001, 1002):
            self.np.testing.assert_allclose(camera.rotation(f), self.poses[f - 1000, :3, :3])
        self.assertFalse(camera.warnings)
        json.dumps(camera.info, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "range"):
            camera.rotation(1000)
        with self.assertRaisesRegex(ValueError, "range"):
            self.read(self.solution, camera_first=1002)

    def test_explicit_offset_and_parallax(self):
        del self.solution["last"]
        self.solution["poses"][0][0][3] = 3.5
        self.source.first, self.source.last = 0, 1
        camera = self.read(self.solution, camera_first=1000)
        self.np.testing.assert_allclose(camera.rotation(1), self.poses[1, :3, :3])
        self.assertEqual(camera.info["camera_last"], 1001)
        self.assertIn("parallax", camera.warnings[0])

    def test_exported_scene(self):
        # Match mm_export's 36 mm sensor, off-axis lens and pixel aspect 1.5.
        world = self.poses.copy()
        world[1, :3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        world[2, :3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        scene = dict(width=640, height=360, first=1000, last=1002, focal_mm=24.75,
                     aperture_mm=[36, 13.5], offset_mm=[-.9, -.375], pixel_aspect=1.5,
                     world_from_camera=world.tolist())
        camera = self.read(dict(camera=scene, meshes=[dict(texture="missing.png")]))
        self.np.testing.assert_allclose(camera.K, self.K)
        for f in (1001, 1002):
            self.np.testing.assert_allclose(camera.rotation(f), self.poses[f - 1000, :3, :3])
        scene["aperture_mm"][1] = 0
        with self.assertRaisesRegex(ValueError, "filmback"):
            self.read(dict(camera=scene))

    def test_geometry_and_matrices(self):
        for changed in (dict(width=641), dict(first=True), dict(last=1003), dict(poses=[]),
                        dict(K=[[100, 0, 2], [0, 0, 4], [0, 0, 1]])):
            with self.subTest(change=changed), self.assertRaises(ValueError):
                self.read(dict(self.solution, **changed))
        for row, col, value in [(0, 0, -1), (2, 2, 2), (3, 0, .1), (0, 3, float("nan"))]:
            poses = self.poses.copy()
            poses[0, row, col] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.read(dict(self.solution, poses=poses.tolist()))

    def test_root_and_size(self):
        outside = self.root.parent / "outside.json"
        outside.write_text(json.dumps(self.solution))
        (self.root / "escape.json").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "MCP root"):
            self.camera.Camera("escape.json", self.source)
        with patch.object(self.camera, "_LIMIT", 128), self.assertRaisesRegex(ValueError, "exceeds"):
            self.read(self.solution)

    def setup_matchmove(self, animated=False):
        self.source = SimpleNamespace(width=7, height=4, first=0, last=1)
        self.directory = self.root / "solve"
        self.directory.mkdir()
        solution = dict(self.solution, width=11, height=8, K=[[9, 0, 5], [0, 9, 3.5], [0, 0, 1]])
        (self.directory / "solution.json").write_text(json.dumps(solution))
        lens = dict(width=7, height=4)
        if animated:
            lens["keys"] = [dict(frame=1000), dict(frame=1002)]
        (self.directory / "lens.json").write_text(json.dumps(lens))

    def write_map(self, suffix="", shift=0., *, width=11):
        import OpenImageIO as oiio

        y, x = self.np.indices((8, width), dtype=self.np.float32) - 2
        x += shift
        uv = self.np.stack([(x + .5) / 7, 1 - (y + .5) / 4, x * 0, y * 0 + 1], axis=2)
        path = str(self.directory / f"undistort{suffix}.exr")
        writer = oiio.ImageOutput.create(path)
        self.assertTrue(writer.open(path, oiio.ImageSpec(width, 8, 4, oiio.FLOAT)))
        self.assertTrue(writer.write_image(uv))
        self.assertTrue(writer.close())
        return self.np.stack([x, y], axis=2)

    @unittest.skipUnless(EXR, "needs OpenImageIO and OpenColorIO")
    def test_static_gate(self):
        self.setup_matchmove()
        expected = self.write_map()
        solve = self.camera.Matchmove("solve", self.source, 1000)
        self.assertEqual((solve.width, solve.height), (11, 8))
        actual = solve.map(0)
        self.assertEqual(actual.dtype, self.np.float32)
        self.np.testing.assert_allclose(actual, expected, atol=1e-6)
        self.assertIs(actual, solve.map(1))
        with self.assertRaisesRegex(ValueError, "range"):
            solve.map(-1)
        self.source.width = 8
        with self.assertRaisesRegex(ValueError, "raw source"):
            self.camera.Matchmove("solve", self.source, 1000)

    @unittest.skipUnless(EXR, "needs OpenImageIO and OpenColorIO")
    def test_animated_frame_mapping(self):
        self.setup_matchmove(animated=True)
        a = self.write_map(".1001")
        b = self.write_map(".1002", .125)
        solve = self.camera.Matchmove("solve", self.source, 1001)
        self.np.testing.assert_allclose(solve.map(0), a, atol=1e-6)
        self.np.testing.assert_allclose(solve.map(1), b, atol=1e-6)
        self.np.testing.assert_allclose(solve.rotation(1), self.poses[2, :3, :3])
        # Each member must be safe at preflight and again at read time.
        member = self.directory / "undistort.1002.exr"
        moved = member.rename(self.root.parent / "outside.exr")
        member.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "MCP root"):
            self.camera.Matchmove("solve", self.source, 1001)
        with self.assertRaisesRegex(ValueError, "MCP root"):
            solve.map(1)

    @unittest.skipUnless(EXR, "needs OpenImageIO and OpenColorIO")
    def test_bad_undistort(self):
        self.setup_matchmove()
        self.write_map(width=12)
        with self.assertRaisesRegex(ValueError, "undistort"):
            self.camera.Matchmove("solve", self.source, 1000)
        self.write_map(shift=float("nan"))
        solve = self.camera.Matchmove("solve", self.source, 1000)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            solve.map(0)

    def lighting(self, alignment):
        stage = self.root / alignment
        stage.mkdir()
        (stage / "environment.exr").touch()
        self.source.last = 1004
        if alignment == "auto":
            with (stage / "frames.jsonl").open("w") as log:
                for i, frame in enumerate([1001, 1003]):
                    row = dict(frame=frame, world_from_camera=self.poses[i, :3, :3].tolist())
                    print(json.dumps(row), file=log)
        K = self.K if alignment == "auto" else None
        name = self.camera.write_lighting(stage, self.source, K, alignment, 23.976)
        usd = stage.rename(stage.with_suffix(".moved")) / name
        if shutil.which("usdcat"):
            subprocess.run(["usdcat", "--loadOnly", str(usd)], check=True, capture_output=True)
        layer = usd.read_text()
        self.assertIn('defaultPrim = "Lighting"', layer)
        self.assertIn('upAxis = "Y"', layer)
        self.assertIn('def DomeLight "Dome"', layer)
        self.assertIn("asset inputs:texture:file = @./environment.exr@", layer)
        self.assertIn('token inputs:texture:format = "latlong"', layer)
        self.assertIn("xformOp:rotateY = 180", layer)
        self.assertNotIn(str(stage), layer)
        return layer

    def test_static_light_layers_leave_existing_camera_and_timebase(self):
        for alignment in ("fixed", "matchmove"):
            layer = self.lighting(alignment)
            self.assertNotIn("def Camera", layer)
            self.assertNotIn("TimeCode", layer)
            self.assertNotIn("PerSecond", layer)

    @unittest.skipUnless(find_spec("cv2"), "needs OpenCV")
    def test_auto_camera_orientation_samples(self):
        layer = self.lighting("auto")
        self.assertIn("timeCodesPerSecond = 23.976", layer)
        self.assertIn("endTimeCode = 1004", layer)
        self.assertIn("float horizontalApertureOffset = -0.009", layer)
        self.assertIn("float verticalApertureOffset = -0.00375", layer)
        self.assertIn("float verticalAperture = 0.135", layer)
        self.assertIn("float focalLength = 0.2475", layer)
        self.assertIn("quatd xformOp:orient.timeSamples", layer)
        self.assertIn("1001: (1, 0, 0, 0)", layer)
        self.assertNotIn("1002:", layer)
        self.assertNotIn("xformOp:translate", layer)
        values = layer.split("1003: (")[1].split(")")[0]
        # Looking along +X is a negative 90 degree turn around USD's +Y axis.
        self.np.testing.assert_allclose(self.np.fromstring(values, sep=","),
                                        self.np.array([1., 0, -1, 0]) / self.np.sqrt(2))


if __name__ == "__main__":
    unittest.main()
