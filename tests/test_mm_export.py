"""Portable host interchange and opt-in real Blender/Alembic round trips."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = all(find_spec(name) for name in ("numpy", "cv2", "scipy"))
BLENDER = os.getenv("ROTOISFUN_TEST_BLENDER")
if AVAILABLE:
    import cv2
    import numpy as np
    from scipy.spatial.transform import Rotation


@unittest.skipUnless(AVAILABLE, "needs OpenCV, NumPy and scipy")
class MatchmoveExport(unittest.TestCase):
    def setUp(self):
        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        ):
            import mm_export
        self.export = mm_export.export
        self.append_lens_nodes = mm_export.append_lens_nodes
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "temporary"
        self.root.mkdir()
        self.assertTrue(cv2.imwrite(str(self.root / "texture.png"), np.full((4, 4, 4), 241, np.uint8)))
        self.K = np.array([[440, 0, 335.5], [0, 660, 169.5], [0, 0, 1.0]])
        self.poses = np.tile(np.eye(4), (4, 1, 1))
        self.poses[:, 0, 3] = np.arange(4) * 0.15
        angles = np.arange(4)[:, None] * [2, 5, -4]
        self.poses[:, :3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        v = np.array([[-1, -1, 5], [1, -1, 5], [-1, 1, 5], [1, 1, 5]], np.float32)
        f = np.array([[0, 2, 1], [1, 2, 3]], np.int32)
        uv = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], np.float32)
        base = dict(name="background", vertices=v, faces=f, uv=uv, texture="texture.png")
        actor = dict(
            base,
            name="actor",
            samples=np.array([v + [0, -t * 0.2, -2] for t in range(4)]),
            visible=[True, True, True, False],
        )
        self.meshes = [base, actor]

    def publish(self, *formats, blender=None):
        info = self.export(
            self.root,
            self.poses,
            self.K,
            640,
            360,
            1001,
            23.976,
            self.meshes,
            formats=formats,
            blender=blender,
            sensor_width=36,
            emit=lambda _: None,
        )
        self.root = self.root.rename(self.root.with_name("published shot"))
        json.dumps(info, allow_nan=False)
        for filename in info["files"].values():
            self.assertTrue((self.root / filename).exists(), filename)
        return info

    def test_interchange(self):
        info = self.publish("nk", "houdini", "blender")  # USD and OBJ dependencies included
        self.assertEqual(info["animated_meshes"], 1)
        self.assertTrue(info["obj_static_reference"])
        self.assertEqual(info["pixel_aspect"], 1.5)
        self.assertEqual(info["sensor_mm"], [36.0, 13.5])
        np.testing.assert_allclose(info["film_offset_mm"], [-0.9, -0.375])
        for file in ("scene_blender.py", "scene_houdini.py"):
            code = (self.root / file).read_text()
            compile(code, file, "exec")
            self.assertNotIn(str(self.root.parent), code)
        obj = (self.root / "scene.obj").read_text()
        self.assertIn("v -1 1 -5", obj)
        self.assertIn("f 5/5 7/7 6/6", obj)
        self.assertIn("map_Kd texture.png", (self.root / "scene.mtl").read_text())
        nk = (self.root / "scene.nk").read_text()
        self.assertIn("x1004 0.45", nk)
        self.assertIn("x1004 -15", nk)
        self.assertIn("x1004 12", nk)
        self.assertIn("]/scene.obj", nk)
        win = nk.split("win_translate {")[1].split("}")[0]
        np.testing.assert_allclose(list(map(float, win.split())), [-0.05, -0.75 / 36])
        usd = (self.root / "scene.usda").read_text()
        self.assertIn('1004: "invisible"', usd)
        self.assertIn("(0.45, 0, 0, 1)", usd)
        self.assertIn("1003: [(-1, 1.4, -3)", usd)
        self.assertIn("asset inputs:file = @texture.png@", usd)
        self.assertIn("float focalLength = 0.2475", usd)
        if shutil.which("usdchecker"):
            subprocess.run(["usdchecker", str(self.root / "scene.usda")], check=True)

    def test_camera_only(self):
        self.meshes = []
        info = self.publish("nk", "usd")
        self.assertEqual(set(info["files"]), {"nk", "usd"})
        self.assertNotIn("ReadGeo", (self.root / "scene.nk").read_text())

    def test_lens_branches(self):
        self.publish("nk")
        path = self.root / "scene.nk"
        camera = path.read_text()
        for animated in (False, True):
            with self.subTest(animated=animated):
                path.write_text(camera)
                self.append_lens_nodes(self.root, 1001, 1004, animated, plates=animated)
                script = path.read_text()
                self.assertTrue(script.startswith(camera))
                branches = script[len(camera) :].split("Read {")[1:]
                self.assertEqual(len(branches), 3 if animated else 2)
                for branch in branches:
                    self.assertIn("first 1001\n last 1004", branch)
                    self.assertIn("raw true", branch)
                for branch, name in zip(branches, ("Undistort", "Redistort")):
                    suffix = ".####.exr" if animated else ".exr"
                    self.assertIn("]/" + name.lower() + suffix, branch)
                    self.assertIn("}\npush 0\nSTMap {\n inputs 2", branch)
                    self.assertIn("uv rgb\n name " + name, branch)
                if animated:
                    self.assertIn("]/plates/plate.####.exr", branches[-1])

    def test_reject_unsafe_or_inconsistent_inputs(self):
        base, actor = self.meshes
        for changes in (
            dict(name="bad\nname"),
            dict(texture="../texture.png"),
            dict(name="BACKGROUND"),
            dict(visible=[True]),
            dict(samples=actor["samples"][:-1]),
            dict(faces=np.array([[0, 3, 4]])),
        ):
            self.meshes = [base, dict(actor, **changes)]
            with self.subTest(changed=list(changes)), self.assertRaises(ValueError):
                self.publish("usd")
        self.meshes = [base]
        with self.assertRaisesRegex(ValueError, "Blender"):
            self.publish("abc")
        self.poses[-1, 0, 0] = 2.0
        with self.assertRaisesRegex(ValueError, "rigid"):
            self.publish("usd")

    @unittest.skipUnless(BLENDER, "set ROTOISFUN_TEST_BLENDER to a local Blender executable")
    def test_native_roundtrip(self):
        self.publish("blender", "abc", "blend", "nk", "usd", blender=BLENDER)
        self.assertIn("]/scene.abc", (self.root / "scene.nk").read_text())
        pts = [(pose[:3, :3].T @ ([0, 0, 5] - pose[:3, 3])) for pose in self.poses]
        expected = np.asarray(pts) @ self.K.T
        np.save(self.root / "expected.npy", expected[:, :2] / expected[:, 2:])
        reader = self.root / "read.py"
        reader.write_text(_READBACK)
        subprocess.run(
            [
                BLENDER,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(reader),
            ],
            check=True,
            timeout=120,
        )


_READBACK = """
from pathlib import Path
import runpy
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

root = Path(__file__).resolve().parent
expected = np.load(root / "expected.npy")

def check(packed, visibility=True):
    scene = bpy.context.scene
    camera, = [obj for obj in scene.objects if obj.type == "CAMERA"]
    if packed:
        assert any(image.packed_file for image in bpy.data.images)
    for t, target in enumerate(expected):
        scene.frame_set(1001 + t)
        graph = bpy.context.evaluated_depsgraph_get()
        actor = scene.objects["actor"].evaluated_get(graph)
        if visibility:
            assert actor.hide_render == (t == 3)
        if t < 3:
            p = actor.matrix_world @ actor.data.vertices[0].co
            np.testing.assert_allclose(p, [-1, 3, 1+.2*t], atol=1e-5)
        p = world_to_camera_view(scene, camera, Vector((0,5,0)))
        np.testing.assert_allclose([640*p[0]-.5, 360*(1-p[1])-.5], target, atol=.001)

runpy.run_path(str(root / "scene_blender.py"))
check(True)
bpy.ops.wm.open_mainfile(filepath=str(root / "scene.blend"))
check(True)
for fmt in ("abc","usda"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Alembic stores time in seconds. Restore the host raster and timebase on import.
    r = bpy.context.scene.render
    r.fps, r.fps_base = 24, 24/23.976
    r.resolution_x, r.resolution_y, r.pixel_aspect_x = 640, 360, 1.5
    if fmt == "abc":
        bpy.ops.wm.alembic_import(filepath=str(root / "scene.abc"), as_background_job=False)
    else:
        bpy.ops.wm.usd_import(filepath=str(root / "scene.usda"))
    # Blender's USD importer does not map animated visibility to hide_render.
    check(False, visibility=fmt=="abc")
"""


if __name__ == "__main__":
    unittest.main()
