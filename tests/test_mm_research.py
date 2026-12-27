"""Contracts for research interchange. Does not require CUDA or model files."""

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

READY = all(find_spec(m) for m in ("cv2", "numpy", "scipy", "OpenImageIO"))
if READY:
    import cv2
    import numpy as np


@unittest.skipUnless(READY, "needs matchmove Python packages")
class Scene(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "source"
        self.pre = self.cache / "precompute"
        (self.pre / "frames").mkdir(parents=True)
        self.out = self.root / "delivery"
        self.req = {
            "source": str(self.cache),
            "output": str(self.out),
            "backend": "cache",
            "fps": 25,
            "baseline_m": 1,
        }
        path = patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        )
        path.start()
        self.addCleanup(path.stop)
        import mm_research

        self.job = mm_research.run
        self.poses = np.tile(np.eye(4), (3, 1, 1))
        self.poses[:, :3, 3] = [[4, 2, 1], [4.25, 2, 1], [4.5, 2, 1]]
        self.intr = np.tile([[100.0, 0, 47.5], [0, 100, 31.5], [0, 0, 1]], (3, 1, 1))
        self.intr[0, 0, 0] = 92
        self.save_camera()
        for i in range(3):
            img = np.full((64, 96, 3), (10, 55, 120), np.uint8)
            cv2.imwrite(str(self.pre / "frames" / f"{i:04d}.png"), img)
        np.savez(self.pre / "depth.npz", depth=np.full((3, 64, 96), 3.0, np.float32))

    def save_camera(self):
        np.savez(self.pre / "cameras.npz", cam_c2w=self.poses, intrinsics=self.intr, image_size=[96, 64])

    def test_scale_timing_and_paths(self):
        self.job(self.req, lambda s: None)
        data = json.loads((self.out / "solution.json").read_text())
        self.assertEqual((data["scale"], data["fps"], data["last"]), ("measured_baseline", 25, 2))
        np.testing.assert_allclose(np.array(data["poses"])[:, :3, 3], [[0, 0, 0], [0.5, 0, 0], [1, 0, 0]])
        self.assertGreater(data["width"], 96)
        self.assertTrue((self.out / "redistort.0002.exr").is_file())
        self.assertTrue((self.out / "looks.mtlx").is_file())
        import OpenImageIO as oiio

        plane = oiio.ImageInput.open(str(self.out / "depth/depth.0001.exr"))
        try:
            self.assertEqual(list(plane.spec().channelnames), ["Z"])
            self.assertEqual(plane.spec().format, oiio.FLOAT)
            self.assertAlmostEqual(plane.read_image(oiio.FLOAT)[32, 48, 0], 6)
        finally:
            plane.close()
        with self.assertRaises(ValueError):
            self.job(self.req, lambda s: None)
        self.assertEqual(json.loads((self.out / "solution.json").read_text()), data)

    def test_depth_raster_must_match_manifest(self):
        manifest = {"backend": "vggt", "depth_hw": [64, 96]}
        (self.cache / "video_scene.json").write_text(json.dumps(manifest))
        for shape in ((3, 96, 64), (3, 1, 1), (2, 64, 96)):
            np.savez(self.pre / "depth.npz", depth=np.ones(shape))
            with self.assertRaises(ValueError):
                self.job(self.req, lambda s: None)
            self.assertFalse(self.out.exists())

    def test_incomplete_or_unusable_input_never_publishes(self):
        for req in (dict(self.req, frames=2), dict(self.req, fps=0), dict(self.req, mesh_step=0)):
            with self.assertRaises(ValueError):
                self.job(req, lambda s: None)
        self.poses[:, 0, 3] = 0
        self.save_camera()
        with self.assertRaises(ValueError):
            self.job(self.req, lambda s: None)
        del self.req["baseline_m"]
        (self.pre / "frames/0001.png").unlink()
        with self.assertRaises(ValueError):
            self.job(self.req, lambda s: None)
        self.assertEqual(list(self.root.iterdir()), [self.cache])

    @unittest.skipUnless(find_spec("pxr"), "needs usd-core with 3DGS")
    def test_native_splats_and_surface_variant(self):
        from pxr import Usd, UsdGeom, UsdVol

        if not hasattr(UsdVol, "ParticleField3DGaussianSplat"):
            self.skipTest("requires ParticleField3DGaussianSplat")
        recon = self.cache / "recon"
        (recon / "object").mkdir(parents=True)
        (self.pre / "masks").mkdir()
        points = np.zeros((3, 3, 64, 96), np.float32)
        points[:, 2] = 3
        # A depth edge breaks the tracked topology on the last frame only.
        points[2, 2, :, :40] = 1
        np.savez(self.pre / "pointmaps.npz", pointmaps=points)
        np.savez(self.pre / "scene.npz", cam_c2w=self.poses)
        sample = {"translation": [1, 2, 3], "scale": [1], "rotation_wxyz": [1, 0, 0, 0]}
        params = {
            "aabb": [0, 0, 0, 1, 1, 1],
            "scaling_bias": 0.1,
            "scaling_activation": "softplus",
            "mininum_kernel_size": 0,
            "opacity_bias": 0.25,
        }
        names = [f"{i:04d}.png" for i in range(3)]
        path = recon / "layout.json"
        c = 0.5**0.5
        rotated = dict(sample, rotation_wxyz=[c, 0, 0, c], scale=[1, 1, 1])
        layout = {"frames": names, "layout": [sample, rotated, sample]}
        path.write_text(json.dumps(layout))
        for i, name in enumerate(names):
            mask = np.zeros((64, 96), np.uint8)
            mask[12:52, 18:65] = 255
            cv2.imwrite(str(self.pre / "masks" / name), mask)
            np.savez(
                recon / "object" / f"{i:04d}.npz",
                init_params=json.dumps(params),
                _xyz=[[float(i == 1), 0.0, 0.0]],
                _rotation=np.zeros((1, 4)),
                _scaling=np.zeros((1, 3)),
                _opacity=np.zeros((1, 1)),
                _features_dc=np.zeros((1, 1, 3)),
            )
        np.savez(self.pre / "scene.npz", cam_c2w=self.poses[::-1])
        with self.assertRaisesRegex(ValueError, "poses disagree"):
            self.job(self.req, lambda s: None)
        np.savez(self.pre / "scene.npz", cam_c2w=self.poses)
        sample["scale"] = [1, 2, 1]
        path.write_text(json.dumps(layout))
        with self.assertRaisesRegex(ValueError, "uniform"):
            self.job(self.req, lambda s: None)
        sample["scale"] = [1]
        path.write_text(json.dumps(layout))
        self.job(self.req, lambda s: None)
        stage = Usd.Stage.Open(str(self.out / "scene.usda"))
        parent = stage.GetDefaultPrim()
        which = parent.GetVariantSets().GetVariantSet("subject")
        self.assertEqual(which.GetVariantSelection(), "surface")
        proxy = UsdGeom.Mesh.Get(stage, "/Matchmove/Geometry/actor_subject")
        self.assertTrue(proxy)
        self.assertAlmostEqual(proxy.GetPointsAttr().Get(1)[0][2], -6)
        patch_path = "/Matchmove/Geometry/actor_subject_frame_0002"
        patch = UsdGeom.Mesh.Get(stage, patch_path)
        self.assertTrue(patch)
        self.assertEqual(proxy.ComputeVisibility(1.5), "inherited")
        np.testing.assert_array_equal(proxy.GetPointsAttr().Get(1.5), proxy.GetPointsAttr().Get(1))
        self.assertEqual(proxy.ComputeVisibility(2), "invisible")
        self.assertEqual(patch.ComputeVisibility(2), "inherited")
        self.assertEqual(patch.ComputeVisibility(1), "invisible")
        self.assertEqual(patch.ComputeVisibility(0), "invisible")
        coords = np.asarray(patch.GetPointsAttr().Get(2))
        triangles = np.asarray(patch.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(coords[triangles, 2], axis=1), 0)
        self.assertTrue(which.SetVariantSelection("splats"))
        self.assertFalse(stage.GetPrimAtPath(patch_path).IsActive())
        cloud = UsdVol.ParticleField3DGaussianSplat.Get(stage, "/Matchmove/Subject")
        self.assertTrue(cloud)
        self.assertFalse(stage.GetPrimAtPath("/Matchmove/Geometry/actor_subject").IsActive())
        np.testing.assert_allclose(cloud.GetPositionsAttr().Get(1), [[-1.5, 2, -6]])
        np.testing.assert_allclose(cloud.GetPositionsAttr().Get(2), [[-1, 4, -6]])
        np.testing.assert_allclose(cloud.GetOpacitiesAttr().Get(1), [0.25])
        np.testing.assert_allclose(cloud.GetScalesAttr().Get(0), [[0.2, 0.2, 0.2]], rtol=1e-5)
        q = cloud.GetOrientationsAttr().Get(0)[0]
        self.assertAlmostEqual(abs(q.GetImaginary()[1]), 1)
        self.assertEqual(cloud.GetPositionsAttr().GetTimeSamples(), [0.0, 1.0, 2.0])
        self.assertEqual(stage.GetTimeCodesPerSecond(), 25)
