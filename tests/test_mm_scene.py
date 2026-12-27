"""Measured projection support and animated geometry from synthetic RGB-D shots."""

from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = all(find_spec(name) for name in ("numpy", "cv2", "scipy"))
if AVAILABLE:
    import cv2
    import numpy as np


@unittest.skipUnless(AVAILABLE, "needs OpenCV, NumPy and scipy")
class Scene(unittest.TestCase):
    def setUp(self):
        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]
        ):
            import mm_scene
        self.module = mm_scene
        dest = tempfile.TemporaryDirectory()
        self.addCleanup(dest.cleanup)
        self.root = Path(dest.name)
        self.h, self.w = 54, 80
        self.K = np.array([[80.0, 0, 40.2], [0, 137.0, 25.8], [0, 0, 1.0]])
        self.poses = np.tile(np.eye(4)[None], (3, 1, 1))
        self.depths = np.full((3, self.h, self.w), 4.0, np.float32)
        self.masks = np.zeros_like(self.depths, bool)
        self.valid = np.ones((self.h, self.w), bool)
        self.rgb = np.random.default_rng(42).integers(0, 256, (3, self.h, self.w, 3), dtype=np.uint8)
        self.actors = {}
        self.points = np.zeros((0, 3))
        self.originals = None

    def build(self, *, reference=0, step=4, clean=True, **kwargs):
        result = self.module.reconstruct(
            self.root,
            self.rgb,
            self.masks,
            self.depths,
            self.K,
            self.poses,
            self.points,
            actors=self.actors,
            first=1001,
            step=step,
            reference=reference,
            clean=clean,
            emit=lambda _: None,
            valid=self.valid,
            originals=self.originals,
            **kwargs,
        )
        json.dumps(result["qc"], allow_nan=False)
        for mesh in result["meshes"]:
            f, v = mesh["faces"], mesh["vertices"]
            self.assertTrue(np.isfinite(v).all())
            self.assertTrue(np.isfinite(mesh["uv"]).all())
            self.assertTrue((mesh["uv"] >= 0).all() and (mesh["uv"] <= 1).all())
            self.assertTrue(0 <= f.min() and f.max() < len(v))
            self.assertTrue((self.root / mesh["texture"]).is_file())
        return result["qc"], {m["name"]: m for m in result["meshes"]}

    def read(self, name):
        return cv2.imread(str(self.root / name), cv2.IMREAD_UNCHANGED)

    def test_masked_foreground_reveals_measured_pixels_and_projection_coordinates(self):
        # Translation of 0.4 at 4 m produces exactly eight pixels of parallax.
        self.poses[:, 0, 3] = [-0.4, 0.0, 0.4]
        self.rgb[1] = 192
        self.masks[1, 12:35, 20:44] = True
        self.depths[1, 12:35, 20:44] = 1.5
        qc, meshes = self.build(reference=1)
        self.assertEqual(qc["clean"]["revealed_pixels"], 23 * 24)
        self.assertEqual(qc["clean"]["source_pixels"], {"1001": 23 * 24})
        self.assertEqual(qc["clean"]["holes_pixels"], 0)
        self.assertGreater(qc["fused_vertices"], 0)
        image = self.read(qc["projection"])
        np.testing.assert_array_equal(image[12:35, 20:44, 2::-1], self.rgb[0, 12:35, 28:52])
        np.testing.assert_array_equal(image[~self.masks[1], :3], 192)
        np.testing.assert_array_equal(image[:, :, 3], 255)
        self.assertGreater(len(meshes), 1)
        for m in meshes.values():
            pts = m["vertices"]
            np.testing.assert_allclose(pts[:, 2], 4.0, atol=1.0e-5)
            a, b, c = pts[m["faces"]].transpose(1, 0, 2)
            self.assertTrue((np.cross(b - a, c - a)[:, 2] < 0).all())
        m = meshes["background"]
        pix = m["vertices"] @ self.K.T
        xy = pix[:, :2] / pix[:, 2, None]
        uv = (xy + 0.5) / [self.w, self.h]
        uv[:, 1] = 1 - uv[:, 1]
        np.testing.assert_allclose(m["uv"], uv, atol=1.0e-6)
        self.assertTrue(any((m["vertices"][:, 0] > 2.0).any() for m in meshes.values()))

    def test_unseen_holes_exclude_overscan_and_projection_never_reads_masked_pixels(self):
        self.valid[:3, :] = False
        self.masks[:, 20:25, 30:36] = True
        qc, meshes = self.build()
        self.assertEqual(qc["clean"]["holes_pixels"], 30)
        self.assertEqual(qc["clean"]["revealed_pixels"], 0)
        self.assertFalse(self.read(qc["clean"]["holes"])[:3].any())
        self.assertFalse(self.read(qc["projection"])[20:25, 30:36].any())
        self.assertFalse(self.read(qc["projection"])[:3].any())
        self.assertEqual(set(meshes), {"background"})

    def test_backward_projection_vetoes_masked_bilinear_taps(self):
        self.poses[1:, 0, 3] = 0.025
        self.masks[0, 20, 20] = True
        self.masks[1:, 20, 19] = True
        self.masks[1:, 20, 21] = True
        qc, _ = self.build()
        self.assertEqual(qc["clean"]["holes_pixels"], 1)
        self.assertEqual(self.read(qc["projection"])[20, 20, 3], 0)

    @unittest.skipUnless(find_spec("OpenImageIO"), "needs OpenImageIO")
    def test_float_clean_preserves_hdr_negative_and_interpolates_in_original_space(self):
        import OpenImageIO as oiio

        self.poses[1:, 0, 3] = 0.025
        self.masks[0, 20:22, 16:30] = True
        self.masks[:, 24:30, 12:16] = True
        self.originals = np.random.default_rng(2).uniform(-4, 7, self.rgb.shape).astype(np.float32)
        qc, _ = self.build()
        src = oiio.ImageInput.open(str(self.root / qc["clean"]["original_rgb"]))
        self.assertTrue(src)
        try:
            self.assertEqual(src.spec().format.basetype, oiio.FLOAT)
            rgba = src.read_image(oiio.FLOAT)
        finally:
            src.close()
        np.testing.assert_array_equal(rgba[~self.masks[0], :3], self.originals[0, ~self.masks[0]])
        expected = 0.5 * (self.originals[1, 20:22, 15:29] + self.originals[1, 20:22, 16:30])
        np.testing.assert_allclose(rgba[20:22, 16:30, :3], expected, atol=3e-5)
        np.testing.assert_array_equal(rgba[24:30, 12:16], 0)
        np.testing.assert_array_equal(rgba[:, :, 3], self.read(qc["clean"]["coverage"]) > 0)

    def test_depth_ridge_between_grid_vertices_cannot_be_bridged(self):
        self.depths[:, :, 17] = 1.5
        self.depths[:, :, 39] = 0
        self.depths[:, :, 58] = 1_000_000
        _, meshes = self.build(step=8, clean=False)
        m = meshes["background"]
        pix = m["vertices"] @ self.K.T
        x = (pix[:, 0] / pix[:, 2])[m["faces"]]
        # A one-pixel ridge can now form its own half-pixel-bounded surface,
        # but a face cannot bridge across it or either unsupported interval.
        for gap in (17, 39, 58):
            over = (x.min(axis=1) < gap) & (x.max(axis=1) > gap)
            if gap == 17:
                self.assertTrue(over.any())
                self.assertTrue((abs(x[over] - gap) < 0.50001).all())
                np.testing.assert_allclose(m["vertices"][m["faces"][over], 2], 1.5)
            else:
                self.assertFalse(over.any())

    def test_adjacent_thin_reveals_survive_coarse_patch_sampling(self):
        # Both views expose one column behind an occluder. The two
        # columns share a coarse grid cell but neither covers the other.
        self.depths[:] = 1.5
        self.depths[1, :, 17] = 4.0
        self.depths[2, :, 18] = 4.0
        qc, meshes = self.build(step=8, clean=False)
        self.assertGreater(qc["edge_refinement"]["patch_quads"], 0)
        for i, col in enumerate((17, 18), 1):
            m = meshes[f"patch_{i:04d}"]
            pts = m["vertices"] @ self.K.T
            np.testing.assert_allclose(pts[:, 2], 4.0)
            x = pts[:, 0] / pts[:, 2]
            np.testing.assert_allclose([x.min(), x.max()], [col - 0.5, col + 0.5], atol=0.0001)

    def test_refined_silhouette_reaches_half_pixels_without_covering_holes(self):
        self.depths[:, :, :23] = 1.5
        self.depths[:, 12:17, 14:18] = 0
        qc, meshes = self.build(step=8, clean=False)
        stats = qc["edge_refinement"]
        self.assertGreater(stats["edge_quads"], 0)
        self.assertEqual(stats["skipped_regions"], 0)
        m = meshes["background"]
        pts = m["vertices"] @ self.K.T
        xy = pts[:, :2] / pts[:, 2, None]
        triangles = xy[m["faces"]]
        z = m["vertices"][m["faces"], 2]
        np.testing.assert_allclose(z.min(axis=1), z.max(axis=1))
        self.assertAlmostEqual(float(triangles[z[:, 0] < 2, :, 0].max()), 22.5, places=4)
        self.assertAlmostEqual(float(triangles[z[:, 0] > 2, :, 0].min()), 22.5, places=4)
        # Exact projected area excludes the 5x4 hole, including half pixels.
        a, b, c = triangles.transpose(1, 0, 2)
        u, v = b - a, c - a
        areas = 0.5 * (u[:, 1] * v[:, 0] - u[:, 0] * v[:, 1])
        self.assertTrue((areas > 0).all())
        self.assertAlmostEqual(areas.sum(), self.w * self.h - 20, delta=0.003)

    def test_refinement_stops_with_diagnostic_at_budget(self):
        d = self.depths[0]
        d[:, ::2] = 1.5
        cols, rows = np.array([0, self.w - 1]), np.array([0, self.h - 1])
        qc = {}
        result = self.module._refine_edges(d, cols, rows, np.ones((1, 1), bool), qc, 32)
        self.assertGreater(qc["skipped_regions"], 0)
        self.assertLessEqual(len(result[0]), 32)

    def test_metric_fusion_rejects_occluded_and_inconsistent_layers(self):
        self.depths[1] = 4.12
        self.depths[2] = 1.8
        self.masks[1, :, 40:] = True
        qc, meshes = self.build()
        m = meshes["background"]["vertices"]
        pix = m @ self.K.T
        x = (pix[:, 0] / pix[:, 2]).round()
        np.testing.assert_allclose(m[x < 40, 2], 4.06, atol=1e-5)
        np.testing.assert_allclose(m[x >= 40, 2], 4.0, atol=1e-5)
        self.assertEqual(qc["fused_vertices"], int((x < 40).sum()))

    def test_sparse_fallback_respects_observation_hull(self):
        self.depths = None
        self.poses[1:, 0, 3] = 0.2
        y, x = np.mgrid[8:50:6, 8:74:6]
        self.points = (
            np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))) @ np.linalg.inv(self.K).T * 4
        )
        self.actors["car"] = np.ones_like(self.masks, np.float32)
        self.masks[0, 20:24, 32:36] = True
        self.masks[0, 0:4, 0:4] = True
        qc, meshes = self.build()
        self.assertEqual(qc["method"], "sparse_delaunay")
        self.assertEqual(qc["clean"]["revealed_pixels"], 16)
        self.assertEqual(qc["clean"]["holes_pixels"], 16)
        self.assertEqual(qc["actors"]["car"]["status"], "requires_depth")
        np.testing.assert_allclose(meshes["background"]["vertices"][:, 2], 4, atol=1e-5)

    def test_no_baseline_can_recover_color_without_inventing_a_surface(self):
        self.depths = None
        self.masks[0, 20:25, 30:36] = True
        qc, meshes = self.build()
        self.assertFalse(meshes)
        self.assertEqual(qc["clean"]["occlusion"], "rotation_only")
        self.assertEqual(qc["clean"]["revealed_pixels"], 30)

    def test_actor_flows_in_world_coordinates_and_hides_during_absence(self):
        self.poses[1, 0, 3] = 0.125
        actor = np.zeros_like(self.masks, np.float32)
        actor[0, 8:34, 10:31] = 1
        actor[1, 8:34, 16:37] = 1
        self.masks |= actor > 0
        self.depths[actor > 0] = 2.0
        self.rgb[1] = np.roll(self.rgb[0], 6, axis=1)
        self.actors["hero"] = actor
        qc, meshes = self.build()
        proxy = meshes["actor_hero"]
        self.assertEqual(proxy["visible"], [True, True, False])
        self.assertEqual(qc["actors"]["hero"]["hidden_frames"], [1003])
        self.assertGreater(qc["actors"]["hero"]["tracked_vertices"][1], 0)
        a, b, hidden = proxy["samples"]
        self.assertGreater(len(a), 10)
        self.assertAlmostEqual(float(np.median((b - a)[:, 0])), 0.275, delta=0.003)
        self.assertTrue((hidden == hidden[0]).all())
        np.testing.assert_allclose(proxy["vertices"], a)

    def test_actor_discontinuity_is_hidden_instead_of_projecting_stretched_faces(self):
        actor = np.zeros_like(self.masks, np.float32)
        actor[:, 8:34, 10:31] = 1
        self.masks |= actor > 0
        self.depths[actor > 0] = 2.0
        self.depths[1, 8:34, 20:31] = 4.0
        self.actors["car"] = actor
        self.rgb[1:] = self.rgb[0]
        qc, meshes = self.build()
        self.assertEqual(meshes["actor_car"]["visible"], [True, False, True])
        self.assertEqual(qc["actors"]["car"]["rejected"], {"1002": "depth_discontinuity"})

    def test_actor_labels_cannot_escape_or_overwrite_textures(self):
        self.masks[:, 8:34, 10:31] = True
        self.actors = {name: self.masks for name in ("../../car", "..//.//caR", "../../CaR")}
        _, meshes = self.build()
        names = [name for name in meshes if name.startswith("actor_")]
        self.assertEqual(len(set(n.lower() for n in names)), 3)
        for name in names:
            self.assertRegex(name, r"^[A-Za-z0-9_]+$")
            self.assertEqual(meshes[name]["texture"], f"projections/{name}.png")

    def test_rigid_car_world_motion_rejects_bad_depth_and_reacquires_after_occlusion(self):
        actor = np.zeros_like(self.masks, np.float32)
        actor[0, 8:34, 10:31] = 1
        actor[2, 8:34, 16:37] = 1
        self.masks |= actor > 0
        self.depths[actor > 0] = 2.0
        self.depths[2, 8:34, 16:20] = 4.0
        self.rgb[2] = np.roll(self.rgb[0], 6, axis=1)
        self.actors["car"] = actor
        self.poses[2, 0, 3] = 0.125
        qc, meshes = self.build(rigid=["car"])
        car = meshes["actor_car"]
        self.assertEqual(car["visible"], [True, False, True])
        fit = qc["actors"]["car"]["rigid_frames"]
        self.assertEqual(fit["1002"]["status"], "absent")
        self.assertIsNone(fit["1002"]["world_from_anchor"])
        data = fit["1003"]
        self.assertGreater(data["coverage"], 0.7)
        self.assertLess(data["inliers"], data["tracks"])
        self.assertLess(data["rmse_px"], 0.1)
        self.assertLess(data["rmse_world"], 0.01)
        T = np.asarray(data["world_from_anchor"])
        np.testing.assert_allclose(T[:3, 3], [0.275, 0, 0], atol=0.005)
        self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0, places=6)
        np.testing.assert_allclose(
            car["samples"][2], car["vertices"] @ T[:3, :3].T + T[:3, 3], atol=2e-6
        )

    def test_rigid_silhouette_refinement_preserves_pixel_area_including_interior_holes(self):
        actor = np.zeros_like(self.masks, np.float32)
        actor[:, 13:43, 11:64] = 1
        actor[:, 8:13, 20:48] = 1
        actor[:, 8, 20:23] = 0
        actor[:, 20:24, 32:36] = 0
        self.masks |= actor > 0
        self.actors["car"] = actor
        self.rgb[1:] = self.rgb[0]
        self.depths[self.masks] = 2.0
        qc, meshes = self.build(rigid=["car"])
        car = meshes["actor_car"]
        info = qc["actors"]["car"]
        self.assertEqual(info["edge_refinement"]["skipped_regions"], 0)
        self.assertGreater(info["vertices"], info["tracking_vertices"])
        self.assertTrue(all(car["visible"]))
        # The unmodified anchor and its tracked copies must preserve footprint,
        # including the roof corners and the transparent window.
        for vertices in car["samples"]:
            p = vertices @ self.K.T
            xy = p[:, :2] / p[:, 2, None]
            a, b, c = xy[car["faces"]].transpose(1, 0, 2)
            u, v = b - a, c - a
            area = (u[:, 1] * v[:, 0] - u[:, 0] * v[:, 1]) * 0.5
            self.assertTrue((area > 0).all())
            self.assertAlmostEqual(area.sum(), actor[0].sum(), delta=0.01)

    def test_rigid_fit_survives_rotation_and_outliers_without_scaling(self):
        y, x = np.mgrid[8:44:2, 18:64:2]
        uv = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        depth = self.depths[0]
        dest = self.module._lift(uv[:, 0], uv[:, 1], depth[y, x].ravel(), self.K, np.eye(4))
        R = cv2.Rodrigues(np.array([0.11, 0.07, -0.16]))[0]
        t = np.array([0.08, -0.1, 0.01])
        xyz = (dest - t) @ R
        depth[y.ravel()[::4], x.ravel()[::4]] = 0.75
        result, stats = self.module._rigid_fit(
            xyz, uv, np.ones(len(xyz), bool), depth, self.valid, self.K, np.eye(4)
        )
        self.assertEqual(stats["status"], "fitted")
        self.assertAlmostEqual(stats["coverage"], 0.75, delta=0.01)
        np.testing.assert_allclose(result[0], dest, atol=2.0e-6)
        T = np.asarray(stats["world_from_anchor"])
        np.testing.assert_allclose(T[:3, :3], R, atol=1.0e-6)
        np.testing.assert_allclose(T[:3, 3], t, atol=1.0e-6)

    def test_no_rigid_solve_can_be_derived_from_bounds_alone(self):
        actor = np.zeros_like(self.masks, np.float32)
        actor[:, 8:34, 10:31] = 1.0
        self.rgb.fill(128)
        self.masks |= actor > 0
        self.actors["car"] = actor
        qc, meshes = self.build(rigid=["car"])
        self.assertEqual(meshes["actor_car"]["visible"], [True, False, False])
        self.assertEqual(qc["actors"]["car"]["rejected"]["1002"], "insufficient_tracks")
        with self.assertRaisesRegex(ValueError, "Rigid labels"):
            self.build(rigid=["unknown"])

    def test_zoom_reveals_only_from_each_source_frame_valid_gate(self):
        self.valid[:, :16] = False
        self.poses[1:, 0, 3] = 0.4
        self.masks[0, 16:30, 18:22] = True
        self.masks[1:, 16:20, :16] = True
        qc, _ = self.build(animated_gate=True)
        self.assertEqual(qc["clean"]["revealed_pixels"], 40)
        self.assertEqual(qc["clean"]["holes_pixels"], 16)
        np.testing.assert_array_equal(
            self.read(qc["projection"])[20:30, 18:22, 2::-1], self.rgb[1, 20:30, 10:14]
        )

    def test_invalid_frame_counts_are_rejected(self):
        self.actors["bad"] = self.masks[:2]
        with self.assertRaisesRegex(ValueError, "frame count"):
            self.build()
