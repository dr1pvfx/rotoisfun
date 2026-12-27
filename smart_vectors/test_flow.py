"""Motion accuracy, discontinuities, occlusion and Nuke channel semantics."""

from pathlib import Path
from fractions import Fraction
import tempfile
import unittest

import cv2 as cv
import numpy as np

from smart_vectors import flow, nuke
from smart_vectors.__main__ import parser, reference_map, run
from smart_vectors.exr import Geometry, frame_rate, write_vectors
from smart_vectors.sources import prepare, sequence, shape_points


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)

    def test_subpixel_rotation_and_camera_jump(self):
        image = np.random.default_rng(42).integers(0, 256, (112, 192), dtype=np.uint8)
        labels = np.zeros_like(image)
        xy = flow.grid(image.shape)
        for matrix in (np.float32([[1, 0, 35.25], [0, 1, -3.5]]),
                       cv.getRotationMatrix2D((96, 56), 7, 1.05)):
            target = cv.warpAffine(image, matrix, (192, 112), borderMode=cv.BORDER_REFLECT)
            f, r = flow.solve(flow.Frame(image, labels), flow.Frame(target, labels))
            roi = np.s_[20:-20, 45:-45]
            for result, transform in [(f, matrix), (r, cv.invertAffineTransform(matrix))]:
                delta = cv.transform(xy, transform) - xy
                err = np.linalg.norm(result[..., :2] - delta, axis=2)
                self.assertLess(np.percentile(err[roi], 95), 0.4)
                self.assertTrue(np.all((result[..., 2] >= 0) & (result[..., 2] <= 1)))

    def test_blank_foreground_needs_either_depth_or_roto(self):
        empty = np.zeros((112, 192), np.uint8)

        def frame(x, y, use_depth):
            mask = empty.copy()
            mask[y:y+52, x:x+66] = 1
            if use_depth:
                return flow.Frame(empty, empty, np.where(mask, 1, 4).astype(np.float32))
            return flow.Frame(empty, mask)

        for use_depth in (False, True):
            f, r = flow.solve(frame(30, 34, use_depth), frame(57, 24, use_depth))
            np.testing.assert_allclose(f[35:85, 31:95, :2] - [27, -10], 0, atol=0.1)
            np.testing.assert_allclose(r[25:75, 58:122, :2] - [-27, 10], 0, atol=0.1)
            self.assertGreater(float(f[50, 72, 2]), 0.4)
            self.assertEqual(float(f[50, 110, 2]), 0)
            self.assertEqual(float(r[50, 40, 2]), 0)
        flat = flow.Frame(empty, empty)
        f, _ = flow.solve(flat, flat)
        self.assertFalse(f[..., 2].any())

    def test_rotation_from_corresponding_spline_keys(self):
        gray = np.zeros((128, 160), np.uint8)
        p = np.float32([[42, 30], [120, 30], [120, 92], [42, 92]])
        q = np.float32([[56, 20], [129, 42], [109, 102], [32, 78]])
        def frame(corners):
            region = cv.fillConvexPoly(gray.copy(), np.int32(corners), 1)
            return flow.Frame(gray, region, anchors={1: ("panel", corners)})

        f, _ = flow.solve(frame(p), frame(q))
        xy = flow.grid(gray.shape)
        expected = cv.perspectiveTransform(xy, cv.getPerspectiveTransform(p, q)) - xy
        delta = np.linalg.norm(f[35:86, 47:115, :2] - expected[35:86, 47:115], axis=2)
        self.assertLess(np.percentile(delta, 95), 0.1)

    def test_held_keys_and_half_pixel_origin(self):
        keys = {"1": {"points": [{"p": [1, 2]}]}, "5": {"points": [{"p": [9, 6]}]}}
        shape = dict(keys=keys)
        scale = np.float32([0.5, 1])
        np.testing.assert_allclose(shape_points(shape, 3, scale), [[2, 3.5]])
        keys["1"]["hold"] = True
        np.testing.assert_allclose(shape_points(shape, 3, scale), [[0, 1.5]])
        np.testing.assert_allclose(shape_points(shape, 6, scale), [[4, 5.5]])

    def test_checked_short_link_recovers_bad_direct_match(self):
        gray = np.zeros((32, 32), np.uint8)
        a = flow.Frame(gray, gray)
        field = np.zeros((32, 32, 3), np.float32)
        link = field.copy()
        link[:] = [2, 0, 0.95]
        result = reference_map(a, a, field, link, link, a)
        np.testing.assert_allclose(result[10, 10], [4, 0, 0.9025], atol=1e-5)
        self.assertFalse(result[:, 28:].any())
        b = flow.Frame(gray, gray + 1)
        self.assertFalse(reference_map(a, b, field, link, link, a).any())

    def test_subpixel_link_never_blends_across_roto_or_depth(self):
        blank = np.zeros((32, 64), np.uint8)
        mask = blank.copy()
        mask[:, 24:] = 1
        previous = np.zeros((*blank.shape, 3), np.float32)
        previous[:] = [16, 0, 1]
        previous[:, :24, 0] = -20
        direct = np.zeros_like(previous)
        step = np.full_like(previous, [-0.375, 0, 1])
        for frame in [flow.Frame(blank, mask), flow.Frame(blank, blank, np.float32(mask * 5 + 1))]:
            result = reference_map(frame, frame, direct, step, previous, frame)
            np.testing.assert_array_equal(result[10, 24], [0, 0, 0])
            np.testing.assert_allclose(result[10, 25], [15.625, 0, 1])

    def test_grade_diagnostics_and_overlapping_splits_do_not_steal_the_surface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = Geometry(96, 64)
            names = ["R", "G", "B", "Z", "depth_near.A", "depth_disagree.A", "all.A", "hero.A"]
            for f in (1, 2):
                pixels = np.ones((64, 96, len(names)), np.float32)
                pixels[..., -1] = 0
                pixels[10:44, f*16:f*16+40, -1] = 1
                write_vectors(root / f"master.{f}.exr", g, names, [pixels], Fraction(24000, 1001))
            args = parser().parse_args([str(root / "master.%d.exr"), "--first", "1",
                                        "--last", "2", "--surface", "hero",
                                        "--output", str(root / "vectors")])
            shot = prepare(args, root)
            self.assertEqual(shot.masks, ("hero.A", "all.A"))
            self.assertEqual(shot.fps, Fraction(24000, 1001))
            self.assertEqual(frame_rate(root / "master.1.exr"), shot.fps)
            self.assertEqual(shot.frame(1).labels[24, 40], 1)
            a, _ = flow.solve(shot.frame(1), shot.frame(2))
            np.testing.assert_allclose(a[24, 40, :2], [16, 0], atol=0.1)
            args.mask = ["all", "hero", "depth_near"]
            self.assertEqual(prepare(args, root).masks, ("all.A", "hero.A", "depth_near.A"))

    def test_surface_padding_changes_only_the_dedicated_ring(self):
        labels = np.zeros((48, 96), np.uint8)
        labels[10:35, 10:60] = 1
        a = np.full((*labels.shape, 3), [0, 0, 1], np.float32)
        a[labels == 1] = [16, 0, 0.9]
        flow.extend_surface(labels, 1, {1: a})
        np.testing.assert_allclose(a[12, 59], [16, 0, 0.9])
        np.testing.assert_allclose(a[12, 76], [16, 0, 0])
        np.testing.assert_allclose(a[12, 88], [0, 0, 1])

    def test_joint_upsampling_preserves_motion_boundary_and_full_scale(self):
        labels = np.zeros((4, 6), np.uint8)
        labels[:, 3:] = 1
        g = Geometry(12, 8, 24, -4, 1.5)
        high = np.repeat(np.repeat(labels, 2, axis=0), 2, axis=1)
        field = np.zeros((4, 6, 3), np.float32)
        field[labels > 0] = [2, -1, 0.8]
        f = flow.Frame(labels, labels)
        guides = (high, None, high.astype(np.float32))
        result = next(nuke.strips(g, f, guides, {1: field}, [1], field))
        self.assertEqual(result[4, 5, 6], 0)
        np.testing.assert_allclose(result[4, 6, 4:], [0, 0, -4, -2, 0, 0.8])
        np.testing.assert_allclose(result[4, 6, :4], [10.5 / 12, 1 - 2.5 / 8, 0.8, 1])

    def test_sequence_and_alignment_failure_leave_no_output(self):
        self.assertEqual(sequence("a.%04d.png", -2), Path("a.-002.png"))
        self.assertEqual(sequence("a.####.exr", 10001), Path("a.10001.exr"))
        for bad in ["still.exr", "x.####.%04d.exr"]:
            with self.assertRaises(ValueError):
                sequence(bad, 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in [1, 2]:
                write_vectors(root / f"master.{i}.exr", Geometry(48, 48, x=i), list("RGB"),
                              [np.zeros((48, 48, 3), np.float32)])
            args = parser().parse_args([str(root / "master.%d.exr"), "--first", "1",
                                        "--last", "2", "--output", str(root / "output")])
            with self.assertRaisesRegex(ValueError, "misaligned"):
                run(args)
            self.assertEqual(len(list(root.iterdir())), 2)
            args.output.mkdir()
            (args.output / "keep").touch()
            with self.assertRaises(ValueError):
                run(args)
            self.assertTrue((args.output / "keep").is_file())


if __name__ == "__main__":
    unittest.main()
