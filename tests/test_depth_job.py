"""Verify external metric Z through the grading worker and actual EXR readback."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import test_grade_prep as fixture
else:
    import test_grade_prep as fixture

if fixture.AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio


@unittest.skipUnless(fixture.AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class DepthJob(unittest.TestCase):
    # Share the real grading fixture without inheriting its test methods.
    write = fixture.GradePrep.write
    read = fixture.GradePrep.read
    submit = fixture.GradePrep.submit
    delivery = fixture.GradePrep.delivery

    def setUp(self):
        fixture.GradePrep.setUp(self)
        self.shot.pop("masks")
        self.z = np.broadcast_to(np.array(
            [.01234567, 1.75, 1.875, 2, 2.125, 2.25, 7.75, 7.875, 8, 8.125, 8.25, 78001.75],
            dtype=np.float32), self.key.shape)
        self.write("z.exr", self.z[..., None], "Z")

    def qc(self, row):
        path = self.out / row["grading"]["qc_file"]
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_video_schedule_and_lens_validation(self):
        opts = dict(preset="depth", depth_model="vda-small", display_ready=True, dry_run=True)
        plan = self.submit(self.shot, **opts)["preview"][0]["depth"]
        self.assertEqual((plan["window"], plan["overlap"], plan["strength"]), (32, 10, 0))
        self.assertNotIn("license_notice", plan)
        big = dict(depth_size=518, depth_encoder_batch=4, depth_precision="bf16", depth_device="cuda")
        tuned = self.submit(self.shot, **opts, **big)["preview"][0]["depth"]
        self.assertEqual((tuned["input_size"], tuned["encoder_batch"], tuned["precision"]), (518, 4, "bf16"))
        for bad in (dict(depth_window=16), dict(depth_overlap=5), dict(depth_focal_px=512),
                    dict(depth_model="metric-anything"), dict(depth_size=513), dict(depth_size=1022),
                    dict(depth_model="depth-pro", depth_size=504), dict(depth_encoder_batch=33),
                    dict(depth_precision="bf16"), dict(depth_device="cuda", depth_precision="fp8"),
                    dict(depth_model="v2-indoor", depth_focal_px=500),
                    dict(depth_model="v2-outdoor", depth_window=32)):
            with self.assertRaises(ValueError):
                self.submit(self.shot, **(opts | bad))

    @unittest.skipUnless(find_spec("cv2"), "needs OpenCV")
    def test_hint_channels_preserve_artist_and_depth_and_allow_subset(self):
        shot = dict(self.shot, masks={"subject": "key.exr"}, depth_source="z.exr")
        for bad in (dict(depth_hint="depth_near"), dict(depth_hint="missing"),
                    dict(depth_hint_radius=4), dict(depth_hint="subject", depth_hint_radius=0),
                    dict(depth_hint="subject", depth_hint_radius=True)):
            with self.assertRaises(ValueError):
                self.submit(shot, dry_run=True, **bad)
        opts = dict(depth_hint="subject", depth_hint_radius=2, bits=32)
        subset = dict(shot, id="subset", aperture=[1, 0, 10, 8])
        dry = self.submit(subset, channels=["depth_disagree"], dry_run=True, **opts)
        self.assertEqual(dry["layers"], ["depth_disagree"])
        row, = self.delivery(self.submit(shot, **opts))
        _, planes = self.read(row, 1001)
        for ch in ("Z", "depth_raw.Z"):
            np.testing.assert_array_equal(planes[ch], self.z)
        np.testing.assert_array_equal(planes["subject.A"], self.key)
        flipped = (self.key >= .5) != planes["depth_candidate.A"]
        np.testing.assert_array_equal(planes["depth_disagree.A"], flipped)
        self.assertEqual(self.qc(row)[0]["depth"]["hint"]["changed_pixels"], int(flipped.sum()))
        self.out = self.out.with_name("subset")
        row, = self.delivery(self.submit(subset, channels=["depth_disagree"], **opts))
        self.assertIn("depth_disagree.A", self.read(row, 1001)[1])

    def test_video_delay_flush_and_cut_keep_predictions_paired_with_sources(self):
        import depth_job
        streams = []
        for i in range(7):
            rgba = np.ones_like(self.grey)
            rgba[..., 0] = (16 + 4*i) / 255
            self.write(f"motion.{i:04d}.exr", rgba)

        class Delayed:
            def stream(self, plan):
                streams.append([])
                return streams[-1]

            def predictions(self, plan, stream, rgb=None):
                if rgb is not None:
                    stream.append(rgb[..., 0].astype(np.float32))
                    if len(stream) < plan.window:
                        return
                keep = plan.overlap if rgb is not None else 0
                while len(stream) > keep:
                    yield stream.pop(0), {"model": plan.name}

        shot = dict(id="edit", source="motion.####.exr", first=0, last=6, cuts=[4])
        settings = dict(preset="depth", depth_model="depth-pro-2-s", depth_window=3,
                        depth_overlap=1, display_ready=True, mode="source", bits=32)
        with patch.object(depth_job.Plan, "validate_model"), \
                patch.object(depth_job.Engines, "get", return_value=Delayed()):
            row, = self.delivery(self.submit(shot, **settings))
        self.assertEqual(streams, [[], []])
        self.assertEqual([q["depth"]["reset"] for q in self.qc(row)],
                         ["first", None, None, None, "cut", None, None])
        for i in range(7):
            _, saved = self.read(row, i)
            np.testing.assert_array_equal(saved["Z"], 16 + 4*i)
            np.testing.assert_array_equal(np.rint(saved["R"]*255), saved["depth_raw.Z"])

    def test_external_only_no_rgb_decode_or_color_view(self):
        args = dict(preset="depth", source=str(self.media / "plate.exr"), first=1001,
                    depth_source=str(self.media / "z.exr"), packs=True)
        with patch("grade_exr.read_source", side_effect=AssertionError("unexpected RGB decode")), \
                patch("model_color.view_rgb", side_effect=AssertionError("unexpected RGB view")):
            pre = self.submit(dry_run=True, **args)
            self.assertTrue(pre["ready"])
            self.assertIsNone(pre["preview"][0]["view"])
            self.assertEqual(pre["depth_models"], ["exr"])
            self.assertEqual(pre["missing_depth"], [])
            self.assertEqual(pre["raw_bytes"], self.z.size * (11 * 2 + 2 * 4))
            self.assertFalse(self.out.exists())
            result = self.submit(**args)
        row, = json.loads(Path(result["delivery"]).read_text())["shots"]
        plan = row["grading"]["depth"]
        self.assertEqual((plan["near"], plan["far"], plan["feather"], plan["strength"]),
                         (2., 8., .25, 0.))
        spec, saved = self.read(row, 1001)
        for name in ("Z", "depth_raw.Z"):
            self.assertEqual(spec.channelformat(spec.channelnames.index(name)), oiio.FLOAT)
            np.testing.assert_array_equal(saved[name], self.z)
        near = np.broadcast_to([1., 1., .75, .5, .25, 0, 0, 0, 0, 0, 0, 0], self.z.shape)
        far = np.broadcast_to([0., 0, 0, 0, 0, 0, 0, .25, .5, .75, 1, 1], self.z.shape)
        _, pack = self.read(row, 1001, 1)
        self.assertEqual(set(pack), set("RGBA"))
        for channel, name, want in zip("RGB", ("depth_near", "depth_mid", "depth_far"),
                                       (near, 1 - near - far, far)):
            self.assertEqual(spec.channelformat(spec.channelnames.index(name + ".A")), oiio.HALF)
            for actual in (saved[name + ".A"], saved[channel], pack[channel]):
                np.testing.assert_array_equal(actual, want)
        np.testing.assert_array_equal(saved["A"], 0)
        np.testing.assert_array_equal(pack["A"], 1)

    def test_per_shot_z_numbering_aperture_cuts_and_untagged_source_passthrough(self):
        # A cropped AOV covers the active region of a larger, offset display.
        full = (-4, 2, 12, 8)
        for i in range(3):
            self.write(f"src.{101+i:04}.exr", self.grey + i, origin=full[:2], full=full, aspect=1.5)
            part = np.full((6, 8, 2), 99, dtype=np.float32)
            part[..., 1] = i + .5
            self.write(f"z.{51+i:04}.exr", part, ["Z", "camera.Z"], origin=(-2, 3),
                       full=full, aspect=1.5)
        cut = dict(id="cut", source="src.####.exr", first=101, last=103, cuts=[103],
                   aperture=[2, 1, 8, 6], depth_source="z.%04d.exr", depth_first=51,
                   depth_channel="camera.Z", depth_near=1, depth_far=2, depth_feather=0)
        still = dict(self.shot, depth_source="z.exr", masks={"hair": "key.exr"})
        with patch("model_color.view_rgb", side_effect=AssertionError("unexpected RGB view")):
            result = self.submit(cut, still, mode="source", preset="depth", bits=32)
        row, other = self.delivery(result)
        self.assertEqual(result["verified_files"], 4)
        self.assertEqual([item["depth"]["reset"] for item in self.qc(row)], ["first", None, "cut"])
        self.assertEqual(self.qc(other)[0]["depth"]["reset"], "first")
        self.assertEqual(other["grading"]["depth"]["near"], 2)
        _, saved = self.read(other, 1001)
        np.testing.assert_array_equal(saved["hair.A"], self.key)
        np.testing.assert_array_equal(saved["Z"], self.z)
        active = np.zeros_like(self.key)
        active[1:7, 2:10] = 1
        for i in range(3):
            spec, saved = self.read(row, 101+i)
            self.assertEqual((spec.x, spec.y, spec.width, spec.height), full)
            self.assertEqual(spec.get_float_attribute("PixelAspectRatio"), 1.5)
            np.testing.assert_array_equal(np.dstack([saved[c] for c in "RGBA"]), self.grey + i)
            for name in ("Z", "depth_raw.Z"):
                np.testing.assert_array_equal(saved[name], active * (i + .5))
            for j, channel in enumerate(("depth_near.A", "depth_mid.A", "depth_far.A")):
                np.testing.assert_array_equal(saved[channel], active if i == j else 0)

    @unittest.skipUnless(find_spec("cv2"), "optional OpenCV temporal filter")
    def test_temporal_history_never_overwrites_raw_and_resets_at_cut(self):
        distances = [4., 4.04, 4.08]
        for i, z in enumerate(distances):
            self.write(f"src.{i}.exr", self.grey)
            self.write(f"z.{i}.exr", np.full((8, 12, 1), z), "Z")
        shot = dict(id="shot", source="src.#.exr", first=0, last=2, cuts=[2], depth_source="z.#.exr")
        result = self.submit(shot, preset="depth", depth_strength=.5, display_ready=True)
        row, = self.delivery(result)
        for i, z in enumerate(distances):
            _, saved = self.read(row, i)
            np.testing.assert_array_equal(saved["depth_raw.Z"], np.float32(z))
            if i == 1:
                self.assertTrue((saved["Z"] > 4).all() and (saved["Z"] < np.float32(z)).all())
            else:
                np.testing.assert_array_equal(saved["Z"], saved["depth_raw.Z"])
        self.assertEqual(self.qc(row)[2]["depth"]["reset"], "cut")

    def test_infinite_sky_is_finite_in_file_and_counted_in_qc(self):
        z = self.z.copy()
        z[3:5, 6] = np.inf
        self.write("sky.exr", z[..., None], "Z")
        row, = self.delivery(self.submit(self.shot, preset="depth", depth_source="sky.exr"))
        self.assertEqual(self.qc(row)[0]["depth"]["infinite_sky_pixels"], 2)
        _, saved = self.read(row, 1001)
        for name in ("Z", "depth_raw.Z"):
            np.testing.assert_array_equal(saved[name][3:5, 6], 1_000_000.)
        np.testing.assert_array_equal(saved["depth_far.A"][3:5, 6], 1.)

    def test_checks_selected_depth_plane_precision_in_mixed_exr(self):
        # A file's aggregate format does not identify a selected channel.
        spec = oiio.ImageSpec(12, 8, 3, oiio.FLOAT)
        spec.channelnames = ["object_id", "Z", "depth_raw.Z"]
        spec.channelformats = [oiio.UINT, oiio.HALF, oiio.FLOAT]
        path = self.media / "combined.exr"
        out = oiio.ImageOutput.create(str(path))
        self.assertTrue(out.open(str(path), spec))
        self.assertTrue(out.write_image(np.dstack((self.key, self.key + 1, self.z))))
        self.assertTrue(out.close())
        opts = dict(preset="depth", depth_source=path.name)
        with self.assertRaisesRegex(ValueError, "half or float"):
            self.submit(self.shot, depth_channel="object_id", dry_run=True, **opts)
        half = dict(self.shot, id="half", depth_channel="Z")
        full = dict(self.shot, id="float", depth_channel="depth_raw.Z")
        a, b = self.delivery(self.submit(half, full, **opts))
        np.testing.assert_array_equal(self.read(a, 1001)[1]["Z"], (self.key + 1).astype(np.float16))
        np.testing.assert_array_equal(self.read(b, 1001)[1]["Z"], self.z)

    def test_invalid_depth_late_in_sequence_rolls_back_whole_delivery(self):
        for i in (0, 1):
            self.write(f"src.{i}.exr", self.grey)
            self.write(f"z.{i}.exr", self.z[..., None], "Z")
        shot = dict(id="sequence", source="src.#.exr", first=0, last=1, depth_source="z.#.exr")
        for bad in (0., -1., -np.inf, np.nan, "shape", "aspect"):
            z = self.z.copy()
            if bad == "shape":
                z = z[:-1]
            elif bad != "aspect":
                z[3, 5] = bad
            self.write("z.1.exr", z[..., None], "Z", aspect=1.5 if bad == "aspect" else 1.)
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "metric Z|Misaligned"):
                self.submit(shot, preset="depth", packs=True)
            self.assertEqual(list(self.root.iterdir()), [self.media])

    def test_preflight_validates_options_and_local_models(self):
        for bad in (dict(depth_channel="missing"), dict(depth_source="key.exr"), dict(depth_first=-1),
                    dict(depth_device="cpu"), dict(depth_focal_px=100), dict(depth_window=3),
                    dict(depth_strength=2), dict(depth_strength=True), dict(depth_near=9),
                    dict(depth_far=-1), dict(depth_feather=-.5), dict(depth_typo=1),
                    dict(depth_model="depth-pro"), dict(depth_model="unregistered")):
            shot = dict(self.shot, depth_source="z.exr")
            shot.update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.submit(shot, preset="depth", dry_run=True)
        with patch.dict(os.environ, ROTOISFUN_DEPTH_MODELS=str(self.media)):
            opts = dict(preset="depth", depth_model="depth-pro", display_ready=True, depth_strength=0)
            missing = self.submit(self.shot, dry_run=True, **opts)
            self.assertFalse(missing["ready"])
            self.assertFalse(missing["preview"][0]["ready"])
            self.assertIn("depth_pro.pt", " ".join(missing["missing_depth"]))
            with self.assertRaisesRegex(ValueError, "depth_pro.pt"):
                self.submit(self.shot, **opts)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
