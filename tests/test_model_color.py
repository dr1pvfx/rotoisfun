"""Exercise automatic model viewing and master delivery with real OCIO and EXRs."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib


AVAILABLE = all(find_spec(p) for p in ("OpenImageIO", "PyOpenColorIO", "numpy"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class ModelColor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        helpers = Path(__file__).resolve().parents[1] / "helpers"
        for ctx in (patch.dict(os.environ, ROTOISFUN_ROOT=str(self.root), ROTOISFUN_GRADE_MEDIA="[]"),
                    patch.object(sys, "path", [str(helpers), *sys.path])):
            ctx.start()
            self.addCleanup(ctx.stop)
        import grade_prep
        import model_color
        import ocio_plate
        from grade_beauty import Beauty

        self.prep, self.color, self.plate = grade_prep, model_color, ocio_plate
        self.config = "ocio://studio-config-latest"
        self.cfg = ocio.Config.CreateFromFile(self.config)
        self.display = "Rec.1886 Rec.709 - Display"
        self.view = next(v for v in ("ACES 2.0 - SDR 100 nits (Rec.709)", "ACES 1.0 - SDR Video")
                         if v in self.cfg.getViews(self.display))
        observed = self.observed = []

        class Spy(Beauty):
            @classmethod
            def available(cls):
                return {"people": True, "beauty": False}

            def __init__(self, preset):
                self.segmenter = self.detector = None

            def process(self, rgb, frame):
                self.qc = dict(frame=frame, flags=[])
                observed.append((frame, rgb.copy()))
                return {"hair": rgb[:, :, 0].astype(np.float32) / 255.}

        detector = patch("grade_beauty.Beauty", Spy)
        detector.start()
        self.addCleanup(detector.stop)
        self.source = "plate.exr"
        self.key = np.linspace(0, 1, 8 * 12, dtype=np.float32).reshape(8, 12)
        self.write("key.exr", self.key[:, :, None])
        self.rgba = np.full((8, 12, 4), .27839584, dtype=np.float32)
        self.rgba[:, :, 3] = .5
        self.shot = dict(id="hero", source=self.source, first=1001, masks={"key": "key.exr"})

    def write(self, name, pixels, **attrs):
        h, w, n = pixels.shape
        spec = oiio.ImageSpec(w, h, n, oiio.FLOAT)
        spec.channelnames = list("RGBA") if n == 4 else ["A"]
        for key, value in attrs.items():
            if key == "chromaticities":
                spec.attribute(key, "float[8]", value)
            else:
                spec.attribute(key, value)
        path = str(self.root / name)
        out = oiio.ImageOutput.create(path)
        self.assertTrue(out.open(path, spec), out.geterror())
        self.assertTrue(out.write_image(pixels), out.geterror())
        self.assertTrue(out.close(), out.geterror())

    def grade(self, dest, mode="source", shots=None, **options):
        request = dict(inventory=dict(version=1, fps=24, shots=shots or [self.shot]),
                       output=str(self.root / dest), preset="people", mode=mode, bits=32, packs=False,
                       shots=[], channels=["hair", "key"], full_media=False, skip_unsupported=False,
                       dry_run=False, config=self.config, display_ready=False)
        request.update(options)
        result = self.prep.run(request, lambda _: None)
        json.dumps(result, allow_nan=False)
        if request["dry_run"]:
            self.assertFalse((self.root / dest).exists())
            return result["preview"]
        delivery = Path(result["delivery"])
        row, = json.loads(delivery.read_text())["shots"]
        source = delivery.parent / row["mattes"][0]["pattern"].replace("####", "1001")
        inp = oiio.ImageInput.open(str(source))
        self.assertIsNotNone(inp, oiio.geterror())
        spec = inp.spec()
        data = inp.read_image(oiio.FLOAT)
        self.assertTrue(inp.close())
        return row["grading"], spec, dict(zip(spec.channelnames, data.transpose(2, 0, 1)))

    def reference(self, rgb, source):
        view = ocio.DisplayViewTransform(src=source, display=self.display, view=self.view)
        expected = np.array(rgb, dtype=np.float32, order="C", copy=True)
        self.cfg.getProcessor(view).getDefaultCPUProcessor().applyRGB(expected)
        return np.rint(np.clip(expected, 0., 1.) * 255).astype(np.uint8)

    def test_logc4_model_view_is_identical_in_all_three_output_modes(self):
        self.rgba[:, 0, :3] = 0.
        self.rgba[:, -1, :3] = 1.
        self.rgba[:, 1, :3] = (.17, .36, .57)
        self.write(self.source, self.rgba, **{"ocio:colorspace": "ARRI LogC4"})
        self.shot["alpha"] = "straight"
        expected = self.reference(self.rgba[:, :, :3], "ARRI LogC4")
        for mode in ("source", "masks", "convert"):
            with self.subTest(mode=mode):
                output = dict(target_space="ACEScg") if mode == "convert" else {}
                report, spec, channels = self.grade(mode, mode=mode, **output)
                view = report["view"]
                self.assertEqual((view["display"], view["view"]), (self.display, self.view))
                self.assertEqual(view["input_space"], "ARRI LogC4")
                frame, observed = self.observed[-1]
                self.assertEqual(frame, 1001)
                self.assertEqual(observed.dtype, np.uint8)
                np.testing.assert_array_equal(observed, expected)
                red = expected[:, :, 0].astype(np.float32) / 255.
                np.testing.assert_array_equal(channels["hair.A"], red)
                np.testing.assert_array_equal(channels["key.A"], self.key)
                rgb = np.dstack([channels[c] for c in "RGB"])
                if mode == "source":
                    np.testing.assert_array_equal(rgb, self.rgba[:, :, :3])
                    np.testing.assert_array_equal(channels["A"], self.rgba[:, :, 3])
                    self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "ARRI LogC4")
                elif mode == "masks":
                    np.testing.assert_array_equal(channels["R"], red)
                    np.testing.assert_array_equal(channels["G"], self.key)
                    np.testing.assert_array_equal(channels["A"], 0.)
                    self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "Raw")
                else:
                    converted = self.rgba[:, :, :3].copy()
                    self.cfg.getProcessor("ARRI LogC4", "ACEScg").getDefaultCPUProcessor().applyRGB(converted)
                    np.testing.assert_allclose(rgb, converted, rtol=2e-6, atol=1e-6)
                    np.testing.assert_allclose(rgb[0, 3], .18, atol=2e-6)
                    self.assertLess(float(rgb.min()), 0.)
                    self.assertGreater(float(rgb.max()), 460.)
                    np.testing.assert_array_equal(channels["A"], self.rgba[:, :, 3])
                    self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "ACEScg")

    def test_associated_acescg_unpremultiplies_only_the_model_copy(self):
        straight = np.full((8, 12, 3), (.15, .31, .49), np.float32)
        straight[:, 1] = (6., .11, -.05)
        alpha = np.linspace(0., 1., 12, dtype=np.float32)[None, :]
        self.rgba[:, :, :3] = straight * alpha[:, :, None]
        self.rgba[:, :, 3] = alpha
        self.rgba[:, 0, :3] = (1., 0., .4)  # hidden emission
        self.write(self.source, self.rgba, colorInteropID="lin_ap1_scene")
        report, _, channels = self.grade("premult")
        self.assertEqual(report["view"]["input_space"], "ACEScg")
        expected = self.reference(straight, "ACEScg")
        expected[:, 0] = 0
        np.testing.assert_array_equal(self.observed[0][1], expected)
        np.testing.assert_array_equal(np.dstack([channels[c] for c in "RGBA"]), self.rgba)
        np.testing.assert_array_equal(channels["key.A"], self.key)

    def test_chromaticities_allow_review_but_require_confirmation_for_conversion(self):
        self.write(self.source, self.rgba, chromaticities=self.color.PRIMARIES["ACEScg"])
        shot, = self.grade("probe", dry_run=True)
        self.assertEqual(shot["view"]["input_space"], "ACEScg")
        self.assertIn("assumed", shot["view"]["resolved_by"])
        with self.assertRaisesRegex(ValueError, "input_space"):
            self.grade("unsafe", mode="convert", target_space="ACES2065-1", dry_run=True)
        shot, = self.grade("safe", mode="convert", input_space="ACEScg",
                           target_space="ACES2065-1", dry_run=True)
        self.assertEqual(shot["output_space"], "ACES2065-1")
        self.assertEqual(self.observed, [])

    def test_mixed_conform_selects_a_fixed_view_per_clip(self):
        shots = []
        for i, name in enumerate(("ARRI LogC4", "ACEScg", "Rec.1886 Rec.709 - Display")):
            path = f"s{i}.exr"
            self.write(path, self.rgba, **{"ocio:colorspace": name})
            shots.append(dict(self.shot, source=path, id=str(i)))
        rows = self.grade("plan", shots=shots, dry_run=True)
        self.assertEqual([r["view"]["input_space"] for r in rows], ["ARRI LogC4", "ACEScg", self.display])
        self.assertEqual([r["view"]["view"] for r in rows], [self.view, self.view, "Identity"])
        self.assertEqual(self.observed, [])

    def test_explicit_relabel_does_not_keep_a_conflicting_interop_id(self):
        self.write(self.source, self.rgba, colorInteropID="lin_ap1_scene")
        _, spec, channels = self.grade("override", input_space="ARRI LogC4")
        tags = self.color.image_tags(spec, self.source)
        reopened = self.color.decide(self.cfg, {}, tags)
        self.assertEqual(reopened["input_space"], "ARRI LogC4")
        np.testing.assert_array_equal(np.dstack([channels[c] for c in "RGBA"]), self.rgba)

    def test_real_png_cicp_survives_as_pq_on_the_source_master(self):
        def chunk(name, data):
            return (struct.pack(">I", len(data)) + name + data
                    + struct.pack(">I", zlib.crc32(name + data)))

        # A uniform 16-bit PQ image, unassociated alpha. An opaque and a
        # partially transparent column must give the same displayed RGB.
        path = self.root / "pq.png"
        sample = np.full((8, 12, 4), 38055, dtype=">u2")
        sample[:, :, 3] = 65535
        sample[:, 1, 3] = 16384
        scanlines = b"".join(b"\0" + row.tobytes() for row in sample)
        path.write_bytes(b"\x89PNG\r\n\x1a\n"
                         + chunk(b"IHDR", struct.pack(">2I5B", 12, 8, 16, 6, 0, 0, 0))
                         + chunk(b"cICP", bytes([9, 16, 0, 1]))
                         + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))
        self.shot["source"] = path.name
        report, spec, channels = self.grade("hdr")
        self.assertEqual(report["view"]["kind"], "pq2020")
        self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "Rec.2100-PQ - Display")
        np.testing.assert_allclose(np.dstack([channels[c] for c in "RGBA"]),
                                   sample.astype(np.float32)/65535, atol=1e-7)
        np.testing.assert_allclose(self.observed[0][1], 220, atol=1)

    def test_sequence_metadata_drift_aborts_delivery(self):
        for frame, name in enumerate(("ACEScg", "ARRI LogC4"), 1001):
            self.write(f"shot.{frame}.exr", self.rgba, **{"ocio:colorspace": name})
        self.shot.update(source="shot.####.exr", last=1002, masks={})
        with self.assertRaisesRegex(ValueError, "metadata or precision"):
            self.grade("drift", channels=["hair"])
        self.assertFalse((self.root / "drift").exists())

    def test_ambiguous_clip_and_conflicting_tags_are_rejected(self):
        for tags in (dict(format="exr", samples="float"), dict(format="dpx", samples="uint16"),
                     {"format": "exr", "ocio:colorspace": "Log"},
                     {"format": "exr", "ocio:colorspace": "Raw"},
                     {"format": "exr", "ocio:colorspace": "Rec.2100-PQ - Display",
                      "chromaticities": self.color.PRIMARIES["Linear Rec.709 (sRGB)"]},
                     {"format": "exr", "ocio:colorspace": "ACEScg", "colorInteropID": "lin_ap0_scene"},
                     {"format": "exr", "acesImageContainerFlag": 1,
                      "chromaticities": self.color.PRIMARIES["ACEScg"]},
                     dict(format="movie", transfer="smpte2084", primaries="bt709"),
                     dict(format="movie", transfer="arib-std-b67", primaries="bt2020", matrix="bt709"),
                     dict(format="movie", transfer="log100"),
                     dict(format="png", cicp=[9, 16, 0, 0])):
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                self.color.decide(self.cfg, {}, tags)
        with self.assertRaises(ValueError):
            self.color.decide(self.cfg, dict(display_ready=True, input_space="ACEScg"),
                              dict(format="exr", samples="float"))
        for tags in (dict(format="movie", transfer="smpte2084"), dict(format="png", cicp=[9, 18, 0, 1]),
                     {"format": "exr", "ocio:colorspace": "Rec.2100-PQ - Display"}):
            with self.assertRaises(ValueError):
                self.color.decide(self.cfg, dict(display_ready=True), tags)

    def test_hdr_video_and_cicp_agree_and_never_receive_an_aces_view(self):
        for t, signal, kind in (("smpte2084", 16, "pq2020"), ("arib-std-b67", 18, "hlg2020")):
            sources = [dict(format="movie", primaries="bt2020", transfer=t, matrix="bt2020nc"),
                       dict(format="png", cicp=[9, signal, 0, 1], srgb=True)]
            values = []
            for tags in sources:
                cpu, info = self.color.plan(self.cfg, {}, tags, self.plate.processor_for)
                self.assertEqual(info["kind"], kind)
                self.assertEqual(info["target_peak_nits"], 100)
                self.assertEqual(info["view"], "HDR to SDR")
                sample = np.full((1, 1, 3), .75, dtype=np.float32)
                result, _ = self.color.view_rgb(sample, cpu, False)
                values.append(result)
                np.testing.assert_array_equal(sample, .75)
                self.assertGreater(float(result.min()), .8)
                self.assertLess(float(result.max()), 1.)
            np.testing.assert_array_equal(*values)

    def test_tagged_srgb_and_rec709_are_separate_display_paths(self):
        image = np.full((3, 5, 3), .5, np.float32)
        for tags, expected in ((dict(format="movie", transfer="bt709", primaries="bt709"), .5),
                               (dict(format="png", srgb=True), .52606)):
            cpu, _ = self.color.plan(self.cfg, {}, tags, self.plate.processor_for)
            result, _ = self.color.view_rgb(image, cpu, False)
            np.testing.assert_allclose(result, expected, atol=.0001)
            self.assertFalse(np.shares_memory(result, image))

    def test_explicit_show_view_and_exposure_affect_detection_only(self):
        self.write(self.source, self.rgba, **{"ocio:colorspace": "ACEScg"})
        self.shot.update(alpha="straight", exposure=1.)
        display = "sRGB - Display"
        report, _, channels = self.grade("show", display=display, view=self.view)
        self.assertEqual(report["view"]["display"], display)
        self.assertEqual(report["view"]["exposure"], 1.)
        expected = self.rgba[:, :, :3] * 2.
        view = ocio.DisplayViewTransform(src="ACEScg", display=display, view=self.view)
        self.cfg.getProcessor(view).getDefaultCPUProcessor().applyRGB(expected)
        np.testing.assert_allclose(self.observed[0][1], np.rint(expected * 255), atol=1)
        np.testing.assert_array_equal(np.dstack([channels[c] for c in "RGBA"]), self.rgba)
        np.testing.assert_array_equal(channels["key.A"], self.key)

    def test_unknown_display_and_clipping_are_reported(self):
        tags = dict(format="movie", transfer="bt709", primaries="bt709")
        for req in (dict(exposure=2.), dict(display="not-a-display"), dict(view="Raw")):
            with self.subTest(req=req), self.assertRaises(ValueError):
                self.color.plan(self.cfg, req, tags, self.plate.processor_for)
        original = np.array([[[1.5, -.5, .25, 1.]]], np.float32)
        rgb, stats = self.color.view_rgb(original, None, False)
        self.assertEqual((stats["above_one"], stats["below_zero"]), (1, 1))
        np.testing.assert_array_equal(rgb, [[[1., 0., .25]]])
        np.testing.assert_array_equal(original, [[[1.5, -.5, .25, 1.]]])


if __name__ == "__main__":
    unittest.main()
