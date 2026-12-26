"""End-to-end grading tests using real files, without Resolve or downloaded models."""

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


AVAILABLE = all(find_spec(p) for p in ("OpenImageIO", "PyOpenColorIO", "numpy"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class GradePrep(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "workspace"
        self.media = self.root / "media"
        self.media.mkdir(parents=True)
        self.out = self.root / "delivery"
        for context in (
            patch.dict(os.environ, ROTOISFUN_ROOT=str(self.root), ROTOISFUN_GRADE_MEDIA="[]"),
            patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]),
        ):
            context.start()
            self.addCleanup(context.stop)
        import grade_prep
        self.prep = grade_prep
        self.events = []
        self.grey = np.full((8, 12, 4), .27839583655, np.float32)
        self.grey[..., 3] = .5
        self.key = np.linspace(0, 1, 96, dtype=np.float32).reshape(8, 12)
        self.write("plate.exr", self.grey)
        self.write("key.exr", self.key[..., None], ["A"])
        self.shot = dict(id="still", source="plate.exr", first=1001, masks={"hair": "key.exr"})

    def write(self, name, data, channels="RGBA", origin=(0, 0), full=None, aspect=1.):
        h, w, n = data.shape
        spec = oiio.ImageSpec(w, h, n, oiio.FLOAT)
        spec.channelnames = list(channels)
        spec.x, spec.y = origin
        spec.full_x, spec.full_y, spec.full_width, spec.full_height = full or (*origin, w, h)
        spec.attribute("PixelAspectRatio", float(aspect))
        path = str(self.media / name)
        out = oiio.ImageOutput.create(path)
        self.assertTrue(out.open(path, spec), out.geterror())
        self.assertTrue(out.write_image(np.ascontiguousarray(data, dtype=np.float32)), out.geterror())
        self.assertTrue(out.close(), out.geterror())

    def read(self, row, frame, stream=0):
        pattern = row["mattes"][stream]["pattern"]
        path = self.out / pattern.replace("####", f"{frame:04d}")
        inp = oiio.ImageInput.open(str(path))
        self.assertIsNotNone(inp, oiio.geterror())
        spec = inp.spec()
        data = inp.read_image(oiio.FLOAT)
        self.assertTrue(inp.close())
        return spec, {name: data[:, :, i] for i, name in enumerate(spec.channelnames)}

    def submit(self, *rows, **options):
        request = dict(
            inventory=None, conform=None, source=None, current=False, first=None, last=None, fps=None,
            output=str(self.out), preset="custom", mode="masks", bits=16, packs=False, shots=[],
            channels=[], full_media=False, skip_unsupported=False, dry_run=False,
            config="ocio://studio-config-latest", input_space=None, target_space=None,
            display=None, view=None, display_ready=False,
        )
        if rows:
            doc = dict(version=1, timeline_id="timeline", fps=24, shots=list(rows))
            conform = self.media / "conform.json"
            conform.write_text(json.dumps(doc))
            request.update(inventory=doc, conform=str(conform))
        request.update(options)
        result = self.prep.run(request, self.events.append)
        json.dumps([result, self.events], allow_nan=False)
        return result

    def delivery(self, result):
        path = Path(result["delivery"])
        self.assertEqual(path, self.out / "delivery.json")
        self.assertEqual(result["verified_files"], len(list(self.out.rglob("*.exr"))))
        report = json.loads(path.read_text())
        self.assertEqual(report["timeline_id"], "timeline")
        return report["shots"]

    def test_single_source_preflight_without_models(self):
        args = dict(source=str(self.media / "plate.exr"), first=1001, dry_run=True)
        with self.assertRaisesRegex(ValueError, "input_space"):
            self.submit(preset="people", **args)
        result = self.submit(preset="people", input_space="ARRI LogC4", **args)
        self.assertEqual((result["shots"], result["frames"]), (1, 1))
        self.assertIn("hair", result["layers"])
        self.assertEqual(result["preview"][0]["first"], 1001)
        self.assertEqual(result["preview"][0]["view"]["input_space"], "ARRI LogC4")
        self.assertFalse(self.out.exists())

    def test_single_source_inference_and_writes_stay_in_frame_order(self):
        # Substitute only the detector. Feed four known display-red levels to
        # the driver's overlapped inference / EXR writer and verify each file.
        from grade_beauty import Beauty

        class RedDetector(Beauty):
            @classmethod
            def available(cls):
                return {"people": True, "beauty": False}

            def __init__(self, preset):
                self.segmenter = self.detector = None

            def process(self, rgb, frame):
                self.qc = dict(frame=frame, flags=["check"] if frame == 102 else [])
                return {"hair": rgb[..., 0].astype(np.float32) / 255}

        for i in range(4):
            self.write(f"src.{100+i:04}.exr", np.full((8, 12, 3), i / 3), "RGB")
        with patch("grade_beauty.Beauty", RedDetector):
            result = self.submit(source=str(self.media / "src.####.exr"), first=100, last=103,
                                 preset="people", channels=["hair"], display_ready=True, bits=32)
        row, = json.loads(Path(result["delivery"]).read_text())["shots"]
        self.assertEqual((row["id"], result["verified_files"]), ("single", 4))
        self.assertEqual(result["qc_flags"], {"check": 1})
        for i in range(4):
            _, master = self.read(row, 100+i)
            np.testing.assert_array_equal(master["hair.A"], np.float32(i / 3))

    def test_convert_logc4_to_acescg_only_affects_rgb(self):
        self.grey[:, 0, :3] = 0
        self.grey[:, -1, :3] = 1
        self.write("plate.exr", self.grey)
        shot = dict(self.shot, input_space="ARRI LogC4", alpha="straight")
        result = self.submit(shot, mode="convert", bits=32, target_space="ACEScg")
        row, = self.delivery(result)
        spec, planes = self.read(row, 1001)
        self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "ACEScg")
        for c in "RGB":
            np.testing.assert_allclose(planes[c][:, 1:-1], .18, atol=2e-6)
            self.assertTrue((planes[c][:, 0] < 0).all())
            self.assertTrue((planes[c][:, -1] > 460).all())
        np.testing.assert_array_equal(planes["A"], .5)
        np.testing.assert_array_equal(planes["hair.A"], self.key)

    def test_multi_shot_preserves_edit_order_windows_and_named_mattes(self):
        full = (-4, 2, 12, 8)
        for i in range(2):
            # Cropped source data slides inside the same nonzero display.
            self.write(f"cut.{101+i:04}.exr", self.grey[:3, :4], origin=(-3+i, 4), full=full, aspect=1.5)
            self.write(f"m.{51+i:04}.exr", np.dstack((self.grey, self.key if not i else 1-self.key)),
                       ["R", "G", "B", "A", "coat.A"])
        seq = dict(id="moving", source="cut.####.exr", first=101, last=102,
                   record_first=900, record_last=901,
                   masks={"coat": dict(source="m.%04d.exr", channel="coat.A", first=51)})
        result = self.submit(seq, self.shot, mode="source", bits=32)
        self.assertEqual((result["shots"], result["frames"], result["verified_files"]), (2, 3, 3))
        row, still = self.delivery(result)
        self.assertEqual((row["id"], row["record_first"], still["id"]), ("moving", 900, "still"))
        qc = [json.loads(line) for line in (self.out / row["grading"]["qc_file"]).read_text().splitlines()]
        self.assertEqual([frame["frame"] for frame in qc], [101, 102])
        for i in range(2):
            spec, planes = self.read(row, 101+i)
            self.assertEqual((spec.x, spec.y, spec.width, spec.height), full)
            self.assertEqual(spec.get_float_attribute("PixelAspectRatio"), 1.5)
            expected = np.zeros_like(self.grey)
            expected[2:5, 1+i:5+i] = self.grey[:3, :4]
            for j, channel in enumerate("RGBA"):
                np.testing.assert_array_equal(planes[channel], expected[..., j])
            np.testing.assert_array_equal(planes["coat.A"], self.key if not i else 1-self.key)
        np.testing.assert_array_equal(self.read(still, 1001)[1]["hair.A"], self.key)

    def test_masks_only_channel_order_aperture_and_resolve_packs(self):
        names = ["coat", "iris", "face", "hair", "sky"]
        keys = np.stack([self.key*(i+1)/5 for i in range(5)], axis=2)
        self.write("parts.exr", keys, [k+".A" for k in names])
        masks = {k: dict(source="parts.exr", channel=k+".A") for k in reversed(names)}
        shot = dict(self.shot, masks=masks, aperture=[2, 1, 8, 6])
        result = self.submit(shot, packs=True, channels=names)
        row, = self.delivery(result)
        self.assertEqual(result["verified_files"], 3)
        self.assertEqual(row["grading"]["rgba"], names[:4])
        self.assertEqual([p["rgb"] for p in row["grading"]["packs"]], [names[:3], names[3:]+[None]])
        spec, master = self.read(row, 1001)
        self.assertEqual(spec.format, oiio.HALF)
        self.assertEqual(spec.get_string_attribute("ocio:colorspace"), "Raw")
        keys = keys.astype(np.float16).astype(np.float32)
        expected = np.zeros_like(keys)
        expected[1:7, 2:10] = keys[1:7, 2:10]
        for i, name in enumerate(names):
            np.testing.assert_array_equal(master[name+".A"], expected[..., i])
            if i < 4:
                np.testing.assert_array_equal(master["RGBA"[i]], expected[..., i])
        for i in (0, 1):
            _, pack = self.read(row, 1001, i+1)
            for j, name in enumerate("RGB"):
                k = i*3+j
                np.testing.assert_array_equal(pack[name], expected[..., k] if k < 5 else 0)
            np.testing.assert_array_equal(pack["A"], 1)

    def test_late_invalid_mask_rolls_back_complete_delivery(self):
        for i in (1, 2):
            self.write(f"src.{i}.exr", self.grey)
            self.write(f"a.{i}.exr", self.key[..., None]*i, ["A"])
        bad = dict(id="bad", source="src.#.exr", first=1, last=2, masks={"eye": "a.#.exr"})
        with self.assertRaisesRegex(ValueError, "linear coverage"):
            self.submit(self.shot, bad, packs=True)
        self.assertTrue(any("frame 2/2" in e["stage"] for e in self.events))
        self.assertEqual(list(self.root.iterdir()), [self.media])

    def test_selected_shot_full_media_keeps_visible_range_and_handles(self):
        for i in range(4):
            self.write(f"plate.{i+10:04}.exr", self.grey)
            self.write(f"key.{i}.exr", self.key[..., None] * (i / 4), ["Y"])
        shot = dict(id="trim", source="plate.####.exr", first=11, last=12,
                    source_first=10, source_last=13, record_first=9000, record_last=9001,
                    masks={"hair": dict(source="key.%d.exr", first=0)})
        result = self.submit(self.shot, shot, shots=["trim"], full_media=True, bits=32)
        row, = self.delivery(result)
        self.assertEqual((row["id"], row["first"], row["last"]), ("trim", 11, 12))
        item, = row["mattes"]
        self.assertEqual((item["first"], item["last"], result["frames"]), (10, 13, 4))
        for i in range(4):
            _, planes = self.read(row, 10+i)
            np.testing.assert_array_equal(planes["R"], self.key * (i / 4))
            np.testing.assert_array_equal(planes["A"], 0)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg and ffprobe")
    def test_movie_decode_indices_and_independently_numbered_mattes(self):
        rgb = np.broadcast_to(np.eye(3, dtype=np.uint8)[:, None, None, :]*255, (3, 8, 12, 3))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "12x8", "-r", "24", "-i", "pipe:0", "-c:v", "png",
                        str(self.media / "clip.mov")], input=rgb.tobytes(), check=True)
        for i in (0, 1):
            self.write(f"key.{1001+i}.exr", self.key[..., None] * i, ["A"])
        shot = dict(id="clip", source="clip.mov", first=1, last=2,
                    masks={"hair": dict(source="key.####.exr", first=1001)})
        result = self.submit(shot, mode="source", bits=32)
        row, = self.delivery(result)
        self.assertEqual((row["source_first"], row["source_last"], row["fps"]), (0, 2, 24))
        for i in (1, 2):
            _, planes = self.read(row, i)
            actual = np.dstack([planes[c] for c in "RGB"])
            np.testing.assert_allclose(actual, rgb[i] / 255, atol=.005)
            np.testing.assert_array_equal(planes["hair.A"], self.key * (i-1))

    def test_reject_ambiguous_edits_and_reused_output(self):
        for patch_row, message in (
            (dict(record_first=100, record_last=101), "Retime"),
            (dict(source_stamp="stale"), "changed"),
            (dict(fps=25), "Mixed frame rates"),
            (dict(width=10), "size"),
            (dict(masks={"eye": dict(source="key.exr", channel="Z")}), "Missing mask"),
            (dict(aperture=[1, 0, 12, 8]), "aperture"),
        ):
            with self.subTest(patch_row=patch_row), self.assertRaisesRegex(ValueError, message):
                self.submit(dict(self.shot, **patch_row))
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        (self.out / "marker").write_text("keep")
        with self.assertRaisesRegex(ValueError, "new grading output"):
            self.submit(self.shot)
        self.assertEqual((self.out / "marker").read_text(), "keep")

    def test_external_media_roots_are_read_only(self):
        outside = self.root.parent / "assets"
        outside.mkdir()
        (self.media / "key.exr").rename(outside / "key.exr")
        (self.media / "link").symlink_to(outside, target_is_directory=True)
        shot = dict(self.shot, masks={"sky": "link/key.exr"})
        with self.assertRaisesRegex(ValueError, "Outside"):
            self.submit(shot)
        with patch.dict(os.environ, ROTOISFUN_GRADE_MEDIA=json.dumps([str(outside)])):
            with self.assertRaisesRegex(ValueError, "Outside"):
                self.submit(shot, output=str(self.media / "link" / "out"))
            self.assertEqual(self.submit(shot)["verified_files"], 1)
        self.assertEqual(list(outside.iterdir()), [outside / "key.exr"])


if __name__ == "__main__":
    unittest.main()
