"""Exercise the real EXR worker between inventory and a simulated Resolve Media Pool."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__:
    from .test_resolve_grade import ResolveFixture, bridge
else:
    from test_resolve_grade import ResolveFixture, bridge


AVAILABLE = all(find_spec(name) for name in ("numpy", "OpenImageIO", "PyOpenColorIO"))
if AVAILABLE:
    import numpy as np
    import OpenImageIO as oiio


@unittest.skipUnless(AVAILABLE, "needs OpenImageIO, OpenColorIO and NumPy")
class GradeLink(ResolveFixture):
    def setUp(self):
        super().setUp()
        os.environ["ROTOISFUN_GRADE_MEDIA"] = "[]"
        for n in range(1001, 1006):
            # The changing red value identifies each source frame exactly, even in half.
            pixels = np.empty((32, 64, 4), dtype=np.float32)
            pixels[:] = [(n - 1000) / 8, 0.125, 0.25, 1]
            path = str(self.root / f"plate.{n}.exr")
            spec = oiio.ImageSpec(64, 32, 4, oiio.FLOAT)
            out = oiio.ImageOutput.create(path)
            self.assertTrue(out.open(path, spec))
            self.assertTrue(out.write_image(pixels))
            self.assertTrue(out.close())
        self.properties["File Path"] = str(self.root / "plate.[1001-1005].exr")
        self.storage.GetFileList = self.grouped_files

    @staticmethod
    def grouped_files(directory):
        # Simulate the Media Storage sequence display from the actual output files.
        files = sorted(Path(directory).glob("*.exr"))
        prefix, first = files[0].stem.rsplit(".", 1)
        last = files[-1].stem.rsplit(".", 1)[1]
        return [str(Path(directory) / f"{prefix}.[{first}-{last}].exr")]

    def publish(self, full):
        inventory = bridge.run(dict(action="inventory"), self.host)
        self.assertEqual(inventory["unsupported"], [])
        row, = inventory["shots"]
        self.assertEqual((row["first"], row["last"]), (1002, 1004))
        names = ["subject", "face", "hair", "sky"]
        row["masks"] = {name: dict(source=row["source"], channel=c)
                        for name, c in zip(names, "RGBA")}
        output = self.root / "publish"
        req = dict(inventory=inventory, output=str(output), shots=[], skip_unsupported=False,
                   full_media=full, preset="custom", mode="source" if full else "masks",
                   bits=32 if full else 16, channels=names, packs=True, display_ready=False,
                   config="ocio://studio-config-latest", dry_run=False)
        helpers = Path(__file__).resolve().parents[1] / "helpers"
        events = []
        with patch.object(sys, "path", [str(helpers), *sys.path]):
            import grade_prep
            preview = grade_prep.run(dict(req, dry_run=True), events.append)
            self.assertTrue(preview["ready"])
            self.assertFalse(output.exists())
            result = grade_prep.run(req, events.append)
        self.assertEqual(result["verified_files"], 3 * (5 if full else 3))
        delivery = Path(result["delivery"])
        rendered, = json.loads(delivery.read_text())["shots"]
        self.assertEqual(rendered["source_stamp"], row["source_stamp"])
        self.assertEqual([p["rgb"] for p in rendered["grading"]["packs"]],
                         [names[:3], ["sky", None, None]])
        for matte in rendered["mattes"]:
            for n in range(matte["first"], matte["last"] + 1):
                path = output / matte["pattern"].replace("####", str(n))
                reader = oiio.ImageInput.open(str(path))
                try:
                    pixel = dict(zip(reader.spec().channelnames, reader.read_image(oiio.FLOAT)[0, 0]))
                finally:
                    reader.close()
                if matte["name"] == "master":
                    self.assertEqual(pixel["subject.A"], (n - 1000) / 8)
                elif matte["name"] == "pack01":
                    self.assertEqual(pixel, dict(R=(n - 1000) / 8, G=0.125, B=0.25, A=1))
                else:
                    self.assertEqual(pixel, dict(R=1, G=0, B=0, A=1))
        return dict(action="link", delivery=str(delivery), selection="all", mode="clip")

    def check_link(self, full):
        request = self.publish(full)
        preview = bridge.run(request, self.host)
        self.assertEqual((preview["pending"], preview["ready"]), (3, full))
        for action in preview["actions"]:
            self.assertEqual(action["matte_offset"], 1 if full else 0)
            self.assertEqual(action["timeline_offset"], 25)
        self.storage.AddClipMattesToMediaPool.assert_not_called()
        request.update(apply=True, accept_manual_alignment=not full)
        self.assertEqual(bridge.run(request, self.host)["added"], 3)
        again = bridge.run(request, self.host)
        self.assertEqual((again["existing"], again["added"]), (3, 0))
        self.assertEqual(self.storage.AddClipMattesToMediaPool.call_count, 3)

    def test_trimmed_half_masks(self):
        self.check_link(full=False)

    def test_full_media_float_source(self):
        self.check_link(full=True)

    def test_depth_master_with_half_mattes_links_once(self):
        inventory = bridge.run(dict(action="inventory"), self.host)
        shot, = inventory["shots"]
        # This fixture's R pass contains frame-specific positive sample values.
        shot.update(depth_source=shot["source"], depth_channel="R")
        helpers = Path(__file__).resolve().parents[1] / "helpers"
        with patch.object(sys, "path", [str(helpers), *sys.path]):
            import grade_prep
            result = grade_prep.run(dict(
                inventory=inventory, output=str(self.root / "depth"), shots=[], skip_unsupported=False,
                full_media=True, preset="depth", mode="source", bits=16, channels=[], packs=False,
                display_ready=False, config="ocio://studio-config-latest", dry_run=False), lambda _: None)
        request = dict(action="link", delivery=result["delivery"], selection="master", mode="clip")
        self.assertTrue(bridge.run(request, self.host)["ready"])
        self.assertEqual(bridge.run(dict(request, apply=True), self.host)["added"], 1)
        self.assertEqual(bridge.run(dict(request, apply=True), self.host)["existing"], 1)
        self.storage.AddClipMattesToMediaPool.assert_called_once()

    def test_lost_frame_after_preflight_blocks_all_additions(self):
        request = self.publish(True)
        self.assertTrue(bridge.run(request, self.host)["ready"])
        path, = self.root.glob("publish/*/pack02/*.1003.exr")
        path.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            bridge.run(dict(request, apply=True), self.host)
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_wrong_master_with_consistent_geometry(self):
        request = self.publish(True)
        # A complete, valid RGBA pack still lacks the master's named alpha layers.
        for master in self.root.glob("publish/*/master/*.exr"):
            pack = master.parents[1] / "pack01" / master.name.replace("master", "pack01")
            master.write_bytes(pack.read_bytes())
        with self.assertRaisesRegex(ValueError, "channels disagree"):
            bridge.run(dict(request, apply=True), self.host)
        self.storage.AddClipMattesToMediaPool.assert_not_called()


if __name__ == "__main__":
    unittest.main()
