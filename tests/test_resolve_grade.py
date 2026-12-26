"""Simulate Resolve's media pool. No Resolve process, project or server required."""

from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "hosts" / "resolve_grade.py"
spec = spec_from_file_location("resolve_grade", SCRIPT)
bridge = module_from_spec(spec)
spec.loader.exec_module(bridge)


def header(width=64, channels=b"RGBA", x=0, fps=24):
    # Minimal header and dummy scanline data for the bridge's header checks.
    def attr(key, kind, value):
        return key + b"\0" + kind + b"\0" + struct.pack("<I", len(value)) + value

    ch = b"".join(bytes([c, 0]) + struct.pack("<4i", 2, 0, 1, 1) for c in channels) + b"\0"
    display = struct.pack("<4i", x, 0, x + width - 1, 31)
    overscan = struct.pack("<4i", x - 12, -1, x + width + 3, 32)
    return (struct.pack("<II", 20000630, 2) + attr(b"channels", b"chlist", ch)
            + attr(b"displayWindow", b"box2i", display) + attr(b"dataWindow", b"box2i", overscan)
            + attr(b"framesPerSecond", b"rational", struct.pack("<iI", fps, 1))
            + bytes(150))


class ResolveFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.env = patch.dict(os.environ, {"ROTOISFUN_ROOT": str(self.root)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.original = self.root / "original.mov"
        self.original.write_bytes(b"untouched")
        self.properties = {"FPS": "24", "Frames": "5", "Resolution": "64x32",
                           "File Path": str(self.original), "Type": "Video"}
        self.media = SimpleNamespace(GetClipProperty=lambda: self.properties, GetMediaId=lambda: "asset-A",
                                     GetUniqueId=lambda: "pool-A")
        self.item = SimpleNamespace(GetUniqueId=lambda: "clip-A", GetName=lambda: "Shot",
                                    GetClipEnabled=lambda: True, GetMediaPoolItem=lambda: self.media,
                                    GetStart=lambda precise: 86425, GetEnd=lambda precise: 86428,
                                    GetDuration=lambda precise: 3, GetLeftOffset=lambda precise: 1,
                                    GetRightOffset=lambda precise: 1, GetSourceStartFrame=lambda: 1,
                                    GetSourceEndFrame=lambda: 4, GetProperty=lambda: {})
        self.items = [self.item]
        self.timeline = SimpleNamespace(GetUniqueId=lambda: "timeline-A", GetSetting=lambda _: "24",
                                        GetStartFrame=lambda: 86400, GetTrackCount=lambda _: 1,
                                        GetItemListInTrack=lambda *_: self.items,
                                        GetIsTrackEnabled=lambda *_: True)
        self.folder = SimpleNamespace(GetUniqueId=lambda: "bin-A", GetSubFolderList=lambda: [])
        self.clip_mattes, self.timeline_mattes, self.listings = [], [], []
        self.pool = SimpleNamespace(GetCurrentFolder=lambda: self.folder, GetRootFolder=lambda: self.folder,
                                    GetClipMatteList=lambda _: self.clip_mattes,
                                    GetTimelineMatteList=lambda _: self.timeline_mattes)
        self.project = SimpleNamespace(GetUniqueId=lambda: "project-A",
                                       GetCurrentTimeline=lambda: self.timeline,
                                       GetMediaPool=lambda: self.pool)
        self.storage = SimpleNamespace(GetFileList=lambda _: self.listings,
                                       AddClipMattesToMediaPool=Mock(side_effect=self.add_clip),
                                       AddTimelineMattesToMediaPool=Mock(side_effect=self.add_timeline))
        self.host = SimpleNamespace(GetMediaStorage=lambda: self.storage,
                                    GetProjectManager=lambda: SimpleNamespace(GetCurrentProject=lambda: self.project))

    def add_clip(self, target, files):
        self.assertIs(target, self.media)
        self.clip_mattes.extend(files)
        return True

    def add_timeline(self, files):
        matte = SimpleNamespace(GetClipProperty=lambda k: files[0])
        self.timeline_mattes.append(matte)
        return [matte]


class ResolveSim(ResolveFixture):
    def setUp(self):
        super().setUp()
        self.manifest = self.root / "delivery.json"
        self.doc = bridge.inventory(self.host)
        self.row = self.doc["shots"][0]
        self.row["mattes"] = []
        self.sequence("master")

    def sequence(self, name, first=1, last=3):
        self.row["mattes"].append(dict(name=name, pattern=name + ".####.exr", first=first, last=last))
        for n in range(first, last + 1):
            (self.root / f"{name}.{n:04}.exr").write_bytes(header(x=-50))
        self.listings.append(str(self.root / f"{name}.[{first:04}-{last:04}].exr"))

    def check(self, **kw):
        self.manifest.write_text(json.dumps(self.doc))
        return bridge.run(dict(action="link", delivery=str(self.manifest), **kw), self.host)

    def test_inventory_uses_inclusive_movie_and_absolute_timeline_frames(self):
        self.assertEqual((self.row["first"], self.row["last"], self.row["source_first"],
                          self.row["source_last"]), (1, 3, 0, 4))
        self.assertEqual((self.row["record_first"], self.row["record_last"]), (86425, 86427))
        self.assertTrue(bridge.same_rate("29.97 DF", "30000/1001"))
        self.assertFalse(bridge.same_rate(24, "23.976"))
        self.assertEqual(self.doc["unsupported"], [])

    def test_inventory_uses_source_numbers_in_consolidated_sequences(self):
        self.properties["File Path"] = str(self.root / "plate.[1001-1005].exr")
        for frame in (1002, 1003, 1004):
            (self.root / f"plate.{frame}.exr").write_bytes(header())
        for start in (1, 1002):
            self.item.GetSourceStartFrame = lambda: start
            self.item.GetSourceEndFrame = lambda: start + 3
            row = bridge.inventory(self.host)["shots"][0]
            self.assertEqual((row["source_first"], row["first"], row["last"]), (1001, 1002, 1004))
            self.assertEqual(row["source"], str(self.root / "plate.####.exr"))
        (self.root / "plate.1003.exr").unlink()
        self.assertIn("missing", bridge.inventory(self.host)["unsupported"][0]["reason"])

    def test_no_guessing_disabled_offline_mixed_or_retimed_cuts(self):
        for method, value in [("GetMediaPoolItem", None), ("GetClipEnabled", False),
                              ("GetProperty", {"Reverse": True}), ("GetProperty", {"Speed": 50}),
                              ("GetLeftOffset", 1.25), ("GetSourceEndFrame", 8),
                              ("GetSourceStartFrame", 2), ("GetRightOffset", 2)]:
            with self.subTest(method=method), patch.object(self.item, method, return_value=value):
                actual = bridge.inventory(self.host)
                self.assertEqual(actual["shots"], [])
                self.assertEqual(len(actual["unsupported"]), 1)
        self.properties["FPS"] = "23.976"
        self.assertIn("Mixed rates", bridge.inventory(self.host)["unsupported"][0]["reason"])

    def test_dry_run_and_explicit_manual_alignment(self):
        out = self.check()
        self.assertFalse(out["ready"])
        self.assertEqual(out["pending"], 1)
        a = out["actions"][0]
        self.assertEqual((a["source_offset"], a["timeline_offset"], a["matte_offset"]), (1, 25, 0))
        with self.assertRaisesRegex(ValueError, "manual alignment"):
            self.check(apply=True)
        self.storage.AddClipMattesToMediaPool.assert_not_called()
        result = self.check(apply=True, accept_manual_alignment=True)
        self.assertEqual(result["added"], 1)
        self.assertEqual(self.check(apply=True)["existing"], 1)
        self.storage.AddClipMattesToMediaPool.assert_called_once_with(self.media, self.listings)
        self.assertEqual(self.original.read_bytes(), b"untouched")

    def test_full_media_and_packed_rgb_selection(self):
        self.row["mattes"].clear()
        self.listings.clear()
        self.sequence("master", 0, 4)
        self.sequence("pack01", 0, 4)
        self.assertTrue(self.check()["ready"])
        result = self.check(apply=True, selection="packs")
        self.assertEqual(result["actions"][0]["name"], "pack01")
        self.assertEqual(result["actions"][0]["matte_offset"], 1)
        result = self.check(apply=True, selection="all")
        self.assertEqual((result["added"], result["existing"]), (1, 1))
        self.assertCountEqual(self.listings, self.clip_mattes)

    def test_timeline_is_separate_and_checks_every_folder(self):
        with self.assertRaisesRegex(ValueError, "manual alignment"):
            self.check(mode="timeline", apply=True)
        out = self.check(mode="timeline", apply=True, accept_manual_alignment=True)
        self.assertEqual((out["added"], out["folder_id"]), (1, "bin-A"))
        child = SimpleNamespace(GetUniqueId=lambda: "child", GetSubFolderList=lambda: [])
        self.folder.GetSubFolderList = lambda: [child]
        self.pool.GetTimelineMatteList = lambda f: self.timeline_mattes if f is child else []
        self.assertEqual(self.check(mode="timeline", apply=True)["existing"], 1)
        self.storage.AddTimelineMattesToMediaPool.assert_called_once_with(self.listings)
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_duplicate_identity_and_carrier(self):
        self.items.append(self.item)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bridge.inventory(self.host)
        self.items.pop()
        self.doc["shots"].append(deepcopy(self.row))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.check()
        self.doc["shots"].pop()
        self.row["mattes"].append(dict(self.row["mattes"][0], name="pack01"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.check(selection="all")
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_revalidate_live_identity_trim_and_replaced_source(self):
        for field in ("media_id", "id", "pool_item_id", "first", "last", "source", "record_first",
                      "width", "track", "source_stamp", "fps", "timeline_id", "project_id",
                      "timeline_first"):
            target = self.doc if field in self.doc else self.row
            with self.subTest(field=field), patch.dict(target, {field: 888}):
                with self.assertRaises(ValueError):
                    self.check(apply=True, accept_manual_alignment=True)
        self.original.write_bytes(b"same location, different media")
        with self.assertRaisesRegex(ValueError, "source_stamp"):
            self.check(apply=True, accept_manual_alignment=True)
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_stale_after_preflight_does_not_mutate(self):
        def changed(_):
            self.item.GetUniqueId = lambda: "replacement"
            return self.listings
        self.storage.GetFileList = changed
        with self.assertRaisesRegex(RuntimeError, "disappeared"):
            self.check(apply=True, accept_manual_alignment=True)
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_scan_each_header_before_first_add(self):
        self.sequence("pack01")
        file = self.root / "pack01.0002.exr"
        for data in (header(width=18), header(channels=b"A"), header(fps=25),
                     header(x=5), b"malformed"):
            file.write_bytes(data)
            with self.assertRaises(ValueError):
                self.check(selection="all", apply=True, accept_manual_alignment=True)
        file.unlink()
        with self.assertRaises(FileNotFoundError):
            self.check(selection="all", apply=True, accept_manual_alignment=True)
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_range_disagreement_and_unsupported_grouping(self):
        self.row["mattes"][0]["last"] = 4
        with self.assertRaisesRegex(ValueError, "exact edit"):
            self.check()
        self.row["mattes"][0]["last"] = 3
        self.listings = ["master.0001.exr", "master.0002.exr", "master.0003.exr"]
        with self.assertRaisesRegex(ValueError, "Media Storage"):
            self.check()

    def test_root_escape_and_truthy_flags_are_rejected(self):
        with patch.dict(os.environ, {"ROTOISFUN_ROOT": str(self.root.parent.parent / "invalid-root")}):
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.check(apply=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.check(apply="false")
        self.row["mattes"][0]["pattern"] = "../master.####.exr"
        with self.assertRaisesRegex(ValueError, "relative"):
            self.check(apply=True, accept_manual_alignment=True)
        self.storage.AddClipMattesToMediaPool.assert_not_called()

    def test_unconfirmed_registration_never_reports_success(self):
        self.storage.AddClipMattesToMediaPool = Mock(return_value=True)
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self.check(apply=True, accept_manual_alignment=True)
        self.storage.AddClipMattesToMediaPool.assert_called_once()

    def test_embedded_stdio_and_no_clobber(self):
        args = io.StringIO('{"action":"inventory"}')
        out = io.StringIO()
        with patch.object(bridge, "resolve", self.host, create=True), patch("sys.stdin", args), redirect_stdout(out):
            bridge.main(["--stdio"])
            self.assertEqual(json.loads(out.getvalue())["shots"][0]["id"], "clip-A")
            self.manifest.write_text("untouched")
            with self.assertRaises(FileExistsError):
                bridge.main(["--inventory", str(self.manifest)])
            self.assertEqual(self.manifest.read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
