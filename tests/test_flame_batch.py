"""Run the generated Batch builder against a fake flame module."""

from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


BUILDER = Path(__file__).resolve().parents[1] / "hosts" / "flame_batch.py"


class BatchBuilder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.script = self.root / "shot.py"
        self.script.write_text(BUILDER.read_text())
        self.batch = Mock()
        self.batch.name.get_value.return_value = "Roto_ABC123"
        desktop = SimpleNamespace(batch_groups=[])
        project = SimpleNamespace(current_workspace=SimpleNamespace(desktop=desktop))
        flame = SimpleNamespace(batch=self.batch, projects=SimpleNamespace(current_project=project))
        self.module_patch = patch.dict(sys.modules, {"flame": flame})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.config = {
            "FOLDER": "shot_mattes_ABC123", "FIRST": 1001, "COUNT": 2,
            "NAMES": ["M0_alpha", "M1_fg"],
        }
        self.folder = self.root / self.config["FOLDER"]
        self.folder.mkdir()
        for name in self.config["NAMES"]:
            for index in ("000001", "000002"):
                (self.folder / f"{name}.{index}.exr").write_text("frame")

    def build(self):
        runpy.run_path(str(self.script), init_globals=self.config)

    def test_setup_creation(self):
        self.build()
        self.batch.create_batch_group.assert_called_once_with(
            "Roto_ABC123", reels=["Mattes"], start_frame=1001, duration=2
        )
        self.assertEqual(self.batch.import_clip.call_count, 2)
        for name in self.config["NAMES"]:
            self.batch.import_clip.assert_any_call(
                str(self.folder / f"{name}.[000001-000002].exr"), "Mattes"
            )
        self.batch.save_setup.assert_called_once_with(str(self.root / "shot.batch"))

    def test_missing_frame_stops_before_group_creation(self):
        (self.folder / "M1_fg.000002.exr").unlink()
        with self.assertRaises(FileNotFoundError):
            self.build()
        self.batch.create_batch_group.assert_not_called()

    def test_existing_setup_is_preserved(self):
        (self.root / "shot.batch").touch()
        with self.assertRaises(FileExistsError):
            self.build()
        self.batch.create_batch_group.assert_not_called()

    def test_wrong_active_group_stops_before_import(self):
        self.batch.name.get_value.return_value = "another_group"
        with self.assertRaises(RuntimeError):
            self.build()
        self.batch.import_clip.assert_not_called()


if __name__ == "__main__":
    unittest.main()
