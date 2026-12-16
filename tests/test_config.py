import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.config import LEGACY_PROJECT_ROOT, PipelineConfig, resolve_project_root


class TestPipelineConfig(unittest.TestCase):
    def test_review_calibrated_default_rock_threshold(self):
        self.assertEqual(PipelineConfig().rock_min_confidence, 0.80)

    def test_explicit_project_root_beats_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"COASTPILOT_ROOT": temp}):
                resolved = resolve_project_root("/tmp/coastpilot-explicit")
        self.assertEqual(resolved, Path("/tmp/coastpilot-explicit").resolve())

    def test_environment_project_root(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"COASTPILOT_ROOT": temp}):
                self.assertEqual(PipelineConfig().project_root, Path(temp).resolve())

    def test_legacy_root_when_present(self):
        with patch.dict(os.environ, {"COASTPILOT_ROOT": ""}, clear=False):
            os.environ.pop("COASTPILOT_ROOT", None)
            with patch.object(Path, "is_dir", lambda self: self == LEGACY_PROJECT_ROOT):
                self.assertEqual(resolve_project_root(), LEGACY_PROJECT_ROOT.resolve())

    def test_falls_back_to_cwd_when_legacy_root_is_missing(self):
        with patch.dict(os.environ, {"COASTPILOT_ROOT": ""}, clear=False):
            os.environ.pop("COASTPILOT_ROOT", None)
            with patch.object(Path, "is_dir", lambda self: False):
                self.assertEqual(resolve_project_root(), Path.cwd().resolve())


if __name__ == '__main__':
    unittest.main()
