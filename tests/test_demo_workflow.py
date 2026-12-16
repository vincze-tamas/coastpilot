import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_demo import DEMO_BBOX, demo_workspace, prepare_demo_inputs, resolve_demo_provider


class TestDemoWorkflow(unittest.TestCase):
    def test_offline_demo_writes_filterable_map(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            proc = subprocess.run(
                [sys.executable, "scripts/run_demo.py", "--project-root", str(root)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            html_path = demo_workspace(root) / "public" / "coastpilot_map.html"
            self.assertTrue(html_path.is_file())
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("leaflet", html.lower())
            self.assertIn("cobble", html)
            self.assertIn("Rock recommendations only", html)
            self.assertIn("seg_", html)
            self.assertTrue((demo_workspace(root) / "data" / "segments_classified.geojson").is_file())
            manifest = (demo_workspace(root) / "data" / "manifest_demo.json").read_text(encoding="utf-8")
            self.assertIn('"status": "success"', manifest)

    def test_offline_demo_stays_on_local_heuristic_when_paid_provider_is_configured(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            env = os.environ.copy()
            env["BEACH_MAP_AI_PROVIDER"] = "poke_vision"
            env["GEMINI_API_KEY"] = "test-key-not-used"
            proc = subprocess.run(
                [sys.executable, "scripts/run_demo.py", "--project-root", str(root)],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            command = next(line for line in proc.stdout.splitlines() if line.startswith("Running:"))
            self.assertIn("--ai-provider local_heuristic", command)
            self.assertNotIn("poke_vision", command)
            manifest = (demo_workspace(root) / "data" / "manifest_demo.json").read_text(encoding="utf-8")
            self.assertIn('"ai_provider": "local_heuristic"', manifest)

    def test_online_switch_in_the_same_directory_drops_offline_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            proc = subprocess.run(
                [sys.executable, "scripts/run_demo.py", "--project-root", str(root)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            demo_data = demo_workspace(root) / "data"
            self.assertTrue((demo_data / "raw_osm.geojson").is_file())
            self.assertTrue((demo_data / "segments_classified.geojson").is_file())
            with patch.dict(os.environ, {"BEACH_MAP_AI_PROVIDER": "poke_vision"}):
                self.assertEqual(resolve_demo_provider(None, online=False), "local_heuristic")
                self.assertEqual(resolve_demo_provider(None, online=True), "poke_vision")
            cleared = prepare_demo_inputs(root, online=True, provider="poke_vision", bbox=DEMO_BBOX, force=False)
            self.assertTrue(cleared)
            self.assertFalse((demo_data / "raw_osm.geojson").exists())
            self.assertFalse((demo_data / "segments.geojson").exists())
            self.assertFalse((demo_data / "segments_classified.geojson").exists())

    def test_existing_pipeline_artifacts_without_a_stamp_stay_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            originals = {
                data / "raw_osm.geojson": "PIPELINE-RAW-KEEP",
                data / "segments.geojson": "PIPELINE-SEGMENTS-KEEP",
                data / "segments_classified.geojson": "PIPELINE-CLASSIFIED-KEEP",
            }
            for path, text in originals.items():
                path.write_text(text, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "scripts/run_demo.py", "--project-root", str(root)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            for path, text in originals.items():
                self.assertEqual(path.read_text(encoding="utf-8"), text)
            self.assertFalse((data / "demo_run.json").exists())
            self.assertTrue((demo_workspace(root) / "data" / "segments_classified.geojson").is_file())

    def test_forced_offline_rebuild_does_not_call_overpass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            proc = subprocess.run(
                [sys.executable, "scripts/run_demo.py", "--project-root", str(root), "--force"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            combined = proc.stdout + proc.stderr
            self.assertNotIn("Fetching Overpass", combined)
            self.assertIn("skipping collection", combined)
            command = next(line for line in proc.stdout.splitlines() if line.startswith("Running:"))
            self.assertNotIn(" --force", command)
            raw = (demo_workspace(root) / "data" / "raw_osm.geojson").read_text(encoding="utf-8")
            self.assertIn('"osm_id": 1001', raw)
            self.assertIn("demo", raw)


if __name__ == "__main__":
    unittest.main()
