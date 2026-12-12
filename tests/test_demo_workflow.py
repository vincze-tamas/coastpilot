import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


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
            html_path = root / "public" / "coastpilot_map.html"
            self.assertTrue(html_path.is_file())
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("leaflet", html.lower())
            self.assertIn("cobble", html)
            self.assertIn("Rock recommendations only", html)
            self.assertIn("seg_", html)
            self.assertTrue((root / "data" / "segments_classified.geojson").is_file())
            manifest = (root / "data" / "manifest_demo.json").read_text(encoding="utf-8")
            self.assertIn('"status": "success"', manifest)


if __name__ == "__main__":
    unittest.main()
