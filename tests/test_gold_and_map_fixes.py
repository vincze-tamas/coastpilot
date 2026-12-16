import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from scripts.build_gold_sample import select_annotation_rows
from scripts.build_map_ui import _hex


class TestMapColors(unittest.TestCase):
    def test_cobble_is_distinct_from_unknown(self):
        self.assertNotEqual(_hex("cobble"), _hex("unknown"))
        self.assertEqual(_hex("cobble"), "#7c3aed")
        self.assertEqual(_hex("unknown"), "#111827")

    def test_map_html_uses_cobble_color(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "in.geojson"
            output = root / "map.html"
            gdf = gpd.GeoDataFrame(
                [
                    {"segment_id": "seg_1", "ai_surface_class": "cobble", "ai_confidence": 0.8, "rock_preference_score": 0.2, "geometry": Point(13.91, 44.77)},
                    {"segment_id": "seg_2", "ai_surface_class": "unknown", "ai_confidence": 0.1, "rock_preference_score": 0.0, "geometry": Point(13.92, 44.78)},
                ],
                geometry="geometry",
                crs="EPSG:4326",
            )
            gdf.to_file(source, driver="GeoJSON")
            proc = subprocess.run(
                [sys.executable, "scripts/build_map_ui.py", "--input", str(source), "--output", str(output)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            html = output.read_text(encoding="utf-8")
            self.assertIn("#7c3aed", html)
            self.assertIn("Rock recommendations only", html)
            self.assertIn("seg_1", html)

    def test_model_text_stays_inert_in_popup_and_embedded_json(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "in.geojson"
            output = root / "map.html"
            payload = "</script><img src=x onerror=alert(1)>"
            gdf = gpd.GeoDataFrame(
                [{
                    "segment_id": payload,
                    "ai_surface_class": "rock",
                    "ai_confidence": 0.9,
                    "ai_rationale": payload,
                    "rock_preference_score": 0.9,
                    "geometry": Point(13.91, 44.77),
                }],
                geometry="geometry",
                crs="EPSG:4326",
            )
            gdf.to_file(source, driver="GeoJSON")
            proc = subprocess.run(
                [sys.executable, "scripts/build_map_ui.py", "--input", str(source), "--output", str(output)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            html = output.read_text(encoding="utf-8")
            start = html.index("const geojson = ")
            end = html.index("const map", start)
            embedded = html[start:end]
            self.assertNotIn("</script>", embedded)
            self.assertNotIn("<img", embedded)
            self.assertIn("\\u003c/script\\u003e", embedded)
            self.assertIn("\\u003cimg", embedded)
            self.assertIn("function esc(value)", html)
            popup = html[html.index("function popup"): html.index("function redraw")]
            self.assertIn("esc(p.rationale", popup)
            self.assertIn("esc(p.segment_id", popup)


class TestGoldSampleDedup(unittest.TestCase):
    def test_fillup_does_not_repeat_segment_ids(self):
        rows = []
        classes = ["rock", "pebble", "cobble", "sand", "built", "unknown"]
        for label in classes:
            for number in (1, 2):
                rows.append({"segment_id": f"{label}-{number}", "ai_surface_class": label})
        sample = pd.DataFrame(rows)
        selected = select_annotation_rows(sample, size=10, seed=42)
        self.assertEqual(len(selected), 10)
        self.assertEqual(selected["segment_id"].nunique(), 10)
        self.assertTrue(set(selected["segment_id"]).issubset(set(sample["segment_id"])))

    def test_cli_writes_unique_rows_and_redacts_urls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "in.geojson"
            output = root / "gold.csv"
            rows = []
            classes = ["rock", "pebble", "cobble", "sand", "built", "unknown"]
            for index, label in enumerate(classes):
                for number in (1, 2):
                    rows.append({
                        "segment_id": f"{label}-{number}",
                        "ai_surface_class": label,
                        "ai_confidence": 0.5,
                        "vision_image_url": "https://maps.example/static?key=super-secret-key",
                        "geometry": Point(13.9 + index / 100, 44.77),
                    })
            gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326").to_file(source, driver="GeoJSON")
            proc = subprocess.run(
                [sys.executable, "scripts/build_gold_sample.py", "--input", str(source), "--output", str(output), "--size", "10", "--seed", "42"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            frame = pd.read_csv(output)
            self.assertEqual(frame["segment_id"].nunique(), len(frame))
            self.assertNotIn("super-secret-key", output.read_text(encoding="utf-8"))
            self.assertIn("[REDACTED]", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
