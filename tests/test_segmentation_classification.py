import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon

from pipeline.classification import classify_segments
from pipeline.config import PipelineConfig
from pipeline.segmentation import _segment_line


class TestSegmentLine(unittest.TestCase):
    def test_curved_substring_keeps_vertices(self):
        line = LineString([(0, 0), (10, 0), (10, 10)])
        segments = _segment_line(line, 15)
        self.assertGreaterEqual(len(segments), 2)
        first = [(round(x, 5), round(y, 5)) for x, y in segments[0].coords]
        self.assertGreaterEqual(len(first), 3)
        self.assertIn((10.0, 0.0), first)
        self.assertGreater(segments[0].length, LineString([first[0], first[-1]]).length)

    def test_short_line_is_unchanged(self):
        line = LineString([(0, 0), (1, 1), (2, 0)])
        segments = _segment_line(line, 100)
        self.assertEqual(len(segments), 1)
        self.assertEqual(len(list(segments[0].coords)), 3)

    def test_zero_length_line_is_empty(self):
        self.assertEqual(_segment_line(LineString([(0, 0), (0, 0)]), 10), [])


class TestNearestBeach(unittest.TestCase):
    def test_matches_nearest_beach_within_75m_not_the_first(self):
        origin = Point(400000, 5000000)
        near = Point(400000, 5000020)
        farther = Point(400000, 5000060)
        outside = Point(400300, 5000000)

        def box(point, size=4):
            x, y = point.x, point.y
            return Polygon([(x - size, y - size), (x + size, y - size), (x + size, y + size), (x - size, y + size)])

        raw = gpd.GeoDataFrame(
            [
                {"osm_id": 2, "natural": "beach", "surface": "sand", "geometry": box(farther)},
                {"osm_id": 3, "natural": "beach", "surface": "rock", "geometry": box(near)},
                {"osm_id": 4, "natural": "beach", "surface": "pebble", "geometry": box(outside)},
            ],
            geometry="geometry",
            crs="EPSG:32633",
        ).to_crs(4326)
        segments = gpd.GeoDataFrame(
            [
                {"segment_id": "seg_near", "geometry": LineString([(origin.x - 5, origin.y), (origin.x + 5, origin.y)])},
                {"segment_id": "seg_far", "geometry": LineString([(400000 - 5, 5000500), (400000 + 5, 5000500)])},
            ],
            geometry="geometry",
            crs="EPSG:32633",
        ).to_crs(4326)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_path = root / "raw.geojson"
            segments_path = root / "segments.geojson"
            output_path = root / "classified.geojson"
            raw.to_file(raw_path, driver="GeoJSON")
            segments.to_file(segments_path, driver="GeoJSON")
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            classified = classify_segments(
                raw_path,
                segments_path,
                output_path,
                PipelineConfig(project_root=root, match_distance_m=75),
                logger,
                force=True,
            )
        by_id = {row.segment_id: row for row in classified.itertuples()}
        self.assertEqual(by_id["seg_near"].surface_class, "rock")
        self.assertEqual(int(by_id["seg_near"].matched_beach_osm_id), 3)
        self.assertTrue(by_id["seg_far"].needs_ai)
        far_surface = by_id["seg_far"].surface_class
        self.assertTrue(far_surface is None or (isinstance(far_surface, float) and math.isnan(far_surface)))


if __name__ == "__main__":
    unittest.main()
