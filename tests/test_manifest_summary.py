import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

from pipeline.config import PipelineConfig
from pipeline.osm import save_geojson
from run_pipeline import _config_from_args, _run_summary


class TestRunSummary(unittest.TestCase):
    def test_newly_labeled_and_remaining_come_from_the_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = PipelineConfig(project_root=root)
            frame = gpd.GeoDataFrame(
                [
                    {"segment_id": "a", "ai_surface_class": "rock", "geometry": Point(13.9, 44.77)},
                    {"segment_id": "b", "ai_surface_class": "unknown", "geometry": Point(13.91, 44.78)},
                    {"segment_id": "c", "ai_surface_class": None, "geometry": Point(13.92, 44.79)},
                ],
                geometry="geometry",
                crs="EPSG:4326",
            )
            save_geojson(frame, config.classified_geojson)
            summary = _run_summary(config, {"ai_vision": {"details": {"newly_labeled_segments": 4, "tokens_used": 120, "estimated_usd": 0.25}}})
        self.assertEqual(summary["total_segments"], 3)
        self.assertEqual(summary["ai_labeled_total"], 1)
        self.assertEqual(summary["remaining_unlabeled"], 2)
        self.assertEqual(summary["newly_labeled_this_run"], 4)
        self.assertEqual(summary["estimated_tokens"], 120)
        self.assertEqual(summary["estimated_cost_usd"], 0.25)

    def test_provider_and_budget_flags(self):
        from types import SimpleNamespace
        args = SimpleNamespace(
            bbox=None,
            segment_length_m=50.0,
            match_distance_m=75.0,
            ai_provider=None,
            ai_endpoint=None,
            ai_model=None,
            rock_min_confidence=0.8,
            prefer_rock_weight=1.0,
            project_root=None,
            ai_budget_max_tokens=None,
            ai_budget_max_usd=None,
        )
        with tempfile.TemporaryDirectory() as temp:
            import os
            from unittest.mock import patch
            with patch.dict(os.environ, {"BEACH_MAP_AI_PROVIDER": "local_heuristic", "COASTPILOT_AI_BUDGET_MAX_TOKENS": "50", "COASTPILOT_AI_BUDGET_MAX_USD": "0.2", "COASTPILOT_ROOT": temp}):
                config = _config_from_args(args)
        self.assertEqual(config.ai_provider, "local_heuristic")
        self.assertEqual(config.ai_budget_max_tokens, 50)
        self.assertEqual(config.ai_budget_max_usd, 0.2)
        self.assertEqual(config.project_root, Path(temp).resolve())


if __name__ == "__main__":
    unittest.main()
