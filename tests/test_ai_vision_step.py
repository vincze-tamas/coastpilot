import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import geopandas as gpd
from shapely.geometry import Point

from pipeline.steps.ai_vision import AIVisionStep


class DummyAnalyzer:
    name = 'dummy'
    image_cache_dir = Path('/tmp')
    model = 'dummy'
    calls = []

    def classify_segment(self, segment, context=None):
        self.calls.append(segment.get('segment_id'))
        from pipeline.ai.base import AIClassification
        return AIClassification(label='sand', confidence=0.9, rationale='ok', provider='dummy', raw={'image_meta': {'cache_hit': True}})


class TestAIVisionStep(unittest.TestCase):
    def test_cached_candidate_not_skipped(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            gdf = gpd.GeoDataFrame([
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0,45.0)}
            ], geometry='geometry', crs='EPSG:4326')
            in_path = tmp_path / 'segments.geojson'
            out_path = tmp_path / 'segments_classified.geojson'
            gdf.to_file(in_path, driver='GeoJSON')

            cfg = SimpleNamespace(
                classified_geojson=out_path,
                segments_geojson=in_path,
                cache_dir=tmp_path / 'cache',
                data_dir=tmp_path / 'data',
                version='test'
            )
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            cfg.data_dir.mkdir(parents=True, exist_ok=True)

            class Req: pass
            req=Req(); req.image_path=tmp_path/'x.jpg'; req.meta_path=tmp_path/'x.meta.json'
            req.image_path.write_bytes(b'x'); req.meta_path.write_text('{}')

            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: DummyAnalyzer()):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    res = AIVisionStep(batch_limit=10).run(cfg, logger)
            self.assertEqual(res.details['processed_segments'], 1)


    def test_strict_rock_threshold_demotes_low_confidence_rock(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            gdf = gpd.GeoDataFrame([
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0,45.0)}
            ], geometry='geometry', crs='EPSG:4326')
            in_path = tmp_path / 'segments.geojson'
            out_path = tmp_path / 'segments_classified.geojson'
            gdf.to_file(in_path, driver='GeoJSON')

            cfg = SimpleNamespace(
                classified_geojson=out_path,
                segments_geojson=in_path,
                cache_dir=tmp_path / 'cache',
                data_dir=tmp_path / 'data',
                version='test',
                rock_min_confidence=0.90,
                prefer_rock_weight=1.0,
            )
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            cfg.data_dir.mkdir(parents=True, exist_ok=True)

            class Req: pass
            req=Req(); req.image_path=tmp_path/'x.jpg'; req.meta_path=tmp_path/'x.meta.json'
            req.image_path.write_bytes(b'x'); req.meta_path.write_text('{}')

            class RockAnalyzer(DummyAnalyzer):
                def classify_segment(self, segment, context=None):
                    from pipeline.ai.base import AIClassification
                    return AIClassification(label='rock', confidence=0.89, rationale='low confidence rock', provider='dummy', raw={'image_meta': {'cache_hit': True}})

            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: RockAnalyzer()):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    AIVisionStep(batch_limit=10).run(cfg, logger)
            out = gpd.read_file(out_path)
            self.assertEqual(out.loc[0, 'ai_surface_class'], 'unknown')
            self.assertIn('rock_preference_score', out.columns)
            self.assertIn('rock_recommendation_band', out.columns)

    def test_target_segment_ids_restricts_ai_candidates(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            gdf = gpd.GeoDataFrame([
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0,45.0)},
                {'segment_id': 'b', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.1,45.1)},
            ], geometry='geometry', crs='EPSG:4326')
            in_path = tmp_path / 'segments.geojson'
            out_path = tmp_path / 'segments_classified.geojson'
            gdf.to_file(in_path, driver='GeoJSON')
            cfg = SimpleNamespace(
                classified_geojson=out_path,
                segments_geojson=in_path,
                cache_dir=tmp_path / 'cache',
                data_dir=tmp_path / 'data',
                version='test',
                rock_min_confidence=0.90,
                prefer_rock_weight=1.0,
            )
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            cfg.data_dir.mkdir(parents=True, exist_ok=True)
            class Req: pass
            req=Req(); req.image_path=tmp_path/'x.jpg'; req.meta_path=tmp_path/'x.meta.json'
            req.image_path.write_bytes(b'x'); req.meta_path.write_text('{}')
            analyzer = DummyAnalyzer(); analyzer.calls = []
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: analyzer):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    res = AIVisionStep(batch_limit=10, target_segment_ids={'b'}).run(cfg, logger)
            self.assertEqual(analyzer.calls, ['b'])
            self.assertEqual(res.details['target_segment_ids'], 1)
            self.assertEqual(res.details['target_matched_segments'], 1)


    def test_stores_raw_label_before_strict_rock_demote(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            gdf = gpd.GeoDataFrame([
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0,45.0)}
            ], geometry='geometry', crs='EPSG:4326')
            in_path = tmp_path / 'segments.geojson'
            out_path = tmp_path / 'segments_classified.geojson'
            gdf.to_file(in_path, driver='GeoJSON')
            cfg = SimpleNamespace(classified_geojson=out_path, segments_geojson=in_path, cache_dir=tmp_path / 'cache', data_dir=tmp_path / 'data', version='test', rock_min_confidence=0.90, prefer_rock_weight=1.0)
            cfg.cache_dir.mkdir(parents=True, exist_ok=True); cfg.data_dir.mkdir(parents=True, exist_ok=True)
            class Req: pass
            req=Req(); req.image_path=tmp_path/'x.jpg'; req.meta_path=tmp_path/'x.meta.json'
            req.image_path.write_bytes(b'x'); req.meta_path.write_text('{}')
            class RockAnalyzer(DummyAnalyzer):
                def classify_segment(self, segment, context=None):
                    from pipeline.ai.base import AIClassification
                    return AIClassification(label='rock', confidence=0.85, rationale='rocky but not certain', provider='dummy', raw={'image_meta': {'cache_hit': True}})
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: RockAnalyzer()):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    AIVisionStep(batch_limit=10).run(cfg, logger)
            out = gpd.read_file(out_path)
            self.assertEqual(out.loc[0, 'ai_surface_class'], 'unknown')
            self.assertEqual(out.loc[0, 'ai_raw_surface_class'], 'rock')
            self.assertAlmostEqual(float(out.loc[0, 'ai_raw_confidence']), 0.85)

    def test_reapplies_threshold_from_raw_label_when_no_model_calls(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            gdf = gpd.GeoDataFrame([
                {'segment_id': 'a', 'needs_ai': False, 'ai_surface_class': 'unknown', 'ai_raw_surface_class': 'rock', 'ai_confidence': 0.85, 'ai_raw_confidence': 0.85, 'ai_vision_version': 'test', 'geometry': Point(14.0,45.0)}
            ], geometry='geometry', crs='EPSG:4326')
            out_path = tmp_path / 'segments_classified.geojson'
            gdf.to_file(out_path, driver='GeoJSON')
            cfg = SimpleNamespace(classified_geojson=out_path, segments_geojson=tmp_path / 'segments.geojson', cache_dir=tmp_path / 'cache', data_dir=tmp_path / 'data', version='test', rock_min_confidence=0.80, prefer_rock_weight=1.0)
            cfg.cache_dir.mkdir(parents=True, exist_ok=True); cfg.data_dir.mkdir(parents=True, exist_ok=True)
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: DummyAnalyzer()):
                res = AIVisionStep(batch_limit=10).run(cfg, logger, force=False)
            out = gpd.read_file(out_path)
            self.assertTrue(res.skipped)
            self.assertEqual(out.loc[0, 'ai_surface_class'], 'rock')


    def test_rethreshold_ignores_nan_raw_columns(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            gdf = gpd.GeoDataFrame([
                {'segment_id': 'a', 'needs_ai': False, 'ai_surface_class': 'sand', 'ai_raw_surface_class': None, 'ai_confidence': 0.85, 'ai_raw_confidence': None, 'ai_vision_version': 'test', 'geometry': Point(14.0,45.0)},
                {'segment_id': 'b', 'needs_ai': False, 'ai_surface_class': 'unknown', 'ai_raw_surface_class': 'rock', 'ai_confidence': 0.85, 'ai_raw_confidence': 0.85, 'ai_vision_version': 'test', 'geometry': Point(14.1,45.1)},
            ], geometry='geometry', crs='EPSG:4326')
            out_path = tmp_path / 'segments_classified.geojson'
            gdf.to_file(out_path, driver='GeoJSON')
            cfg = SimpleNamespace(classified_geojson=out_path, segments_geojson=tmp_path / 'segments.geojson', cache_dir=tmp_path / 'cache', data_dir=tmp_path / 'data', version='test', rock_min_confidence=0.80, prefer_rock_weight=1.0)
            cfg.cache_dir.mkdir(parents=True, exist_ok=True); cfg.data_dir.mkdir(parents=True, exist_ok=True)
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: DummyAnalyzer()):
                AIVisionStep(batch_limit=10).run(cfg, logger, force=False)
            out = gpd.read_file(out_path)
            self.assertEqual(out.loc[0, 'ai_surface_class'], 'sand')


class RecordingAnalyzer(DummyAnalyzer):
    def __init__(self):
        self.calls = []

    def classify_segment(self, segment, context=None):
        self.calls.append(segment.get('segment_id'))
        from pipeline.ai.base import AIClassification
        return AIClassification(
            label='sand',
            confidence=0.9,
            rationale='ok',
            provider='dummy',
            raw={'usage': {'total_tokens': 100}, 'image_meta': {'cache_hit': True}},
        )


def _vision_fixture(tmp_path, rows):
    gdf = gpd.GeoDataFrame(rows, geometry='geometry', crs='EPSG:4326')
    in_path = tmp_path / 'segments.geojson'
    out_path = tmp_path / 'segments_classified.geojson'
    gdf.to_file(in_path, driver='GeoJSON')
    cfg = SimpleNamespace(
        classified_geojson=out_path,
        segments_geojson=in_path,
        cache_dir=tmp_path / 'cache',
        data_dir=tmp_path / 'data',
        version='test',
        rock_min_confidence=0.90,
        prefer_rock_weight=1.0,
        ai_provider='noop',
        vision_image_width=320,
        vision_image_height=240,
        vision_image_zoom=17,
        vision_image_extent_m=500.0,
        ai_budget_max_tokens=None,
        ai_budget_max_usd=None,
        ai_max_output_tokens=384,
        ai_usd_per_million_tokens=0.30,
    )
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg


class TestAIVisionFixes(unittest.TestCase):
    def test_provider_override_is_not_hardcoded_and_cache_size_is_propagated(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            cfg = _vision_fixture(tmp_path, [
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0, 45.0)},
            ])
            class Req: pass
            req = Req()
            req.image_path = tmp_path / 'x.jpg'
            req.meta_path = tmp_path / 'x.meta.json'
            req.image_path.write_bytes(b'x')
            req.meta_path.write_text('{}')
            captured = {}

            def fake_build(config, overrides=None):
                captured['provider'] = config.ai_provider
                captured['overrides'] = overrides
                return DummyAnalyzer()

            def fake_resolve(segment, cache_dir, **kwargs):
                captured['cache'] = Path(cache_dir)
                captured['width'] = kwargs.get('width')
                captured['height'] = kwargs.get('height')
                return req

            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', fake_build):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', fake_resolve):
                    AIVisionStep(batch_limit=10).run(cfg, logger)
            self.assertEqual(captured['provider'], 'noop')
            self.assertTrue(not captured['overrides'])
            self.assertEqual(captured['cache'], cfg.cache_dir / 'vision')
            self.assertEqual(captured['width'], 320)
            self.assertEqual(captured['height'], 240)

    def test_failed_call_is_not_marked_done_and_is_retried(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            cfg = _vision_fixture(tmp_path, [
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0, 45.0)},
            ])
            class Req: pass
            req = Req()
            req.image_path = tmp_path / 'x.jpg'
            req.meta_path = tmp_path / 'x.meta.json'
            req.image_path.write_bytes(b'x')
            req.meta_path.write_text('{}')

            class FailAnalyzer(DummyAnalyzer):
                def classify_segment(self, segment, context=None):
                    from pipeline.ai.base import AIClassification
                    return AIClassification(
                        label=None,
                        confidence=None,
                        rationale='vision backend failed: key=super-secret-key',
                        provider='poke_vision',
                        raw={
                            'vision_backend_error': 'boom key=super-secret-key',
                            'fallback': 'none',
                            'image_meta': {'url': 'https://maps.example/static?key=super-secret-key', 'cache_hit': False},
                        },
                    )

            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: FailAnalyzer()):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    AIVisionStep(batch_limit=10).run(cfg, logger)
            stored = cfg.classified_geojson.read_text(encoding='utf-8')
            self.assertNotIn('super-secret-key', stored)
            out = gpd.read_file(cfg.classified_geojson)
            version = out.loc[0, 'ai_vision_version']
            self.assertTrue(version is None or str(version) in {'', 'None', 'nan'})
            self.assertEqual(out.loc[0, 'ai_rationale'], 'vision_backend_error')

            retry = RecordingAnalyzer()
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: retry):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    again = AIVisionStep(batch_limit=10).run(cfg, logger, force=False)
            self.assertEqual(retry.calls, ['a'])
            self.assertEqual(again.details['processed_segments'], 1)
            retried = gpd.read_file(cfg.classified_geojson)
            self.assertEqual(retried.loc[0, 'ai_surface_class'], 'sand')

    def test_token_budget_stops_later_segments(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            cfg = _vision_fixture(tmp_path, [
                {'segment_id': name, 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0 + offset, 45.0)}
                for offset, name in enumerate(('a', 'b', 'c'))
            ])
            cfg.ai_budget_max_tokens = 150
            class Req: pass
            req = Req()
            req.image_path = tmp_path / 'x.jpg'
            req.meta_path = tmp_path / 'x.meta.json'
            req.image_path.write_bytes(b'x')
            req.meta_path.write_text('{}')
            analyzer = RecordingAnalyzer()
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: analyzer):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    result = AIVisionStep(batch_limit=10).run(cfg, logger)
            self.assertEqual(analyzer.calls, ['a', 'b'])
            self.assertTrue(result.details['stopped_for_budget'])
            self.assertEqual(result.details['tokens_used'], 200)
            self.assertEqual(result.details['processed_segments'], 2)

    def test_zero_usd_budget_stops_before_any_call(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            tmp_path = Path(td)
            cfg = _vision_fixture(tmp_path, [
                {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0, 45.0)},
            ])
            cfg.ai_budget_max_usd = 0
            class Req: pass
            req = Req()
            req.image_path = tmp_path / 'x.jpg'
            req.meta_path = tmp_path / 'x.meta.json'
            req.image_path.write_bytes(b'x')
            req.meta_path.write_text('{}')
            analyzer = RecordingAnalyzer()
            logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
            with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: analyzer):
                with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                    result = AIVisionStep(batch_limit=10).run(cfg, logger)
            self.assertEqual(analyzer.calls, [])
            self.assertTrue(result.details['stopped_for_budget'])
            self.assertEqual(result.details['processed_segments'], 0)

    def test_openai_usage_formats_stop_the_budget_before_the_next_call(self):
        from pipeline.ai.base import AIClassification
        formats = {
            'chat': {'openai': {'usage': {'prompt_tokens': 4000, 'completion_tokens': 1000, 'total_tokens': 5000}}, 'endpoint': 'https://api.openai.com/v1/chat/completions'},
            'responses': {'responses': {'usage': {'input_tokens': 4000, 'output_tokens': 1000, 'total_tokens': 5000}}, 'endpoint': 'https://api.openai.com/v1/responses'},
        }
        for name, raw_usage in formats.items():
            with self.subTest(format=name):
                from tempfile import TemporaryDirectory
                with TemporaryDirectory() as td:
                    tmp_path = Path(td)
                    cfg = _vision_fixture(tmp_path, [
                        {'segment_id': 'a', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.0, 45.0)},
                        {'segment_id': 'b', 'needs_ai': True, 'ai_surface_class': None, 'ai_vision_version': None, 'geometry': Point(14.1, 45.1)},
                    ])
                    cfg.ai_budget_max_tokens = 5000
                    cfg.ai_max_output_tokens = 384

                    class OpenAIUsageAnalyzer(DummyAnalyzer):
                        def __init__(self):
                            self.calls = []

                        def classify_segment(self, segment, context=None):
                            self.calls.append(segment.get('segment_id'))
                            return AIClassification(
                                label='sand',
                                confidence=0.9,
                                rationale='ok',
                                provider='poke_vision',
                                raw={'image_meta': {'cache_hit': True}, **raw_usage},
                            )

                    class Req: pass
                    req = Req()
                    req.image_path = tmp_path / 'x.jpg'
                    req.meta_path = tmp_path / 'x.meta.json'
                    req.image_path.write_bytes(b'x')
                    req.meta_path.write_text('{}')
                    analyzer = OpenAIUsageAnalyzer()
                    logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
                    with patch('pipeline.steps.ai_vision.build_ai_analyzer', lambda *a, **k: analyzer):
                        with patch('pipeline.steps.ai_vision.resolve_imagery_request', lambda *a, **k: req):
                            result = AIVisionStep(batch_limit=10).run(cfg, logger)
                    self.assertEqual(analyzer.calls, ['a'])
                    self.assertEqual(result.details['tokens_used'], 5000)
                    self.assertTrue(result.details['stopped_for_budget'])
                    self.assertEqual(result.details['processed_segments'], 1)


if __name__ == '__main__':
    unittest.main()
