import json
import logging
import math
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from shapely.geometry import LineString

from pipeline.ai.factory import build_ai_analyzer
from pipeline.ai.providers import (
    OUTBOUND_SEGMENT_FIELDS,
    HttpAIAnalyzer,
    LocalCommandAIAnalyzer,
    OpenAICompatibleAnalyzer,
    PokeVisionProvider,
    _jsonable,
    _outbound_segment,
    _validate_structured_output,
)
from pipeline.config import PipelineConfig


class TestAIProviders(unittest.TestCase):
    def test_validate_structured_output_invalid(self):
        out = _validate_structured_output({'label': 'BAD', 'confidence': None, 'rationale': ''})
        self.assertEqual(out['label'], 'unknown')

    def test_validate_structured_output_valid(self):
        out = _validate_structured_output({'label': 'sand', 'confidence': 0.91, 'rationale': 'ok'})
        self.assertEqual(out['label'], 'sand')
        self.assertGreaterEqual(out['confidence'], 0)
        self.assertLessEqual(out['confidence'], 1)

    def test_validate_structured_output_accepts_canonical_cobble(self):
        out = _validate_structured_output({'label': 'cobble', 'confidence': 0.74, 'rationale': 'rounded stones'})
        self.assertEqual(out['label'], 'cobble')

    def test_vision_prompt_defines_rock_against_sand_and_built(self):
        provider = PokeVisionProvider(image_cache_dir=Path('/tmp'))
        prompt = provider._vision_prompt({'segment_id': 'seg_x'}, {'image_path': '/tmp/x.jpg'})
        self.assertIn('exposed bedrock', prompt)
        self.assertIn('man-made', prompt)
        self.assertIn('sand: light', prompt)

    def test_openai_chat_and_responses_usage_is_attached(self):
        bodies = {
            'https://api.openai.com/v1': {
                'choices': [{'message': {'content': '{"label":"sand","confidence":0.9,"rationale":"beach"}'}}],
                'usage': {'prompt_tokens': 4000, 'completion_tokens': 1000, 'total_tokens': 5000},
            },
            'https://api.openai.com/v1/responses': {
                'output': [{'content': [{'type': 'output_text', 'text': '{"label":"rock","confidence":0.95,"rationale":"bedrock"}'}]}],
                'usage': {'input_tokens': 4200, 'output_tokens': 800, 'total_tokens': 5000},
            },
        }
        for endpoint, body in bodies.items():
            with self.subTest(endpoint=endpoint):
                provider = PokeVisionProvider(image_cache_dir=Path('/tmp'), endpoint=endpoint, model='gpt-4o')
                response = Mock()
                response.json.return_value = body
                with patch.object(provider, '_image_b64', return_value='aaaa'):
                    with patch('pipeline.ai.providers._post_with_retry', return_value=(response, 0, 5)):
                        result = provider._call_openai_compatible({'segment_id': 's'}, {'image_path': '/tmp/x.jpg'})
                self.assertEqual(result.raw['usage']['total_tokens'], 5000)
                self.assertNotEqual(result.raw['usage']['total_tokens'], 384)


class TestNonVisionProviderPayloads(unittest.TestCase):
    def setUp(self):
        self.segment = {
            "segment_id": "seg_payload",
            "geometry": LineString([(13.9, 44.77), (13.91, 44.78)]),
        }
        self.context = {"version": "1.0.0", "batch_limit": 2, "logger": logging.getLogger("coastpilot-payload-test")}

    def assert_payload_keeps_geometry_and_drops_logger(self, payload):
        json.dumps(payload)
        geometry = payload["segment"]["geometry"]
        self.assertEqual(geometry["type"], "LineString")
        self.assertEqual(geometry["coordinates"][0], [13.9, 44.77])
        self.assertEqual(geometry["coordinates"][1], [13.91, 44.78])
        self.assertNotIn("logger", payload["context"])
        self.assertEqual(payload["context"]["version"], "1.0.0")

    def test_http_and_openai_compatible_send_json_without_the_logger(self):
        captured = {}

        def fake_post(url, json=None, headers=None, timeout=None):
            captured["json"] = json
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {"label": "sand", "confidence": 0.66, "rationale": "fixture"}
            return response

        cases = (
            ("http", HttpAIAnalyzer(endpoint="http://127.0.0.1:9/classify", model="fixture")),
            ("openai_compatible", OpenAICompatibleAnalyzer(endpoint="http://127.0.0.1:9/v1", model="fixture")),
        )
        for name, analyzer in cases:
            with self.subTest(provider=name):
                captured.clear()
                with patch("pipeline.ai.providers.requests.post", fake_post):
                    result = analyzer.classify_segment(self.segment, self.context)
                self.assertEqual(result.label, "sand")
                self.assert_payload_keeps_geometry_and_drops_logger(captured["json"])

    def test_local_command_receives_json_geometry_without_the_logger(self):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "echo_label.py"
            script.write_text(textwrap.dedent("""
                import json
                import sys
                payload = json.load(sys.stdin)
                geometry = payload["segment"]["geometry"]
                if geometry["type"] != "LineString" or geometry["coordinates"][0] != [13.9, 44.77]:
                    raise SystemExit("geometry was not preserved")
                if "logger" in payload.get("context", {}):
                    raise SystemExit("logger was serialized")
                json.dump({"label": "rock", "confidence": 0.84, "rationale": "local fixture"}, sys.stdout)
            """), encoding="utf-8")
            analyzer = LocalCommandAIAnalyzer(command=[sys.executable, str(script)])
            result = analyzer.classify_segment(self.segment, self.context)
        self.assertEqual(result.label, "rock")
        self.assertAlmostEqual(result.confidence, 0.84)
        self.assertEqual(result.rationale, "local fixture")

    def test_factory_provider_choices_accept_geometry_and_logger(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "echo_label.py"
            script.write_text(textwrap.dedent("""
                import json, sys
                payload = json.load(sys.stdin)
                if payload["segment"]["geometry"]["type"] != "LineString":
                    raise SystemExit("missing geometry")
                if "logger" in payload.get("context", {}):
                    raise SystemExit("logger leaked")
                json.dump({"label": "pebble", "confidence": 0.5, "rationale": "factory"}, sys.stdout)
            """), encoding="utf-8")
            http = build_ai_analyzer(PipelineConfig(project_root=root, ai_provider="http", ai_endpoint="http://127.0.0.1:9/classify"))
            openai = build_ai_analyzer(PipelineConfig(project_root=root, ai_provider="openai_compatible", ai_endpoint="http://127.0.0.1:9/v1"))
            with patch.dict("os.environ", {"BEACH_MAP_AI_COMMAND": f"{sys.executable} {script}"}):
                command = build_ai_analyzer(PipelineConfig(project_root=root, ai_provider="local_command"))

            def fake_post(url, **kwargs):
                payload = kwargs["json"]
                json.dumps(payload)
                if payload["segment"]["geometry"]["type"] != "LineString" or "logger" in payload["context"]:
                    raise AssertionError("payload was not safe")
                response = Mock()
                response.raise_for_status.return_value = None
                response.json.return_value = {"label": "sand", "confidence": 0.4, "rationale": "http fixture"}
                return response

            with patch("pipeline.ai.providers.requests.post", fake_post):
                self.assertEqual(http.classify_segment(self.segment, self.context).label, "sand")
                self.assertEqual(openai.classify_segment(self.segment, self.context).label, "sand")
            self.assertEqual(command.classify_segment(self.segment, self.context).label, "pebble")

    def test_missing_numbers_become_json_null_and_geometry_stays(self):
        line = LineString([(13.9, 44.77), (13.91, 44.78)])
        matched = {
            "segment_id": "matched",
            "matched_beach_osm_id": np.int64(3),
            "segment_length_m": np.float64(50.0),
            "geometry": line,
        }
        unmatched = {
            "segment_id": "unmatched",
            "matched_beach_osm_id": np.float64("nan"),
            "segment_length_m": float("nan"),
            "source_osm_id": float("inf"),
            "geometry": line,
        }
        self.assertIsNone(_jsonable(float("nan")))
        self.assertIsNone(_jsonable(float("-inf")))
        self.assertIsNone(_jsonable(np.float64("nan")))
        self.assertEqual(_jsonable(np.float64(1.5)), 1.5)
        encoded = json.dumps([_outbound_segment(matched), _outbound_segment(unmatched)], allow_nan=False)
        parsed = json.loads(encoded)
        self.assertEqual(parsed[0]["matched_beach_osm_id"], 3)
        self.assertEqual(parsed[0]["segment_length_m"], 50.0)
        self.assertIsNone(parsed[1]["matched_beach_osm_id"])
        self.assertIsNone(parsed[1]["segment_length_m"])
        self.assertIsNone(parsed[1]["source_osm_id"])
        self.assertEqual(parsed[0]["geometry"]["type"], "LineString")
        self.assertEqual(parsed[0]["geometry"]["coordinates"], [[13.9, 44.77], [13.91, 44.78]])
        self.assertEqual(parsed[1]["geometry"]["coordinates"], [[13.9, 44.77], [13.91, 44.78]])
        self.assertFalse(math.isnan(parsed[0]["segment_length_m"]))

    def test_outbound_segment_allowlist_omits_legacy_urls_and_logger(self):
        placeholder_url = "https://example.invalid/imagery?key=placeholder-basemap"
        placeholder_token = "placeholder-access-token"
        placeholder_note = "placeholder-legacy-rationale"
        segment = {
            "segment_id": "seg_allow",
            "surface_class": "rock",
            "matched_beach_osm_id": 3,
            "geometry": LineString([(13.9, 44.77), (13.901, 44.771)]),
            "vision_image_url": placeholder_url,
            "vision_image_path": "/tmp/cache/segment.jpg",
            "ai_rationale": placeholder_note,
            "access_token": placeholder_token,
        }
        context = {
            "version": "1.0.0",
            "batch_limit": 1,
            "logger": logging.getLogger("coastpilot-allowlist-test"),
            "api_key": "placeholder-context-key",
        }
        captured = {}

        def fake_post(url, json=None, headers=None, timeout=None):
            captured["json"] = json
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {"label": "rock", "confidence": 0.5, "rationale": "allowlist"}
            return response

        analyzer = HttpAIAnalyzer(endpoint="http://127.0.0.1:9/classify", model="fixture")
        with patch("pipeline.ai.providers.requests.post", fake_post):
            result = analyzer.classify_segment(segment, context)
        self.assertEqual(result.label, "rock")
        encoded = json.dumps(captured["json"], allow_nan=False)
        self.assertNotIn(placeholder_url, encoded)
        self.assertNotIn(placeholder_token, encoded)
        self.assertNotIn(placeholder_note, encoded)
        self.assertNotIn("placeholder-context-key", encoded)
        self.assertNotIn("logger", encoded)
        sent = captured["json"]["segment"]
        self.assertTrue(set(sent).issubset(OUTBOUND_SEGMENT_FIELDS))
        self.assertNotIn("vision_image_url", sent)
        self.assertNotIn("access_token", sent)
        self.assertEqual(sent["segment_id"], "seg_allow")
        self.assertEqual(sent["geometry"]["type"], "LineString")
        self.assertEqual(sent["matched_beach_osm_id"], 3)
        self.assertEqual(set(captured["json"]["context"]), {"version", "batch_limit"})


if __name__ == '__main__':
    unittest.main()
