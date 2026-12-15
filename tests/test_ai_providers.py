import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline.ai.providers import PokeVisionProvider, _validate_structured_output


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


if __name__ == '__main__':
    unittest.main()
