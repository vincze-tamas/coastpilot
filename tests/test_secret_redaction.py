import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from shapely.geometry import LineString

from pipeline.ai.providers import PokeVisionProvider, _append_gemini_usage_log
from pipeline.redaction import redact_secrets
from pipeline.vision.imagery import download_segment_satellite_image, resolve_imagery_request


JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
SECRET = "super-secret-key"


class FakeResponse:
    def __init__(self, content, content_type="image/jpeg", status_code=200):
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"status {self.status_code} url=https://example.test?key={SECRET}")


class ListLogger:
    def __init__(self):
        self.messages = []

    def info(self, *args, **kwargs):
        self.messages.append(" ".join(str(arg) for arg in args))

    def warning(self, *args, **kwargs):
        self.messages.append(" ".join(str(arg) for arg in args))


class TestSecretRedaction(unittest.TestCase):
    def test_query_secrets_are_redacted(self):
        google = redact_secrets(f"https://maps.googleapis.com/maps/api/staticmap?center=1,2&key={SECRET}&zoom=1")
        mapbox = redact_secrets(f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/1,2,3/64x64?access_token={SECRET}")
        self.assertNotIn(SECRET, google)
        self.assertNotIn(SECRET, mapbox)
        self.assertIn("key=[REDACTED]", google)
        self.assertIn("access_token=[REDACTED]", mapbox)

    def test_download_persists_redacted_url_and_rejects_html(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = {"segment_id": "seg_1", "geometry": LineString([(13.9, 44.77), (13.901, 44.771)])}
            logger = ListLogger()
            html = FakeResponse(b"<html>error key=%s</html>" % SECRET.encode(), "text/html")
            with patch.dict("os.environ", {"BEACH_MAP_GOOGLE_STATIC_MAPS_KEY": SECRET}, clear=False):
                with patch("pipeline.vision.imagery.requests.get", return_value=html) as fetched:
                    with self.assertRaises(RuntimeError) as raised:
                        download_segment_satellite_image(segment, root, logger, max_retries=1, retry_backoff_seconds=0)
            self.assertEqual(fetched.call_count, 2)
            self.assertIn(SECRET, fetched.call_args.args[0])
            self.assertNotIn(SECRET, str(raised.exception))
            self.assertIsNone(raised.exception.__cause__)
            self.assertFalse(any(path.suffix == ".jpg" and path.is_file() for path in root.rglob("*")))
            self.assertFalse(any(SECRET in message for message in logger.messages))

            image = FakeResponse(JPEG, "image/jpeg")
            with patch.dict("os.environ", {"BEACH_MAP_GOOGLE_STATIC_MAPS_KEY": SECRET}, clear=False):
                with patch("pipeline.vision.imagery.requests.get", return_value=image):
                    meta = download_segment_satellite_image(segment, root, logger, max_retries=0, retry_backoff_seconds=0)
            self.assertNotIn(SECRET, meta["url"])
            self.assertNotIn(SECRET, Path(meta["meta_path"]).read_text(encoding="utf-8"))
            self.assertTrue(Path(meta["image_path"]).read_bytes().startswith(b"\xff\xd8\xff"))

    def test_cached_metadata_is_rewritten_without_secrets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = {"segment_id": "seg_1", "geometry": LineString([(13.9, 44.77), (13.901, 44.771)])}
            with patch.dict("os.environ", {"BEACH_MAP_GOOGLE_STATIC_MAPS_KEY": SECRET}, clear=False):
                request = resolve_imagery_request(segment, root)
                request.image_path.write_bytes(JPEG)
                request.meta_path.write_text(json.dumps({"url": request.url, "segment_id": "seg_1"}), encoding="utf-8")
                meta = download_segment_satellite_image(segment, root, None)
            self.assertNotIn(SECRET, meta["url"])
            self.assertNotIn(SECRET, request.meta_path.read_text(encoding="utf-8"))
            self.assertTrue(meta["cache_hit"])

    def test_gemini_key_goes_in_header_and_usage_log_stays_clean(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            provider = PokeVisionProvider(
                image_cache_dir=root,
                endpoint=f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={SECRET}",
                model="gemini-2.5-flash",
            )
            response = Mock()
            response.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": '{"label":"sand","confidence":0.8,"rationale":"beach"}'}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10},
            }
            usage_path = root / "usage.log"
            with patch.object(provider, "_api_key", return_value=SECRET):
                with patch.object(provider, "_image_b64", return_value="aaaa"):
                    with patch("pipeline.ai.providers._post_with_retry", return_value=(response, 0, 5)) as posted:
                        with patch("pipeline.ai.providers._gemini_usage_log_path", return_value=usage_path):
                            result = provider._call_gemini({"segment_id": "s"}, {"image_path": str(root / "x.jpg"), "url": f"https://example.test?key={SECRET}"})
            url = posted.call_args.args[0]
            headers = posted.call_args.kwargs["headers"]
            self.assertEqual(headers["x-goog-api-key"], SECRET)
            self.assertNotIn(SECRET, url)
            self.assertNotIn("key=", url)
            logged = usage_path.read_text(encoding="utf-8")
            self.assertNotIn(SECRET, logged)
            self.assertNotIn(SECRET, json.dumps(result.raw))
            self.assertNotIn(SECRET, result.rationale or "")

    def test_gemini_exception_text_is_not_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            provider = PokeVisionProvider(
                image_cache_dir=Path(temp),
                endpoint="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                model="gemini-2.5-flash",
            )
            logger = ListLogger()
            with patch.object(provider, "_api_key", return_value=SECRET):
                with patch("pipeline.ai.providers.download_segment_satellite_image", return_value={"image_path": str(Path(temp) / "x.jpg"), "url": f"https://example.test?key={SECRET}"}):
                    with patch("pipeline.ai.providers._post_with_retry", side_effect=RuntimeError(f"401 https://example.test?key={SECRET}")):
                        result = provider.classify_segment({"segment_id": "s"}, context={"logger": logger})
            self.assertEqual(result.rationale, "vision_backend_error")
            blob = json.dumps(result.raw) + " ".join(logger.messages)
            self.assertNotIn(SECRET, blob)

    def test_usage_log_redacts_a_dirty_endpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "usage.log"
            with patch("pipeline.ai.providers._gemini_usage_log_path", return_value=path):
                _append_gemini_usage_log(
                    segment_id="s",
                    model="gemini-2.5-flash",
                    endpoint=f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={SECRET}",
                    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "source": "response.usageMetadata"},
                    response={"candidates": [{"finishReason": "STOP"}]},
                    parsed={"label": "sand"},
                )
            self.assertNotIn(SECRET, path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
