from __future__ import annotations

import os
import re
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

SECRET_QUERY_KEYS = frozenset(
    {"key", "api_key", "apikey", "access_token", "token", "client_secret", "x-goog-api-key"}
)

_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:key|api_key|apikey|access_token|token|client_secret|x-goog-api-key)=)([^&#\s\"']+)"
)
_ASSIGN_SECRET = re.compile(
    r"(?i)(\b(?:key|api_key|apikey|access_token|token|client_secret|x-goog-api-key)\b\s*[=:]\s*)([^\s&\"',}]+)"
)

_SECRET_ENV_VARS = (
    "BEACH_MAP_GOOGLE_STATIC_MAPS_KEY",
    "GOOGLE_STATIC_MAPS_API_KEY",
    "BEACH_MAP_MAPBOX_ACCESS_TOKEN",
    "MAPBOX_ACCESS_TOKEN",
    "BEACH_MAP_VISION_API_KEY",
    "BEACH_MAP_AI_API_KEY",
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "COASTPILOT_LABEL_TOKEN",
)


def known_secret_values() -> list[str]:
    values: list[str] = []
    for name in _SECRET_ENV_VARS:
        raw = os.getenv(name)
        if not raw:
            continue
        secret = raw.strip().strip('"').strip("'")
        if len(secret) >= 6:
            values.append(secret)
    return values


def strip_secret_query(url: str) -> str:
    if not url or "://" not in url:
        return url
    parts = urlsplit(url)
    kept = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in SECRET_QUERY_KEYS
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment))


def redact_secrets(value, extra_secrets: list[str] | tuple[str, ...] | None = None) -> str:
    """Remove API keys and access tokens from URLs, logs, and error text."""
    if value is None:
        return ""
    text = str(value)
    secrets: list[str] = []
    for secret in list(extra_secrets or []) + known_secret_values():
        if not secret:
            continue
        cleaned = str(secret).strip().strip('"').strip("'")
        if len(cleaned) >= 6 and cleaned not in secrets:
            secrets.append(cleaned)
    for secret in secrets:
        text = text.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded and encoded != secret:
            text = text.replace(encoded, "[REDACTED]")
    text = _QUERY_SECRET.sub(r"\1[REDACTED]", text)
    text = _ASSIGN_SECRET.sub(r"\1[REDACTED]", text)
    return text
