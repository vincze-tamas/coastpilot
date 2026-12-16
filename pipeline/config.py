from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

LEGACY_PROJECT_ROOT = Path("/opt/apps/coastpilot")


def load_dotenv(path: Path, *, override: bool = False) -> None:
    """Load KEY=VALUE pairs. Existing environment variables win unless override is set."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or (key in os.environ and not override):
            continue
        os.environ[key] = value.strip().strip('"').strip("'")


def resolve_project_root(explicit: str | Path | None = None) -> Path:
    """CLI flag, then COASTPILOT_ROOT, then the legacy install path, then the working directory."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.getenv("COASTPILOT_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if LEGACY_PROJECT_ROOT.is_dir():
        return LEGACY_PROJECT_ROOT.resolve()
    return Path.cwd().resolve()


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path = field(default_factory=resolve_project_root)
    version: str = "1.0.0"
    overpass_url: str = "https://overpass-api.de/api/interpreter"
    bbox: Tuple[float, float, float, float] = (13.35, 44.95, 15.05, 45.85)
    segment_length_m: float = 50.0
    match_distance_m: float = 75.0
    ai_provider: str = "noop"
    ai_endpoint: str | None = None
    ai_model: str | None = None
    ai_api_key_env: str = "BEACH_MAP_AI_API_KEY"
    ai_timeout_seconds: float = 120.0
    ai_max_retries: int = 2
    ai_retry_backoff_seconds: float = 1.5
    ai_max_output_tokens: int = 384
    ai_budget_max_tokens: int | None = None
    ai_budget_max_usd: float | None = None
    ai_usd_per_million_tokens: float = 0.30
    vision_image_width: int = 640
    vision_image_height: int = 640
    vision_image_zoom: int = 17
    vision_image_extent_m: float = 500.0
    rock_min_confidence: float = 0.80
    prefer_rock_weight: float = 1.0

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def cache_dir(self) -> Path:
        return self.project_root / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def raw_geojson(self) -> Path:
        return self.data_dir / "raw_osm.geojson"

    @property
    def segments_geojson(self) -> Path:
        return self.data_dir / "segments.geojson"

    @property
    def classified_geojson(self) -> Path:
        return self.data_dir / "segments_classified.geojson"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / f"manifest_v{self.version}.json"

    @property
    def log_path(self) -> Path:
        return self.logs_dir / f"pipeline_v{self.version}.log"
