#!/usr/bin/env python3
"""Run a small southern-Istria CoastPilot demo and write the Leaflet map.

Offline mode (the default) uses the bundled coastline sample and the local
heuristic, so it does not call Overpass or a paid model. Pass --online to
fetch that same bounding box, and --ai-provider poke_vision once GEMINI_API_KEY,
OPENAI_API_KEY, or a local Ollama endpoint is configured.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_dotenv

DEMO_BBOX = "13.898,44.767,13.908,44.775"
FIXTURE = ROOT / "fixtures" / "istria_mini.geojson"


def _has_api_key() -> bool:
    return any(os.getenv(name) for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "BEACH_MAP_AI_API_KEY", "BEACH_MAP_VISION_API_KEY"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the small Istria CoastPilot demo and build the map")
    parser.add_argument("--online", action="store_true", help="Fetch live OSM for the demo bounding box")
    parser.add_argument("--bbox", default=DEMO_BBOX, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--project-root", default=None, help="Where data/ and public/ are written. Defaults to the repository")
    parser.add_argument("--ai-provider", default=None, help="Defaults to BEACH_MAP_AI_PROVIDER or local_heuristic")
    parser.add_argument("--vision-limit", type=int, default=30)
    parser.add_argument("--ai-budget-max-usd", type=float, default=1.0)
    parser.add_argument("--ai-budget-max-tokens", type=int, default=200_000)
    parser.add_argument("--force", action="store_true", help="Rebuild derived files. Offline mode recopies the bundled sample")
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve() if args.project_root else ROOT
    load_dotenv(ROOT / ".env")
    if root != ROOT:
        load_dotenv(root / ".env")

    provider = args.ai_provider or os.getenv("BEACH_MAP_AI_PROVIDER") or "local_heuristic"
    if provider == "local_heuristic" and _has_api_key() and not args.ai_provider and not os.getenv("BEACH_MAP_AI_PROVIDER"):
        print("An API key is set. This demo stays on local_heuristic.")
        print("Re-run with --ai-provider poke_vision to use Gemini, OpenAI, or Ollama. Budget caps still apply.")

    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "raw_osm.geojson"
    if not args.online and (args.force or not raw_path.exists()):
        shutil.copyfile(FIXTURE, raw_path)
    if args.force and not args.online:
        for name in ("segments.geojson", "segments_classified.geojson"):
            derived = data_dir / name
            if derived.exists():
                derived.unlink()

    env = os.environ.copy()
    env["COASTPILOT_ROOT"] = str(root)
    command = [
        sys.executable,
        str(ROOT / "run_pipeline.py"),
        "--step",
        "all",
        "--skip-eu",
        "--project-root",
        str(root),
        "--bbox",
        args.bbox,
        "--ai-provider",
        provider,
        "--vision-limit",
        str(args.vision_limit),
        "--ai-budget-max-usd",
        str(args.ai_budget_max_usd),
        "--ai-budget-max-tokens",
        str(args.ai_budget_max_tokens),
        "--manifest-path",
        str(data_dir / "manifest_demo.json"),
    ]
    if args.online and args.force:
        command.append("--force")
    print("Running:", " ".join(command))
    subprocess.run(command, check=True, cwd=str(ROOT), env=env)

    classified = data_dir / "segments_classified.geojson"
    map_path = root / "public" / "coastpilot_map.html"
    map_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "build_map_ui.py"),
        "--input",
        str(classified),
        "--output",
        str(map_path),
    ]
    subprocess.run(map_cmd, check=True, cwd=str(ROOT), env=env)
    print(f"Map written to {map_path}")
    print(f"Provider: {provider}. Esri imagery is used automatically when no Google or Mapbox key is set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
