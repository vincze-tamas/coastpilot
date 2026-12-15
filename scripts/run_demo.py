#!/usr/bin/env python3
"""Run a small southern-Istria CoastPilot demo and write the Leaflet map.

Offline mode (the default) uses the bundled coastline sample and the local
heuristic, so it does not call Overpass or a paid model. A configured
BEACH_MAP_AI_PROVIDER does not change that. Pass --online to fetch the same
bounding box, and --ai-provider poke_vision once GEMINI_API_KEY, OPENAI_API_KEY,
or a local Ollama endpoint is configured. Switching mode or provider in the
same directory rebuilds the OSM and classification artifacts.
"""
from __future__ import annotations

import argparse
import json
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
DEMO_DIR_NAME = "demo"
DEMO_STAMP = "demo_run.json"
DERIVED_NAMES = ("raw_osm.geojson", "segments.geojson", "segments_classified.geojson")


def demo_workspace(project_root: Path) -> Path:
    """Pipeline root used only by the demo, separate from data/ and public/."""
    return Path(project_root) / DEMO_DIR_NAME


def _has_api_key() -> bool:
    return any(os.getenv(name) for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "BEACH_MAP_AI_API_KEY", "BEACH_MAP_VISION_API_KEY"))


def resolve_demo_provider(explicit: str | None, *, online: bool) -> str:
    """Offline stays on the local heuristic unless the CLI names a provider."""
    if explicit:
        return explicit
    if not online:
        return "local_heuristic"
    return os.getenv("BEACH_MAP_AI_PROVIDER") or "local_heuristic"


def demo_signature(*, online: bool, provider: str, bbox: str) -> dict[str, str]:
    return {"mode": "online" if online else "offline", "provider": provider, "bbox": bbox}


def _read_stamp(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def prepare_demo_inputs(project_root: Path, *, online: bool, provider: str, bbox: str, force: bool) -> bool:
    """Drop demo-workspace artifacts that belong to a different mode or provider.

    Ordinary pipeline files under project_root/data are never removed.
    Returns True when demo files were removed so the next run rebuilds them.
    """
    data_dir = demo_workspace(project_root) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    signature = demo_signature(online=online, provider=provider, bbox=bbox)
    previous = _read_stamp(data_dir / DEMO_STAMP)
    changed = force or previous != signature
    if changed:
        for name in DERIVED_NAMES:
            path = data_dir / name
            if path.is_file():
                path.unlink()
    raw_path = data_dir / "raw_osm.geojson"
    if not online and not raw_path.exists():
        shutil.copyfile(FIXTURE, raw_path)
    return changed


def write_demo_stamp(project_root: Path, *, online: bool, provider: str, bbox: str) -> None:
    path = demo_workspace(project_root) / "data" / DEMO_STAMP
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(demo_signature(online=online, provider=provider, bbox=bbox), indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the small Istria CoastPilot demo and build the map")
    parser.add_argument("--online", action="store_true", help="Fetch live OSM for the demo bounding box")
    parser.add_argument("--bbox", default=DEMO_BBOX, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--project-root", default=None, help="Project that owns the demo/ workspace. Defaults to the repository. Files in data/ are left untouched")
    parser.add_argument("--ai-provider", default=None, help="Offline default is local_heuristic. Online default is BEACH_MAP_AI_PROVIDER or local_heuristic")
    parser.add_argument("--vision-limit", type=int, default=30)
    parser.add_argument("--ai-budget-max-usd", type=float, default=1.0)
    parser.add_argument("--ai-budget-max-tokens", type=int, default=200_000)
    parser.add_argument("--force", action="store_true", help="Rebuild derived files. Offline mode recopies the bundled sample")
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve() if args.project_root else ROOT
    load_dotenv(ROOT / ".env")
    if root != ROOT:
        load_dotenv(root / ".env")

    provider = resolve_demo_provider(args.ai_provider, online=args.online)
    if not args.online and provider == "local_heuristic" and (_has_api_key() or os.getenv("BEACH_MAP_AI_PROVIDER")):
        print("Offline demo stays on local_heuristic.")
        print("Re-run with --ai-provider poke_vision, or add --online, to use Gemini, OpenAI, or Ollama. Budget caps still apply.")

    workspace = demo_workspace(root)
    prepare_demo_inputs(root, online=args.online, provider=provider, bbox=args.bbox, force=args.force)
    data_dir = workspace / "data"

    env = os.environ.copy()
    env["COASTPILOT_ROOT"] = str(workspace)
    command = [
        sys.executable,
        str(ROOT / "run_pipeline.py"),
        "--step",
        "all",
        "--skip-eu",
        "--project-root",
        str(workspace),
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
    write_demo_stamp(root, online=args.online, provider=provider, bbox=args.bbox)

    classified = data_dir / "segments_classified.geojson"
    map_path = workspace / "public" / "coastpilot_map.html"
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
