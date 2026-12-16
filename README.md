# CoastPilot

CoastPilot is a geospatial pipeline for coastline segmentation and shoreline surface classification.

It processes coastal geometry, enriches it, and applies AI vision classification to unresolved segments.

## What it does

1. Collects coastline and beach-related geometry.
2. Splits coastline into fixed-length segments.
3. Runs initial rule-based classification.
4. Enriches segments with external coastal reference data.
5. Runs AI vision classification for unresolved segments.
6. Produces versioned artifacts and manifest metadata.

Canonical surface labels used by AI vision and gold labels:
- rock
- pebble
- cobble
- sand
- built
- unknown

Strict rocky policy: only `rock` counts as rocky. `pebble` and `cobble` are separate non-rocky classes for evaluation and recommendation QA.

## Main features

- Deterministic segmentation and reproducible outputs.
- Cached imagery reuse for faster reruns.
- Configurable AI providers and models.
- Retry/backoff and structured-output validation for model responses.
- Run manifest with step-level details and summary.
- Unit tests for core AI pipeline behavior.

## Repository structure

- pipeline/
  - ai/: provider routing and model-call logic
  - steps/: pipeline execution steps
  - vision/: imagery resolve/download/cache helpers
  - qa/: quality metrics helpers
- run_pipeline.py: CLI entrypoint
- tests/: unit tests
- docs/: fix plan, quality review, spec review

## Requirements

- Python 3.11+
- Linux recommended
- Dependencies from requirements.txt
- API keys for token-billed providers (when using hosted models)

## Quickstart

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/run_demo.py
```

That one command runs the bundled southern Istria sample (near Rt Kamenjak, bbox `13.898,44.767,13.908,44.775`) with `--ai-provider local_heuristic` and no paid API key. It writes `demo/public/coastpilot_map.html`: a Leaflet map with a surface legend, confidence and rock-score filters, a rock-recommendation toggle, and segment popups. Demo files stay under `demo/` and do not replace `data/raw_osm.geojson` or other pipeline outputs.

Open the HTML file in a browser. Tiles and Leaflet load from the network; the segment data is embedded.

### Docker

```sh
docker build -t coastpilot .
docker run --rm -v "$PWD/demo:/app/demo" coastpilot
```

The image default is the same offline demo. Pass extra arguments to override it:

```sh
docker run --rm -v "$PWD/demo:/app/demo" --env-file .env \
  coastpilot python scripts/run_demo.py --online --ai-provider poke_vision --vision-limit 10 --ai-budget-max-usd 0.5
```

### Live OSM and paid or local models

```sh
# Live Overpass for the same small bbox, still no model bill
python scripts/run_demo.py --online --ai-provider noop

# Gemini, OpenAI, or local Ollama. Put the key or endpoint in .env.
# poke_vision uses Esri World Imagery unless a Google or Mapbox key is set.
python scripts/run_demo.py --online --ai-provider poke_vision --vision-limit 10 --ai-budget-max-usd 0.50
```

`GEMINI_API_KEY` is sent as the `x-goog-api-key` header. `OPENAI_API_KEY` is a bearer token. A local Ollama endpoint is `BEACH_MAP_VISION_ENDPOINT` (default `http://127.0.0.1:11434/api/chat`). Leaving `BEACH_MAP_AI_PROVIDER` empty keeps `run_pipeline.py` on `noop`. The offline demo always uses `local_heuristic` unless you pass `--ai-provider`. `--online` uses that flag, then `BEACH_MAP_AI_PROVIDER`, then `local_heuristic`. Switching demo mode or provider rebuilds the OSM extract and classified segments inside `demo/`. `--force` offline recopies the bundled fixture and does not call Overpass.

Project root is `--project-root`, then `COASTPILOT_ROOT`, then `/opt/apps/coastpilot` when that directory exists, otherwise the working directory.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Usage

Run full pipeline:
- python run_pipeline.py --step all

Run AI step only:
- python run_pipeline.py --step ai --vision-limit 100 --ai-provider local_heuristic

Resume/stop controls:
- python run_pipeline.py --step all --resume-from eu --stop-after ai

Explicit manifest output:
- python run_pipeline.py --step all --manifest-path /tmp/coastpilot_manifest.json

Skip the large EU coastline download:
- python run_pipeline.py --step all --skip-eu

Budget caps (also `COASTPILOT_AI_BUDGET_MAX_TOKENS` and `COASTPILOT_AI_BUDGET_MAX_USD`):
- python run_pipeline.py --step ai --ai-provider poke_vision --vision-limit 20 --ai-budget-max-usd 1 --ai-budget-max-tokens 200000

Optional quality report:
- python run_pipeline.py --step classify --quality-report /tmp/coastpilot_quality.json

After a successful run, `--quality-report PATH` writes JSON metrics from
`data/segments_classified.geojson`: label coverage, unknown ratio, class
distribution, and confidence bands. The classified file must exist and the
output directory must already exist. Without the flag, no quality report is
generated.

## Review labeler

Start the standalone labeler with `python tools/labeler_app.py`. It binds to
`127.0.0.1:8787` by default; use an SSH local forward for remote review rather
than exposing the development server.

- `COASTPILOT_LABEL_HOST` overrides the bind address. Non-loopback addresses
  (including `0.0.0.0` and `::`) require a non-blank `COASTPILOT_LABEL_TOKEN`;
  otherwise startup exits before opening a listener.
- When a token is configured, every route requires it in the `token` query
  parameter, the `X-Label-Token` header, or the `label_token` cookie. The
  comparison uses `hmac.compare_digest`. Keep tokens out of source control and
  shared logs; use a private, high-entropy value and HTTPS for network access.
- `/image` only serves files that resolve inside `COASTPILOT_IMAGE_CACHE`
  (default `<project>/cache`) and that have an image extension plus image bytes.
- The startup guard applies to the standalone script. If using an alternative
  WSGI launcher or reverse proxy, configure a token explicitly before making
  the app reachable beyond localhost; those launchers control their own bind.
- `COASTPILOT_LABEL_INPUT` and `COASTPILOT_LABEL_OUTPUT` select the CSV paths.

## Outputs

Typical outputs:
- data/segments.geojson
- data/segments_classified.geojson
- data/manifest_v<version>.json

Manifest includes:
- configuration context
- per-step records/details
- AI vision metadata
- run summary

## AI cost notes

Current token-cost path is hosted AI vision inference (for example Gemini/OpenAI-compatible endpoints).

The project includes:
- response contract validation
- retry/backoff
- timeout controls
- usage logging (gemini_usage.log when Gemini route is used)
- reduced default output-token settings

## Quality checks

- python -m compileall run_pipeline.py pipeline tests scripts tools
- python -m unittest discover -s tests -v

GitHub Actions runs the `Python tests` job on pull requests targeting `main`
and pushes to `main`, using Python 3.12 on `ubuntu-latest` with a 10-minute
timeout and read-only repository access. From the repository root it runs:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m compileall -q run_pipeline.py pipeline tests scripts tools
python -m unittest discover -s tests -v
```

The same workflow also runs a `Docker offline demo` job. It builds the image
from the checkout, runs `python scripts/run_demo.py` with `--network none`, and
checks that `demo/public/coastpilot_map.html` is nonempty. That job uses the
bundled fixture only. CI does not require production secrets, publish an image,
start a live data collection, call a paid vision API, or deploy.

## Current limitations

- Token and estimated-USD budgets stop an AI vision run before the next segment. The USD figure uses `ai_usd_per_million_tokens` (default 0.30) and is an estimate, not an invoice.
- Resume is step-level, not per-segment checkpoint-level. Rows whose model call failed are left unlabeled so the next run retries them without `--force`.
- Full long-run benchmark depends on environment and provider limits.
- The demo skips EU coastline enrichment (`--skip-eu`). Run `--step eu` when you want that dataset.

## License

No license file is currently included.
Add one before public/commercial distribution.
