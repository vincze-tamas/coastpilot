# Changelog

## [Unreleased]

### Added

- Add an offline southern-Istria demo (`python scripts/run_demo.py`) that writes a filterable Leaflet map, plus Docker, `.env.example`, and a configurable project root (`COASTPILOT_ROOT` or `--project-root`).
- Enforce `ai_budget_max_tokens` and `ai_budget_max_usd` while the AI vision step is running.
- Add a minimal GitHub Actions `Python tests` job for pull requests to `main`
  and pushes to `main`, checking dependencies, Python compilation, and unit
  tests on Python 3.12 without production secrets or live pipeline execution.

### Fixed

- Keep API keys and access tokens out of cached metadata, GeoJSON, gold CSVs, usage logs, and error text. Gemini calls send the key in `x-goog-api-key` instead of the URL.
- Count OpenAI chat and responses usage before the token budget, keep the offline demo on the local heuristic, rebuild demo artifacts when the mode changes, and escape model text in the map.
- Write the demo under `demo/` so it does not replace pipeline files in `data/`, and keep `--force` offline on the bundled fixture instead of calling Overpass.
- Send JSON-safe segment geometry to the `http`, `openai_compatible`, and `local_command` providers, and leave the logger out of those payloads.
- Turn missing and non-finite numbers into JSON null, and send those providers only an allowlisted segment payload so legacy imagery URLs stay local.
- Build the Docker image from the tracked runtime sources only, and keep generated `data/` and `demo/` trees out of the build context.
- Add a GitHub Actions smoke job that builds the image and runs the offline demo with no network.
- Honor `--ai-provider`, and do not mark failed AI rows done, so the next run retries them.
- Write a failure manifest and exit non-zero when a pipeline run raises. Report the real `newly_labeled_this_run` count.
- Retry satellite downloads and refuse to cache non-image responses. Share `cache/vision` and the configured image size between the vision step and the provider.
- Keep curved coastline geometry, match the nearest beach within the configured distance, give `cobble` its own map color, and stop gold-sample dedup from reusing the wrong index.
- Wire `--quality-report PATH` to write quality metrics from classified data
  after a successful pipeline run, with CLI regression tests and usage docs.
- Use valid pandas boolean masks in quality metrics and include `cobble` in
  the class distribution, with regression tests for labels, confidence bands,
  missing columns, empty inputs, and persisted JSON output.

### Security

- Restrict the labeler image proxy to the configured cache directory and real image files. Compare the label token with `hmac.compare_digest`, and accept it from the query string, `X-Label-Token`, or the `label_token` cookie.
- Bind the standalone review labeler to `127.0.0.1` by default and refuse
  non-loopback startup unless `COASTPILOT_LABEL_TOKEN` is non-blank.
- Add regression tests for safe startup defaults, rejected unauthenticated
  network startup, and token-protected read/write routes using temporary CSVs.
- Document SSH-tunnel access and the token requirement for alternative launchers.
