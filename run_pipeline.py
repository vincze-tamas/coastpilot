from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone

from pipeline.config import PipelineConfig, load_dotenv, resolve_project_root
from pipeline.logging_utils import setup_logging
from pipeline.redaction import redact_secrets
from pipeline.steps.ai_vision import AIVisionStep, count_remaining_unlabeled
from pipeline.steps.collection import OSMDataCollectionStep
from pipeline.steps.eu_enrichment import EUEnrichmentStep
from pipeline.steps.initial_classification import InitialClassificationStep
from pipeline.steps.segmentation_step import SegmentationStep
from pipeline.qa.metrics import build_quality_metrics


def build_manifest(config: PipelineConfig, results: dict[str, dict], source_meta: dict, eu_meta: dict | None, vision_meta: dict | None) -> dict:
    return {
        "version": config.version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bbox": config.bbox,
        "segment_length_m": config.segment_length_m,
        "match_distance_m": config.match_distance_m,
        "ai_provider": config.ai_provider,
        "raw_osm": str(config.raw_geojson),
        "segments": str(config.segments_geojson),
        "classified_segments": str(config.classified_geojson),
        "source_meta": source_meta,
        "eu_dataset": eu_meta,
        "vision": vision_meta,
        "steps": results,
    }




def _detail_sum(results: dict | None, key: str, caster):
    if not results:
        return caster(0)
    total = 0
    found = False
    for record in results.values():
        details = (record or {}).get("details") or {}
        if key in details and details[key] is not None:
            found = True
            total += caster(details[key])
    return caster(total) if found else caster(0)


def _run_summary(config: PipelineConfig, results: dict | None = None) -> dict:
    try:
        from pipeline.osm import load_geojson
        segments = load_geojson(config.classified_geojson) if config.classified_geojson.exists() else None
    except Exception:
        segments = None
    newly = int(_detail_sum(results, "newly_labeled_segments", int))
    estimated_tokens = int(_detail_sum(results, "tokens_used", int))
    estimated_cost = float(_detail_sum(results, "estimated_usd", float))
    if segments is None or len(segments) == 0:
        total = 0
        remaining = 0
        ai_total = 0
    else:
        total = int(len(segments))
        remaining = count_remaining_unlabeled(segments)
        ai_total = total - remaining
    return {
        "total_segments": total,
        "ai_labeled_total": ai_total,
        "newly_labeled_this_run": newly,
        "remaining_unlabeled": remaining,
        "estimated_tokens": estimated_tokens,
        "estimated_cost_usd": estimated_cost,
    }


def _env_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    return int(raw)


def _env_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    return float(raw)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Beach map OSM pipeline")
    parser.add_argument("--step", choices=["all", "fetch", "segment", "classify", "eu", "ai"], default="all")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if files exist")
    parser.add_argument("--segment-length-m", type=float, default=50.0)
    parser.add_argument("--match-distance-m", type=float, default=75.0)
    parser.add_argument("--bbox", type=str, default=None, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--project-root", type=str, default=None, help="Project root. Defaults to COASTPILOT_ROOT, /opt/apps/coastpilot when that directory exists, or the working directory")
    parser.add_argument("--ai-provider", type=str, default=None, help="AI provider. Defaults to BEACH_MAP_AI_PROVIDER or noop")
    parser.add_argument("--ai-endpoint", type=str, default=None)
    parser.add_argument("--ai-model", type=str, default=None)
    parser.add_argument("--vision-limit", type=int, default=100, help="Maximum number of segments to process in the AI vision step")
    parser.add_argument("--vision-segment-ids-csv", type=str, default=None, help="Optional CSV whose segment_id values define the exact AI vision candidates")
    parser.add_argument("--vision-segment-id-column", type=str, default="segment_id", help="Column to read from --vision-segment-ids-csv")
    parser.add_argument("--resume-from", choices=["fetch","segment","classify","eu","ai"], default=None, help="Start execution from this step")
    parser.add_argument("--stop-after", choices=["fetch","segment","classify","eu","ai"], default=None, help="Stop execution after this step")
    parser.add_argument("--manifest-path", type=str, default=None, help="Explicit manifest output path")
    defaults = PipelineConfig()
    parser.add_argument("--rock-min-confidence", type=float, default=defaults.rock_min_confidence, help="Minimum confidence for strict rock-positive outputs")
    parser.add_argument("--prefer-rock-weight", type=float, default=defaults.prefer_rock_weight, help="Weight boost for rock preference ranking")
    parser.add_argument("--quality-report", type=str, default=None, help="Optional path to write quality report JSON")
    parser.add_argument("--ai-budget-max-tokens", type=int, default=None, help="Stop the AI vision step at this token count")
    parser.add_argument("--ai-budget-max-usd", type=float, default=None, help="Stop the AI vision step at this estimated USD cost")
    parser.add_argument("--skip-eu", action="store_true", help="Skip the EU coastline enrichment download")
    return parser.parse_args()


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else PipelineConfig().bbox
    provider = args.ai_provider or os.getenv("BEACH_MAP_AI_PROVIDER") or "noop"
    token_budget = args.ai_budget_max_tokens
    if token_budget is None:
        token_budget = _env_int("COASTPILOT_AI_BUDGET_MAX_TOKENS")
    usd_budget = args.ai_budget_max_usd
    if usd_budget is None:
        usd_budget = _env_float("COASTPILOT_AI_BUDGET_MAX_USD")
    return PipelineConfig(
        project_root=resolve_project_root(getattr(args, "project_root", None)),
        segment_length_m=args.segment_length_m,
        match_distance_m=args.match_distance_m,
        bbox=bbox,
        ai_provider=provider,
        ai_endpoint=args.ai_endpoint,
        ai_model=args.ai_model,
        rock_min_confidence=args.rock_min_confidence,
        prefer_rock_weight=args.prefer_rock_weight,
        ai_budget_max_tokens=token_budget,
        ai_budget_max_usd=usd_budget,
    )


def _load_segment_ids_csv(path: str | None, column: str) -> set[str] | None:
    if not path:
        return None
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or column not in reader.fieldnames:
            raise SystemExit(f"{path} does not contain required column {column!r}")
        values = {str(row[column]).strip() for row in reader if str(row.get(column, "")).strip()}
    if not values:
        raise SystemExit(f"No segment ids found in {path} column {column!r}")
    return values


def _write_manifest(args, config, results, source_meta, eu_meta, vision_meta, *, status: str, error: dict | None, logger) -> None:
    manifest = build_manifest(config, results, source_meta, eu_meta, vision_meta)
    manifest["status"] = status
    if error:
        manifest["error"] = error
    try:
        manifest["run_summary"] = _run_summary(config, results)
    except Exception:
        manifest["run_summary"] = {
            "total_segments": 0,
            "ai_labeled_total": 0,
            "newly_labeled_this_run": 0,
            "remaining_unlabeled": 0,
            "estimated_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
    manifest_out = Path(args.manifest_path) if args.manifest_path else config.manifest_path
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if logger is not None:
        logger.info("Wrote manifest to %s", manifest_out)


def main() -> int:
    args = parse_args()
    load_dotenv(Path.cwd() / ".env")
    preliminary_root = resolve_project_root(getattr(args, "project_root", None))
    if preliminary_root.resolve() != Path.cwd().resolve():
        load_dotenv(preliminary_root / ".env")
    config = _config_from_args(args)
    config.project_root.mkdir(parents=True, exist_ok=True)
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    config.logs_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(config.log_path)
    logger.info("Starting pipeline version %s", config.version)
    logger.info("Configuration: %s", config)

    results: dict[str, dict] = {}
    source_meta: dict = {}
    eu_meta: dict = {}
    vision_meta: dict = {}
    exit_code = 0
    error_info = None

    collection_step = OSMDataCollectionStep()
    segmentation_step = SegmentationStep()
    classification_step = InitialClassificationStep()
    eu_step = EUEnrichmentStep()
    vision_step = AIVisionStep(batch_limit=args.vision_limit, target_segment_ids=_load_segment_ids_csv(args.vision_segment_ids_csv, args.vision_segment_id_column))

    step_order = ["fetch", "segment", "classify", "eu", "ai"]
    resume_idx = step_order.index(args.resume_from) if args.resume_from else 0
    stop_idx = step_order.index(args.stop_after) if args.stop_after else len(step_order)-1

    try:
        _run_selected_steps(
            args, config, logger, results,
            collection_step, segmentation_step, classification_step, eu_step, vision_step,
            resume_idx, stop_idx,
        )
        source_meta = results.get("_source_meta", {})
        eu_meta = results.pop("_eu_meta", {})
        vision_meta = results.pop("_vision_meta", {})
        results.pop("_source_meta", None)
    except Exception as exc:
        exit_code = 1
        error_info = {"type": type(exc).__name__, "message": redact_secrets(str(exc))[:1000]}
        source_meta = results.pop("_source_meta", {})
        eu_meta = results.pop("_eu_meta", {})
        vision_meta = results.pop("_vision_meta", {})
        logger.exception("Pipeline run failed")

    try:
        _write_manifest(
            args, config, results, source_meta, eu_meta, vision_meta,
            status="success" if exit_code == 0 else "failed",
            error=error_info,
            logger=logger,
        )
    except Exception:
        logger.exception("Failed to write manifest")
        return 1
    if exit_code == 0 and args.quality_report:
        build_quality_metrics(config.classified_geojson, Path(args.quality_report))
    return exit_code


def _run_selected_steps(args, config, logger, results, collection_step, segmentation_step, classification_step, eu_step, vision_step, resume_idx, stop_idx) -> None:
    source_meta: dict = {}
    eu_meta: dict = {}
    vision_meta: dict = {}
    try:
        _execute_steps(args, config, logger, results, collection_step, segmentation_step, classification_step, eu_step, vision_step, resume_idx, stop_idx, source_meta, eu_meta, vision_meta)
    finally:
        results["_source_meta"] = source_meta
        results["_eu_meta"] = eu_meta
        results["_vision_meta"] = vision_meta


def _adopt(target: dict, value) -> None:
    if not isinstance(value, dict) or value is target:
        return
    copied = dict(value)
    target.clear()
    target.update(copied)


def _execute_steps(args, config, logger, results, collection_step, segmentation_step, classification_step, eu_step, vision_step, resume_idx, stop_idx, source_meta, eu_meta, vision_meta) -> None:
    if args.step in ("all", "fetch") and resume_idx <= 0 <= stop_idx:
        outcome = collection_step.run(config, logger, force=args.force)
        results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        _adopt(source_meta, outcome.details.get("source_meta", source_meta))

    if args.step in ("all", "segment") and resume_idx <= 1 <= stop_idx:
        if not config.raw_geojson.exists():
            outcome = collection_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
            _adopt(source_meta, outcome.details.get("source_meta", source_meta))
        outcome = segmentation_step.run(config, logger, force=args.force)
        results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}

    if args.step in ("all", "classify") and resume_idx <= 2 <= stop_idx:
        if not config.raw_geojson.exists():
            outcome = collection_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
            _adopt(source_meta, outcome.details.get("source_meta", source_meta))
        if not config.segments_geojson.exists():
            outcome = segmentation_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        outcome = classification_step.run(config, logger, force=args.force)
        results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}

    eu_ran = False

    if args.step in ("all", "eu") and resume_idx <= 3 <= stop_idx and not args.skip_eu:
        if not config.raw_geojson.exists():
            outcome = collection_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
            _adopt(source_meta, outcome.details.get("source_meta", source_meta))
        if not config.segments_geojson.exists():
            outcome = segmentation_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        if not config.classified_geojson.exists():
            outcome = classification_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        outcome = eu_step.run(config, logger, force=args.force)
        results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        _adopt(eu_meta, outcome.details.get("dataset", eu_meta))
        eu_ran = True

    if args.step in ("all", "ai") and resume_idx <= 4 <= stop_idx:
        if not config.raw_geojson.exists():
            outcome = collection_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
            _adopt(source_meta, outcome.details.get("source_meta", source_meta))
        if not config.segments_geojson.exists():
            outcome = segmentation_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        if not config.classified_geojson.exists():
            outcome = classification_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        if not eu_ran and not args.skip_eu:
            outcome = eu_step.run(config, logger, force=args.force)
            results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
            _adopt(eu_meta, outcome.details.get("dataset", eu_meta))
        outcome = vision_step.run(config, logger, force=args.force)
        results[outcome.name] = {"output_path": str(outcome.output_path), "records": outcome.records, "skipped": outcome.skipped, "details": outcome.details}
        _adopt(vision_meta, outcome.details)


if __name__ == "__main__":
    raise SystemExit(main())
