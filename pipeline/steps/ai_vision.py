from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import geopandas as gpd
import pandas as pd

from ..ai.base import AIClassification
from ..ai.factory import build_ai_analyzer
from ..config import PipelineConfig
from ..osm import load_geojson, save_geojson
from ..recommendation import preference_score, recommendation_band
from ..redaction import redact_secrets
from ..vision.imagery import resolve_imagery_request, vision_image_cache_dir
from .base import StepResult

_FREE_AI_PROVIDERS = {
    "",
    "noop",
    "none",
    "dummy",
    "local",
    "local_heuristic",
    "heuristic",
    "rule",
    "local_command",
    "command",
}


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        return False
    text = str(value).strip()
    return text in {"", "None", "nan", "<NA>"}


def _call_failed(classification: AIClassification) -> bool:
    return _is_blank(classification.label)


def _failure_code(classification: AIClassification) -> str:
    raw = classification.raw or {}
    if raw.get("vision_backend_error"):
        return "vision_backend_error"
    text = (classification.rationale or "").lower()
    if "not configured" in text or "no ai provider" in text:
        return "ai_not_configured"
    return "ai_call_failed"


def count_remaining_unlabeled(segments) -> int:
    """Rows with a missing label or an unknown label. Matches the post-run AI vision count."""
    if segments is None or len(segments) == 0:
        return 0
    if "ai_surface_class" not in getattr(segments, "columns", []):
        return int(len(segments))
    labels = segments["ai_surface_class"]
    text = labels.astype(str).str.strip().str.lower()
    unlabeled = labels.isna() | text.isin({"", "none", "nan", "unknown", "<na>"})
    return int(unlabeled.sum())


def _image_meta(classification: AIClassification) -> dict[str, Any]:
    meta = (classification.raw or {}).get("image_meta") or {}
    return meta if isinstance(meta, dict) else {}


def _tokens_for_call(classification: AIClassification, fallback_tokens: int) -> int:
    usage = (classification.raw or {}).get("usage")
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if total is None:
            try:
                total = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
            except (TypeError, ValueError):
                total = 0
        try:
            total = int(total or 0)
        except (TypeError, ValueError):
            total = 0
        if total > 0:
            return total
    provider = str(classification.provider or "").strip().lower()
    if provider in _FREE_AI_PROVIDERS:
        return 0
    if (classification.raw or {}).get("endpoint") or (classification.raw or {}).get("vision_backend_error") or usage is not None:
        return max(1, int(fallback_tokens))
    return 0


def _budget_reached(tokens_used: int, usd_used: float, config: PipelineConfig) -> bool:
    max_tokens = getattr(config, "ai_budget_max_tokens", None)
    max_usd = getattr(config, "ai_budget_max_usd", None)
    if max_tokens is not None and tokens_used >= int(max_tokens):
        return True
    if max_usd is not None and usd_used >= float(max_usd):
        return True
    return False


def _imagery_request_for(row, config: PipelineConfig):
    return resolve_imagery_request(
        row.to_dict(),
        vision_image_cache_dir(config.cache_dir),
        width=int(getattr(config, "vision_image_width", 640) or 640),
        height=int(getattr(config, "vision_image_height", 640) or 640),
        zoom=int(getattr(config, "vision_image_zoom", 17) or 17),
        extent_m=float(getattr(config, "vision_image_extent_m", 500.0) or 500.0),
    )




def _confidence_value(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _strict_rock_label(label: str | None, confidence: Any, rock_min_confidence: float) -> str | None:
    if label != "rock":
        return label
    conf = _confidence_value(confidence)
    if conf is None or conf < rock_min_confidence:
        return "unknown"
    return label


def _apply_rock_objective_columns(segments, config: PipelineConfig):
    updated = segments.copy()
    if "ai_surface_class" not in updated.columns:
        return updated

    def usable(value: Any) -> bool:
        return value not in (None, "", "None") and not pd.isna(value)

    def raw_label(row) -> str | None:
        value = row.get("ai_raw_surface_class") if "ai_raw_surface_class" in updated.columns else None
        if usable(value):
            return value
        return row.get("ai_surface_class")

    def raw_confidence(row) -> Any:
        value = row.get("ai_raw_confidence") if "ai_raw_confidence" in updated.columns else None
        if usable(value):
            return value
        return row.get("ai_confidence")

    def strict_label_row(row) -> str | None:
        return _strict_rock_label(
            raw_label(row),
            raw_confidence(row),
            getattr(config, "rock_min_confidence", 0.90),
        )

    def score_row(row) -> float:
        return preference_score(
            row.get("ai_surface_class"),
            raw_confidence(row),
            prefer_rock=getattr(config, "prefer_rock_weight", 1.0),
        )

    updated["ai_surface_class"] = updated.apply(strict_label_row, axis=1)
    updated["rock_preference_score"] = updated.apply(score_row, axis=1)
    updated["rock_recommendation_band"] = updated["rock_preference_score"].apply(recommendation_band)
    return updated

def _backup_output_file(output_path, backup_root, logger) -> None:
    if not output_path.exists():
        logger.warning("Backup skipped because output file is missing: %s", output_path)
        return

    backup_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    base_name = f"{output_path.stem}_{timestamp}{output_path.suffix}"
    backup_path = backup_root / base_name
    counter = 1
    while backup_path.exists():
        backup_path = backup_root / f"{output_path.stem}_{timestamp}_{counter}{output_path.suffix}"
        counter += 1
    shutil.copy2(output_path, backup_path)
    logger.info("Backed up AI batch output to %s", backup_path)


@dataclass
class AIVisionStep:
    name: str = "ai_vision"
    batch_limit: int = 100
    target_segment_ids: set[str] | None = None

    def run(self, config: PipelineConfig, logger, force: bool = False) -> StepResult:
        output_path = config.classified_geojson
        segments = load_geojson(output_path) if output_path.exists() else load_geojson(config.segments_geojson)

        backup_root = config.data_dir / "backups" / "segments_classified"

        if segments.empty:
            logger.warning("No segments available for AI vision classification")
            save_geojson(segments, output_path)
            _backup_output_file(output_path, backup_root, logger)
            return StepResult(name=self.name, output_path=output_path, records=0, details={"batch_limit": self.batch_limit})

        analyzer = build_ai_analyzer(config)
        candidates: list[tuple[int, bool, str]] = []
        skipped_already_done = 0
        cache_hits = 0
        target_segment_ids = {str(s) for s in self.target_segment_ids} if self.target_segment_ids else None
        target_total = 0
        target_missing = 0
        for idx, row in segments.iterrows():
            segment_id = str(row.get("segment_id") or idx)
            if target_segment_ids is not None:
                if segment_id not in target_segment_ids:
                    continue
                target_total += 1
            needs_ai = bool(row.get("needs_ai", True))
            version_text = "" if _is_blank(row.get("ai_vision_version")) else str(row.get("ai_vision_version")).strip()
            already_done = version_text == str(config.version)
            current_label = row.get("ai_surface_class")
            label_text = "" if _is_blank(current_label) else str(current_label).strip().lower()
            label_missing = label_text == ""
            if target_segment_ids is not None and (label_missing or label_text == "unknown"):
                target_missing += 1
            if already_done and not force:
                skipped_already_done += 1
                continue
            try:
                request = _imagery_request_for(row, config)
                has_cached_image = request.image_path.exists() and request.meta_path.exists()
            except Exception as exc:
                logger.warning("Unable to resolve imagery request for %s: %s", row.get("segment_id"), redact_secrets(str(exc)))
                has_cached_image = False
            if has_cached_image:
                cache_hits += 1
            if force:
                candidates.append((idx, has_cached_image, segment_id))
            elif needs_ai or label_missing:
                candidates.append((idx, has_cached_image, segment_id))

        candidates.sort(key=lambda item: (0 if item[1] else 1, item[2]))
        candidates = candidates[: self.batch_limit]

        if not candidates:
            logger.info("AI vision batch already complete for the requested limit, applying rock objective columns and skipping model calls")
            updated = _apply_rock_objective_columns(segments, config)
            save_geojson(updated, output_path)
            _backup_output_file(output_path, backup_root, logger)
            return StepResult(name=self.name, output_path=output_path, records=int(len(updated)), skipped=True, details={"batch_limit": self.batch_limit, "processed": 0, "skipped_already_done": skipped_already_done, "cache_hit_candidates": cache_hits, "target_segment_ids": len(target_segment_ids) if target_segment_ids is not None else None, "target_matched_segments": target_total if target_segment_ids is not None else None, "target_missing_or_unknown_before_run": target_missing if target_segment_ids is not None else None, "remaining_unlabeled": count_remaining_unlabeled(updated), "tokens_used": 0, "estimated_usd": 0.0, "stopped_for_budget": False})

        logger.info("Running AI vision classification for %s segments (limit=%s)", len(candidates), self.batch_limit)
        updated = segments.copy()
        results = []
        newly_labeled = 0
        failed_segments = 0
        tokens_used = 0
        rate = float(getattr(config, "ai_usd_per_million_tokens", 0.30) or 0.30)
        estimated_usd = 0.0
        stopped_for_budget = False
        fallback_tokens = int(getattr(config, "ai_max_output_tokens", 384) or 384)
        for idx, _cache_hit, _segment_id in candidates:
            if _budget_reached(tokens_used, estimated_usd, config):
                stopped_for_budget = True
                logger.info(
                    "AI vision budget reached (tokens=%s, estimated_usd=%.6f); stopping before remaining segments",
                    tokens_used,
                    estimated_usd,
                )
                break
            segment = updated.loc[idx].to_dict()
            try:
                classification = analyzer.classify_segment(segment, context={"version": config.version, "batch_limit": self.batch_limit, "logger": logger})
            except Exception as exc:
                safe = redact_secrets(str(exc))
                logger.warning("AI classification failed for %s: %s", segment.get("segment_id"), safe)
                classification = AIClassification(
                    label=None,
                    confidence=None,
                    rationale="ai_call_failed",
                    provider=getattr(analyzer, "name", "unknown"),
                    raw={"vision_backend_error": safe, "fallback": "none"},
                )
            tokens_used += _tokens_for_call(classification, fallback_tokens)
            estimated_usd = round(tokens_used * rate / 1_000_000.0, 6)
            rock_min_confidence = getattr(config, "rock_min_confidence", 0.90)
            failed = _call_failed(classification)
            if failed:
                failed_segments += 1
                label = None
                rationale = _failure_code(classification)
            else:
                label = _strict_rock_label(classification.label, classification.confidence, rock_min_confidence)
                rationale = redact_secrets(classification.rationale or "")
                if label != classification.label:
                    rationale = f"{rationale}; demoted below rock_min_confidence={rock_min_confidence:.2f}"
            meta = _image_meta(classification)
            image_url = meta.get("url")
            updated.at[idx, "ai_raw_surface_class"] = classification.label
            updated.at[idx, "ai_raw_confidence"] = classification.confidence
            updated.at[idx, "ai_surface_class"] = label
            updated.at[idx, "ai_confidence"] = classification.confidence
            updated.at[idx, "ai_rationale"] = rationale
            updated.at[idx, "ai_provider"] = classification.provider
            updated.at[idx, "ai_vision_version"] = None if failed else config.version
            updated.at[idx, "ai_vision_source"] = meta.get("provider")
            updated.at[idx, "vision_image_path"] = meta.get("image_path")
            updated.at[idx, "vision_image_url"] = redact_secrets(image_url) if image_url else None
            updated.at[idx, "vision_midpoint_lon"] = meta.get("midpoint_lon")
            updated.at[idx, "vision_midpoint_lat"] = meta.get("midpoint_lat")
            cache_hit = meta.get("cache_hit")
            updated.at[idx, "vision_image_cached"] = float(cache_hit) if cache_hit is not None else float("nan")
            if not failed and classification.label not in (None, "", "unknown") and classification.confidence is not None:
                updated.at[idx, "needs_ai"] = False
                newly_labeled += 1
            results.append(classification)

        updated["pipeline_version"] = config.version
        updated = _apply_rock_objective_columns(updated, config)
        save_geojson(updated, output_path)
        _backup_output_file(output_path, backup_root, logger)
        downloaded = sum(1 for r in results if _image_meta(r).get("cache_hit") is False)
        cached = sum(1 for r in results if _image_meta(r).get("cache_hit") is True)
        unknown_count = sum(1 for r in results if r.label in (None, "unknown", ""))
        remaining_unlabeled = count_remaining_unlabeled(updated)
        logger.info("AI vision classified %s segments; downloaded %s images and reused %s cache entries", len(results), downloaded, cached)
        return StepResult(
            name=self.name,
            output_path=output_path,
            records=int(len(updated)),
            details={
                "batch_limit": self.batch_limit,
                "processed_segments": len(results),
                "newly_labeled_segments": newly_labeled,
                "failed_segments": failed_segments,
                "unknown_results": unknown_count,
                "skipped_already_done": skipped_already_done,
                "cache_hit_candidates": cache_hits,
                "downloaded_images": downloaded,
                "cached_images": cached,
                "target_segment_ids": len(target_segment_ids) if target_segment_ids is not None else None,
                "target_matched_segments": target_total if target_segment_ids is not None else None,
                "target_missing_or_unknown_before_run": target_missing if target_segment_ids is not None else None,
                "remaining_unlabeled": remaining_unlabeled,
                "tokens_used": tokens_used,
                "estimated_usd": estimated_usd,
                "stopped_for_budget": stopped_for_budget,
                "budget_max_tokens": getattr(config, "ai_budget_max_tokens", None),
                "budget_max_usd": getattr(config, "ai_budget_max_usd", None),
                "vision_backend": getattr(analyzer, "name", None),
                "vision_model": getattr(analyzer, "model", None),
                "image_cache_dir": str(getattr(analyzer, "image_cache_dir", vision_image_cache_dir(config.cache_dir))),
            },
        )


AIClassificationStep = AIVisionStep
