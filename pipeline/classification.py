from __future__ import annotations

from pathlib import Path
from typing import Optional

import geopandas as gpd
import pandas as pd

from .config import PipelineConfig
from .osm import load_geojson, save_geojson

PROJECTED_CRS = "EPSG:32633"
SURFACE_ALIASES = {
    "sand": "sand",
    "pebble": "pebble",
    "pebbles": "pebble",
    "rock": "rock",
    "rocks": "rock",
    "rocky": "rock",
    "cobble": "cobble",
    "cobbles": "cobble",
    "cobblestone": "cobble",
    "cobblestones": "cobble",
    "built": "built",
    "concrete": "built",
    "paved": "built",
}


def _normalize_surface(surface: object) -> list[str]:
    if surface is None or pd.isna(surface):
        return []
    if not isinstance(surface, str):
        surface = str(surface)
    parts = [p.strip().lower() for p in surface.replace("/", ";").replace(",", ";").replace("|", ";").split(";")]
    labels: list[str] = []
    for part in parts:
        label = SURFACE_ALIASES.get(part)
        if label and label not in labels:
            labels.append(label)
    return labels


def _extract_beaches(raw: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    beaches = raw[raw["natural"] == "beach"].copy()
    if beaches.empty:
        return gpd.GeoDataFrame(columns=["surface", "geometry"], geometry="geometry", crs="EPSG:4326")
    beaches["surface_class"] = beaches["surface"].apply(lambda s: "+".join(_normalize_surface(s)) or None)
    return beaches


def _blank(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        return False
    return False


def _clean_id(value: object) -> Optional[int]:
    if _blank(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return value  # type: ignore[return-value]


def classify_segments(
    raw_path: Path,
    segments_path: Path,
    output_path: Path,
    config: PipelineConfig,
    logger,
    force: bool = False,
) -> gpd.GeoDataFrame:
    if output_path.exists() and not force:
        logger.info("Classified segments already exist, skipping classification: %s", output_path)
        return load_geojson(output_path)

    logger.info("Loading segments from %s", segments_path)
    segments = load_geojson(segments_path)
    raw = load_geojson(raw_path)

    segments_proj = segments.to_crs(PROJECTED_CRS)
    beaches = _extract_beaches(raw)
    if not beaches.empty:
        beaches = beaches.to_crs(PROJECTED_CRS)

    surface_values: list[Optional[str]] = [None] * len(segments)
    needs_ai_flags: list[bool] = [True] * len(segments)
    matched_ids: list[Optional[int]] = [None] * len(segments)

    if not beaches.empty and not segments_proj.empty:
        midpoints = segments_proj.geometry.interpolate(0.5, normalized=True).reset_index(drop=True)
        left = gpd.GeoDataFrame(
            {"_row": list(range(len(midpoints)))},
            geometry=midpoints,
            crs=PROJECTED_CRS,
        )
        right = beaches.reset_index(drop=True)
        columns = ["geometry", "surface_class"]
        if "osm_id" in right.columns:
            columns.append("osm_id")
        joined = gpd.sjoin_nearest(
            left,
            right[columns],
            how="left",
            max_distance=float(config.match_distance_m),
            distance_col="match_distance_m",
        )
        joined = joined.sort_values("match_distance_m", na_position="last")
        joined = joined.loc[~joined.index.duplicated(keep="first")]
        for _, match in joined.iterrows():
            position = int(match["_row"])
            distance = match.get("match_distance_m")
            if _blank(distance):
                continue
            surface = match.get("surface_class")
            surface_values[position] = None if _blank(surface) else str(surface)
            needs_ai_flags[position] = not bool(surface_values[position])
            matched_ids[position] = _clean_id(match.get("osm_id")) if "osm_id" in joined.columns else None

    segments["surface_class"] = surface_values
    segments["needs_ai"] = needs_ai_flags
    segments["matched_beach_osm_id"] = matched_ids
    segments["pipeline_version"] = config.version
    save_geojson(segments, output_path)
    logger.info("Wrote classified segments to %s", output_path)
    return segments
