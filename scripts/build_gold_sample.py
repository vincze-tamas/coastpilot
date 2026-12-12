#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.redaction import redact_secrets

CLASSES = ["rock", "pebble", "cobble", "sand", "built", "unknown"]


def select_annotation_rows(sample: pd.DataFrame, size: int, seed: int, classes: list[str] | None = None) -> pd.DataFrame:
    """Stratified sample that fills the quota from rows that were not already picked."""
    classes = classes or CLASSES
    per = max(1, size // max(1, len(classes)))
    groups = []
    for label in classes:
        subset = sample[sample["ai_surface_class"] == label]
        if len(subset) > 0:
            groups.append(subset.sample(n=min(per, len(subset)), random_state=seed))
    if groups:
        combined = pd.concat(groups)
    else:
        combined = sample.sample(n=min(size, len(sample)), random_state=seed)
    if len(combined) < size and len(sample) > len(combined):
        remaining = sample.drop(index=combined.index, errors="ignore")
        need = min(size - len(combined), len(remaining))
        if need > 0 and len(remaining) > 0:
            combined = pd.concat([combined, remaining.sample(n=need, random_state=seed)])
    combined = combined.reset_index(drop=True)
    if "segment_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["segment_id"], keep="first")
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Build annotation sample CSV from classified GeoJSON")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gdf = gpd.read_file(args.input)
    if gdf.empty:
        raise SystemExit("No data in input geojson")

    cols = ["segment_id", "ai_surface_class", "ai_confidence", "vision_image_url", "vision_image_path", "geometry"]
    for column in cols:
        if column not in gdf.columns:
            gdf[column] = None

    combined = select_annotation_rows(gdf[cols].copy(), args.size, args.seed)
    if "vision_image_url" in combined.columns:
        combined["vision_image_url"] = combined["vision_image_url"].map(
            lambda value: redact_secrets(value) if isinstance(value, str) else value
        )
    combined["gold_label"] = ""
    combined["gold_confidence"] = ""
    combined["reviewer_note"] = ""
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)
    print(f"Wrote {len(combined)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
