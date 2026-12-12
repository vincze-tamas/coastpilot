from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import geopandas as gpd
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge, substring

from .config import PipelineConfig
from .osm import load_geojson, save_geojson

PROJECTED_CRS = "EPSG:32633"


def _iter_line_parts(geometry) -> Iterable[LineString]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry]
    if isinstance(geometry, MultiLineString):
        return list(geometry.geoms)
    try:
        merged = linemerge(geometry)
        if isinstance(merged, LineString):
            return [merged]
        if isinstance(merged, MultiLineString):
            return list(merged.geoms)
    except Exception:
        pass
    return []


def _as_lines(geometry) -> List[LineString]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length > 0 else []
    if isinstance(geometry, MultiLineString):
        return [part for part in geometry.geoms if isinstance(part, LineString) and part.length > 0]
    return []


def _segment_line(line: LineString, segment_length_m: float) -> List[LineString]:
    """Split a line into pieces that keep the original vertices, not endpoint chords."""
    length = float(line.length)
    if length == 0:
        return []
    if length <= segment_length_m:
        return [line]
    segments: List[LineString] = []
    start = 0.0
    while start < length - 1e-6:
        end = min(start + segment_length_m, length)
        piece = substring(line, start, end)
        segments.extend(_as_lines(piece))
        if end >= length - 1e-6:
            break
        start = end
    return segments


def build_segments(
    raw_path: Path,
    output_path: Path,
    config: PipelineConfig,
    logger,
    force: bool = False,
) -> gpd.GeoDataFrame:
    if output_path.exists() and not force:
        logger.info("Segments already exist, skipping segmentation: %s", output_path)
        return load_geojson(output_path)

    logger.info("Loading raw OSM data from %s", raw_path)
    raw = load_geojson(raw_path)
    coastline = raw[raw["natural"] == "coastline"].copy()
    if coastline.empty:
        raise RuntimeError("No coastline features found in raw data")

    coastline = coastline.to_crs(PROJECTED_CRS)
    records = []
    counter = 1
    for _, row in coastline.iterrows():
        src_id = row.get("osm_id")
        source_geom = row.geometry
        for part in _iter_line_parts(source_geom):
            for seg in _segment_line(part, config.segment_length_m):
                records.append(
                    {
                        "segment_id": f"seg_{counter:06d}",
                        "source_osm_id": src_id,
                        "segment_length_m": float(seg.length),
                        "pipeline_version": config.version,
                        "geometry": seg,
                    }
                )
                counter += 1

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=PROJECTED_CRS)
    gdf = gdf.to_crs("EPSG:4326")
    save_geojson(gdf, output_path)
    logger.info("Wrote %s segments to %s", len(gdf), output_path)
    return gdf
