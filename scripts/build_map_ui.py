#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.redaction import redact_secrets

COLORS = {
    "rock": "#2563eb",
    "pebble": "#6b7280",
    "cobble": "#7c3aed",
    "sand": "#f59e0b",
    "built": "#ef4444",
    "unknown": "#111827",
}


def _hex(label: str) -> str:
    return COLORS.get(label, COLORS["unknown"])


def _missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in {"", "none", "nan", "<na>"}


def _num(value, default=0.0):
    if _missing(value):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def _text(value, default=""):
    if _missing(value):
        return default
    return redact_secrets(str(value))


def _embed_json(payload: dict) -> str:
    """Serialize JSON so it cannot close the surrounding script element."""
    text = json.dumps(payload, allow_nan=False)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _band(score: float, explicit) -> str:
    if not _missing(explicit):
        return str(explicit)
    if score >= 0.75:
        return "strong_match"
    if score >= 0.45:
        return "possible_match"
    return "weak_match"


def main() -> int:
    p = argparse.ArgumentParser(description="Build standalone filterable map HTML from classified geojson")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    gdf = gpd.read_file(args.input).to_crs(epsg=4326)
    if gdf.empty:
        raise SystemExit("Input geojson is empty")
    if "ai_surface_class" not in gdf.columns:
        gdf["ai_surface_class"] = None
    if "ai_confidence" not in gdf.columns:
        gdf["ai_confidence"] = 0.0
    if "recommendation_score" not in gdf.columns:
        if "rock_preference_score" in gdf.columns:
            gdf["recommendation_score"] = gdf["rock_preference_score"]
        else:
            gdf["recommendation_score"] = 0.0

    features = []
    for _, row in gdf.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        ai_label = row.get("ai_surface_class")
        surface = row.get("surface_class")
        if _missing(ai_label):
            label = _text(surface, "unknown").lower()
        else:
            label = str(ai_label).strip().lower()
        if label not in COLORS:
            label = "unknown"
        score = _num(row.get("recommendation_score"))
        band = _band(score, row.get("rock_recommendation_band"))
        features.append({
            "type": "Feature",
            "geometry": row.geometry.__geo_interface__,
            "properties": {
                "segment_id": _text(row.get("segment_id"), "n/a"),
                "label": label,
                "confidence": _num(row.get("ai_confidence")),
                "recommendation_score": score,
                "recommendation_band": band,
                "color": _hex(label),
                "segment_length_m": _num(row.get("segment_length_m"), default=None),
                "surface_class": _text(surface, ""),
                "rationale": _text(row.get("ai_rationale"), "")[:280],
            },
        })

    fc = {"type": "FeatureCollection", "features": features}
    legend = "".join(
        f"<div class='swatch'><i style='background:{color}'></i>{name}</div>"
        for name, color in COLORS.items()
    )
    html = """<!doctype html>
<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'/>
<title>CoastPilot Map</title>
<link rel='stylesheet' href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'/>
<script src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'></script>
<style>
html,body,#map{height:100%;margin:0}
.panel{position:absolute;top:10px;right:10px;z-index:999;background:#fff;padding:12px 14px;border-radius:10px;font-family:Arial,sans-serif;max-width:280px;box-shadow:0 8px 24px rgba(15,23,42,.18)}
.panel h1{font-size:16px;margin:0 0 4px}
.panel p{margin:0 0 8px;color:#475569;font-size:12px}
label{display:block;font-size:12px;margin:8px 0 2px;color:#334155}
select,input[type=range]{width:100%}
.legend{display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;margin:8px 0}
.swatch{font-size:12px;display:flex;align-items:center;gap:6px}
.swatch i{width:12px;height:12px;border-radius:3px;display:inline-block}
#count{font-size:12px;margin-top:8px;color:#0f172a}
</style>
</head><body>
<div class='panel'>
<h1>CoastPilot</h1>
<p>Shoreline surface and rock recommendations</p>
<div class='legend'>__LEGEND__</div>
<label>Surface <select id='label'><option value='all'>all</option><option>rock</option><option>pebble</option><option>cobble</option><option>sand</option><option>built</option><option>unknown</option></select></label>
<label>Recommendation <select id='band'><option value='all'>all</option><option value='strong_match'>strong match</option><option value='possible_match'>possible match</option><option value='weak_match'>weak match</option></select></label>
<label><input id='rockonly' type='checkbox'/> Rock recommendations only</label>
<label>Min confidence <input id='conf' type='range' min='0' max='1' step='0.05' value='0'/><span id='confv'>0.00</span></label>
<label>Min rock score <input id='score' type='range' min='0' max='1' step='0.05' value='0'/><span id='scorev'>0.00</span></label>
<div id='count'></div>
</div>
<div id='map'></div>
<script>
const geojson = __GEOJSON__;
const map = L.map('map');
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19, attribution:'&copy; OpenStreetMap'}).addTo(map);
let layer;
function esc(value){
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
function popup(p){
  const length = p.segment_length_m == null ? 'n/a' : Number(p.segment_length_m).toFixed(1) + ' m';
  return '<b>' + esc(p.segment_id || 'segment') + '</b><br>'
    + 'Surface: ' + esc(p.label || 'n/a') + '<br>'
    + 'Confidence: ' + Number(p.confidence || 0).toFixed(2) + '<br>'
    + 'Rock score: ' + Number(p.recommendation_score || 0).toFixed(2) + '<br>'
    + 'Band: ' + esc(p.recommendation_band || 'n/a') + '<br>'
    + 'Length: ' + esc(length) + '<br>'
    + 'OSM surface: ' + esc(p.surface_class || 'n/a') + '<br>'
    + 'Note: ' + esc(p.rationale || '');
}
function redraw(){
 const label=document.getElementById('label').value;
 const band=document.getElementById('band').value;
 const rockOnly=document.getElementById('rockonly').checked;
 const conf=parseFloat(document.getElementById('conf').value);
 const score=parseFloat(document.getElementById('score').value);
 document.getElementById('confv').textContent=conf.toFixed(2);
 document.getElementById('scorev').textContent=score.toFixed(2);
 const filtered={type:'FeatureCollection',features:geojson.features.filter(function(f){
   const p=f.properties||{};
   const okLabel = rockOnly ? p.label==='rock' : (label==='all'||p.label===label);
   const okBand = rockOnly
     ? (p.recommendation_band==='strong_match' || p.recommendation_band==='possible_match')
     : (band==='all' || p.recommendation_band===band);
   return okLabel && okBand && Number(p.confidence||0)>=conf && Number(p.recommendation_score||0)>=score;
 })};
 if(layer) map.removeLayer(layer);
 layer=L.geoJSON(filtered,{style:function(f){return {color:(f.properties||{}).color||'#111827',weight:4};},onEachFeature:function(f,l){
   l.bindPopup(popup(f.properties||{}));
 }}).addTo(map);
 document.getElementById('count').textContent = filtered.features.length + ' segments';
 if(layer.getLayers().length){ map.fitBounds(layer.getBounds().pad(0.2)); }
 else { map.setView([44.77, 13.91], 12); }
}
['label','band','conf','score','rockonly'].forEach(function(id){document.getElementById(id).addEventListener('input',redraw);});
redraw();
</script></body></html>"""

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rendered = html.replace("__LEGEND__", legend).replace("__GEOJSON__", _embed_json(fc))
    out.write_text(rendered, encoding="utf-8")
    print(f"Wrote map HTML to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
