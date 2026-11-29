"""Build static/data/counties.geojson: county outlines around Lubbock for the web page map.

Source: US Census Bureau cartographic boundary file (public domain), 1:5,000,000 counties:
https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_5m.zip

Usage (one-off, needs `pip install pyshp`):
    python tools/build_county_map.py path/to/cb_2023_us_county_5m.shp
"""

import json
import sys
from pathlib import Path

import shapefile  # pyshp

# A box a little larger than the 100-mile ring around Lubbock (33.58 N, 101.85 W)
LAT_MIN, LAT_MAX = 31.3, 35.9
LON_MIN, LON_MAX = -105.2, -98.5
OUT = Path(__file__).resolve().parent.parent / "static" / "data" / "counties.geojson"


def overlaps(bbox):
    lon0, lat0, lon1, lat1 = bbox
    return lon1 >= LON_MIN and lon0 <= LON_MAX and lat1 >= LAT_MIN and lat0 <= LAT_MAX


def rounded(geom):
    """Round coordinates to 3 decimals (about 100 m): plenty for this map, much smaller file."""
    def walk(x):
        if isinstance(x[0], (int, float)):
            return [round(x[0], 3), round(x[1], 3)]
        return [walk(y) for y in x]
    return {"type": geom["type"], "coordinates": walk(geom["coordinates"])}


def main(shp_path):
    reader = shapefile.Reader(shp_path)
    fields = [f[0] for f in reader.fields[1:]]
    features = []
    for sr in reader.iterShapeRecords():
        rec = dict(zip(fields, sr.record))
        if rec["STUSPS"] not in ("TX", "NM", "OK") or not overlaps(sr.shape.bbox):
            continue
        features.append({"type": "Feature",
                         "properties": {"name": rec["NAME"], "state": rec["STUSPS"]},
                         "geometry": rounded(sr.shape.__geo_interface__)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")))
    print(f"{len(features)} counties -> {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main(sys.argv[1])
