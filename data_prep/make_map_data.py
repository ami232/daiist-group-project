"""
Map data for the website: airport positions and a US outline, projected once to SVG coordinates.

    uv run python data_prep/make_map_data.py AIRPORTS_CSV STATES_GEOJSON

AIRPORTS_CSV:   https://davidmegginson.github.io/ourairports-data/airports.csv (public domain)
STATES_GEOJSON: https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json

Writes app_data/airports.csv (code, city, lat, lon, x, y) and app_data/us_states_path.txt
(one SVG path). The projection is an Albers USA-style composite (lower 48, plus Alaska,
Hawaii and Puerto Rico as insets) on a 960 x 600 canvas, like d3.geoAlbersUsa.
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K = 1070  # scale
TX, TY = 480, 250  # translate


def _conic(rotate, center, parallels, scale, translate):
    p1, p2 = map(math.radians, parallels)
    n = (math.sin(p1) + math.sin(p2)) / 2
    c = math.cos(p1) ** 2 + 2 * n * math.sin(p1)

    def raw(lon, lat):
        lam = math.radians(((lon + rotate + 180) % 360) - 180)
        rho = math.sqrt(max(c - 2 * n * math.sin(math.radians(lat)), 0)) / n
        return rho * math.sin(n * lam), -rho * math.cos(n * lam)

    cx, cy = raw(center[0], center[1])

    def project(lon, lat):
        x, y = raw(lon, lat)
        return translate[0] + scale * (x - cx), translate[1] - scale * (y - cy)
    return project


LOWER48 = _conic(96, (-96.6, 38.7), (29.5, 45.5), K, (TX, TY))
ALASKA = _conic(154, (-156, 58.5), (55, 65), 0.35 * K, (TX - 0.307 * K, TY + 0.201 * K))
HAWAII = _conic(157, (-160, 19.9), (8, 18), K, (TX - 0.205 * K, TY + 0.212 * K))
CARIBBEAN = _conic(66, (-66, 18.2), (8, 18), K, (TX + 0.33 * K, TY + 0.235 * K))


def project(lon: float, lat: float) -> tuple[float, float]:
    if lat > 50:
        return ALASKA(lon, lat)
    if lon < -150:
        return HAWAII(lon, lat)
    if lat < 24.5 and lon > -70:
        return CARIBBEAN(lon, lat)
    return LOWER48(lon, lat)


def ring_path(ring, min_step=0.9) -> str:
    points, last = [], None
    for lon, lat in ring:
        x, y = project(lon, lat)
        if last is None or math.hypot(x - last[0], y - last[1]) >= min_step:
            points.append((x, y))
            last = (x, y)
    if len(points) < 3:
        return ""
    return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in points) + "Z"


def main(airports_csv: str, states_geojson: str) -> None:
    connections = pd.read_csv(ROOT / "app_data" / "connections.csv")
    schedule = pd.read_csv(ROOT / "app_data" / "schedule.csv")
    codes = set(connections["in_origin"]) | set(connections["out_dest"]) | set(connections["hub"]) | set(schedule["dest"])

    airports = pd.read_csv(airports_csv, usecols=["iata_code", "municipality", "latitude_deg", "longitude_deg", "type"])
    airports = airports[airports["iata_code"].isin(codes) & airports["type"].str.contains("airport")]
    airports = airports.sort_values("type").drop_duplicates("iata_code")
    # Airports the source lists without an IATA code.
    extra = pd.DataFrame([{"iata_code": "PBI", "municipality": "West Palm Beach", "latitude_deg": 26.6832,
                           "longitude_deg": -80.0956, "type": "large_airport"}])
    airports = pd.concat([airports, extra[~extra["iata_code"].isin(airports["iata_code"])]])
    xy = [project(lon, lat) for lon, lat in zip(airports["longitude_deg"], airports["latitude_deg"])]
    out = pd.DataFrame({
        "code": airports["iata_code"], "city": airports["municipality"],
        "lat": airports["latitude_deg"].round(4), "lon": airports["longitude_deg"].round(4),
        "x": [round(x, 1) for x, _ in xy], "y": [round(y, 1) for _, y in xy],
    }).sort_values("code")
    out.to_csv(ROOT / "app_data" / "airports.csv", index=False)
    missing = sorted(codes - set(out["code"]))
    print(f"{len(out)} airports written" + (f"; missing: {missing}" if missing else ""))

    parts = []
    for feature in json.loads(Path(states_geojson).read_text())["features"]:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for polygon in polygons:
            parts.append(ring_path(polygon[0]))
    path = "".join(p for p in parts if p)
    (ROOT / "app_data" / "us_states_path.txt").write_text(path)
    print(f"US outline: {len(path) / 1000:.0f} kB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
