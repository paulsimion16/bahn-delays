"""Export the small files the dashboard needs, so the deployed app never talks to Postgres.

Writes app/data/*.parquet, app/data/metrics.json and copies the models to app/models/.
Station coordinates come from the open db-stations dataset (DB station data, CC BY 4.0).

Usage: uv run python src/export_app_data.py   (after build_db.py, train.py and cluster.py)
"""
import json
import shutil
import urllib.request

import pandas as pd

from bahn_delays.db import ROOT, get_engine, read_sql_fast

OUT = ROOT / "app/data"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "app/models").mkdir(parents=True, exist_ok=True)
engine = get_engine()

# 1. Marts as they are (already small)
for table in ["mart_daily", "mart_hour_dow", "mart_line", "mart_station_hour", "mart_route_profile"]:
    df = read_sql_fast(engine, f"SELECT * FROM {table} ORDER BY 1, 2, 3")
    df.to_parquet(OUT / f"{table.removeprefix('mart_')}.parquet", index=False)
    print(f"{table:<20} {len(df):>6} rows")

# 2. Stations: mart + cluster + coordinates
STATIONS_URL = "https://unpkg.com/db-stations@5.0.2/full.ndjson"
cache = ROOT / "data/db-stations.ndjson"
if not cache.exists():
    urllib.request.urlretrieve(STATIONS_URL, cache)
coords = {}
for line in cache.read_text().splitlines():
    s = json.loads(line)
    loc = s.get("location") or {}
    for eva in [s["id"], *s.get("additionalIds", [])]:
        coords[int(eva)] = (loc.get("latitude"), loc.get("longitude"))

stations = read_sql_fast(engine, """
    SELECT m.*, c.cluster, c.cluster_name, c.peak_ratio, c.weekend_ratio
    FROM mart_station m
    LEFT JOIN station_clusters c USING (station)
    ORDER BY station
""")
stations["lat"] = stations.eva.map(lambda e: coords.get(int(e), (None, None))[0])
stations["lon"] = stations.eva.map(lambda e: coords.get(int(e), (None, None))[1])
missing = stations[stations.lat.isna()].station.tolist()
print(f"stations             {len(stations):>6} rows, {len(missing)} without coordinates {missing}")
stations.to_parquet(OUT / "station.parquet", index=False)

# 3. Inputs for the "predict" tab: typical route position per (station, line), plus the most recent
#    7-day late shares (what the model would see for a trip tomorrow)
combos = read_sql_fast(engine, """
    SELECT
        station,
        line,
        mode() WITHIN GROUP (ORDER BY train_category)          AS train_category,
        count(*)                                               AS n,
        percentile_disc(0.5) WITHIN GROUP (ORDER BY stop_index) AS stop_index,
        percentile_disc(0.5) WITHIN GROUP (ORDER BY ride_stops) AS ride_stops,
        round(avg(route_progress), 3)                          AS route_progress,
        percentile_disc(0.5) WITHIN GROUP (ORDER BY min_since_prev) AS min_since_prev,
        avg(is_terminus::int) > 0.5                            AS is_terminus
    FROM features
    GROUP BY station, line
    HAVING count(*) >= 200
    ORDER BY station, line
""")
combos.to_parquet(OUT / "predict_combos.parquet", index=False)
recent = read_sql_fast(engine, """
    WITH last_week AS (SELECT * FROM features WHERE service_date > (SELECT max(service_date) - 7 FROM features))
    SELECT 'station' AS kind, station AS key, avg(is_late::int) AS late_share_7d FROM last_week GROUP BY station
    UNION ALL
    SELECT 'line', line, avg(is_late::int) FROM last_week GROUP BY line
    ORDER BY 1, 2
""")
recent.to_parquet(OUT / "recent_7d.parquet", index=False)
print(f"predict_combos       {len(combos):>6} rows | recent_7d {len(recent)} rows")

# 4. Route patterns for the journey planner (sql/05_routes.sql)
read_sql_fast(engine, """
    SELECT pattern_id, line, train_category, destination, n_stops, rides FROM route_patterns ORDER BY pattern_id
""").to_parquet(OUT / "route_patterns.parquet", index=False)
read_sql_fast(engine, "SELECT * FROM route_pattern_stops ORDER BY pattern_id, position").to_parquet(
    OUT / "route_pattern_stops.parquet", index=False)
read_sql_fast(engine, "SELECT * FROM route_hist ORDER BY 1, 2, 3, 4").to_parquet(OUT / "route_hist.parquet", index=False)
print("route patterns exported")

# 5. Model metrics + cluster summary + models
shutil.copy(ROOT / "reports/metrics.json", OUT / "metrics.json")
shutil.copy(ROOT / "reports/clusters.json", OUT / "clusters.json")
for name in ["planning", "live"]:
    shutil.copy(ROOT / f"models/hgb_{name}.joblib", ROOT / f"app/models/hgb_{name}.joblib")
print("done")
