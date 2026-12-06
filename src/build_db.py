"""Rebuild every derived table from raw_stops: stops -> features -> marts.

Usage: uv run python src/build_db.py
(Run src/load_raw.py first to (re)load raw_stops from the parquet files.)
"""
import time

from sqlalchemy import text

from bahn_delays.db import ROOT, get_engine, run_sql_file

STEPS = ["02_clean.sql", "03_features.sql", "04_marts.sql", "05_routes.sql"]

engine = get_engine()
for step in STEPS:
    t0 = time.time()
    run_sql_file(engine, ROOT / "sql" / step)
    print(f"{step:<18} {time.time() - t0:6.1f}s")

with engine.connect() as c:
    for table in ["raw_stops", "stops", "features", "mart_station", "mart_line", "route_patterns", "route_pattern_stops"]:
        n = c.execute(text(f"SELECT count(*) FROM {table}")).scalar()
        print(f"{table:<18} {n:>10,} rows")
