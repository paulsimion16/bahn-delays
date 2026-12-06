"""Load Munich-area stops from the monthly parquet files into Postgres (table raw_stops).

Munich area = every station served by an S-Bahn ride that stops at a "München ..." station,
with at least 10 S-Bahn stops per day on average (filters out mislabelled trains).
The station set is computed once over all files, so every month covers the same stations.

Usage: uv run python src/load_raw.py [data/raw/data-YYYY-MM.parquet ...]   (default: all files in data/raw)
"""
import io
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.dataset as ds

from bahn_delays.db import ROOT, get_engine, run_sql_file

TABLE = "raw_stops"
paths = sys.argv[1:] or sorted(str(p) for p in (ROOT / "data/raw").glob("data-*.parquet"))
print("Files:", *paths, sep="\n  ")

engine = get_engine()
dataset = ds.dataset(paths, format="parquet")
columns = dataset.schema.names

# Pass 1: S-Bahn stops only, three columns, small enough to keep in Arrow memory
s_stops = dataset.to_table(
    columns=["station_name", "train_line_ride_id", "time"],
    filter=pc.field("train_type") == "S",
)
munich_rides = pc.unique(
    pc.filter(s_stops["train_line_ride_id"], pc.match_substring(s_stops["station_name"], "München"))
)
on_munich_rides = s_stops.filter(pc.is_in(s_stops["train_line_ride_id"], value_set=munich_rides))

# A few regional trains are mislabelled as S-Bahn in the source (e.g. "S6" at Garmisch-Partenkirchen),
# which would drag stations 90 km away into the "Munich area". So a station only counts if at least
# MIN_S_PER_DAY S-Bahn stops happen there per day on average.
MIN_S_PER_DAY = 10
n_days = len(pc.unique(pc.cast(s_stops["time"], pa.date32())))
counts = on_munich_rides.group_by("station_name").aggregate([("station_name", "count")])
keep = pc.greater_equal(counts["station_name_count"], MIN_S_PER_DAY * n_days)
stations = pc.filter(counts["station_name"], keep)
dropped = sorted(pc.filter(counts["station_name"], pc.invert(keep)).to_pylist())
print(f"{len(munich_rides)} Munich S-Bahn ride ids, {n_days} days, {len(stations)} stations kept")
print(f"Dropped (< {MIN_S_PER_DAY} S-Bahn stops/day): {dropped}")

# Pass 2: stream all stops (any train type) at those stations into Postgres with COPY.
# COPY is roughly 10x faster than pandas.to_sql's INSERTs for millions of rows.
run_sql_file(engine, ROOT / "sql/00_raw_schema.sql")
rows = 0
raw = engine.raw_connection()
try:
    with raw.cursor() as cur:
        for batch in dataset.to_batches(filter=pc.field("station_name").isin(stations), batch_size=200_000):
            if batch.num_rows == 0:
                continue
            # Arrow's CSV writer keeps ints as ints and nulls as empty fields (pandas would turn
            # nullable ints into floats like "0.0", which Postgres rejects for integer columns)
            buf = io.BytesIO()
            pa_csv.write_csv(batch, buf, write_options=pa_csv.WriteOptions(include_header=False))
            with cur.copy(f"COPY {TABLE} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv)") as copy:
                copy.write(buf.getvalue())
            rows += batch.num_rows
            print(f"\r{rows:,} rows loaded", end="", flush=True)
    raw.commit()
finally:
    raw.close()
print(f"\nDone: {rows:,} rows in {TABLE}")
