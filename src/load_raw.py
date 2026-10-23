"""Load Munich-area stops from a monthly parquet file into Postgres (table raw_stops).

Munich area = every station served by an S-Bahn ride that stops at a "München ..." station.
Usage: uv run python src/load_raw.py [path/to/data-YYYY-MM.parquet]
"""
import os
import sys

import pyarrow.compute as pc
import pyarrow.dataset as ds
from dotenv import load_dotenv
from sqlalchemy import create_engine

PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/raw/data-2026-09.parquet"
TABLE = "raw_stops"

load_dotenv()
e = os.environ
engine = create_engine(f"postgresql+psycopg://{e['POSTGRES_USER']}:{e['POSTGRES_PASSWORD']}@localhost:5432/{e['POSTGRES_DB']}")

dataset = ds.dataset(PARQUET)

# Pass 1: S-Bahn stops only, two columns, small enough to keep in Arrow memory
s_stops = dataset.to_table(
    columns=["station_name", "train_line_ride_id"],
    filter=pc.field("train_type") == "S",
)
munich_rides = pc.unique(
    pc.filter(s_stops["train_line_ride_id"], pc.match_substring(s_stops["station_name"], "München"))
)
stations = pc.unique(
    pc.filter(s_stops["station_name"], pc.is_in(s_stops["train_line_ride_id"], value_set=munich_rides))
)
print(f"{len(munich_rides)} Munich S-Bahn rides, {len(stations)} stations")

# Pass 2: stream all stops (any train type) at those stations into Postgres
rows = 0
for i, batch in enumerate(dataset.to_batches(filter=pc.field("station_name").isin(stations), batch_size=100_000)):
    if batch.num_rows == 0:
        continue
    batch.to_pandas().to_sql(TABLE, engine, if_exists="replace" if rows == 0 else "append", index=False, chunksize=10_000)
    rows += batch.num_rows
    print(f"\r{rows:,} rows loaded", end="", flush=True)
print(f"\nDone: {rows:,} rows in {TABLE}")
