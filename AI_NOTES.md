# How AI assistance was used

I used Claude (Anthropic) as a coding assistant on this project. This file records what I did, what it generated
and what I checked, so it's clear which parts are mine.

## What I did myself (Oct 2026)

* Set up the environment: WSL 2, Docker Desktop, Postgres 17 in Docker, uv, VS Code, Git/GitHub.
* First look at the raw parquet file (`notebooks/00_peek.ipynb`).
* First load script: the two-pass "Munich area" idea (find S-Bahn runs through München stations, then load every
  train at the stations they serve), streaming batches into Postgres.
* Sanity checks #1–2c in `sql/01_sanity_checks.sql`, including spotting the low-traffic days in September.

## What Claude generated (6 Dec 2026, at my request to finish the project)

| Part | Files |
|---|---|
| Multi-month loader with `COPY`, the 10-S-Bahn-stops-per-day station filter (after we found Garmisch in the station list) | `src/load_raw.py`, `sql/00_raw_schema.sql` |
| Sanity checks #3–7 and updated results for three months | `sql/01_sanity_checks.sql` |
| Cleaning, feature and mart SQL; rebuild script | `sql/02_clean.sql`, `sql/03_features.sql`, `sql/04_marts.sql`, `src/build_db.py` |
| Exploration notebook and findings | `notebooks/01_explore.ipynb` |
| Models, evaluation, clustering | `src/train.py`, `src/cluster.py`, `src/bahn_delays/modeling.py` |
| Dashboard and export | `app/streamlit_app.py`, `src/export_app_data.py` |
| Helpers, Makefile, README | `src/bahn_delays/db.py`, `src/bahn_delays/plotstyle.py`, `Makefile`, `README.md` |

Data issues found along the way (worth knowing for interviews): `train_line_ride_id` repeats daily, so runs had to be
rebuilt from the stop id; cancelled stops still carry delay values; some regional trains are labelled as S-Bahn;
pandas turns nullable ints into floats, which breaks `COPY`; Postgres row order changed a model result between runs
until the training query got an `ORDER BY`.

## Journey planner (6 Dec 2026, my idea, Claude built it)

I asked for a way to enter a start and a destination and get the delay probability. Claude wrote
`sql/05_routes.sql` (route patterns per line and direction), `src/bahn_delays/journey.py` (direct trips, one-change
fallback, model applied at the destination) and the "Plan a journey" tab, and checked the answers against the history
for the same trip and hour.

## My review notes

_To fill in as I go through the code: what I changed, what I'd do differently, what I had to look up._
