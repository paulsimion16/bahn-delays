# bahn-delays — project context

## What this is
Portfolio project #1 (of 3) for Paul, a CS bachelor student (VU Amsterdam, on Erasmus at LMU Munich until ~end of Feb 2027). Goal: land a working-student / junior AI or data role in Amsterdam from March 2027. Recruiters will look at this repo, so it must be clean, finished, and deployed.

Question: Which stations, lines and hours around Munich are most delay-prone, and can we predict whether a stop will be 6+ minutes late? (6 min = DB's own punctuality cutoff.)

## Data
- Source: Hugging Face dataset piebro/deutsche-bahn-data (CC BY 4.0, by Deutsche Bahn), monthly files monthly_processed_data/data-YYYY-MM.parquet
- Local: data/raw/data-2026-09/10/11.parquet (gitignored, ~350 MB each: never load a full month into pandas; filter while reading)
- Columns: station_name, xml_station_name, eva, train_number, line_number (null for ICE/IC/EC), final_destination_station, delay_in_min, time, arrival_is_canceled, departure_is_canceled, train_type, is_additional_stop, is_replacement_train, replaced_train_type, replaced_train_number, has_plan_record, train_line_ride_id, train_line_station_num, arrival_planned_time, arrival_change_time, departure_planned_time, departure_change_time, id
- Gotchas: train_line_ride_id repeats daily (one run = regexp_replace(id, '-[0-9]+$', '')); cancelled stops still have delay values; delay_in_min = departure delay, or arrival delay at a terminus
- Tables: raw_stops (as loaded) -> stops (clean) -> features -> mart_* ; route_patterns / route_pattern_stops / route_hist (sql/05_routes.sql, used by the journey planner in src/bahn_delays/journey.py) ; station_clusters from src/cluster.py

## Pipeline
make db · make all (data, load, build, train, cluster, export, notebook) · make app. Details and design decisions in README.md.

## Stack / environment
- Windows 11 + WSL2 Ubuntu 22.04, VS Code with WSL extension
- Python 3.10 managed with uv (always use uv add / uv run, never pip)
- Postgres 17 in Docker (docker-compose.yml, credentials in .env, never commit .env)
- SQLAlchemy + psycopg, pandas, pyarrow, scikit-learn, matplotlib, Jupyter, Streamlit (+ Altair, pydeck)
- Dashboard reads only app/data + app/models (exported by src/export_app_data.py); app/requirements.txt is for Streamlit Community Cloud
- Stretch: scheduled monthly ingest + dbt

## Structure
app/ · data/raw (gitignored) · models/ (gitignored) · notebooks/ · reports/ · sql/ · src/ (+ src/bahn_delays helpers) · Makefile · docker-compose.yml · .env / .env.example · README.md · AI_NOTES.md

## Milestones
1. Setup (Docker, Postgres, uv, data, GitHub) ✅
2. Munich-area data in Postgres + exploration notebook with findings ✅
3. Clean data + feature table in SQL, one command rebuilds it ✅
4. Classifier (planning + live) and station clustering, honest evaluation ✅
5. Streamlit dashboard + README with design decisions ✅ deployed at https://munich-rail-delays.streamlit.app (Streamlit Community Cloud, Python 3.12, redeploys on push to main)
Finished 6 Dec 2026. Next: P2.

## How to help me
- I'm learning. I write the core parts myself: the SQL feature table, the pandas exploration, and the data mining step. For those, explain, give hints, and review my code; don't write them for me unless I explicitly ask.
- Boilerplate is fine to write: load scripts, config, Streamlit layout, Docker fixes, README drafts.
- Before writing code, briefly say what you'll do and why. Keep changes small so I can review the diff.
- Remind me to commit before big changes.
- Log notable AI contributions in AI_NOTES.md (what you generated, what I changed and why). It's interview material.
- Style: casual, direct, concise. Numbered steps for instructions. Code blocks must be copy-paste safe (no extra indentation).
