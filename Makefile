# Whole pipeline: make db && make all   (then: make app)
.PHONY: db data load build train cluster export notebook all app

db:        ## start Postgres in Docker
	docker compose up -d

data:      ## download Sep–Nov 2026 parquet files (~1 GB) into data/raw
	uv run python src/download_data.py 2026-09 2026-10 2026-11

load:      ## parquet -> raw_stops (Munich-area filter, COPY)
	uv run python src/load_raw.py

build:     ## raw_stops -> stops -> features -> marts (sql/02-04)
	uv run python src/build_db.py

train:     ## classifiers + metrics + figures
	uv run python src/train.py

cluster:   ## station clustering
	uv run python src/cluster.py

export:    ## small files for the dashboard
	uv run python src/export_app_data.py

notebook:  ## re-run the exploration notebook in place
	cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 01_explore.ipynb

all: data load build train cluster export notebook

app:       ## run the dashboard locally
	uv run streamlit run app/streamlit_app.py
