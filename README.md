# bahn-delays: when and where Munich's trains run late

Which stations, lines and hours around Munich are most delay-prone, and can you predict whether a stop will be
**6+ minutes late** (Deutsche Bahn's own punctuality threshold)?

2.7 million planned train stops at 147 stations in the Munich S-Bahn area, September–November 2026, loaded into
Postgres, cleaned and modelled in SQL, explored in a notebook, used to train two classifiers and a station
clustering, and served as an interactive Streamlit dashboard with a **journey planner**: pick a start station, a
destination, a day and a time, and it shows every direct line (or the best routes with one change) with the chance
of arriving 6+ minutes late.

**Live dashboard: [munich-rail-delays.streamlit.app](https://munich-rail-delays.streamlit.app)**

![Journey planner](docs/img/dashboard_journey.png)

## Key findings

| | |
|---|---|
| **1 in 5 stops is late** | 20.3 % of served stops leave 6+ min late, 4.7 % of planned stops are cancelled, average delay 3.6 min. |
| **Rush hour breaks punctuality** | 26–28 % late at 7–8 am and 5–6 pm on weekdays vs 12–13 % in the early afternoon. |
| **Weekends are far better** | Sat 14 %, Sun 11 % late vs 21–24 % Mon–Fri. Tuesday is worst (24 % late, 7.6 % cancelled). |
| **The central trunk line is the bottleneck** | The Stammstrecke stations every S-Bahn line shares (Laim → Ostbahnhof) are 27–35 % late; outer western termini (Türkenfeld, Grafrath, Herrsching) 4–6 %. |
| **S1 worst, S4 best** | S1 32 % late, S4 11 %. Cancellations are a separate problem: S3 cancels 7.9 % of stops. |
| **Delay is sticky** | 6–9 min late at the previous stop → 88 % chance of 6+ min late at this one; 0–2 min → 1 %. |
| **It got better** | 22.2 % late in September, 20.1 % in October, 18.4 % in November. |

![Dashboard overview](docs/img/dashboard.png)

## Prediction results

Trained on September–October (1.79 M stops), tested on **November** (0.82 M stops, 18.4 % late), never seen during
training.

| Model | Features | ROC-AUC | PR-AUC | Precision in riskiest 10 % |
|---|---|---|---|---|
| Base rate | none | 0.500 | 0.184 | ~18 % |
| Line × hour lookup | historical late share | 0.640 | 0.281 | 35 % |
| Logistic regression | planning | 0.726 | 0.390 | 47 % |
| **Gradient boosting** | **planning** | **0.735** | **0.401** | **48 %** |
| Previous-stop delay, no model | live | 0.956 | 0.896 | 99 % |
| **Gradient boosting** | **planning + live** | **0.984** | **0.959** | **>99 %** |

* **Planning model** (what is known the day before: station, line, hour, weekday, position in the run, last 7 days):
  more than doubles the PR-AUC of guessing. Useful for "this trip is risky", not for certainty.
* **Live model** (adds the delay at the previous stop): almost all of its power comes from one fact, delays are sticky.
  The baseline row above shows the plain rule already gets most of the way; the model adds well-calibrated
  probabilities and handles stops without a previous stop.

![PR curves](reports/figures/pr_curves.png)

**Station clustering** (k-means, k = 3 chosen by silhouette) splits stations into *Reliable* (60 stations, 12 % late),
*Cancellation-prone* (36, 13 % late but 7 % cancelled, mostly S2/S3 branches) and *Delay-prone* (50, 23 % late: the
trunk and core). Silhouette is only 0.30, so this is a summary, not natural types.

## How it works

```mermaid
flowchart LR
    A[Hugging Face<br/>monthly parquet] -->|load_raw.py<br/>filter + COPY| B[(raw_stops)]
    B -->|02_clean.sql| C[(stops)]
    C -->|03_features.sql| D[(features)]
    C -->|04_marts.sql| E[(mart_*)]
    C -->|05_routes.sql| R[(route_patterns)]
    D -->|train.py| F[models + metrics]
    C -->|cluster.py| G[(station_clusters)]
    E --> H[export_app_data.py]
    F --> H
    G --> H
    R --> H
    H -->|small parquet files| I[Streamlit dashboard]
```

| Step | File | Time on a laptop |
|---|---|---|
| Download 3 months (~1 GB) | `src/download_data.py` | ~1 min |
| Filter to Munich area, load 2.8 M rows | `src/load_raw.py` | ~20 s |
| Clean → features → marts → route patterns | `sql/02_clean.sql` … `05_routes.sql` via `src/build_db.py` | ~2 min |
| Train + evaluate 6 models | `src/train.py` | ~5 min |
| Cluster stations | `src/cluster.py` | ~15 s |
| Export dashboard files | `src/export_app_data.py` | ~20 s |
| Exploration (8 findings) | `notebooks/01_explore.ipynb` | |
| Sanity checks on the raw data | `sql/01_sanity_checks.sql` | |

## Run it yourself

Needs Docker and [uv](https://docs.astral.sh/uv/).

1. `git clone https://github.com/paulsimion16/bahn-delays && cd bahn-delays`
2. `cp .env.example .env` and set a password
3. `make db` starts Postgres 17 in Docker
4. `make all` downloads the data and runs every step above
5. `make app` opens the dashboard on http://localhost:8501

Only want the dashboard? `uv run streamlit run app/streamlit_app.py` works straight after cloning, without the
database, because the app reads the exported files in `app/data`.

## Repo structure

```
app/            Streamlit dashboard + the small data/model files it reads
notebooks/      00_peek (first look at the raw file), 01_explore (findings)
reports/        metrics.json, clusters.json, figures used in this README
sql/            00 raw schema · 01 sanity checks · 02 clean · 03 features · 04 marts · 05 route patterns
src/            pipeline scripts; src/bahn_delays/ = shared helpers (db, feature encoding, journey planner, plot style)
```

## Design decisions

The choices that shaped the project, why I made them and what I traded off.

### Data and scope

**Data source: a public archive of DB's API, not the API itself.** DB's Timetables API only shows the next ~18 hours
and is rate-limited (60 requests/min), so building months of history myself would have taken months.
[piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) collects that API every few
hours for stations across Germany and publishes processed monthly parquet files (CC BY 4.0). *Trade-off:* I depend on someone else's collection and
processing, e.g. the delay is the last value the API reported, which may be a forecast rather than a measured time.

**"Munich area" = stations on S-Bahn runs through Munich.** Pass 1 finds every S-Bahn run that stops at a
"München …" station and keeps the stations those runs serve; pass 2 loads *all* trains (S-Bahn, regional, ICE) at
those stations. This gives a natural, data-defined area instead of a hand-made list. While checking the result I found
Garmisch-Partenkirchen (90 km away) in the list: a few regional trains are labelled as S-Bahn in the source. Fix:
a station must have at least 10 S-Bahn stops per day on average, which drops 11 stations (the Werdenfelsbahn plus two
tiny ones) and keeps 147.

**Three months, split by time.** Sep–Oct for training, November for testing. Three months is enough for ~2.6 M served
stops but not for seasonality (winter, holidays), which I call out as a limitation.

### Storage and loading

**Postgres in Docker.** The project is meant to show SQL work (CTEs, window functions, aggregations) in the database
people actually run in production, and Docker makes the database a one-command, throw-away setup that is identical on
any machine. *Alternative:* DuckDB directly on the parquet files would be faster and simpler for a single-user
analysis; I chose Postgres for realism and for the SQL practice.

**Filter while reading, never load a month into pandas.** A month is ~15 M rows for all of Germany. `pyarrow.dataset`
pushes the station filter into the parquet scan, so only the ~1 M Munich rows per month ever reach Python.

**`COPY` instead of `pandas.to_sql`.** Postgres' bulk `COPY` loads all 2.8 M rows in ~20 s; `to_sql` sends
`INSERT` statements, which is much slower at this size. I write each Arrow batch with Arrow's own CSV writer, because pandas turns nullable integer columns into
floats (`"0.0"`), which Postgres rejects for `integer` columns. That bug showed up on the first run.

**Raw → clean → features → marts.** `raw_stops` is never modified, so every later step can be rebuilt from it with one
command (`make build`). This is the same layering dbt uses (staging → intermediate → marts), just in plain SQL files.

### Cleaning (`sql/02_clean.sql`)

**"Late" means ≥ 6 minutes.** That is DB's official threshold (a train counts as punctual up to 5:59 min), so the
numbers are comparable with what DB publishes.

**One event per stop.** A stop has an arrival and a departure. I use the departure, or the arrival where the train
ends. Delay and cancellation both refer to that same event, so the definitions can't disagree.

**Cancelled stops are excluded from delay statistics and counted separately.** Sanity check #7 showed cancelled stops
still carry a delay value in the source (average 4.1 min); counting them would mix two different failures. Every
share in the project is "late / served" or "cancelled / planned".

**Early trains count as 0, delays over 300 min are dropped.** ~10 k stops are slightly early (DB also counts these as
on time); 13 stops have implausible delays above 5 hours. Replacement buses, extra unplanned stops and rows without a
planned time are removed (they aren't the same thing as a scheduled train stop).

**A "ride" had to be reconstructed.** `train_line_ride_id` looks like a trip id but repeats every day for the same
timetable trip (15 k ids vs 238 k real runs). The stop `id` has the form `<ride id>-<start time>-<stop number>`, so
one physical run is the id without the last part. Without this, every window function "over the ride" would have
mixed 90 different days.

### Features (`sql/03_features.sql`)

**Two feature sets for two questions.**
*Planning* features are known before the day starts: station, line, train type, hour, weekday, position in the run,
and how late this station and this line ran over the previous 7 days. *Live* features are known once the train has
left its previous stop: the delay there and the planned minutes since it. Keeping them apart answers both "should I
plan for a delay tomorrow?" and "my train is 4 min late now, will it be 6+ at my stop?".

**No leakage by construction.** The 7-day history uses a window frame that ends at *1 day preceding*, so a stop never
sees its own day. The frame is `RANGE` over dates, not `ROWS`, so a day with no data doesn't silently stretch the
window to 8+ days. The previous-stop delay comes from `LAG()` over the same run ordered by stop number.

### Modelling (`src/train.py`)

**Time-based split, not random.** A random split would put stops of the same run, and of the same disrupted day, in
both train and test; the model would look better than it really is. Testing on a later month is what using the
model would look like. It also exposes drift: November was more punctual (18.4 % vs 21.2 % in training), and the
calibration plot shows the planning model slightly over-predicts high risks because of it.

**Baselines before models.** A constant base rate, a line × hour lookup table (what a human would build in Excel) and
the plain "previous stop was late" rule. A model only counts as useful if it beats these.

**Metrics for an imbalanced problem.** Only ~18 % of stops are late, so accuracy is meaningless (always predicting
"on time" gives 82 %). I report PR-AUC (focuses on the late class), ROC-AUC, the Brier score / a calibration plot
(are the probabilities honest?) and precision in the riskiest 10 % (an actionable number: "of the trips we'd warn
about, how many were really late?").

**Gradient boosting (HistGradientBoosting) as the main model.** It handles categorical features (147 stations,
65 lines) and missing values (first stop has no previous stop, first week has no 7-day history) natively, trains on
1.8 M rows in under a minute, and captures interactions like "this station, but only at rush hour". Logistic
regression with one-hot features is the comparison: it gets 97 % of the gradient boosting's PR-AUC, so the gain from
the more complex model is real but small.

**No tuning on the test month.** Hyperparameters are fixed, sensible values; early stopping uses an internal
validation split of the training data. November is used exactly once, for the final numbers.

**Permutation importance, not built-in importance.** It measures how much PR-AUC drops on unseen data when a feature
is shuffled, which works the same for every model and isn't biased towards high-cardinality features. For the
planning model the top drivers are station, position in the run, hour, line and weekday.

### Clustering (`src/cluster.py`)

**k-means on station *profiles*, not raw delays.** Each station is described by its late share, how much worse rush
hour is than off-peak, how much better weekends are, its cancellation share and its 90th-percentile delay, all
standardised so no feature dominates by scale. k is chosen by silhouette score within 2–6 (more groups than that
aren't readable on a dashboard). The best silhouette is only 0.30: the honest reading is that stations form a
continuum, and the three clusters are a useful way to summarise it.

### Dashboard (`app/`)

**The app never connects to the database.** `export_app_data.py` writes ~120 KB of aggregates plus the two models
(~7 MB) into `app/`. The deployed app needs no secrets, no running Postgres and no paid hosting, and loads instantly.
*Trade-off:* the dashboard is a snapshot of Sep–Nov 2026 until the pipeline is re-run.

**Same feature code in training and serving.** `src/bahn_delays/modeling.py` defines the feature lists and the
encoding; both `train.py` and the app import it, so a feature can't be encoded differently in production. The app's
`requirements.txt` pins scikit-learn to the training version, because pickled models aren't portable across versions.

**Deployed on Streamlit Community Cloud.** Free, redeploys on every push to `main`. It looks for a dependency file
next to the entrypoint first, so the slim `app/requirements.txt` (7 packages) is used instead of the full `uv.lock`
with Jupyter, Postgres drivers and so on, which keeps the build fast.

### Journey planner (`sql/05_routes.sql`, `src/bahn_delays/journey.py`)

**Routes come from the data, not from a timetable API.** Every run is reduced to its line plus its exact sequence of
stations; identical sequences form a *route pattern* (each direction and each short-turn variant is its own pattern).
450 patterns that ran at least 30 times cover 99 % of all runs. For each pattern stop, SQL stores the median position
and minutes from the start, and how often trains were late there per hour and weekday/weekend. A trip from A to B is
then "every pattern that stops at A and later at B", which needs no routing engine and no extra data source.

**The model is applied at the destination with direction-aware inputs.** The planning model was trained per stop, so
the journey's answer is the model's prediction at the destination stop, with the hour shifted by the typical travel
time (a 23:45 departure correctly lands on the next day) and the real position in that direction's run. When several
patterns of a line serve the trip, their predictions are averaged weighted by how often each ran. Next to it the app
shows what actually happened on that trip at that hour in Sep–Nov, so the estimate can be sanity-checked. The model is
usually lower (by up to ~15 points on the trips I checked), because its "last 7 days" inputs come from the end of
November, which ran more punctually than the three-month average.

**One change, kept simple.** With no direct line, the planner finds stations reachable from A that also have a line to
B, ranks them by typical total travel time and shows the best three, with a fixed 5-minute transfer. It reports each
leg's risk and "at least one leg 6+ min late" assuming independent legs, and says so, because the real dependence
(delay carried into a missed connection) isn't modelled.

**Logic in a module, not in the UI.** `journey.py` has no Streamlit code, so it can be tested in a plain script
(direct trips, trips needing a change, a departure that crosses midnight) and reused elsewhere.

### Reproducibility

`uv.lock` pins every Python package, Docker pins Postgres 17, `make all` rebuilds everything from the raw files, and
fixed random seeds plus ordered reads (`ORDER BY stop_id`) make the numbers above identical on every run. The
ordering mattered: Postgres doesn't guarantee row order, and the early-stopping split depends on it, so before the fix
two runs differed in the third decimal.

## Limitations and next steps

* **Three months, autumn only.** No winter weather, no summer holidays. Next: add months as they appear.
* **Delays are what the API last reported**, which is usually but not always the final actual time.
* **The journey planner predicts for the typical train on a line, not for a specific departure.** It doesn't know the
  actual timetable, so it can suggest a line at an hour where that line doesn't run, and it doesn't model missed
  connections. Next: join the planned departures so it can answer for "the 08:12 S8". (The *Single stop* tab still
  averages both directions; the planner is the direction-aware version.)
* **The live model is mostly the previous-stop rule.** Next: features about the whole network right now (how late
  the tunnel is in the last 30 minutes), which the rule can't capture.
* **No automatic refresh.** Next: a monthly scheduled job (e.g. GitHub Actions) that downloads the new month, rebuilds
  and redeploys; possibly move the SQL into dbt for tests and documentation.

## Data and credits

* Delay data: [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data), Deutsche Bahn,
  CC BY 4.0.
* Station coordinates: [db-stations](https://github.com/derhuerst/db-stations), Deutsche Bahn station data, CC BY 4.0.
* Not affiliated with Deutsche Bahn.
* How I used AI assistance on this project: [AI_NOTES.md](AI_NOTES.md).
