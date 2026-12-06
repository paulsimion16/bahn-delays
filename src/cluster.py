"""Cluster stations by their delay profile (k-means on standardised station features).

Profile = how late a station is overall AND how that lateness is shaped (rush hour vs off-peak,
weekday vs weekend, cancellations, how bad the bad days get). k is chosen by silhouette score.

Usage: uv run python src/cluster.py
Outputs: table station_clusters, reports/clusters.json, reports/figures/clusters.png
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from bahn_delays import plotstyle as ps
from bahn_delays.db import ROOT, get_engine, read_sql_fast

SEED = 0
MIN_SERVED = 1000  # stations with fewer served stops are too noisy to profile
ps.use()
engine = get_engine()

profile = read_sql_fast(engine, f"""
    SELECT
        station,
        count(delay_min)                                                                  AS served,
        avg(is_cancelled::int)                                                            AS cancel_share,
        avg(is_late::int)                                                                 AS late_share,
        avg(is_late::int) FILTER (WHERE dow <= 5 AND hour IN (6, 7, 8, 16, 17, 18))       AS late_peak,
        avg(is_late::int) FILTER (WHERE dow <= 5 AND hour NOT IN (6, 7, 8, 16, 17, 18))   AS late_offpeak,
        avg(is_late::int) FILTER (WHERE dow >= 6)                                         AS late_weekend,
        percentile_cont(0.9) WITHIN GROUP (ORDER BY delay_min)                            AS p90_delay,
        avg((train_category = 'S-Bahn')::int)                                             AS sbahn_share
    FROM stops
    GROUP BY station
    HAVING count(delay_min) >= {MIN_SERVED}
    ORDER BY station
""")
profile["peak_ratio"] = profile.late_peak / profile.late_offpeak
profile["weekend_ratio"] = profile.late_weekend / profile.late_offpeak

FEATURES = ["late_share", "peak_ratio", "weekend_ratio", "cancel_share", "p90_delay"]
X = StandardScaler().fit_transform(profile[FEATURES])

# k from 2 to 6: more groups than that out of ~140 stations stop being readable on a dashboard.
# Silhouette is low for every k (~0.3), so the clusters are a useful summary, not natural types.
sil = {}
for k in range(2, 7):
    labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
    sil[k] = round(float(silhouette_score(X, labels)), 4)
print("silhouette by k:", sil)
k = max(sil, key=sil.get)

km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
profile["cluster_raw"] = km.labels_
# Renumber clusters from most to least punctual so the ids mean something and stay stable across runs
order = profile.groupby("cluster_raw").late_share.mean().sort_values().index
profile["cluster"] = profile.cluster_raw.map({c: i + 1 for i, c in enumerate(order)})
profile = profile.drop(columns="cluster_raw")

summary = (profile.groupby("cluster")
           .agg(stations=("station", "count"), served=("served", "sum"), **{f: (f, "mean") for f in FEATURES},
                sbahn_share=("sbahn_share", "mean"))
           .round(3))


def name_clusters(summary):
    """Readable names from the centroids (only defined for k=3, the k this data picks)."""
    names = {c: f"Cluster {c}" for c in summary.index}
    if len(summary) == 3:
        late = summary.late_share.idxmax()
        rest = summary.drop(late)
        cancel = rest.cancel_share.idxmax()
        names |= {late: "Delay-prone", cancel: "Cancellation-prone", rest.drop(cancel).index[0]: "Reliable"}
    return names


names = name_clusters(summary)
profile["cluster_name"] = profile.cluster.map(names)
summary.insert(0, "name", summary.index.map(names))
examples = (profile.sort_values("served", ascending=False).groupby("cluster").station
            .apply(lambda s: s.head(6).tolist()).to_dict())
print(summary.to_string())
for c, ex in examples.items():
    print(f"  cluster {c}: {ex}")

profile.to_sql("station_clusters", engine, if_exists="replace", index=False)
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/clusters.json").write_text(json.dumps({
    "features": FEATURES, "k": k, "silhouette_by_k": sil,
    "summary": summary.reset_index().to_dict(orient="records"),
    "largest_stations_per_cluster": examples,
}, indent=2, ensure_ascii=False))

# Scatter: overall late share vs rush-hour ratio, one colour per cluster (marker shape as second cue)
fig, ax = ps.plt.subplots(figsize=(7, 4.6))
# Same colours and shapes as the dashboard; warm orange for the delay-prone group
style = {"Reliable": (ps.BLUE, "o"), "Cancellation-prone": (ps.AQUA, "s"), "Delay-prone": (ps.ORANGE, "^")}
for c in sorted(profile.cluster.unique()):
    d = profile[profile.cluster == c]
    color, marker = style.get(names[c], (ps.SERIES[(c - 1) % len(ps.SERIES)], "o"))
    ax.scatter(d.late_share, d.peak_ratio, s=np.clip(d.served / 400, 12, 260), alpha=0.85,
               color=color, marker=marker,
               edgecolor="white", linewidth=0.8, label=f"{names[c]} ({len(d)} stations)")
for _, r in profile.nlargest(4, "served").iterrows():
    ax.annotate(r.station.replace("München ", "").replace("München-", ""), (r.late_share, r.peak_ratio),
                xytext=(7, -3), textcoords="offset points", fontsize=8, color=ps.INK_2)
ax.set(xlabel="Share of stops 6+ min late", ylabel="Rush-hour late share ÷ off-peak late share")
ps.pct_axis(ax, "x")
ax.grid(axis="x")
ax.set_title(f"Station delay profiles, k-means (k={k})")
ax.text(0.99, 0.98, "Marker size = number of stops", transform=ax.transAxes, ha="right", va="top",
        color=ps.INK_2, fontsize=8.5)
leg = ax.legend(fontsize=8.5, loc="lower right")
for h in leg.legend_handles:
    h.set_sizes([45])
fig.savefig(ROOT / "reports/figures/clusters.png")
print("done")
