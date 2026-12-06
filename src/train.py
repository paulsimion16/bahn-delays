"""Train and evaluate the "will this stop be 6+ minutes late?" classifiers.

Split by time, never at random: train on September + October, test on November.
Compared on the same November stops:
  base rate            always predict the training late share (the floor)
  line x hour lookup   historical late share of that line at that hour (what a human would do)
  logistic regression  planning features, one-hot encoded
  gradient boosting    planning features             -> "planning model" (known the day before)
  prev-stop delay      the raw delay at the previous stop, no model (the obvious live rule)
  gradient boosting    planning + previous-stop delay -> "live model" (known when the train leaves the previous stop)

Usage: uv run python src/train.py
Outputs: models/*.joblib, reports/metrics.json, reports/figures/*.png
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bahn_delays import plotstyle as ps
from bahn_delays.db import ROOT, get_engine, read_sql_fast
from bahn_delays.modeling import CATEGORICAL, LIVE, PLANNING, TARGET, encode

SPLIT_DATE = "2026-11-01"
SEED = 0
FIG = ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
ps.use()

t0 = time.time()
# ORDER BY: Postgres doesn't guarantee row order, and the early-stopping validation split depends on it
df = read_sql_fast(get_engine(), "SELECT * FROM features WHERE service_date >= '2026-09-01' ORDER BY stop_id")
df["service_date"] = pd.to_datetime(df["service_date"])
train, test = df[df.service_date < SPLIT_DATE], df[df.service_date >= SPLIT_DATE]
y_train, y_test = train[TARGET].astype(int).to_numpy(), test[TARGET].astype(int).to_numpy()
print(f"loaded {len(df):,} rows in {time.time() - t0:.0f}s | train {len(train):,} ({y_train.mean():.1%} late)"
      f" | test {len(test):,} ({y_test.mean():.1%} late)")

categories = {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORICAL}


def evaluate(name, score, proba=True):
    """Ranking metrics for any score; Brier only for real probabilities."""
    order = np.argsort(-score)
    top10 = order[: len(score) // 10]
    m = {
        "model": name,
        "roc_auc": round(roc_auc_score(y_test, score), 4),
        "pr_auc": round(average_precision_score(y_test, score), 4),
        "precision_top10pct": round(y_test[top10].mean(), 4),
        "brier": round(brier_score_loss(y_test, score), 4) if proba else None,
    }
    print(f"  {name:<34} ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
          f"precision@top10% {m['precision_top10pct']:.1%}  Brier {m['brier']}")
    return m


results, scores = [], {}

# 1. Base rate
scores["Base rate"] = np.full(len(test), y_train.mean())
results.append(evaluate("Base rate", scores["Base rate"]))

# 2. Line x hour lookup, shrunk towards the overall rate so rare combinations don't get extreme values
prior, m = y_train.mean(), 50
lookup = train.groupby(["line", "hour"])[TARGET].agg(["sum", "count"])
lookup["p"] = (lookup["sum"] + m * prior) / (lookup["count"] + m)
s = test.join(lookup["p"], on=["line", "hour"])["p"].fillna(prior).to_numpy()
scores["Line × hour lookup"] = s
results.append(evaluate("Line × hour lookup", s))

# 3. Logistic regression on planning features (one-hot categoricals incl. hour and weekday)
onehot_cols = CATEGORICAL + ["hour", "dow"]
numeric_cols = [c for c in PLANNING if c not in onehot_cols]
logreg = make_pipeline(
    ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), onehot_cols),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_cols),
    ]),
    LogisticRegression(max_iter=500, C=1.0),
)
logreg.fit(train[PLANNING].assign(is_weekend=lambda d: d.is_weekend.astype(float),
                                  is_terminus=lambda d: d.is_terminus.astype(float)), y_train)
s = logreg.predict_proba(test[PLANNING].assign(is_weekend=lambda d: d.is_weekend.astype(float),
                                               is_terminus=lambda d: d.is_terminus.astype(float)))[:, 1]
scores["Logistic regression"] = s
results.append(evaluate("Logistic regression (planning)", s))


def fit_hgb(features):
    model = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=400, max_leaf_nodes=63, min_samples_leaf=200,
        l2_regularization=1.0, categorical_features="from_dtype",
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=SEED,
    )
    t0 = time.time()
    model.fit(encode(train, features, categories), y_train)
    print(f"  fitted in {time.time() - t0:.0f}s, {model.n_iter_} trees")
    return model


# 4. Gradient boosting, planning features
hgb_plan = fit_hgb(PLANNING)
s = hgb_plan.predict_proba(encode(test, PLANNING, categories))[:, 1]
scores["Gradient boosting (planning)"] = s
results.append(evaluate("Gradient boosting (planning)", s))

# 5. The obvious live rule: delay at the previous stop, no model
prev = test["prev_delay"].fillna(test["prev_delay"].median()).to_numpy()
scores["Previous-stop delay (no model)"] = prev
results.append(evaluate("Previous-stop delay (no model)", prev, proba=False))
has_prev = test["prev_delay"].notna().to_numpy()
rule = test["prev_delay"].to_numpy() >= 6
rule_stats = {
    "rule": "late if previous stop was 6+ min late (stops with a previous stop)",
    "precision": round(y_test[has_prev & rule].mean(), 4),
    "recall": round(rule[has_prev & (y_test == 1)].mean(), 4),
}
print("  rule:", rule_stats)

# 6. Gradient boosting, planning + live features
hgb_live = fit_hgb(LIVE)
s = hgb_live.predict_proba(encode(test, LIVE, categories))[:, 1]
scores["Gradient boosting (live)"] = s
results.append(evaluate("Gradient boosting (live)", s))
pred = s >= 0.5
live_stats = {"threshold": 0.5, "precision": round(y_test[pred].mean(), 4), "recall": round(pred[y_test == 1].mean(), 4)}
print("  live model @0.5:", live_stats)

# Permutation importance on a test sample (drop in PR-AUC when one feature is shuffled)
sample = test.sample(100_000, random_state=SEED)
importance = {}
for name, model, feats in [("planning", hgb_plan, PLANNING), ("live", hgb_live, LIVE)]:
    t0 = time.time()
    r = permutation_importance(model, encode(sample, feats, categories), sample[TARGET].astype(int),
                               scoring="average_precision", n_repeats=3, random_state=SEED, n_jobs=1)
    importance[name] = dict(sorted(zip(feats, np.round(r.importances_mean, 4).tolist()), key=lambda kv: -kv[1]))
    print(f"  importance ({name}, {time.time() - t0:.0f}s):", list(importance[name].items())[:5])

# Late share by month, to show drift between train and test
monthly = (df.assign(month=df.service_date.dt.strftime("%Y-%m")).groupby("month")[TARGET].mean().round(4).to_dict())

# --- save models + metrics ---
for name, model, feats in [("planning", hgb_plan, PLANNING), ("live", hgb_live, LIVE)]:
    joblib.dump({"model": model, "features": feats, "categories": categories}, ROOT / f"models/hgb_{name}.joblib")
metrics = {
    "split": {"train": "2026-09-01 .. 2026-10-31", "test": "2026-11-01 .. 2026-11-30",
              "train_rows": len(train), "test_rows": len(test),
              "train_late_share": round(y_train.mean(), 4), "test_late_share": round(y_test.mean(), 4)},
    "late_share_by_month": monthly,
    "results": results,
    "prev_delay_rule": rule_stats,
    "live_model_at_0_5": live_stats,
    "permutation_importance_pr_auc": importance,
}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/metrics.json").write_text(json.dumps(metrics, indent=2))

# --- figures ---
# Precision-recall curves
fig, ax = ps.plt.subplots(figsize=(7, 4.6))
show = [("Line × hour lookup", ps.INK_2, "--"), ("Gradient boosting (planning)", ps.BLUE, "-"),
        ("Previous-stop delay (no model)", ps.AQUA, "--"), ("Gradient boosting (live)", ps.ORANGE, "-")]
for name, color, ls in show:
    p, r, _ = precision_recall_curve(y_test, scores[name])
    ax.plot(r, p, color=color, ls=ls, lw=2, label=f"{name}  (PR-AUC {average_precision_score(y_test, scores[name]):.2f})")
ax.axhline(y_test.mean(), color=ps.INK_2, lw=1, ls=":")
ax.text(0.99, y_test.mean() - 0.045, f"random guess = {y_test.mean():.0%}", ha="right", color=ps.INK_2, fontsize=9)
ax.set(xlabel="Recall (share of late stops caught)", ylabel="Precision (share of alerts that were late)",
       xlim=(0, 1), ylim=(0, 1.02))
ps.pct_axis(ax, "x"); ps.pct_axis(ax, "y")
ax.set_title("Predicting 6+ min delays, test month November")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2, fontsize=8.5)
fig.savefig(FIG / "pr_curves.png"); ps.plt.close(fig)

# Calibration
fig, ax = ps.plt.subplots(figsize=(5.2, 4.6))
ax.plot([0, 1], [0, 1], color=ps.INK_2, lw=1, ls=":")
for name, color in [("Gradient boosting (planning)", ps.BLUE), ("Gradient boosting (live)", ps.ORANGE)]:
    frac, mean_pred = calibration_curve(y_test, scores[name], n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, marker="o", ms=5, color=color, label=name)
ax.set(xlabel="Predicted probability", ylabel="Observed late share", xlim=(0, 1), ylim=(0, 1))
ps.pct_axis(ax, "x"); ps.pct_axis(ax, "y")
ax.set_title("Calibration on November")
ax.legend(loc="upper left", fontsize=8.5)
fig.savefig(FIG / "calibration.png"); ps.plt.close(fig)

# Feature importance (planning model)
imp = pd.Series(importance["planning"]).sort_values()
fig, ax = ps.plt.subplots(figsize=(6.5, 4.2))
ax.barh(imp.index, imp.values, color=ps.BLUE, height=0.6)
ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set(xlabel="Drop in PR-AUC when the feature is shuffled")
ax.set_title("What the planning model relies on")
fig.savefig(FIG / "importance_planning.png"); ps.plt.close(fig)
print("done")
