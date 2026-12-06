"""Feature definitions shared by training and the dashboard, so both encode inputs the same way."""
import pandas as pd

CATEGORICAL = ["station", "line", "train_category"]
PLANNING = CATEGORICAL + [
    "hour",
    "dow",
    "is_weekend",
    "is_terminus",
    "stop_index",
    "ride_stops",
    "route_progress",
    "station_late_share_7d",
    "line_late_share_7d",
]
LIVE = PLANNING + ["prev_delay", "min_since_prev"]
TARGET = "is_late"


def encode(df: pd.DataFrame, features: list[str], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Select features and give categorical columns a fixed category list (unknown values -> NaN)."""
    X = df[features].copy()
    for col in CATEGORICAL:
        if col in X:
            X[col] = pd.Categorical(X[col], categories=categories[col])
    for col in ["is_weekend", "is_terminus"]:
        if col in X:
            X[col] = X[col].astype(float)
    return X
