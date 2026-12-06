"""Journey planner: chance of a 6+ minute delay between two stations at a given day and time.

Works on the route patterns from sql/05_routes.sql (one line running one exact sequence of stations) and
the planning model. No database needed, so the dashboard can use it directly.

Times are "week minutes": minutes since Monday 00:00, so a trip past midnight rolls into the next day.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bahn_delays.modeling import encode

WEEK = 7 * 24 * 60
TRANSFER_MIN = 5  # minutes allowed for changing trains


def week_minute(dow: int, hour: int, minute: int = 0) -> int:
    """dow: 1 = Monday ... 7 = Sunday."""
    return ((dow - 1) * 24 * 60 + hour * 60 + minute) % WEEK


def split_week_minute(t):
    t = np.asarray(t) % WEEK
    return t // (24 * 60) + 1, (t % (24 * 60)) // 60  # dow, hour


@dataclass
class Option:
    """One way to get from A to B on one line (all patterns of that line that serve A then B)."""
    line: str
    towards: str
    stops: int
    minutes: int
    trains_per_day: float
    p_depart_late: float
    p_arrive_late: float
    arrive_t: int
    hist_served: int
    hist_late: int
    profile: pd.DataFrame = field(repr=False)  # predicted chance at every stop of the main pattern

    @property
    def hist_share(self):
        return self.hist_late / self.hist_served if self.hist_served else None


class JourneyPlanner:
    def __init__(self, patterns, pattern_stops, hist, recent_7d, model_bundle, n_days):
        self.patterns = patterns.set_index("pattern_id")
        self.stops = pattern_stops
        self.hist = hist.set_index(["pattern_id", "position", "hour", "is_weekend"])[["served", "late"]]
        self.recent = recent_7d.set_index(["kind", "key"]).late_share_7d
        self.model = model_bundle
        self.n_days = n_days
        self.stations = sorted(pattern_stops.station.unique())

    # ---------- building blocks ----------
    def _segments(self, frm, to):
        """All patterns that stop at `frm` and later at `to`."""
        a = self.stops.loc[self.stops.station == frm, ["pattern_id", "position", "offset_min"]]
        b = self.stops.loc[self.stops.station == to, ["pattern_id", "position", "offset_min"]]
        seg = a.merge(b, on="pattern_id", suffixes=("_from", "_to"))
        return seg[seg.position_from < seg.position_to].join(self.patterns, on="pattern_id")

    def predict(self, pattern_id, pos_from, pos_to, start_t):
        """Planning-model chance of a 6+ min delay at each stop from pos_from to pos_to, for a train that
        leaves pos_from at week minute start_t."""
        pat = self.patterns.loc[pattern_id]
        rows = self.stops[(self.stops.pattern_id == pattern_id) & self.stops.position.between(pos_from, pos_to)]
        off0 = rows.offset_min.iloc[0]
        t = start_t + (rows.offset_min.to_numpy() - off0)
        dow, hour = split_week_minute(t)
        X = pd.DataFrame({
            "station": rows.station.to_numpy(),
            "line": pat.line,
            "train_category": pat.train_category,
            "hour": hour,
            "dow": dow,
            "is_weekend": dow >= 6,
            "is_terminus": rows.is_terminus.to_numpy(),
            "stop_index": rows.stop_index.to_numpy(),
            "ride_stops": pat.n_stops,
            "route_progress": np.round(rows.stop_index.to_numpy() / pat.n_stops, 3),
            "station_late_share_7d": [self.recent.get(("station", s), np.nan) for s in rows.station],
            "line_late_share_7d": self.recent.get(("line", pat.line), np.nan),
        })
        m = self.model
        p = m["model"].predict_proba(encode(X, m["features"], m["categories"]))[:, 1]
        return pd.DataFrame({"position": rows.position.to_numpy(), "station": rows.station.to_numpy(),
                             "minutes": rows.offset_min.to_numpy() - off0, "hour": hour, "p_late": p})

    # ---------- journeys ----------
    def direct(self, frm, to, start_t):
        """Direct trains from `frm` to `to`, one Option per line, fastest first."""
        seg = self._segments(frm, to)
        if seg.empty:
            return []
        options = []
        for line, g in seg.groupby("line"):
            g = g.sort_values("rides", ascending=False)
            preds = [self.predict(r.pattern_id, r.position_from, r.position_to, start_t) for r in g.itertuples()]
            w = g.rides.to_numpy() / g.rides.sum()
            p_dep = float(np.dot(w, [p.p_late.iloc[0] for p in preds]))
            p_arr = float(np.dot(w, [p.p_late.iloc[-1] for p in preds]))
            minutes = int(np.round(np.median(g.offset_min_to - g.offset_min_from)))
            arrive_t = (start_t + minutes) % WEEK
            dow, hour = split_week_minute(arrive_t)
            served = late = 0
            for r in g.itertuples():
                key = (r.pattern_id, r.position_to, int(hour), bool(dow >= 6))
                if key in self.hist.index:
                    served += int(self.hist.loc[key, "served"])
                    late += int(self.hist.loc[key, "late"])
            top = g.iloc[0]
            options.append(Option(
                line=line, towards=top.destination, stops=int(top.position_to - top.position_from),
                minutes=minutes, trains_per_day=round(g.rides.sum() / self.n_days, 1),
                p_depart_late=p_dep, p_arrive_late=p_arr, arrive_t=arrive_t,
                hist_served=served, hist_late=late, profile=preds[0],
            ))
        return sorted(options, key=lambda o: (o.minutes, -o.trains_per_day))

    def with_one_change(self, frm, to, start_t, max_options=3):
        """Two-leg journeys via one transfer station, fastest first. Each item: (hub, leg1, leg2)."""
        s = self.stops
        a = s[s.station == frm][["pattern_id", "position", "offset_min"]]
        after = s.merge(a, on="pattern_id", suffixes=("", "_from"))
        after = after[after.position > after.position_from]
        after = after.assign(t1=after.offset_min - after.offset_min_from).groupby("station").t1.min()
        b = s[s.station == to][["pattern_id", "position", "offset_min"]]
        before = s.merge(b, on="pattern_id", suffixes=("", "_to"))
        before = before[before.position < before.position_to]
        before = before.assign(t2=before.offset_min_to - before.offset_min).groupby("station").t2.min()
        hubs = pd.concat([after, before], axis=1, join="inner").drop(index=[frm, to], errors="ignore")
        hubs = (hubs.t1 + hubs.t2).sort_values()
        out = []
        for hub in hubs.index:
            leg1 = self.direct(frm, hub, start_t)
            if not leg1:
                continue
            leg2 = self.direct(hub, to, (leg1[0].arrive_t + TRANSFER_MIN) % WEEK)
            if leg2:
                out.append((hub, leg1[0], leg2[0]))
            if len(out) == max_options:
                break
        return out
