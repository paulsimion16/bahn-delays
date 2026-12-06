"""Munich rail delays dashboard.

Reads only the small files in app/data and app/models (written by src/export_app_data.py),
so it runs anywhere without the Postgres database.
Run locally: uv run streamlit run app/streamlit_app.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import pydeck as pdk
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))
from bahn_delays.journey import TRANSFER_MIN, JourneyPlanner, week_minute  # noqa: E402
from bahn_delays.modeling import encode  # noqa: E402  (same encoding as training)

DATA, MODELS = APP / "data", APP / "models"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK_2 = "#666666"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CATEGORY_COLORS = alt.Scale(domain=["S-Bahn", "Regional", "Long-distance"], range=[BLUE, ORANGE, AQUA])
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CLUSTERS = ["Reliable", "Cancellation-prone", "Delay-prone"]

st.set_page_config(page_title="Munich rail delays", page_icon="🚆", layout="wide")


@st.cache_data
def load():
    d = {name: pd.read_parquet(DATA / f"{name}.parquet") for name in
         ["daily", "hour_dow", "station", "line", "station_hour", "route_profile", "predict_combos", "recent_7d"]}
    d["metrics"] = json.loads((DATA / "metrics.json").read_text())
    d["clusters"] = json.loads((DATA / "clusters.json").read_text())
    return d


@st.cache_resource
def load_models():
    return {name: joblib.load(MODELS / f"hgb_{name}.joblib") for name in ["planning", "live"]}


@st.cache_resource
def load_planner():
    daily = pd.read_parquet(DATA / "daily.parquet")
    n_days = pd.to_datetime(daily.service_date).loc[lambda s: s >= "2026-09-01"].nunique()
    return JourneyPlanner(
        pd.read_parquet(DATA / "route_patterns.parquet"),
        pd.read_parquet(DATA / "route_pattern_stops.parquet"),
        pd.read_parquet(DATA / "route_hist.parquet"),
        pd.read_parquet(DATA / "recent_7d.parquet"),
        load_models()["planning"],
        n_days,
    )


def fmt_p(p):
    return "<1%" if p < 0.01 else ">99%" if p > 0.99 else f"{p:.0%}"


def shares(df):
    df = df.copy()
    df["late_share"] = df.late / df.served
    df["cancel_share"] = df.cancelled / df.planned
    return df


d = load()
daily = d["daily"].assign(service_date=lambda x: pd.to_datetime(x.service_date))
daily = daily[daily.service_date >= "2026-09-01"]

# ---------------- header ----------------
st.title("Munich rail delays")
st.caption(
    "Deutsche Bahn data for 147 stations in the Munich S-Bahn area, September–November 2026. "
    "**Late** = departs 6+ minutes after the timetable (DB's own threshold). "
    "Data: piebro/deutsche-bahn-data (Deutsche Bahn, CC BY 4.0)."
)
tot = daily[["planned", "cancelled", "served", "late", "delay_sum"]].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Train stops analysed", f"{tot.planned / 1e6:.2f} M")
c2.metric("Late (6+ min)", f"{tot.late / tot.served:.1%}")
c3.metric("Cancelled", f"{tot.cancelled / tot.planned:.1%}")
c4.metric("Average delay", f"{tot.delay_sum / tot.served:.1f} min")

tab_journey, tab_when, tab_where, tab_lines, tab_clusters, tab_predict, tab_model = st.tabs(
    ["Plan a journey", "When", "Where", "Lines", "Station types", "Single stop", "About the model"]
)

# ---------------- Plan a journey ----------------
with tab_journey:
    jp = load_planner()
    st.subheader("Will my train be late?")
    st.caption("Pick two stations in the Munich S-Bahn area, a day and a time. You get every direct line between "
               "them (or the best routes with one change) and the chance of a 6+ minute delay.")
    c1, c2, c3, c4 = st.columns([3, 3, 1.4, 1.4])
    frm = c1.selectbox("From", jp.stations, index=jp.stations.index("München-Pasing"), key="j_from")
    to = c2.selectbox("To", jp.stations, index=jp.stations.index("Flughafen München"), key="j_to")
    j_day = c3.selectbox("Day", DAYS, index=1, key="j_day")
    dep = c4.time_input("Departure", value=dt.time(8, 0), step=900, key="j_time")
    start_t = week_minute(DAYS.index(j_day) + 1, dep.hour, dep.minute)
    base = d["metrics"]["split"]["test_late_share"]

    def stops_text(n):
        return "non-stop" if n == 1 else f"{n} stops"

    if frm == to:
        st.info("Pick two different stations.")
    else:
        options = jp.direct(frm, to, start_t)
        if options:
            st.markdown(f"**{len(options)} direct line{'s' if len(options) > 1 else ''}**, fastest first")
            for o in options[:5]:
                with st.container(border=True):
                    st.markdown(f"#### {o.line} towards {o.towards}")
                    per_day = f"{o.trains_per_day:.0f}" if o.trains_per_day >= 10 else f"{o.trains_per_day:.1f}"
                    st.caption(f"{stops_text(o.stops)} · about {o.minutes} min · ~{per_day} trains a day in Sep–Nov")
                    a, b, c = st.columns(3)
                    a.metric(f"Leaves {frm} 6+ min late", fmt_p(o.p_depart_late))
                    b.metric(f"Arrives at {to} 6+ min late", fmt_p(o.p_arrive_late),
                             delta=f"{100 * (o.p_arrive_late - base):+.0f} pts vs average stop", delta_color="inverse",
                             help="Model estimate for a typical train on this line at this time. It uses the last "
                                  "7 days of data (end of November, a punctual period) as input, so it's often "
                                  "below the Sep–Nov history next to it.")
                    if o.hist_served >= 20:
                        c.metric("Same trip at that hour, Sep–Nov", f"{o.hist_share:.0%}",
                                 help=f"{o.hist_late} of {o.hist_served} trains arrived 6+ min late")
                    else:
                        c.metric("Same trip at that hour, Sep–Nov", "too few trains")
            o = options[0]
            st.markdown(f"##### {o.line}: chance of a 6+ min delay at each stop from {frm} to {to}")
            prof = o.profile.assign(label=lambda x: [f"{i + 1}. {s}" for i, s in enumerate(x.station)],
                                    when=lambda x: [f"+{m} min" for m in x.minutes])
            along = alt.Chart(prof).mark_bar(color=BLUE, cornerRadiusEnd=3, height=14).encode(
                y=alt.Y("label:N", sort=list(prof.label), title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("p_late:Q", title="Chance of 6+ min delay", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, max(0.5, float(prof.p_late.max()) + 0.05)])),
                tooltip=["station", alt.Tooltip("when:N", title="after departure"),
                         alt.Tooltip("p_late:Q", format=".0%", title="chance 6+ min late")],
            ).properties(height=22 * len(prof) + 40)
            st.altair_chart(along, width="stretch")
        else:
            changes = jp.with_one_change(frm, to, start_t)
            if changes:
                st.markdown("**No direct train between these stations.** Best routes with one change:")
                for hub, l1, l2 in changes:
                    with st.container(border=True):
                        st.markdown(f"#### {l1.line} to {hub}, then {l2.line} to {to}")
                        total = l1.minutes + TRANSFER_MIN + l2.minutes
                        st.caption(f"about {total} min including {TRANSFER_MIN} min to change · "
                                   f"{stops_text(l1.stops)} + {stops_text(l2.stops)}")
                        a, b, c = st.columns(3)
                        a.metric(f"{l1.line} reaches {hub} 6+ min late", fmt_p(l1.p_arrive_late))
                        b.metric(f"{l2.line} reaches {to} 6+ min late", fmt_p(l2.p_arrive_late))
                        c.metric("At least one leg 6+ min late",
                                 fmt_p(1 - (1 - l1.p_arrive_late) * (1 - l2.p_arrive_late)),
                                 help="Treats the two legs as independent, so it's a rough guide.")
            else:
                st.warning("No route with at most one change found in the data for these two stations.")
    st.caption("Chances come from the planning model (timetable info and the last 7 days of data, no live data), "
               "applied to the typical train on each line. Based on Sep–Nov 2026: later timetable changes "
               "or works aren't known.")

# ---------------- When ----------------
with tab_when:
    cats = st.multiselect("Train types", ["S-Bahn", "Regional", "Long-distance"],
                          default=["S-Bahn", "Regional", "Long-distance"], key="when_cats")
    hd = d["hour_dow"][d["hour_dow"].train_category.isin(cats)]
    if hd.empty:
        st.info("Pick at least one train type.")
    else:
        hd = hd.assign(daytype=hd.dow.map(lambda x: "Weekend" if x >= 6 else "Weekday"))
        by_hour = shares(hd.groupby(["daytype", "hour"], as_index=False)[["planned", "cancelled", "served", "late"]].sum())
        left, right = st.columns(2)
        with left:
            st.subheader("By hour of day")
            chart = alt.Chart(by_hour).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
                x=alt.X("hour:O", title="Planned hour"),
                y=alt.Y("late_share:Q", title="Late share", axis=alt.Axis(format="%")),
                color=alt.Color("daytype:N", title=None, scale=alt.Scale(domain=["Weekday", "Weekend"], range=[BLUE, ORANGE]),
                                legend=alt.Legend(orient="top")),
                tooltip=["daytype", "hour", alt.Tooltip("late_share:Q", format=".1%", title="late"),
                         alt.Tooltip("served:Q", format=",", title="stops")],
            ).properties(height=320)
            st.altair_chart(chart, width="stretch")
        with right:
            st.subheader("Hour × weekday")
            grid = shares(hd.groupby(["dow", "hour"], as_index=False)[["planned", "cancelled", "served", "late"]].sum())
            grid["day"] = grid.dow.map(lambda x: DAYS[x - 1])
            heat = alt.Chart(grid).mark_rect(stroke="white", strokeWidth=1).encode(
                x=alt.X("hour:O", title="Planned hour"),
                y=alt.Y("day:O", sort=DAYS, title=None),
                color=alt.Color("late_share:Q", title="Late", scale=alt.Scale(range=BLUES), legend=alt.Legend(format="%")),
                tooltip=["day", "hour", alt.Tooltip("late_share:Q", format=".1%", title="late"),
                         alt.Tooltip("served:Q", format=",", title="stops")],
            ).properties(height=320)
            st.altair_chart(heat, width="stretch")

        st.subheader("Day by day")
        dd = shares(daily[daily.train_category.isin(cats)].groupby("service_date", as_index=False)[
            ["planned", "cancelled", "served", "late"]].sum())
        dd["7-day average"] = dd.late_share.rolling(7, center=True, min_periods=4).mean()
        base = alt.Chart(dd).encode(x=alt.X("service_date:T", title=None))
        line = (
            base.mark_line(strokeWidth=1, opacity=0.45, color=BLUE).encode(
                y=alt.Y("late_share:Q", title="Late share", axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("service_date:T", title="day"), alt.Tooltip("late_share:Q", format=".1%", title="late"),
                         alt.Tooltip("cancel_share:Q", format=".1%", title="cancelled")])
            + base.mark_line(strokeWidth=2.5, color=BLUE).encode(y="7-day average:Q")
        ).properties(height=260)
        st.altair_chart(line, width="stretch")
        st.caption("Thin line: daily share of late stops. Thick line: 7-day average. Punctuality improved each month.")

# ---------------- Where ----------------
with tab_where:
    stations = shares(d["station"])
    overall = tot.late / tot.served
    st.subheader("Late share by station")
    st.caption(f"Red = later than the area average ({overall:.0%}), blue = more punctual. Circle size = number of stops.")

    def rgb(v):
        """Diverging blue - grey - red around the area average."""
        t = max(-1.0, min(1.0, (v - overall) / 0.15))
        grey, blue, red = (190, 190, 190), (37, 125, 224), (236, 70, 71)
        end = red if t > 0 else blue
        return [int(g + abs(t) * (e - g)) for g, e in zip(grey, end)] + [210]

    m = stations.dropna(subset=["lat", "lon"]).copy()
    m["color"] = m.late_share.map(rgb)
    m["radius"] = (m.planned ** 0.5) * 4
    m["late_pct"] = (100 * m.late_share).round(1)
    m["cancel_pct"] = (100 * m.cancel_share).round(1)
    layer = pdk.Layer("ScatterplotLayer", data=m, get_position="[lon, lat]", get_fill_color="color",
                      get_radius="radius", radius_min_pixels=3, pickable=True, stroked=True,
                      get_line_color=[255, 255, 255], line_width_min_pixels=1)
    view = pdk.ViewState(latitude=48.14, longitude=11.57, zoom=9.2)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_provider="carto",
                             map_style=pdk.map_styles.CARTO_LIGHT,
                             tooltip={"text": "{station}\nLate: {late_pct}%\nCancelled: {cancel_pct}%\nStops: {planned}"}))

    min_served = st.slider("Only stations with at least this many served stops", 0, 20000, 3000, step=1000)
    table = stations[stations.served >= min_served].sort_values("late_share", ascending=False)
    st.dataframe(
        table[["station", "late_share", "cancel_share", "avg_delay", "p90_delay", "served", "cluster_name"]],
        hide_index=True, width="stretch",
        column_config={
            "station": "Station",
            "late_share": st.column_config.ProgressColumn("Late (6+ min)", format="percent", min_value=0, max_value=0.4),
            "cancel_share": st.column_config.NumberColumn("Cancelled", format="percent"),
            "avg_delay": st.column_config.NumberColumn("Avg delay (min)", format="%.1f"),
            "p90_delay": st.column_config.NumberColumn("90th pct delay (min)", format="%d"),
            "served": st.column_config.NumberColumn("Served stops", format="localized"),
            "cluster_name": "Station type",
        },
    )

# ---------------- Lines ----------------
with tab_lines:
    lines = shares(d["line"])
    lines = lines[lines.served >= 2000].sort_values("late_share", ascending=False)
    st.subheader("Late share by line")
    bars = alt.Chart(lines).mark_bar(cornerRadiusEnd=3, height=12).encode(
        y=alt.Y("line:N", sort="-x", title=None),
        x=alt.X("late_share:Q", title="Late share", axis=alt.Axis(format="%")),
        color=alt.Color("train_category:N", title=None, scale=CATEGORY_COLORS, legend=alt.Legend(orient="top")),
        tooltip=["line", "train_category", alt.Tooltip("late_share:Q", format=".1%", title="late"),
                 alt.Tooltip("cancel_share:Q", format=".1%", title="cancelled"),
                 alt.Tooltip("avg_delay:Q", format=".1f", title="avg delay (min)"), alt.Tooltip("served:Q", format=",")],
    ).properties(height=max(300, 17 * len(lines)))
    st.altair_chart(bars, width="stretch")
    st.caption("Lines with at least 2,000 served stops in the area. ICE / RJ have no line number, so they're grouped by train type.")

    st.subheader("How delay builds up along an S-Bahn run")
    prof = d["route_profile"]
    s_lines = sorted(prof.line.unique(), key=lambda s: (len(s), s))
    pick = st.multiselect("Lines", s_lines, default=[l for l in ["S1", "S4", "S8"] if l in s_lines])
    p = prof[prof.line.isin(pick) & (prof.served >= 2000)]
    line_chart = alt.Chart(p).mark_line(strokeWidth=2).encode(
        x=alt.X("stop_index:Q", title="Stop number within the run (Munich area)"),
        y=alt.Y("avg_delay:Q", title="Average delay (min)"),
        color=alt.Color("line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=s_lines, range=[BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#666666"])),
        tooltip=["line", "stop_index", alt.Tooltip("avg_delay:Q", format=".1f"), alt.Tooltip("late_share:Q", format=".1%")],
    ).properties(height=320)
    st.altair_chart(line_chart, width="stretch")

# ---------------- Station types ----------------
with tab_clusters:
    cl = d["clusters"]
    st.subheader("Three types of station (k-means clustering)")
    st.markdown(
        "Each station is described by its late share, how much worse rush hour is than off-peak, how much better "
        "weekends are, its cancellation share and its 90th-percentile delay. k-means on the standardised features, "
        f"k chosen by silhouette score (k = {cl['k']}). Silhouette is only ~0.3, so read these as a useful summary, "
        "not as sharply separated groups."
    )
    summary = pd.DataFrame(cl["summary"]).rename(columns={
        "name": "Type", "stations": "Stations", "late_share": "Late share", "peak_ratio": "Rush-hour ratio",
        "weekend_ratio": "Weekend ratio", "cancel_share": "Cancelled", "p90_delay": "90th pct delay"})
    summary["Biggest stations"] = summary["cluster"].astype(str).map(
        {k: ", ".join(v[:4]) for k, v in cl["largest_stations_per_cluster"].items()})
    st.dataframe(summary.drop(columns=["cluster", "served", "sbahn_share"]), hide_index=True, width="stretch",
                 column_config={"Late share": st.column_config.NumberColumn(format="percent"),
                                "Cancelled": st.column_config.NumberColumn(format="percent"),
                                "Rush-hour ratio": st.column_config.NumberColumn(format="%.2f"),
                                "Weekend ratio": st.column_config.NumberColumn(format="%.2f"),
                                "90th pct delay": st.column_config.NumberColumn(format="%.1f min")})
    sc = shares(d["station"]).dropna(subset=["cluster_name"])
    scatter = alt.Chart(sc).mark_point(filled=True, opacity=0.85, stroke="white", strokeWidth=0.8).encode(
        x=alt.X("late_share:Q", title="Late share", axis=alt.Axis(format="%", tickCount=8)),
        y=alt.Y("peak_ratio:Q", title="Rush-hour late share ÷ off-peak", scale=alt.Scale(zero=False)),
        color=alt.Color("cluster_name:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=CLUSTERS, range=[BLUE, AQUA, ORANGE])),
        shape=alt.Shape("cluster_name:N", legend=None, scale=alt.Scale(domain=CLUSTERS, range=["circle", "square", "triangle-up"])),
        size=alt.Size("planned:Q", legend=None, scale=alt.Scale(range=[30, 500])),
        tooltip=["station", "cluster_name", alt.Tooltip("late_share:Q", format=".1%"),
                 alt.Tooltip("cancel_share:Q", format=".1%"), alt.Tooltip("peak_ratio:Q", format=".2f")],
    ).properties(height=380)
    st.altair_chart(scatter, width="stretch")

# ---------------- Predict ----------------
with tab_predict:
    models = load_models()
    combos = d["predict_combos"]
    recent = d["recent_7d"].set_index(["kind", "key"]).late_share_7d
    st.subheader("How likely is a 6+ minute delay?")
    a, b, c, e = st.columns(4)
    station_list = sorted(combos.station.unique())
    station = a.selectbox("Station", station_list, index=station_list.index("München Marienplatz")
                          if "München Marienplatz" in station_list else 0)
    line_opts = combos[combos.station == station].sort_values("n", ascending=False).line.tolist()
    line = b.selectbox("Line", line_opts)
    day = c.selectbox("Day", DAYS, index=1)
    hour = e.slider("Departure hour", 0, 23, 8)

    combo = combos[(combos.station == station) & (combos.line == line)].iloc[0]
    dow = DAYS.index(day) + 1
    row = pd.DataFrame([{
        "station": station, "line": line, "train_category": combo.train_category, "hour": hour, "dow": dow,
        "is_weekend": dow >= 6, "is_terminus": bool(combo.is_terminus), "stop_index": combo.stop_index,
        "ride_stops": combo.ride_stops, "route_progress": combo.route_progress,
        "station_late_share_7d": recent.get(("station", station)), "line_late_share_7d": recent.get(("line", line)),
        "min_since_prev": combo.min_since_prev,
    }])
    plan = models["planning"]
    p_plan = plan["model"].predict_proba(encode(row, plan["features"], plan["categories"]))[0, 1]
    base = d["metrics"]["split"]["test_late_share"]

    left, right = st.columns(2)
    with left:
        st.markdown("##### Before the trip (timetable only)")
        st.metric("Chance of a 6+ min delay", fmt_p(p_plan), delta=f"{100 * (p_plan - base):+.0f} pts vs average stop",
                  delta_color="inverse")
        st.caption("Planning model: station, line, hour, weekday, position in the run and how late this station "
                   "and line ran over the last 7 days of data.")
    with right:
        st.markdown("##### Once the train is on its way")
        prev_delay = st.slider("Delay at the previous stop (min)", 0, 20, 3)
        live = models["live"]
        p_live = live["model"].predict_proba(encode(row.assign(prev_delay=prev_delay), live["features"], live["categories"]))[0, 1]
        st.metric("Chance of a 6+ min delay here", fmt_p(p_live))
        st.caption("Live model: everything above plus the delay at the previous stop.")

    sh = shares(d["station_hour"][d["station_hour"].station == station])
    hist = alt.Chart(sh).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
        x=alt.X("hour:O", title="Planned hour"), y=alt.Y("late_share:Q", title="Late share", axis=alt.Axis(format="%")),
        tooltip=["hour", alt.Tooltip("late_share:Q", format=".1%"), alt.Tooltip("served:Q", format=",")],
    ).properties(height=220, title=f"{station}: late share by hour, all lines, Sep–Nov")
    st.altair_chart(hist, width="stretch")
    st.caption("Route position is the typical one for this station and line (both directions averaged), "
               "so the prediction is a rough guide, not a timetable lookup.")

# ---------------- Model ----------------
with tab_model:
    met = d["metrics"]
    sp = met["split"]
    st.subheader("How well can a 6+ min delay be predicted?")
    st.markdown(
        f"Trained on **September–October** ({sp['train_rows']:,} stops, {sp['train_late_share']:.1%} late), "
        f"tested on **November** ({sp['test_rows']:,} stops, {sp['test_late_share']:.1%} late). "
        "The split is by time so the test month is genuinely unseen, like in real use."
    )
    res = pd.DataFrame(met["results"])[["model", "roc_auc", "pr_auc", "precision_top10pct", "brier"]]
    st.dataframe(res, hide_index=True, width="stretch", column_config={
        "model": "Model", "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
        "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
        "precision_top10pct": st.column_config.NumberColumn("Precision in riskiest 10 %", format="percent"),
        "brier": st.column_config.NumberColumn("Brier score", format="%.3f")})
    st.markdown(
        "- **Planning model** (gradient boosting, no live data): PR-AUC 0.40 vs 0.18 for guessing. Of the 10 % of stops it "
        "flags as riskiest, about half are really late — useful for planning, not for certainty.\n"
        "- **Live model** (adds the delay at the previous stop): PR-AUC 0.96. Most of that comes from one fact — "
        "delays are sticky. The simple rule *\"late here if 6+ min late at the previous stop\"* already gets most of it; "
        "the model adds well-ranked probabilities on top."
    )
    fig = ROOT / "reports/figures/pr_curves.png"
    if fig.exists():
        st.image(str(fig), caption="Precision–recall curves on November")
    imp = pd.Series(met["permutation_importance_pr_auc"]["planning"]).rename("drop in PR-AUC").reset_index()
    imp_chart = alt.Chart(imp).mark_bar(color=BLUE, cornerRadiusEnd=3, height=12).encode(
        y=alt.Y("index:N", sort="-x", title=None), x=alt.X("drop in PR-AUC:Q"),
        tooltip=["index", alt.Tooltip("drop in PR-AUC:Q", format=".3f")],
    ).properties(height=300, title="Planning model: permutation importance")
    st.altair_chart(imp_chart, width="stretch")

st.divider()
st.caption("Built by Paul Simion · code: github.com/paulsimion16/bahn-delays · "
           "Station locations: db-stations (Deutsche Bahn station data, CC BY 4.0).")
