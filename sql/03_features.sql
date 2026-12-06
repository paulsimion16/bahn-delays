-- Step 3: stops -> features (one row per served stop, i.e. not cancelled and with a delay).
-- Two kinds of features, kept apart because they answer different questions:
--   * planning features: known from the timetable + past days only (station, line, hour, day,
--     position in the route, how late this station/line ran over the previous 7 days)
--   * live features: known once the train has left its previous stop (delay there)
-- No feature may use information from the stop itself or from later in the same day.

DROP TABLE IF EXISTS features CASCADE;

CREATE TABLE features AS
WITH served AS (
    SELECT *
    FROM stops
    WHERE NOT is_cancelled
      AND delay_min IS NOT NULL
),

-- 7-day history per station / per line. RANGE (not ROWS) so a missing day doesn't stretch the window,
-- and the frame stops at "1 day preceding" so today's own delays never leak into today's features.
station_day AS (
    SELECT station, service_date::timestamp AS d, count(*) AS n, sum(is_late::int) AS late
    FROM served
    GROUP BY 1, 2
),
station_hist AS (
    SELECT
        station,
        d::date AS service_date,
        sum(late) OVER w::numeric / nullif(sum(n) OVER w, 0) AS station_late_share_7d
    FROM station_day
    WINDOW w AS (PARTITION BY station ORDER BY d RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING)
),
line_day AS (
    SELECT line, service_date::timestamp AS d, count(*) AS n, sum(is_late::int) AS late
    FROM served
    GROUP BY 1, 2
),
line_hist AS (
    SELECT
        line,
        d::date AS service_date,
        sum(late) OVER w::numeric / nullif(sum(n) OVER w, 0) AS line_late_share_7d
    FROM line_day
    WINDOW w AS (PARTITION BY line ORDER BY d RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING)
),

-- Position of the stop inside its run (over all planned stops of the run, cancelled ones included)
ride_shape AS (
    SELECT
        stop_id,
        stop_seq - min(stop_seq) OVER r + 1 AS stop_index,
        count(*) OVER r                     AS ride_stops
    FROM stops
    WINDOW r AS (PARTITION BY ride_id)
),

-- Delay at the previous served stop of the same run (live feature)
prev_stop AS (
    SELECT
        stop_id,
        lag(delay_min) OVER r                                                 AS prev_delay,
        extract(epoch FROM planned_time - lag(planned_time) OVER r)::int / 60 AS min_since_prev
    FROM served
    WINDOW r AS (PARTITION BY ride_id ORDER BY stop_seq)
)

SELECT
    s.stop_id,
    s.ride_id,
    s.planned_time,
    s.service_date,
    -- planning features
    s.station,
    s.line,
    s.train_category,
    s.hour,
    s.dow,
    s.dow >= 6                                 AS is_weekend,
    s.is_terminus,
    rs.stop_index,
    rs.ride_stops,
    round(rs.stop_index::numeric / rs.ride_stops, 3) AS route_progress,
    round(sh.station_late_share_7d, 4)         AS station_late_share_7d,
    round(lh.line_late_share_7d, 4)            AS line_late_share_7d,
    -- live features
    p.prev_delay,
    p.min_since_prev,
    -- targets
    s.delay_min,
    s.is_late
FROM served s
JOIN ride_shape rs USING (stop_id)
JOIN prev_stop p USING (stop_id)
LEFT JOIN station_hist sh ON sh.station = s.station AND sh.service_date = s.service_date
LEFT JOIN line_hist lh ON lh.line = s.line AND lh.service_date = s.service_date;

ALTER TABLE features ADD PRIMARY KEY (stop_id);
CREATE INDEX ON features (service_date);
ANALYZE features;
