-- Step 4: small aggregate tables ("marts") for the notebook and the dashboard.
-- Convention: planned = all planned stops, served = not cancelled, late = served and delay >= 6 min.
-- Shares are computed later from the counts, so marts can be re-aggregated without averaging averages.

DROP TABLE IF EXISTS mart_daily;
CREATE TABLE mart_daily AS
SELECT
    service_date,
    train_category,
    count(*)                               AS planned,
    count(*) FILTER (WHERE is_cancelled)   AS cancelled,
    count(delay_min)                       AS served,
    count(*) FILTER (WHERE is_late)        AS late,
    sum(delay_min)                         AS delay_sum
FROM stops
GROUP BY 1, 2;

DROP TABLE IF EXISTS mart_hour_dow;
CREATE TABLE mart_hour_dow AS
SELECT
    hour,
    dow,
    train_category,
    count(*)                               AS planned,
    count(*) FILTER (WHERE is_cancelled)   AS cancelled,
    count(delay_min)                       AS served,
    count(*) FILTER (WHERE is_late)        AS late,
    sum(delay_min)                         AS delay_sum
FROM stops
GROUP BY 1, 2, 3;

DROP TABLE IF EXISTS mart_station;
CREATE TABLE mart_station AS
SELECT
    station,
    min(eva)                                                              AS eva,
    count(*)                                                              AS planned,
    count(*) FILTER (WHERE is_cancelled)                                  AS cancelled,
    count(delay_min)                                                      AS served,
    count(*) FILTER (WHERE is_late)                                       AS late,
    round(avg(delay_min), 2)                                              AS avg_delay,
    percentile_cont(0.9) WITHIN GROUP (ORDER BY delay_min)                AS p90_delay,
    count(*) FILTER (WHERE train_category = 'S-Bahn')                     AS planned_sbahn,
    count(DISTINCT line)                                                  AS n_lines
FROM stops
GROUP BY 1;

DROP TABLE IF EXISTS mart_line;
CREATE TABLE mart_line AS
SELECT
    line,
    train_category,
    count(*)                                                              AS planned,
    count(*) FILTER (WHERE is_cancelled)                                  AS cancelled,
    count(delay_min)                                                      AS served,
    count(*) FILTER (WHERE is_late)                                       AS late,
    round(avg(delay_min), 2)                                              AS avg_delay,
    percentile_cont(0.9) WITHIN GROUP (ORDER BY delay_min)                AS p90_delay,
    count(DISTINCT station)                                               AS n_stations
FROM stops
GROUP BY 1, 2;

DROP TABLE IF EXISTS mart_station_hour;
CREATE TABLE mart_station_hour AS
SELECT
    station,
    hour,
    count(*)                               AS planned,
    count(*) FILTER (WHERE is_cancelled)   AS cancelled,
    count(delay_min)                       AS served,
    count(*) FILTER (WHERE is_late)        AS late
FROM stops
GROUP BY 1, 2;

-- How delay builds up along a run: average delay by position in the run (S-Bahn only, served stops)
DROP TABLE IF EXISTS mart_route_profile;
CREATE TABLE mart_route_profile AS
SELECT
    s.line,
    f.stop_index,
    count(*)                       AS served,
    round(avg(f.delay_min), 2)     AS avg_delay,
    round(avg(f.is_late::int), 4)  AS late_share
FROM features f
JOIN stops s USING (stop_id)
WHERE f.train_category = 'S-Bahn'
GROUP BY 1, 2;
