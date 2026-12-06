-- Sanity checks on raw_stops (Sep–Nov 2026, Munich area). Results noted under each query.
-- Run them one by one (e.g. in VS Code SQLTools) after src/load_raw.py.

-- 1. How many stops have no delay value?
SELECT
    count(*) AS total_rows,
    count(delay_in_min) AS rows_with_delay,
    count(*) - count(delay_in_min) AS null_delays,
    round(100.0 * (count(*) - count(delay_in_min)) / count(*), 2) AS pct_null
FROM raw_stops;
--result: 2,778,910 rows, 2,190 without a delay (0.08 %)

-- 2. Rows per day: any missing or tiny days?
SELECT
    time::date AS day,
    to_char(time, 'Dy') AS weekday,
    count(*) AS stops
FROM raw_stops
GROUP BY day, weekday
ORDER BY stops;

-- 2b. How many distinct days are in the data? (expect 91 for Sep–Nov)
SELECT count(DISTINCT time::date) AS days
FROM raw_stops;
--result: all 91 days are there

-- 2c. Days with unusually few stops (< 80% of the average day)
WITH daily AS (
    SELECT
    time::date AS day,
    to_char(time, 'Dy') AS weekday,
    count(*) AS stops
FROM raw_stops
GROUP BY day, weekday
)
SELECT
    day,
    stops,
    weekday,
    round(100.0 * stops / (SELECT avg(stops) FROM daily), 1) AS pct_of_avg
FROM daily
WHERE stops < 0.8 * (SELECT avg(stops) FROM daily)
ORDER BY day;
--result (September only): 9th–13th September under average stops, so likely a disruption in that period
--result (Sep–Nov): 12–13 Sep and 17–18 Oct (two weekends at 62–75 % of a normal day), Sun 1 Nov
-- (All Saints, public holiday in Bavaria) and Thu 5 Nov (80 %). Weekend dips look like planned closures,
-- not missing data: every day is present.

-- 3. Cancellation rate: what % of rows are cancelled?
SELECT
    count(*) FILTER (WHERE arrival_is_canceled OR departure_is_canceled) AS cancelled,
    round(100.0 * count(*) FILTER (WHERE arrival_is_canceled OR departure_is_canceled) / count(*), 2) AS pct_cancelled
FROM raw_stops;
--result: 142,965 rows (5.14 %) have the arrival or the departure cancelled

-- 4. Delay range: min, max, average, 99th percentile
SELECT
    min(delay_in_min),
    max(delay_in_min),
    round(avg(delay_in_min), 2) AS avg,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY delay_in_min) AS median,
    percentile_cont(0.99) WITHIN GROUP (ORDER BY delay_in_min) AS p99
FROM raw_stops;
--result: -100 to 406 min, avg 3.67, median 2, p99 28.
-- 9,619 rows are negative (mostly -1 to -3 = slightly early). Extremes need handling in cleaning.

-- 5. Rows per train type
SELECT train_type, count(*)
FROM raw_stops
GROUP BY train_type
ORDER BY count(*) DESC;
--result: S-Bahn 2.46M (88 %), then BRB, RB, ARV, ICE, RE. 13,750 'Bus' rows = rail replacement buses.

-- 6. Is id unique?
SELECT count(*) AS rows, count(DISTINCT id) AS distinct_ids
FROM raw_stops;
--result: yes, 2,778,910 = 2,778,910.
-- Note: train_line_ride_id is NOT one ride. It repeats every day for the same timetable trip
-- (15k ids vs 238k real runs). id = <ride id>-<start yymmddHHMM>-<stop number>, so one physical
-- run is regexp_replace(id, '-[0-9]+$', ''). Window functions must partition by that.

-- 7. Are the NULL delays the cancelled stops?
SELECT
    count(*) AS null_delay_rows,
    count(*) FILTER (WHERE arrival_is_canceled OR departure_is_canceled) AS of_which_cancelled,
    count(*) FILTER (WHERE arrival_planned_time IS NULL AND departure_planned_time IS NULL) AS of_which_no_planned_time
FROM raw_stops
WHERE delay_in_min IS NULL;
--result: no. The 2,250 NULL delays are rows with no planned time at all (only 32 are cancelled).
-- The other way round matters more: cancelled stops still carry a delay value (avg 4.1 min),
-- so cleaning has to drop cancelled stops from every delay statistic.
