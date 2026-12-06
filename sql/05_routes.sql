-- Step 5: route patterns for the journey planner.
-- A "pattern" is one line running one exact sequence of stations (so each direction, and each short-turn
-- variant, is its own pattern). For every stop of a pattern we keep its typical position and minutes from
-- the start, which gives direction-aware model inputs, plus how often trains were late there by hour.

DROP TABLE IF EXISTS route_hist;
DROP TABLE IF EXISTS route_pattern_stops;
DROP TABLE IF EXISTS route_ride_stops;
DROP TABLE IF EXISTS route_patterns;

-- 1. One row per pattern that ran at least 30 times in the three months (covers ~99 % of runs)
CREATE TABLE route_patterns AS
WITH rides AS (
    SELECT
        ride_id,
        line,
        mode() WITHIN GROUP (ORDER BY train_category) AS train_category,
        mode() WITHIN GROUP (ORDER BY destination)    AS destination,
        string_agg(station, ' | ' ORDER BY stop_seq)  AS seq,
        count(*)                                      AS n_stops
    FROM stops
    GROUP BY ride_id, line
),
patterns AS (
    SELECT
        line,
        seq,
        n_stops,
        mode() WITHIN GROUP (ORDER BY train_category) AS train_category,
        mode() WITHIN GROUP (ORDER BY destination)    AS destination,
        count(*)                                      AS rides
    FROM rides
    GROUP BY line, seq, n_stops
    HAVING count(*) >= 30
)
SELECT row_number() OVER (ORDER BY line, rides DESC, seq) AS pattern_id, *
FROM patterns;

-- 2. Every stop of every run that follows one of those patterns, with its position in the run
CREATE TABLE route_ride_stops AS
WITH ride_seq AS (
    SELECT ride_id, line, string_agg(station, ' | ' ORDER BY stop_seq) AS seq
    FROM stops
    GROUP BY ride_id, line
)
SELECT
    p.pattern_id,
    s.ride_id,
    s.station,
    s.hour,
    s.dow,
    s.is_terminus,
    s.is_cancelled,
    s.delay_min,
    s.is_late,
    row_number() OVER r                                                            AS position,
    s.stop_seq - min(s.stop_seq) OVER w + 1                                        AS stop_index,
    extract(epoch FROM s.planned_time - min(s.planned_time) OVER w) / 60           AS offset_min,
    extract(epoch FROM s.planned_time - lag(s.planned_time) OVER r) / 60           AS min_since_prev
FROM stops s
JOIN ride_seq rs USING (ride_id, line)
JOIN route_patterns p USING (line, seq)
WINDOW r AS (PARTITION BY s.ride_id ORDER BY s.stop_seq),
       w AS (PARTITION BY s.ride_id);

-- 3. Typical shape of each pattern (medians over all its runs)
CREATE TABLE route_pattern_stops AS
SELECT
    pattern_id,
    position,
    min(station)                                                            AS station,
    percentile_disc(0.5) WITHIN GROUP (ORDER BY stop_index)                 AS stop_index,
    round(percentile_cont(0.5) WITHIN GROUP (ORDER BY offset_min))::int     AS offset_min,
    round(percentile_cont(0.5) WITHIN GROUP (ORDER BY min_since_prev))::int AS min_since_prev,
    avg(is_terminus::int) > 0.5                                             AS is_terminus
FROM route_ride_stops
GROUP BY pattern_id, position;

-- 4. History per pattern stop, planned hour and weekday/weekend
CREATE TABLE route_hist AS
SELECT
    pattern_id,
    position,
    hour,
    dow >= 6                               AS is_weekend,
    count(*)                               AS planned,
    count(*) FILTER (WHERE is_cancelled)   AS cancelled,
    count(delay_min)                       AS served,
    count(*) FILTER (WHERE is_late)        AS late
FROM route_ride_stops
GROUP BY 1, 2, 3, 4;

DROP TABLE route_ride_stops;
ANALYZE route_patterns;
ANALYZE route_pattern_stops;
