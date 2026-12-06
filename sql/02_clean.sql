-- Step 2: raw_stops -> stops (one row per planned train stop, cleaned).
-- Rules (reasons in README "Design decisions"):
--   * keep only planned stops of trains: drop replacement buses, unplanned/extra stops, rows without a planned time
--   * one "event" per stop: the departure, or the arrival if the train ends here. delay and cancellation refer to it
--   * ride_id = one physical run of a train (train_line_ride_id repeats every day, see sanity check #6)
--   * delay_min: NULL when cancelled or implausible (> 300 min), early trains count as 0 (DB counts them as on time)
--   * is_late = delay_min >= 6 (DB's own punctuality threshold: < 6 min counts as on time)

DROP TABLE IF EXISTS stops CASCADE;

CREATE TABLE stops AS
WITH base AS (
    SELECT
        id                                                     AS stop_id,
        regexp_replace(id, '-[0-9]+$', '')                     AS ride_id,
        train_line_station_num                                 AS stop_seq,
        station_name                                           AS station,
        eva,
        train_type,
        CASE
            WHEN train_type = 'S' THEN 'S-Bahn'
            WHEN train_type IN ('ICE', 'IC', 'EC', 'ECE', 'RJ', 'RJX', 'NJ', 'EN', 'TGV', 'WB', 'UEX', 'FLX', 'D')
                THEN 'Long-distance'
            ELSE 'Regional'
        END                                                    AS train_category,
        coalesce(line_number, train_type)                      AS line,
        train_number,
        final_destination_station                              AS destination,
        coalesce(departure_planned_time, arrival_planned_time) AS planned_time,
        departure_planned_time IS NULL                         AS is_terminus,
        CASE
            WHEN departure_planned_time IS NOT NULL THEN departure_is_canceled
            ELSE arrival_is_canceled
        END                                                    AS is_cancelled,
        delay_in_min                                           AS delay_raw
    FROM raw_stops
    WHERE has_plan_record
      AND NOT is_additional_stop
      AND train_type IS NOT NULL
      AND train_type <> 'Bus'
      AND coalesce(departure_planned_time, arrival_planned_time) IS NOT NULL
),
cleaned AS (
    SELECT
        *,
        CASE
            WHEN is_cancelled OR delay_raw IS NULL OR delay_raw > 300 THEN NULL
            ELSE greatest(delay_raw, 0)
        END                                    AS delay_min,
        planned_time::date                     AS service_date,
        extract(hour FROM planned_time)::int   AS hour,
        extract(isodow FROM planned_time)::int AS dow
    FROM base
)
SELECT *, delay_min >= 6 AS is_late
FROM cleaned;

ALTER TABLE stops ADD PRIMARY KEY (stop_id);
CREATE INDEX ON stops (ride_id, stop_seq);
CREATE INDEX ON stops (station);
CREATE INDEX ON stops (service_date);
ANALYZE stops;
