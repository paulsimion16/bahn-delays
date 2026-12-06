-- Raw stops exactly as they come out of the monthly parquet files (no cleaning here).
-- Recreated by src/load_raw.py on every load.
DROP TABLE IF EXISTS raw_stops CASCADE;

CREATE TABLE raw_stops (
    station_name              text,
    xml_station_name          text,
    eva                       text,
    train_number              text,
    line_number               text,
    final_destination_station text,
    delay_in_min              integer,
    time                      timestamp,
    arrival_is_canceled       boolean,
    departure_is_canceled     boolean,
    train_type                text,
    is_additional_stop        boolean,
    is_replacement_train      boolean,
    replaced_train_type       text,
    replaced_train_number     text,
    has_plan_record           boolean,
    train_line_ride_id        text,
    train_line_station_num    integer,
    arrival_planned_time      timestamp,
    arrival_change_time       timestamp,
    departure_planned_time    timestamp,
    departure_change_time     timestamp,
    id                        text
);
