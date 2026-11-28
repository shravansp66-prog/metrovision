"""PostgreSQL storage backend for a hosted/shared deployment."""

import os
from contextlib import contextmanager
from datetime import datetime

import psycopg
from psycopg.rows import dict_row

from UTILS.train_storage import COACH_NUMBERS, DEFAULT_SETTINGS, DEFAULT_STATION


DATABASE_URL = os.environ["DATABASE_URL"]


@contextmanager
def _connect():
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as connection:
        yield connection


def initialize_database():
    with _connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS train_settings (
                train_id TEXT PRIMARY KEY,
                direction TEXT NOT NULL,
                coach_capacity INTEGER NOT NULL CHECK (coach_capacity > 0),
                low_threshold DOUBLE PRECISION NOT NULL,
                medium_threshold DOUBLE PRECISION NOT NULL,
                threshold_basis TEXT NOT NULL DEFAULT 'count',
                updated_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS coach_results (
                train_id TEXT NOT NULL,
                station_name TEXT NOT NULL,
                direction TEXT NOT NULL,
                coach_number INTEGER NOT NULL CHECK (coach_number BETWEEN 1 AND 6),
                average_passenger_count DOUBLE PRECISION NOT NULL CHECK (average_passenger_count >= 0),
                peak_passenger_count DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (peak_passenger_count >= 0),
                occupancy_percentage DOUBLE PRECISION NOT NULL CHECK (occupancy_percentage >= 0),
                crowd_level TEXT NOT NULL CHECK (crowd_level IN ('LOW', 'MEDIUM', 'HIGH')),
                coach_capacity INTEGER NOT NULL CHECK (coach_capacity > 0),
                frames_processed INTEGER NOT NULL CHECK (frames_processed > 0),
                analyzed_at TEXT NOT NULL,
                PRIMARY KEY (train_id, station_name, coach_number)
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analysis_history (
                train_id TEXT NOT NULL,
                station_name TEXT NOT NULL,
                direction TEXT NOT NULL,
                coach_number INTEGER NOT NULL CHECK (coach_number BETWEEN 1 AND 6),
                average_passenger_count DOUBLE PRECISION NOT NULL CHECK (average_passenger_count >= 0),
                peak_passenger_count DOUBLE PRECISION NOT NULL CHECK (peak_passenger_count >= 0),
                occupancy_percentage DOUBLE PRECISION NOT NULL CHECK (occupancy_percentage >= 0),
                crowd_level TEXT NOT NULL CHECK (crowd_level IN ('LOW', 'MEDIUM', 'HIGH')),
                coach_capacity INTEGER NOT NULL CHECK (coach_capacity > 0),
                frames_processed INTEGER NOT NULL CHECK (frames_processed > 0),
                analyzed_at TEXT NOT NULL,
                PRIMARY KEY (train_id, station_name, analyzed_at, coach_number)
            )"""
        )
        connection.execute(
            """INSERT INTO analysis_history
                (train_id, station_name, direction, coach_number, average_passenger_count,
                 peak_passenger_count, occupancy_percentage, crowd_level, coach_capacity,
                 frames_processed, analyzed_at)
               SELECT train_id, station_name, direction, coach_number,
                      average_passenger_count, peak_passenger_count, occupancy_percentage,
                      crowd_level, coach_capacity, frames_processed, analyzed_at
               FROM coach_results
               ON CONFLICT DO NOTHING"""
        )


def get_train_settings(train_id, direction):
    initialize_database()
    with _connect() as connection:
        row = connection.execute(
            "SELECT coach_capacity, low_threshold, medium_threshold FROM train_settings "
            "WHERE train_id = %s AND direction = %s",
            (train_id, direction),
        ).fetchone()
    if row is None:
        return dict(DEFAULT_SETTINGS)
    return {
        "capacity": row["coach_capacity"],
        "low_threshold": row["low_threshold"],
        "medium_threshold": row["medium_threshold"],
    }


def save_train_settings(train_id, direction, capacity, low_threshold, medium_threshold):
    if capacity <= 0:
        raise ValueError("Coach capacity must be greater than zero.")
    if not 0 <= low_threshold < medium_threshold <= 1000:
        raise ValueError("Passenger thresholds must satisfy 0 <= LOW < MEDIUM <= 1000.")
    initialize_database()
    updated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect() as connection:
        connection.execute(
            """INSERT INTO train_settings
                (train_id, direction, coach_capacity, low_threshold, medium_threshold,
                 threshold_basis, updated_at)
               VALUES (%s, %s, %s, %s, %s, 'count', %s)
               ON CONFLICT (train_id) DO UPDATE SET direction = EXCLUDED.direction,
                 coach_capacity = EXCLUDED.coach_capacity,
                 low_threshold = EXCLUDED.low_threshold,
                 medium_threshold = EXCLUDED.medium_threshold,
                 threshold_basis = EXCLUDED.threshold_basis,
                 updated_at = EXCLUDED.updated_at""",
            (train_id, direction, capacity, low_threshold, medium_threshold, updated_at),
        )
        connection.execute(
            """UPDATE coach_results SET crowd_level = CASE
                 WHEN average_passenger_count <= %s THEN 'LOW'
                 WHEN average_passenger_count <= %s THEN 'MEDIUM' ELSE 'HIGH' END
               WHERE train_id = %s""",
            (low_threshold, medium_threshold, train_id),
        )


def save_train_results(
    train_id, direction, capacity, low_threshold, medium_threshold, coach_results,
    station_name=DEFAULT_STATION,
):
    station_name = str(station_name).strip()
    if not station_name:
        raise ValueError("Station name cannot be empty.")
    if capacity <= 0:
        raise ValueError("Coach capacity must be greater than zero.")
    if not 0 <= low_threshold < medium_threshold <= 1000:
        raise ValueError("Passenger thresholds must satisfy 0 <= LOW < MEDIUM <= 1000.")
    coach_numbers = sorted(row["coach_number"] for row in coach_results)
    if not coach_numbers or coach_numbers != list(range(1, len(coach_numbers) + 1)):
        raise ValueError("Results must include a contiguous set of coaches starting at Coach 1.")

    initialize_database()
    analyzed_at = datetime.now().astimezone().isoformat(timespec="microseconds")
    with _connect() as connection:
        connection.execute(
            """INSERT INTO train_settings
                (train_id, direction, coach_capacity, low_threshold, medium_threshold,
                 threshold_basis, updated_at)
               VALUES (%s, %s, %s, %s, %s, 'count', %s)
               ON CONFLICT (train_id) DO UPDATE SET direction = EXCLUDED.direction,
                 coach_capacity = EXCLUDED.coach_capacity,
                 low_threshold = EXCLUDED.low_threshold,
                 medium_threshold = EXCLUDED.medium_threshold,
                 threshold_basis = EXCLUDED.threshold_basis,
                 updated_at = EXCLUDED.updated_at""",
            (train_id, direction, capacity, low_threshold, medium_threshold, analyzed_at),
        )
        connection.execute(
            "DELETE FROM coach_results WHERE train_id = %s AND station_name = %s",
            (train_id, station_name),
        )
        for row in coach_results:
            values = (
                train_id, station_name, direction, row["coach_number"],
                row["average_passenger_count"],
                row.get("peak_passenger_count", row["average_passenger_count"]),
                row["occupancy_percentage"], row["crowd_level"], capacity,
                row["frames_processed"], analyzed_at,
            )
            columns = """(train_id, station_name, direction, coach_number,
                average_passenger_count, peak_passenger_count, occupancy_percentage,
                crowd_level, coach_capacity, frames_processed, analyzed_at)"""
            placeholders = "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            connection.execute(
                f"INSERT INTO coach_results {columns} VALUES {placeholders}", values
            )
            connection.execute(
                f"INSERT INTO analysis_history {columns} VALUES {placeholders}", values
            )
    return analyzed_at


def get_latest_train_results(train_id, station_name=None):
    initialize_database()
    query = """SELECT train_id, direction, coach_number, average_passenger_count,
        peak_passenger_count, occupancy_percentage, crowd_level, coach_capacity,
        frames_processed, analyzed_at, station_name FROM coach_results WHERE train_id = %s"""
    params = [train_id]
    if station_name is not None:
        query += " AND station_name = %s"
        params.append(station_name)
    query += " ORDER BY coach_number"
    with _connect() as connection:
        return list(connection.execute(query, params).fetchall())


def get_analysis_history(train_id, limit=100):
    initialize_database()
    with _connect() as connection:
        rows = connection.execute(
            """SELECT station_name, direction, coach_number, average_passenger_count,
                peak_passenger_count, occupancy_percentage, crowd_level, frames_processed,
                analyzed_at FROM analysis_history WHERE train_id = %s
                ORDER BY analyzed_at DESC, station_name, coach_number LIMIT %s""",
            (train_id, int(limit)),
        ).fetchall()
    return list(rows)


def get_train_stations(train_id):
    initialize_database()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT station_name FROM coach_results WHERE train_id = %s ORDER BY station_name",
            (train_id,),
        ).fetchall()
    return [row["station_name"] for row in rows]
