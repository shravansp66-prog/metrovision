from contextlib import contextmanager
import sqlite3
from datetime import datetime
from pathlib import Path


DATABASE_PATH = Path(__file__).resolve().parents[1] / "RESULTS" / "metro_crowd.sqlite3"
COACH_NUMBERS = tuple(range(1, 7))
DEFAULT_STATION = "Station 1"
DEFAULT_SETTINGS = {
    "capacity": 200,
    "low_threshold": 20,
    "medium_threshold": 30,
}


@contextmanager
def _connect(database_path=DATABASE_PATH):
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(database_path), timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(database_path=DATABASE_PATH):
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS train_settings (
                train_id TEXT PRIMARY KEY,
                direction TEXT NOT NULL,
                coach_capacity INTEGER NOT NULL CHECK (coach_capacity > 0),
                low_threshold REAL NOT NULL,
                medium_threshold REAL NOT NULL,
                threshold_basis TEXT NOT NULL DEFAULT 'count',
                updated_at TEXT NOT NULL
            )
            """
        )
        result_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(coach_results)")
        }
        if result_columns and "station_name" not in result_columns:
            connection.execute("ALTER TABLE coach_results RENAME TO coach_results_legacy")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS coach_results (
                train_id TEXT NOT NULL,
                station_name TEXT NOT NULL,
                direction TEXT NOT NULL,
                coach_number INTEGER NOT NULL CHECK (coach_number BETWEEN 1 AND 6),
                average_passenger_count REAL NOT NULL CHECK (average_passenger_count >= 0),
                peak_passenger_count REAL NOT NULL DEFAULT 0 CHECK (peak_passenger_count >= 0),
                occupancy_percentage REAL NOT NULL CHECK (occupancy_percentage >= 0),
                crowd_level TEXT NOT NULL CHECK (crowd_level IN ('LOW', 'MEDIUM', 'HIGH')),
                coach_capacity INTEGER NOT NULL CHECK (coach_capacity > 0),
                frames_processed INTEGER NOT NULL CHECK (frames_processed > 0),
                analyzed_at TEXT NOT NULL,
                PRIMARY KEY (train_id, station_name, coach_number)
            )
            """
        )
        if result_columns and "station_name" not in result_columns:
            legacy_columns = {row["name"] for row in connection.execute("PRAGMA table_info(coach_results_legacy)")}
            frames_expr = "frames_processed" if "frames_processed" in legacy_columns else "1"
            connection.execute(
                f"""INSERT INTO coach_results
                    (train_id, station_name, direction, coach_number, average_passenger_count,
                     occupancy_percentage, crowd_level, coach_capacity, frames_processed, analyzed_at)
                    SELECT train_id, ?, direction, coach_number, average_passenger_count,
                           occupancy_percentage, crowd_level, coach_capacity, {frames_expr}, analyzed_at
                    FROM coach_results_legacy""",
                ("Station not recorded",),
            )
            connection.execute("DROP TABLE coach_results_legacy")
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(coach_results)")
        }
        if "frames_processed" not in columns:
            connection.execute(
                "ALTER TABLE coach_results ADD COLUMN "
                "frames_processed INTEGER NOT NULL DEFAULT 1 CHECK (frames_processed > 0)"
            )
        if "peak_passenger_count" not in columns:
            connection.execute(
                "ALTER TABLE coach_results ADD COLUMN peak_passenger_count "
                "REAL NOT NULL DEFAULT 0 CHECK (peak_passenger_count >= 0)"
            )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analysis_history (
                train_id TEXT NOT NULL,
                station_name TEXT NOT NULL,
                direction TEXT NOT NULL,
                coach_number INTEGER NOT NULL CHECK (coach_number BETWEEN 1 AND 6),
                average_passenger_count REAL NOT NULL CHECK (average_passenger_count >= 0),
                peak_passenger_count REAL NOT NULL CHECK (peak_passenger_count >= 0),
                occupancy_percentage REAL NOT NULL CHECK (occupancy_percentage >= 0),
                crowd_level TEXT NOT NULL CHECK (crowd_level IN ('LOW', 'MEDIUM', 'HIGH')),
                coach_capacity INTEGER NOT NULL CHECK (coach_capacity > 0),
                frames_processed INTEGER NOT NULL CHECK (frames_processed > 0),
                analyzed_at TEXT NOT NULL,
                PRIMARY KEY (train_id, station_name, analyzed_at, coach_number)
            )"""
        )
        connection.execute(
            """INSERT OR IGNORE INTO analysis_history
                (train_id, station_name, direction, coach_number, average_passenger_count,
                 peak_passenger_count, occupancy_percentage, crowd_level, coach_capacity,
                 frames_processed, analyzed_at)
               SELECT train_id, station_name, direction, coach_number,
                      average_passenger_count, peak_passenger_count, occupancy_percentage,
                      crowd_level, coach_capacity, frames_processed, analyzed_at
               FROM coach_results"""
        )
        setting_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(train_settings)")
        }
        if "threshold_basis" not in setting_columns:
            connection.execute(
                "ALTER TABLE train_settings ADD COLUMN "
                "threshold_basis TEXT NOT NULL DEFAULT 'occupancy'"
            )

        legacy_settings = connection.execute(
            "SELECT train_id FROM train_settings WHERE threshold_basis = 'occupancy'"
        ).fetchall()
        if legacy_settings:
            # Earlier versions stored thresholds as occupancy percentages.
            connection.execute(
                """
                UPDATE train_settings
                SET low_threshold = ?, medium_threshold = ?, threshold_basis = 'count'
                WHERE threshold_basis = 'occupancy'
                """,
                (DEFAULT_SETTINGS["low_threshold"], DEFAULT_SETTINGS["medium_threshold"]),
            )
            for row in legacy_settings:
                connection.execute(
                    """
                    UPDATE coach_results
                    SET crowd_level = CASE
                        WHEN average_passenger_count <= ? THEN 'LOW'
                        WHEN average_passenger_count <= ? THEN 'MEDIUM'
                        ELSE 'HIGH'
                    END
                    WHERE train_id = ?
                    """,
                    (
                        DEFAULT_SETTINGS["low_threshold"],
                        DEFAULT_SETTINGS["medium_threshold"],
                        row["train_id"],
                    ),
                )


def get_train_settings(train_id, direction, database_path=DATABASE_PATH):
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT coach_capacity, low_threshold, medium_threshold "
            "FROM train_settings WHERE train_id = ? AND direction = ?",
            (train_id, direction),
        ).fetchone()

    if row is None:
        return dict(DEFAULT_SETTINGS)
    return {
        "capacity": row["coach_capacity"],
        "low_threshold": row["low_threshold"],
        "medium_threshold": row["medium_threshold"],
    }


def save_train_settings(
    train_id,
    direction,
    capacity,
    low_threshold,
    medium_threshold,
    database_path=DATABASE_PATH,
):
    if capacity <= 0:
        raise ValueError("Coach capacity must be greater than zero.")
    if not 0 <= low_threshold < medium_threshold <= 1000:
        raise ValueError("Passenger thresholds must satisfy 0 <= LOW < MEDIUM <= 1000.")

    initialize_database(database_path)
    updated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO train_settings
                (train_id, direction, coach_capacity, low_threshold, medium_threshold,
                 threshold_basis, updated_at)
            VALUES (?, ?, ?, ?, ?, 'count', ?)
            ON CONFLICT(train_id) DO UPDATE SET
                direction = excluded.direction,
                coach_capacity = excluded.coach_capacity,
                low_threshold = excluded.low_threshold,
                medium_threshold = excluded.medium_threshold,
                threshold_basis = excluded.threshold_basis,
                updated_at = excluded.updated_at
            """,
            (
                train_id, direction, capacity, low_threshold, medium_threshold, updated_at
            ),
        )
        connection.execute(
            """
            UPDATE coach_results
            SET crowd_level = CASE
                WHEN average_passenger_count <= ? THEN 'LOW'
                WHEN average_passenger_count <= ? THEN 'MEDIUM'
                ELSE 'HIGH'
            END
            WHERE train_id = ?
            """,
            (low_threshold, medium_threshold, train_id),
        )


def save_train_results(
    train_id,
    direction,
    capacity,
    low_threshold,
    medium_threshold,
    coach_results,
    database_path=DATABASE_PATH,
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
        raise ValueError(
            "Results must include a contiguous set of coaches starting at Coach 1."
        )

    initialize_database(database_path)
    analyzed_at = datetime.now().astimezone().isoformat(timespec="microseconds")
    with _connect(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "DELETE FROM coach_results WHERE train_id = ? AND station_name = ?",
            (train_id, station_name),
        )
        connection.execute(
            """
            INSERT INTO train_settings
                (train_id, direction, coach_capacity, low_threshold, medium_threshold,
                 threshold_basis, updated_at)
            VALUES (?, ?, ?, ?, ?, 'count', ?)
            ON CONFLICT(train_id) DO UPDATE SET
                direction = excluded.direction,
                coach_capacity = excluded.coach_capacity,
                low_threshold = excluded.low_threshold,
                medium_threshold = excluded.medium_threshold,
                threshold_basis = excluded.threshold_basis,
                updated_at = excluded.updated_at
            """,
            (
                train_id, direction, capacity, low_threshold, medium_threshold, analyzed_at
            ),
        )
        connection.executemany(
            """
            INSERT INTO coach_results
                (train_id, station_name, direction, coach_number, average_passenger_count,
                 peak_passenger_count,
                 occupancy_percentage, crowd_level, coach_capacity, frames_processed, analyzed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(train_id, station_name, coach_number) DO UPDATE SET
                direction = excluded.direction,
                average_passenger_count = excluded.average_passenger_count,
                peak_passenger_count = excluded.peak_passenger_count,
                occupancy_percentage = excluded.occupancy_percentage,
                crowd_level = excluded.crowd_level,
                coach_capacity = excluded.coach_capacity,
                frames_processed = excluded.frames_processed,
                analyzed_at = excluded.analyzed_at
            """,
            [
                (
                    train_id,
                    station_name,
                    direction,
                    row["coach_number"],
                    row["average_passenger_count"],
                    row.get("peak_passenger_count", row["average_passenger_count"]),
                    row["occupancy_percentage"],
                    row["crowd_level"],
                    capacity,
                    row["frames_processed"],
                    analyzed_at,
                )
                for row in coach_results
            ],
        )
        connection.executemany(
            """INSERT INTO analysis_history
                (train_id, station_name, direction, coach_number, average_passenger_count,
                 peak_passenger_count, occupancy_percentage, crowd_level, coach_capacity,
                 frames_processed, analyzed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (train_id, station_name, direction, row["coach_number"],
                 row["average_passenger_count"],
                 row.get("peak_passenger_count", row["average_passenger_count"]),
                 row["occupancy_percentage"], row["crowd_level"], capacity,
                 row["frames_processed"], analyzed_at)
                for row in coach_results
            ],
        )
    return analyzed_at


def get_latest_train_results(train_id, database_path=DATABASE_PATH, station_name=None):
    initialize_database(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT train_id, direction, coach_number, average_passenger_count,
                   peak_passenger_count, occupancy_percentage, crowd_level, coach_capacity,
                   frames_processed, analyzed_at, station_name
            FROM coach_results
            WHERE train_id = ? AND (? IS NULL OR station_name = ?)
            ORDER BY coach_number
            """,
            (train_id, station_name, station_name),
        ).fetchall()
    return [dict(row) for row in rows]


def get_analysis_history(train_id, database_path=DATABASE_PATH, limit=100):
    initialize_database(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            """SELECT station_name, direction, coach_number, average_passenger_count,
                      peak_passenger_count, occupancy_percentage, crowd_level,
                      frames_processed, analyzed_at
               FROM analysis_history WHERE train_id = ?
               ORDER BY analyzed_at DESC, station_name, coach_number LIMIT ?""",
            (train_id, int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def get_train_stations(train_id, database_path=DATABASE_PATH):
    initialize_database(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT DISTINCT station_name FROM coach_results WHERE train_id = ? ORDER BY station_name",
            (train_id,),
        ).fetchall()
    return [row["station_name"] for row in rows]
