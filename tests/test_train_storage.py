import sqlite3
import tempfile
import unittest
from pathlib import Path

from DETECTION.crowd_detector import CrowdDetector
from UTILS.train_storage import (
    COACH_NUMBERS,
    get_latest_train_results,
    get_train_settings,
    initialize_database,
    save_train_results,
    save_train_settings,
)


class TrainStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test.sqlite3"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _coach_results(self, passenger_count, coach_numbers=COACH_NUMBERS):
        return [
            {
                "coach_number": coach_number,
                "average_passenger_count": float(passenger_count),
                "occupancy_percentage": float(passenger_count) / 200 * 100,
                "crowd_level": "LOW",
                "frames_processed": 10,
            }
            for coach_number in coach_numbers
        ]

    def test_saves_and_retrieves_independent_train_results(self):
        save_train_results(
            "TRAIN_1", "Towards Madavara", 200, 50, 80,
            self._coach_results(40), self.database_path,
        )
        save_train_results(
            "TRAIN_1", "Towards Madavara", 200, 50, 80,
            self._coach_results(60), self.database_path,
        )
        save_train_results(
            "TRAIN_2", "Towards Silk Institute", 200, 50, 80,
            self._coach_results(100), self.database_path,
        )

        train_one = get_latest_train_results("TRAIN_1", self.database_path)
        train_two = get_latest_train_results("TRAIN_2", self.database_path)

        self.assertEqual(len(train_one), 6)
        self.assertEqual(len(train_two), 6)
        self.assertEqual(train_one[0]["average_passenger_count"], 60)
        self.assertEqual(train_two[0]["average_passenger_count"], 100)
        self.assertEqual(train_one[0]["direction"], "Towards Madavara")
        self.assertEqual(train_one[0]["frames_processed"], 10)

    def test_rejects_noncontiguous_results_without_replacing_saved_results(self):
        save_train_results(
            "TRAIN_1", "Towards Madavara", 200, 50, 80,
            self._coach_results(40), self.database_path,
        )

        with self.assertRaises(ValueError):
            save_train_results(
                "TRAIN_1", "Towards Madavara", 200, 50, 80,
                self._coach_results(90, (1, 3)), self.database_path,
            )

        rows = get_latest_train_results("TRAIN_1", self.database_path)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["average_passenger_count"], 40)

    def test_partial_run_replaces_old_results_for_the_train(self):
        save_train_results(
            "TRAIN_1", "Towards Madavara", 200, 50, 80,
            self._coach_results(40), self.database_path,
        )
        save_train_results(
            "TRAIN_1", "Towards Madavara", 200, 50, 80,
            self._coach_results(75, (1, 2, 3)), self.database_path,
        )

        rows = get_latest_train_results("TRAIN_1", self.database_path)
        self.assertEqual([row["coach_number"] for row in rows], [1, 2, 3])
        self.assertTrue(all(row["average_passenger_count"] == 75 for row in rows))

    def test_saves_train_specific_settings_and_classifies_passenger_counts(self):
        save_train_settings(
            "TRAIN_2", "Towards Silk Institute", 250, 40, 75,
            self.database_path,
        )

        settings = get_train_settings(
            "TRAIN_2", "Towards Silk Institute", self.database_path
        )
        self.assertEqual(settings["capacity"], 250)
        self.assertEqual(settings["low_threshold"], 40)
        self.assertEqual(settings["medium_threshold"], 75)
        self.assertEqual(CrowdDetector.calculate_occupancy(50, 200), 25)
        self.assertEqual(CrowdDetector.classify_passenger_count(40, 40, 75), "LOW")
        self.assertEqual(CrowdDetector.classify_passenger_count(60, 40, 75), "MEDIUM")
        self.assertEqual(CrowdDetector.classify_passenger_count(90, 40, 75), "HIGH")

    def test_migrates_occupancy_thresholds_to_passenger_counts(self):
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                """
                CREATE TABLE train_settings (
                    train_id TEXT PRIMARY KEY,
                    direction TEXT NOT NULL,
                    coach_capacity INTEGER NOT NULL,
                    low_threshold REAL NOT NULL,
                    medium_threshold REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE coach_results (
                    train_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    coach_number INTEGER NOT NULL,
                    average_passenger_count REAL NOT NULL,
                    occupancy_percentage REAL NOT NULL,
                    crowd_level TEXT NOT NULL,
                    coach_capacity INTEGER NOT NULL,
                    analyzed_at TEXT NOT NULL,
                    PRIMARY KEY (train_id, coach_number)
                )
                """
            )
            connection.execute(
                "INSERT INTO train_settings VALUES (?, ?, ?, ?, ?, ?)",
                ("TRAIN_1", "Towards Madavara", 30, 10, 20, "legacy"),
            )
            connection.executemany(
                """
                INSERT INTO coach_results VALUES
                    ('TRAIN_1', 'Towards Madavara', ?, ?, ?, 'HIGH', 30, 'legacy')
                """,
                [
                    (1, 32.8, 109.3),
                    (2, 13.1, 43.6),
                    (3, 24.9, 82.8),
                ],
            )
            connection.commit()
        finally:
            connection.close()

        initialize_database(self.database_path)
        settings = get_train_settings(
            "TRAIN_1", "Towards Madavara", self.database_path
        )
        rows = get_latest_train_results("TRAIN_1", self.database_path)

        self.assertEqual(settings["low_threshold"], 20)
        self.assertEqual(settings["medium_threshold"], 30)
        self.assertEqual(
            [row["crowd_level"] for row in rows],
            ["HIGH", "LOW", "MEDIUM"],
        )

    def test_migrates_existing_results_database(self):
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                """
                CREATE TABLE coach_results (
                    train_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    coach_number INTEGER NOT NULL,
                    average_passenger_count REAL NOT NULL,
                    occupancy_percentage REAL NOT NULL,
                    crowd_level TEXT NOT NULL,
                    coach_capacity INTEGER NOT NULL,
                    analyzed_at TEXT NOT NULL,
                    PRIMARY KEY (train_id, coach_number)
                )
                """
            )
            connection.commit()
        finally:
            connection.close()

        initialize_database(self.database_path)
        save_train_results(
            "TRAIN_1", "Towards Madavara", 200, 50, 80,
            self._coach_results(40), self.database_path,
        )
        rows = get_latest_train_results("TRAIN_1", self.database_path)
        self.assertEqual(rows[0]["frames_processed"], 10)


if __name__ == "__main__":
    unittest.main()
