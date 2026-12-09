import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from database import MySQLRepository


class FakeCursor:
    def __init__(self):
        self.statements = []
        self.lastrowid = 0

    def execute(self, query, parameters=None):
        self.statements.append((query, parameters))
        if query.lstrip().startswith("INSERT INTO image_records"):
            self.lastrowid = 11
        elif query.lstrip().startswith("INSERT INTO processing_runs"):
            self.lastrowid = 29

    def fetchone(self):
        return None

    def close(self):
        pass


class FakeConnection:
    def __init__(self):
        self.fake_cursor = FakeCursor()
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self, **_kwargs):
        return self.fake_cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class DatabaseRepositoryTests(unittest.TestCase):
    def test_saves_run_metadata_histograms_and_archived_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = MySQLRepository(temporary)
            connection = FakeConnection()
            image = np.array([[10, 20], [30, 40]], dtype=np.uint8)
            result = np.array([[0, 64], [192, 255]], dtype=np.uint8)
            with patch.object(MySQLRepository, "_connection", return_value=connection):
                run_id = repository.save_run(
                    image,
                    result,
                    "sample.png",
                    "Histogram Stretching",
                    parameters={"clip_limit": 2.0},
                    input_source="original",
                )

            self.assertEqual(run_id, 29)
            self.assertTrue(connection.committed)
            self.assertTrue(connection.closed)
            self.assertTrue(
                (Path(temporary) / "data" / "originals" / (
                    repository._image_hash(image) + ".png"
                )).is_file()
            )
            result_files = list((Path(temporary) / "data" / "results").glob("*.png"))
            self.assertEqual(len(result_files), 1)

            image_insert = next(
                params for query, params in connection.fake_cursor.statements
                if query.lstrip().startswith("INSERT INTO image_records")
            )
            run_insert = next(
                params for query, params in connection.fake_cursor.statements
                if query.lstrip().startswith("INSERT INTO processing_runs")
            )
            original_histograms = json.loads(image_insert[-1])
            result_histograms = json.loads(run_insert[-1])
            self.assertEqual(original_histograms["Gray"][10], 1)
            self.assertEqual(result_histograms["Gray"][255], 1)
            self.assertEqual(json.loads(run_insert[2])["input_source"], "original")

    def test_creates_missing_database_when_account_has_privilege(self):
        import mysql.connector

        unknown_database = mysql.connector.Error(
            msg="Unknown database", errno=1049
        )
        bootstrap_connection = FakeConnection()
        selected_connection = FakeConnection()
        with patch.dict(
            os.environ,
            {
                "XLA_DB_USER": "test_user",
                "XLA_DB_PASSWORD": "test_password",
                "XLA_DB_NAME": "test_histogram",
            },
        ):
            with patch(
                "mysql.connector.connect",
                side_effect=[
                    unknown_database,
                    bootstrap_connection,
                    selected_connection,
                ],
            ) as connect:
                connection = MySQLRepository._connection()

        self.assertIs(connection, selected_connection)
        self.assertTrue(bootstrap_connection.committed)
        self.assertTrue(bootstrap_connection.closed)
        self.assertIn(
            "CREATE DATABASE IF NOT EXISTS `test_histogram`",
            bootstrap_connection.fake_cursor.statements[0][0],
        )
        self.assertEqual(connect.call_count, 3)


if __name__ == "__main__":
    unittest.main()
