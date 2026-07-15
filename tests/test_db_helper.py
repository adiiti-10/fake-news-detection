"""
tests/test_db_helper.py
=================================================================
Unit tests for utils/db_helper.py.

We mock mysql.connector.connect() so these tests run WITHOUT
needing XAMPP's MySQL service to be active. This verifies our SQL
query construction and parameter handling in isolation.

Run with:
    pytest tests/test_db_helper.py -v

For a REAL end-to-end database test (actually writing to and
reading from fake_news_db), see the manual testing checklist
in the Phase 7 documentation -- that requires XAMPP's MySQL to
be running.
=================================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import patch, MagicMock

from utils import db_helper


class TestInsertPrediction:

    @patch("utils.db_helper.get_connection")
    def test_insert_prediction_executes_correct_query(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.lastrowid = 42
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        result_id = db_helper.insert_prediction(
            news_text="Some article text",
            cleaned_text="some article text",
            prediction="FAKE",
            confidence=87.5,
            model_used="Passive Aggressive Classifier",
        )

        assert result_id == 42
        mock_cursor.execute.assert_called_once()
        # Confirm the query uses parameterized placeholders (%s),
        # NOT raw string interpolation of user data -- this is our
        # SQL-injection defense, and it's worth asserting explicitly.
        executed_query = mock_cursor.execute.call_args[0][0]
        assert "%s" in executed_query
        assert "INSERT INTO prediction_history" in executed_query
        mock_conn.commit.assert_called_once()
        mock_conn.close.assert_called_once()

    @patch("utils.db_helper.get_connection")
    def test_insert_prediction_rolls_back_on_error(self, mock_get_conn):
        from mysql.connector import Error as MySQLError

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.execute.side_effect = MySQLError("Simulated DB failure")
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        with pytest.raises(MySQLError):
            db_helper.insert_prediction("text", "cleaned", "FAKE", 90.0, "Model")

        mock_conn.rollback.assert_called_once()
        mock_conn.close.assert_called_once()


class TestGetAllHistory:

    @patch("utils.db_helper.get_connection")
    def test_returns_list_of_dicts(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [
            {"id": 1, "news_text": "Sample", "prediction": "REAL", "confidence": 91.2},
        ]
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        rows = db_helper.get_all_history(limit=50)

        assert isinstance(rows, list)
        assert rows[0]["prediction"] == "REAL"
        # Confirm the LIMIT parameter was passed through correctly
        call_args = mock_cursor.execute.call_args[0]
        assert call_args[1] == (50,)


class TestDeletePrediction:

    @patch("utils.db_helper.get_connection")
    def test_delete_existing_record_returns_true(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.rowcount = 1
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        assert db_helper.delete_prediction(5) is True

    @patch("utils.db_helper.get_connection")
    def test_delete_nonexistent_record_returns_false(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.rowcount = 0
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        assert db_helper.delete_prediction(999) is False


class TestGetDashboardStats:

    @patch("utils.db_helper.get_connection")
    def test_empty_table_returns_zeros(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {
            "total_predictions": 0, "fake_count": None,
            "real_count": None, "avg_confidence": None,
        }
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        stats = db_helper.get_dashboard_stats()

        assert stats["total_predictions"] == 0
        assert stats["fake_count"] == 0
        assert stats["real_count"] == 0
        assert stats["avg_confidence"] == 0.0

    @patch("utils.db_helper.get_connection")
    def test_populated_table_returns_correct_values(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {
            "total_predictions": 10, "fake_count": 4,
            "real_count": 6, "avg_confidence": 88.456,
        }
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        stats = db_helper.get_dashboard_stats()

        assert stats["total_predictions"] == 10
        assert stats["fake_count"] == 4
        assert stats["real_count"] == 6
        assert stats["avg_confidence"] == 88.46  # rounded to 2 decimals


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
