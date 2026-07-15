"""
utils/db_helper.py
=================================================================
All MySQL database interactions for the Fake News Detection System
live in this module. app.py NEVER writes raw SQL directly -- it
only calls these functions.

Why this matters:
- Every query below uses parameterized placeholders (%s), which the
  mysql-connector-python driver escapes automatically. This is the
  standard, correct defense against SQL injection -- we NEVER use
  Python string formatting (f-strings, % operator, .format()) to
  build SQL queries with user-supplied data.
- Connections are opened fresh per function call and always closed
  in a `finally` block, even if an error occurs -- this prevents
  connection leaks, which is a common bug in beginner Flask+MySQL
  projects (running out of available connections after many requests).
=================================================================
"""

import mysql.connector
from mysql.connector import Error as MySQLError

from config import DB_CONFIG, MAX_HISTORY_ROWS


def get_connection():
    """
    Opens and returns a new MySQL connection using credentials from
    config.py (which point at the local XAMPP MySQL server by default).

    Returns
    -------
    mysql.connector.connection.MySQLConnection

    Raises
    ------
    mysql.connector.Error
        Propagated to the caller if XAMPP's MySQL service isn't running,
        credentials are wrong, or the database doesn't exist. Callers
        are expected to catch this and show a user-friendly error page
        instead of crashing the whole app.
    """
    return mysql.connector.connect(**DB_CONFIG)


def insert_prediction(news_text, cleaned_text, prediction, confidence, model_used):
    """
    Inserts a single prediction record into prediction_history.

    Parameters
    ----------
    news_text : str
        The original article text as submitted by the user.
    cleaned_text : str
        The preprocessed version of the text (stored for audit/debugging).
    prediction : str
        Either 'FAKE' or 'REAL'.
    confidence : float
        Confidence percentage (0-100).
    model_used : str
        Name of the model that made this prediction.

    Returns
    -------
    int
        The auto-generated ID of the newly inserted row.
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        query = """
            INSERT INTO prediction_history
                (news_text, cleaned_text, prediction, confidence, model_used)
            VALUES (%s, %s, %s, %s, %s)
        """
        # NOTE: Using %s placeholders with a tuple of values -- the
        # driver handles escaping. We NEVER interpolate news_text
        # directly into the query string.
        cursor.execute(query, (news_text, cleaned_text, prediction, confidence, model_used))
        conn.commit()

        new_id = cursor.lastrowid
        cursor.close()
        return new_id

    except MySQLError as e:
        if conn:
            conn.rollback()
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def get_all_history(limit=MAX_HISTORY_ROWS):
    """
    Fetches the most recent prediction history records, newest first.

    Parameters
    ----------
    limit : int
        Maximum number of rows to return (defaults to config's
        MAX_HISTORY_ROWS, keeping the /history page fast even if
        thousands of predictions accumulate over time).

    Returns
    -------
    list[dict]
        Each dict has keys matching the prediction_history columns.
    """
    conn = None
    try:
        conn = get_connection()
        # dictionary=True makes cursor.fetchall() return list[dict]
        # instead of list[tuple], which is much easier to pass
        # straight into Jinja2 templates.
        cursor = conn.cursor(dictionary=True)

        query = """
            SELECT id, news_text, cleaned_text, prediction, confidence,
                   model_used, created_at
            FROM prediction_history
            ORDER BY created_at DESC
            LIMIT %s
        """
        cursor.execute(query, (limit,))
        rows = cursor.fetchall()
        cursor.close()
        return rows

    except MySQLError as e:
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def delete_prediction(record_id):
    """
    Deletes a single prediction_history row by ID.

    Parameters
    ----------
    record_id : int
        The 'id' column value of the row to delete.

    Returns
    -------
    bool
        True if a row was actually deleted, False if no row matched
        that ID (e.g. already deleted, or invalid ID).
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        query = "DELETE FROM prediction_history WHERE id = %s"
        cursor.execute(query, (record_id,))
        conn.commit()

        deleted = cursor.rowcount > 0
        cursor.close()
        return deleted

    except MySQLError as e:
        if conn:
            conn.rollback()
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def delete_all_history():
    """
    Deletes ALL rows from prediction_history. Used by a "Clear All
    History" button on the /history page.

    Returns
    -------
    int
        Number of rows deleted.
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("DELETE FROM prediction_history")
        conn.commit()

        deleted_count = cursor.rowcount
        cursor.close()
        return deleted_count

    except MySQLError as e:
        if conn:
            conn.rollback()
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def get_dashboard_stats():
    """
    Computes aggregate statistics for the /dashboard page:
    total predictions, fake count, real count, and average confidence.

    Returns
    -------
    dict
        {
          'total_predictions': int,
          'fake_count': int,
          'real_count': int,
          'avg_confidence': float
        }
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor(dictionary=True)

        query = """
            SELECT
                COUNT(*) AS total_predictions,
                SUM(CASE WHEN prediction = 'FAKE' THEN 1 ELSE 0 END) AS fake_count,
                SUM(CASE WHEN prediction = 'REAL' THEN 1 ELSE 0 END) AS real_count,
                AVG(confidence) AS avg_confidence
            FROM prediction_history
        """
        cursor.execute(query)
        result = cursor.fetchone()
        cursor.close()

        # SUM()/AVG() return None if the table is empty -- normalize
        # to 0 so the dashboard doesn't crash on a fresh install.
        return {
            "total_predictions": result["total_predictions"] or 0,
            "fake_count": result["fake_count"] or 0,
            "real_count": result["real_count"] or 0,
            "avg_confidence": round(float(result["avg_confidence"]), 2) if result["avg_confidence"] else 0.0,
        }

    except MySQLError as e:
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def get_predictions_over_time():
    """
    Returns daily prediction counts (grouped by date, split by
    Fake/Real) for the last 30 days -- used to render a line/bar
    chart on the dashboard showing prediction volume trends.

    Returns
    -------
    list[dict]
        [{'date': '2026-07-01', 'fake_count': 3, 'real_count': 5}, ...]
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor(dictionary=True)

        query = """
            SELECT
                DATE(created_at) AS date,
                SUM(CASE WHEN prediction = 'FAKE' THEN 1 ELSE 0 END) AS fake_count,
                SUM(CASE WHEN prediction = 'REAL' THEN 1 ELSE 0 END) AS real_count
            FROM prediction_history
            WHERE created_at >= (CURDATE() - INTERVAL 30 DAY)
            GROUP BY DATE(created_at)
            ORDER BY date ASC
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        cursor.close()

        # Convert date objects to ISO strings so they're JSON-serializable
        # (needed later when we pass this data to Chart.js in Phase 6)
        for row in rows:
            row["date"] = row["date"].isoformat()

        return rows

    except MySQLError as e:
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def get_model_information():
    """
    Fetches all rows from model_information -- used on the dashboard
    to show which model is currently active and how it compares to
    the alternatives that were trained in Phase 3.

    Returns
    -------
    list[dict]
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor(dictionary=True)

        query = """
            SELECT id, model_name, accuracy, precision_score, recall_score,
                   f1_score, is_active, trained_at
            FROM model_information
            ORDER BY f1_score DESC
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        cursor.close()
        return rows

    except MySQLError as e:
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def sync_model_information_from_json(metrics_json):
    """
    Takes the model_metrics.json produced by train_model.py (Phase 3)
    and syncs it into the model_information MySQL table -- clearing
    old rows and inserting fresh ones. Called once at Flask startup
    (see app.py) so the dashboard always reflects the most recently
    trained models without requiring manual SQL edits.

    Parameters
    ----------
    metrics_json : dict
        The parsed contents of models/model_metrics.json, expected to
        have keys 'best_model' and 'all_models' (list of per-model dicts).
    """
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        # Clear existing rows so we don't accumulate duplicates every
        # time the Flask app restarts.
        cursor.execute("DELETE FROM model_information")

        best_model_name = metrics_json.get("best_model")

        insert_query = """
            INSERT INTO model_information
                (model_name, accuracy, precision_score, recall_score, f1_score, is_active)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        for model_result in metrics_json.get("all_models", []):
            is_active = (model_result["model_name"] == best_model_name)
            cursor.execute(insert_query, (
                model_result["model_name"],
                model_result["accuracy"],
                model_result["precision"],
                model_result["recall"],
                model_result["f1_score"],
                is_active,
            ))

        conn.commit()
        cursor.close()

    except MySQLError as e:
        if conn:
            conn.rollback()
        raise e
    finally:
        if conn and conn.is_connected():
            conn.close()


def test_connection():
    """
    Simple health-check function -- attempts to open and immediately
    close a connection. Used at Flask startup to fail fast with a
    clear error message if XAMPP's MySQL isn't running, rather than
    letting the first user-facing request crash unexpectedly.

    Returns
    -------
    bool
        True if the connection succeeded.
    """
    conn = None
    try:
        conn = get_connection()
        return conn.is_connected()
    finally:
        if conn and conn.is_connected():
            conn.close()
