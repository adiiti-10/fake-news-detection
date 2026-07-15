"""
tests/test_app_routes.py
=================================================================
Integration tests for Flask routes in app.py, using Flask's
built-in test client.

The ML model, vectorizer, and DB layer are all mocked here -- this
isolates ROUTE/VALIDATION/ERROR-HANDLING behavior from needing a
real trained model or a running XAMPP MySQL instance during
automated test runs.

Run with:
    pytest tests/test_app_routes.py -v

For true end-to-end verification (real model + real MySQL), use
the manual testing checklist in the Phase 7 documentation.
=================================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture
def client():
    """
    Creates a Flask test client with the ML model pre-mocked so
    tests don't depend on model.pkl/vectorizer.pkl existing on disk.
    """
    import app as app_module

    # Inject a fake trained model + vectorizer so predict_news()
    # doesn't raise "No trained model available"
    fake_model = MagicMock()
    fake_model.predict.return_value = [1]  # 1 = REAL
    fake_model.predict_proba.return_value = [[0.12, 0.88]]

    fake_vectorizer = MagicMock()
    fake_vectorizer.transform.return_value = "fake_sparse_matrix"

    app_module.ML_MODEL = fake_model
    app_module.VECTORIZER = fake_vectorizer
    app_module.ACTIVE_MODEL_NAME = "Logistic Regression (Test Mock)"

    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


class TestHomeRoute:

    def test_home_page_loads(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert b"Fake News" in response.data or b"Analyze Article" in response.data


class TestPredictRoute:

    def test_predict_rejects_empty_text(self, client):
        response = client.post("/predict", data={"news_text": ""}, follow_redirects=True)
        assert response.status_code == 200  # redirected back to home with flash message

    def test_predict_rejects_too_short_text(self, client):
        response = client.post("/predict", data={"news_text": "short"}, follow_redirects=True)
        assert response.status_code == 200

    @patch("app.db_helper.insert_prediction")
    def test_predict_accepts_valid_text(self, mock_insert, client):
        mock_insert.return_value = 1

        sample_article = "Scientists confirm major breakthrough in renewable energy research today."
        response = client.post(
            "/predict",
            data={"news_text": sample_article},
            follow_redirects=True,
        )

        assert response.status_code == 200
        mock_insert.assert_called_once()

    @patch("app.db_helper.insert_prediction")
    def test_predict_json_response_format(self, mock_insert, client):
        """
        Verifies the AJAX (JSON) response path used by fetch()
        calls returns the expected keys.
        """
        mock_insert.return_value = 7

        response = client.post(
            "/predict",
            data={"news_text": "A sufficiently long article body for testing purposes here."},
            headers={"X-Requested-With": "XMLHttpRequest"},
        )

        assert response.status_code == 200
        json_data = response.get_json()
        assert json_data["success"] is True
        assert "prediction" in json_data
        assert "confidence" in json_data

    @patch("app.db_helper.insert_prediction")
    def test_predict_continues_even_if_db_insert_fails(self, mock_insert, client):
        """
        Verifies the design decision from Phase 4: if the DB write
        fails, the user still sees their prediction result rather
        than a hard error.
        """
        mock_insert.side_effect = Exception("Simulated DB failure")

        response = client.post(
            "/predict",
            data={"news_text": "A sufficiently long article body for testing purposes here."},
        )

        assert response.status_code == 200


class TestHistoryRoute:

    @patch("app.db_helper.get_all_history")
    def test_history_page_loads_with_records(self, mock_get_history, client):
        mock_get_history.return_value = [
            {
                "id": 1, "news_text": "Sample article", "cleaned_text": "sample article",
                "prediction": "REAL", "confidence": 91.5,
                "model_used": "Logistic Regression", "created_at": "2026-07-08 10:00:00",
            }
        ]
        response = client.get("/history")
        assert response.status_code == 200

    @patch("app.db_helper.get_all_history")
    def test_history_page_handles_db_error_gracefully(self, mock_get_history, client):
        mock_get_history.side_effect = Exception("Simulated connection error")
        response = client.get("/history")
        # Should NOT crash with a 500 -- app.py catches this and
        # renders the page with an empty list + flash message
        assert response.status_code == 200


class TestDeleteRoute:

    @patch("app.db_helper.delete_prediction")
    def test_delete_existing_record_redirects(self, mock_delete, client):
        mock_delete.return_value = True
        response = client.post("/delete/1", follow_redirects=True)
        assert response.status_code == 200
        mock_delete.assert_called_once_with(1)

    @patch("app.db_helper.delete_all_history")
    def test_delete_all_redirects(self, mock_delete_all, client):
        mock_delete_all.return_value = 5
        response = client.post("/delete_all", follow_redirects=True)
        assert response.status_code == 200


class TestDashboardRoute:

    @patch("app.db_helper.get_model_information")
    @patch("app.db_helper.get_predictions_over_time")
    @patch("app.db_helper.get_dashboard_stats")
    def test_dashboard_loads_with_data(self, mock_stats, mock_trend, mock_models, client):
        mock_stats.return_value = {
            "total_predictions": 10, "fake_count": 4,
            "real_count": 6, "avg_confidence": 85.5,
        }
        mock_trend.return_value = [{"date": "2026-07-01", "fake_count": 2, "real_count": 3}]
        mock_models.return_value = [
            {"model_name": "Logistic Regression", "accuracy": 0.98, "precision_score": 0.97,
             "recall_score": 0.98, "f1_score": 0.975, "is_active": True, "trained_at": "2026-07-01"}
        ]

        response = client.get("/dashboard")
        assert response.status_code == 200

    @patch("app.db_helper.get_model_information")
    @patch("app.db_helper.get_predictions_over_time")
    @patch("app.db_helper.get_dashboard_stats")
    def test_dashboard_handles_empty_data(self, mock_stats, mock_trend, mock_models, client):
        mock_stats.return_value = {
            "total_predictions": 0, "fake_count": 0, "real_count": 0, "avg_confidence": 0.0,
        }
        mock_trend.return_value = []
        mock_models.return_value = []

        response = client.get("/dashboard")
        assert response.status_code == 200


class TestErrorHandling:

    def test_404_page(self, client):
        response = client.get("/this-route-does-not-exist")
        assert response.status_code == 404


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
