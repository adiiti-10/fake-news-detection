"""
app.py
=================================================================
Main Flask application for the Fake News Detection System.

Responsibilities:
- Load the trained model (model.pkl), TF-IDF vectorizer
  (vectorizer.pkl), and metrics (model_metrics.json) ONCE at startup.
- Sync model_information table in MySQL from model_metrics.json.
- Define routes:
    GET  /            -> Home page (article input form)
    POST /predict      -> Run prediction, save to DB, show result
    GET  /history       -> View all past predictions
    POST /delete/<id>   -> Delete a single history record
    POST /delete_all    -> Delete all history records
    GET  /dashboard      -> Stats + charts

Run with:
    python app.py
Then visit: http://127.0.0.1:5000
(XAMPP's MySQL must be running -- see README for setup instructions)
=================================================================
"""

import os
import pickle
import json
import traceback

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify
)

from config import (
    FLASK_SECRET_KEY, FLASK_DEBUG, FLASK_HOST, FLASK_PORT,
    MODEL_PATH, VECTORIZER_PATH, METRICS_JSON_PATH,
    MIN_ARTICLE_LENGTH,
)
from preprocess import clean_text
from utils import db_helper

# -----------------------------------------------------------------
# Flask app initialization
# -----------------------------------------------------------------
app = Flask(__name__)
app.secret_key = FLASK_SECRET_KEY


# -----------------------------------------------------------------
# Load ML artifacts ONCE at startup (not per-request)
# -----------------------------------------------------------------
def load_ml_artifacts():
    """
    Loads the trained model, TF-IDF vectorizer, and metrics JSON
    from disk. Called once when the Flask app starts.

    Returns
    -------
    tuple(model, vectorizer, metrics_dict)

    Raises
    ------
    FileNotFoundError
        If model.pkl or vectorizer.pkl don't exist -- with a message
        pointing the user to run train_model.py (Phase 3) first.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Model files not found. Please run 'python prepare_dataset.py' "
            "and then 'python train_model.py' before starting the Flask app."
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    metrics = {}
    if os.path.exists(METRICS_JSON_PATH):
        with open(METRICS_JSON_PATH, "r") as f:
            metrics = json.load(f)

    return model, vectorizer, metrics


try:
    ML_MODEL, VECTORIZER, MODEL_METRICS = load_ml_artifacts()
    ACTIVE_MODEL_NAME = MODEL_METRICS.get("best_model", "Unknown Model")
    print(f"[Startup] Loaded model: {ACTIVE_MODEL_NAME}")
except FileNotFoundError as e:
    # We don't crash the whole app here -- instead we let it start,
    # but /predict will show a friendly error until models are trained.
    # This makes it easier to demo the UI even before training completes.
    ML_MODEL, VECTORIZER, MODEL_METRICS = None, None, {}
    ACTIVE_MODEL_NAME = "Not Trained Yet"
    print(f"[Startup Warning] {e}")


# -----------------------------------------------------------------
# Verify MySQL/XAMPP connection at startup (fail fast, with a clear message)
# -----------------------------------------------------------------
try:
    db_helper.test_connection()
    print("[Startup] MySQL connection successful (XAMPP is running).")

    # Sync model_information table from the latest model_metrics.json,
    # so the dashboard always reflects the most recently trained models.
    if MODEL_METRICS:
        db_helper.sync_model_information_from_json(MODEL_METRICS)
        print("[Startup] model_information table synced.")

except Exception as e:
    print("=" * 70)
    print("[Startup ERROR] Could not connect to MySQL.")
    print("Please make sure XAMPP's MySQL service is running, and that")
    print("you have imported database/schema.sql via phpMyAdmin.")
    print(f"Details: {e}")
    print("=" * 70)


# -----------------------------------------------------------------
# Helper: run a prediction on raw article text
# -----------------------------------------------------------------
def predict_news(raw_text):
    """
    Runs the full prediction pipeline on a single piece of raw text:
    clean -> vectorize -> predict -> confidence score.

    Parameters
    ----------
    raw_text : str
        The original, unprocessed article text submitted by the user.

    Returns
    -------
    dict
        {
          'prediction': 'FAKE' or 'REAL',
          'confidence': float (0-100),
          'cleaned_text': str,
          'model_used': str
        }

    Raises
    ------
    RuntimeError
        If the model/vectorizer haven't been loaded (i.e. train_model.py
        hasn't been run yet).
    """
    if ML_MODEL is None or VECTORIZER is None:
        raise RuntimeError(
            "No trained model is available. Please run train_model.py first."
        )

    cleaned = clean_text(raw_text)

    if cleaned.strip() == "":
        raise ValueError(
            "After preprocessing, no meaningful text remained. "
            "Please enter a longer, more descriptive article."
        )

    features = VECTORIZER.transform([cleaned])

    raw_prediction = ML_MODEL.predict(features)[0]
    label = "REAL" if raw_prediction == 1 else "FAKE"

    # Confidence score calculation:
    # - Models with predict_proba (Logistic Regression, Random Forest)
    #   give a genuine probability estimate.
    # - PassiveAggressiveClassifier has NO predict_proba (it's a
    #   margin-based linear model, not probabilistic), so we convert
    #   its decision_function distance-from-hyperplane into a
    #   pseudo-confidence using a sigmoid squashing function. This is
    #   a well-known workaround for presenting a "confidence-like"
    #   percentage from margin-based classifiers.
    if hasattr(ML_MODEL, "predict_proba"):
        probabilities = ML_MODEL.predict_proba(features)[0]
        confidence = max(probabilities) * 100
    elif hasattr(ML_MODEL, "decision_function"):
        import numpy as np
        margin = ML_MODEL.decision_function(features)[0]
        # Sigmoid squashes the raw margin into a (0, 1) range
        pseudo_probability = 1 / (1 + np.exp(-abs(margin)))
        confidence = pseudo_probability * 100
    else:
        # Fallback -- should not normally happen with our 3 chosen models
        confidence = 50.0

    return {
        "prediction": label,
        "confidence": round(float(confidence), 2),
        "cleaned_text": cleaned,
        "model_used": ACTIVE_MODEL_NAME,
    }


# -----------------------------------------------------------------
# ROUTE: Home page
# -----------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    """
    Renders the home page with the news article input form.
    """
    return render_template("index.html", active_model=ACTIVE_MODEL_NAME)


# -----------------------------------------------------------------
# ROUTE: Predict
# -----------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles article submission:
    1. Validates input
    2. Runs the ML prediction pipeline
    3. Saves the result to MySQL (prediction_history table)
    4. Renders the result page (or returns JSON, if requested via AJAX)
    """
    news_text = request.form.get("news_text", "").strip()

    # ---- Input validation ----
    if not news_text:
        error_msg = "Please enter some article text before submitting."
        if _wants_json():
            return jsonify({"success": False, "error": error_msg}), 400
        flash(error_msg, "danger")
        return redirect(url_for("home"))

    if len(news_text) < MIN_ARTICLE_LENGTH:
        error_msg = f"Article text is too short. Please enter at least {MIN_ARTICLE_LENGTH} characters."
        if _wants_json():
            return jsonify({"success": False, "error": error_msg}), 400
        flash(error_msg, "warning")
        return redirect(url_for("home"))

    # ---- Run prediction ----
    try:
        result = predict_news(news_text)
    except RuntimeError as e:
        # Model not trained yet
        if _wants_json():
            return jsonify({"success": False, "error": str(e)}), 503
        flash(str(e), "danger")
        return redirect(url_for("home"))
    except ValueError as e:
        # Text became empty after cleaning
        if _wants_json():
            return jsonify({"success": False, "error": str(e)}), 400
        flash(str(e), "warning")
        return redirect(url_for("home"))
    except Exception as e:
        # Catch-all for unexpected ML errors -- log full traceback
        # server-side for debugging, but show a generic message to the user
        traceback.print_exc()
        error_msg = "An unexpected error occurred while analyzing the article. Please try again."
        if _wants_json():
            return jsonify({"success": False, "error": error_msg}), 500
        flash(error_msg, "danger")
        return redirect(url_for("home"))

    # ---- Save to MySQL ----
    try:
        record_id = db_helper.insert_prediction(
            news_text=news_text,
            cleaned_text=result["cleaned_text"],
            prediction=result["prediction"],
            confidence=result["confidence"],
            model_used=result["model_used"],
        )
    except Exception as e:
        # If the DB write fails (e.g. XAMPP MySQL stopped mid-session),
        # we still show the prediction result to the user -- losing a
        # history log entry is much less disruptive than losing the
        # actual answer they came here for.
        traceback.print_exc()
        record_id = None
        flash(
            "Prediction succeeded, but saving to history failed "
            "(is XAMPP's MySQL service running?).",
            "warning",
        )

    # ---- Respond ----
    if _wants_json():
        return jsonify({
            "success": True,
            "record_id": record_id,
            "news_text": news_text,
            **result,
        })

    return render_template(
        "result.html",
        news_text=news_text,
        prediction=result["prediction"],
        confidence=result["confidence"],
        model_used=result["model_used"],
    )


# -----------------------------------------------------------------
# ROUTE: History
# -----------------------------------------------------------------
@app.route("/history", methods=["GET"])
def history():
    """
    Displays all saved predictions from MySQL, newest first.
    """
    try:
        records = db_helper.get_all_history()
    except Exception as e:
        traceback.print_exc()
        flash(
            "Could not load prediction history. Please make sure "
            "XAMPP's MySQL service is running.",
            "danger",
        )
        records = []

    return render_template("history.html", records=records)


# -----------------------------------------------------------------
# ROUTE: Delete a single record
# -----------------------------------------------------------------
@app.route("/delete/<int:record_id>", methods=["POST"])
def delete_record(record_id):
    """
    Deletes one prediction_history row by ID, then redirects back
    to the history page with a status message.
    """
    try:
        deleted = db_helper.delete_prediction(record_id)
        if deleted:
            flash(f"Record #{record_id} deleted successfully.", "success")
        else:
            flash(f"Record #{record_id} was not found (already deleted?).", "warning")
    except Exception as e:
        traceback.print_exc()
        flash("Failed to delete the record. Please try again.", "danger")

    return redirect(url_for("history"))


# -----------------------------------------------------------------
# ROUTE: Delete ALL records
# -----------------------------------------------------------------
@app.route("/delete_all", methods=["POST"])
def delete_all_records():
    """
    Deletes every row in prediction_history -- used by a
    "Clear All History" button on the history page.
    """
    try:
        count = db_helper.delete_all_history()
        flash(f"Deleted {count} record(s) from history.", "success")
    except Exception as e:
        traceback.print_exc()
        flash("Failed to clear history. Please try again.", "danger")

    return redirect(url_for("history"))


# -----------------------------------------------------------------
# ROUTE: Dashboard
# -----------------------------------------------------------------
@app.route("/dashboard", methods=["GET"])
def dashboard():
    """
    Displays aggregate statistics and charts:
    - Total / Fake / Real prediction counts
    - Average confidence
    - Predictions-over-time trend
    - Model comparison metrics (from model_information table)
    """
    try:
        stats = db_helper.get_dashboard_stats()
        trend_data = db_helper.get_predictions_over_time()
        model_info = db_helper.get_model_information()
    except Exception as e:
        traceback.print_exc()
        flash(
            "Could not load dashboard data. Please make sure "
            "XAMPP's MySQL service is running.",
            "danger",
        )
        stats = {"total_predictions": 0, "fake_count": 0, "real_count": 0, "avg_confidence": 0.0}
        trend_data = []
        model_info = []

    return render_template(
        "dashboard.html",
        stats=stats,
        trend_data=trend_data,
        model_info=model_info,
    )


# -----------------------------------------------------------------
# Helper: detect whether the client wants a JSON response
# (used by JavaScript fetch() calls in Phase 5/6) vs. a normal
# server-rendered HTML page (used by classic form submission)
# -----------------------------------------------------------------
def _wants_json():
    """
    Returns True if the request expects a JSON response -- either
    because it explicitly asked for application/json in its Accept
    header, or because it was sent via fetch() with X-Requested-With.
    """
    return (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.accept_mimetypes.best == "application/json"
    )


# -----------------------------------------------------------------
# Error handlers -- ensure the app never shows Flask's raw debug
# stack trace to end users in a way that looks unpolished
# -----------------------------------------------------------------
@app.errorhandler(404)
def page_not_found(e):
    return render_template("error.html", error_code=404,
                            error_message="Page not found."), 404


@app.errorhandler(500)
def internal_server_error(e):
    return render_template("error.html", error_code=500,
                            error_message="An internal server error occurred."), 500


# -----------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------
if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
