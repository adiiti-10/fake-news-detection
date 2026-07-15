"""
config.py
=================================================================
Central configuration file for the Fake News Detection System.

Every other file that needs a DB credential, a file path, or a
constant imports it from HERE instead of hardcoding it. If you ever
move from local XAMPP MySQL to a different server, this is the
ONLY file you need to edit.
=================================================================
"""

import os

# -----------------------------------------------------------------
# MySQL / XAMPP Database Configuration
# -----------------------------------------------------------------
# These are the DEFAULT XAMPP settings. XAMPP's MySQL ships with:
#   - username: root
#   - password: "" (empty string) by default
#   - host: localhost
#   - port: 3306
#
# If you've set a root password in phpMyAdmin, update DB_PASSWORD below.
# -----------------------------------------------------------------
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "",              # <-- change this if you set a MySQL root password in XAMPP
    "database": "fake_news_db",
}

# -----------------------------------------------------------------
# Flask App Configuration
# -----------------------------------------------------------------
FLASK_SECRET_KEY = "change-this-secret-key-in-production"  # used for flash messages/sessions
FLASK_DEBUG = True                # Set to False in production
FLASK_HOST = "0.0.0.0"            # Accessible from any network interface
FLASK_PORT = 5000                  # Flask's built-in dev server port (separate from XAMPP's Apache on port 80)

# -----------------------------------------------------------------
# Model / File Paths
# -----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")
METRICS_JSON_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")

# -----------------------------------------------------------------
# Application Constants
# -----------------------------------------------------------------
MIN_ARTICLE_LENGTH = 20   # Minimum characters required for a valid prediction request
MAX_HISTORY_ROWS = 100    # Max rows fetched at once on the /history page (pagination-friendly)
