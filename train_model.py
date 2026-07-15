"""
train_model.py
=================================================================
STEP 2 of the ML pipeline: Model training & evaluation.

Responsibilities:
1. Load the processed dataset (dataset/processed_data.csv)
2. Split into train/test sets (stratified, to preserve class balance)
3. Fit a TF-IDF vectorizer on the training text
4. Train THREE classifiers:
      - Logistic Regression
      - Passive Aggressive Classifier
      - Random Forest
5. Evaluate each on the test set: accuracy, precision, recall, F1,
   confusion matrix, classification report
6. Save comparison charts (confusion matrices + accuracy bar chart)
   to reports/
7. Pick the best model (highest F1-score) and save:
      - models/model.pkl        (the trained classifier)
      - models/vectorizer.pkl   (the fitted TF-IDF vectorizer)
      - models/model_metrics.json (metrics for ALL models, for the
                                    dashboard and model_information table)

Run this AFTER prepare_dataset.py (Phase 2):
    python train_model.py
=================================================================
"""

import os
import json
import pickle
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------
PROCESSED_CSV_PATH = os.path.join("dataset", "processed_data.csv")
MODELS_DIR = "models"
REPORTS_DIR = "reports"
MODEL_PKL_PATH = os.path.join(MODELS_DIR, "model.pkl")
VECTORIZER_PKL_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
METRICS_JSON_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

TEST_SIZE = 0.2          # 80% train / 20% test split
RANDOM_STATE = 42        # Fixed seed for reproducibility
TFIDF_MAX_FEATURES = 5000  # Cap vocabulary size to keep model lightweight


def ensure_dirs():
    """Creates models/ and reports/ directories if they don't exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)


def load_processed_data():
    """
    Loads the cleaned dataset produced by prepare_dataset.py.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    FileNotFoundError
        If processed_data.csv doesn't exist -- guides the user to
        run prepare_dataset.py first.
    """
    if not os.path.exists(PROCESSED_CSV_PATH):
        raise FileNotFoundError(
            f"'{PROCESSED_CSV_PATH}' not found. Please run "
            f"'python prepare_dataset.py' first (Phase 2)."
        )
    df = pd.read_csv(PROCESSED_CSV_PATH)

    # Safety net: drop any rows where cleaned_content ended up null
    # (can happen if the CSV was edited manually after Phase 2)
    df = df.dropna(subset=["cleaned_content"])
    print(f"Loaded processed dataset: {df.shape[0]} rows")
    return df


def split_data(df):
    """
    Splits the dataset into train/test sets using STRATIFIED sampling
    on the label column. Stratification ensures both the train and
    test sets preserve the original Fake/Real class ratio -- without
    it, a random split could accidentally produce a test set with
    a very different class balance than the training set, making
    evaluation metrics misleading.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test) -- text (not yet
        vectorized) and integer labels.
    """
    X = df["cleaned_content"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")
    return X_train, X_test, y_train, y_test


def build_tfidf_vectorizer(X_train):
    """
    Fits a TF-IDF vectorizer on the TRAINING text only.

    IMPORTANT: We fit ONLY on training data, then use .transform()
    (not .fit_transform()) on the test data. Fitting on the full
    dataset (train+test combined) would leak information about the
    test set's vocabulary into the model -- a subtle but serious
    form of data leakage that inflates evaluation metrics.

    Parameters
    ----------
    X_train : pandas.Series
        Cleaned training text.

    Returns
    -------
    tuple(TfidfVectorizer, scipy.sparse matrix)
        The fitted vectorizer and the transformed training features.
    """
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),   # unigrams + bigrams capture short phrases
        min_df=2,             # ignore terms appearing in fewer than 2 docs (noise)
        max_df=0.9,           # ignore terms appearing in >90% of docs (too common)
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return vectorizer, X_train_tfidf


def evaluate_model(model, X_test_tfidf, y_test, model_name):
    """
    Runs predictions on the test set and computes all evaluation
    metrics for a single trained model.

    Parameters
    ----------
    model : sklearn estimator
        A trained/fitted classifier.
    X_test_tfidf : scipy.sparse matrix
        TF-IDF-transformed test features.
    y_test : pandas.Series
        True labels for the test set.
    model_name : str
        Human-readable name, used in printed output and saved reports.

    Returns
    -------
    dict
        {
          'model_name': str,
          'accuracy': float,
          'precision': float,
          'recall': float,
          'f1_score': float,
          'confusion_matrix': list[list[int]],
          'classification_report': str
        }
    """
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["FAKE", "REAL"])

    print(f"\n{'=' * 50}")
    print(f"Model: {model_name}")
    print(f"{'=' * 50}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_confusion_matrix(cm, model_name, save_name):
    """
    Saves a heatmap visualization of a confusion matrix to reports/.
    Helps visually communicate where each model gets confused
    (false positives vs false negatives) -- important for a fake
    news detector, since a false negative (fake news marked real)
    is arguably more harmful than a false positive.
    """
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["FAKE", "REAL"], yticklabels=["FAKE", "REAL"],
    )
    plt.title(f"Confusion Matrix -- {model_name}", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, save_name), dpi=150)
    plt.close()
    print(f"Saved: {REPORTS_DIR}/{save_name}")


def plot_model_comparison(all_results):
    """
    Saves a grouped bar chart comparing Accuracy/Precision/Recall/F1
    across all trained models -- this is the single most useful
    chart for the dashboard and the final report, since it lets a
    viewer instantly see which model performed best.
    """
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    model_names = [r["model_name"] for r in all_results]

    x = np.arange(len(metrics))
    width = 0.25

    plt.figure(figsize=(9, 5))
    for i, result in enumerate(all_results):
        values = [result[m] for m in metrics]
        plt.bar(x + i * width, values, width, label=result["model_name"])

    plt.xticks(x + width, [m.replace("_", " ").title() for m in metrics])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Performance Comparison", fontsize=14, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "model_comparison.png"), dpi=150)
    plt.close()
    print(f"Saved: {REPORTS_DIR}/model_comparison.png")


def train_all_models(X_train_tfidf, y_train):
    """
    Instantiates and trains all three classifiers on the same
    TF-IDF training features.

    Returns
    -------
    dict[str, sklearn estimator]
        Mapping of model name -> trained model instance.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",   # robust to any residual class imbalance
            random_state=RANDOM_STATE,
        ),
        "Passive Aggressive Classifier": PassiveAggressiveClassifier(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,   # use all CPU cores for faster training
        ),
    }

    trained_models = {}
    for name, model in models.items():
        print(f"\nTraining: {name} ...")
        model.fit(X_train_tfidf, y_train)
        trained_models[name] = model
        print(f"{name} training complete.")

    return trained_models


def save_artifacts(best_model_name, best_model, vectorizer, all_results):
    """
    Persists the winning model, the fitted vectorizer, and a JSON
    summary of ALL models' metrics to disk.

    - model.pkl        -> loaded by app.py at Flask startup
    - vectorizer.pkl    -> loaded by app.py to transform live user input
    - model_metrics.json -> read by the /dashboard route (Phase 6) and
                             can also be bulk-inserted into the
                             model_information MySQL table (Phase 4)
    """
    with open(MODEL_PKL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    print(f"\nSaved best model ({best_model_name}) to: {MODEL_PKL_PATH}")

    with open(VECTORIZER_PKL_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Saved TF-IDF vectorizer to: {VECTORIZER_PKL_PATH}")

    metrics_output = {
        "best_model": best_model_name,
        "trained_at": datetime.now().isoformat(),
        "all_models": all_results,
    }
    with open(METRICS_JSON_PATH, "w") as f:
        json.dump(metrics_output, f, indent=4)
    print(f"Saved model metrics to: {METRICS_JSON_PATH}")


def main():
    """
    Orchestrates the full training & evaluation pipeline end-to-end.
    """
    print("=" * 60)
    print("FAKE NEWS DETECTION -- MODEL TRAINING")
    print("=" * 60)

    ensure_dirs()

    # Step 1: Load processed data (from Phase 2)
    df = load_processed_data()

    # Step 2: Stratified train/test split
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 3: Fit TF-IDF on training data only, transform both sets
    vectorizer, X_train_tfidf = build_tfidf_vectorizer(X_train)
    X_test_tfidf = vectorizer.transform(X_test)  # transform only, no fitting

    # Step 4: Train all three models
    trained_models = train_all_models(X_train_tfidf, y_train)

    # Step 5: Evaluate each model, collect results
    all_results = []
    for name, model in trained_models.items():
        result = evaluate_model(model, X_test_tfidf, y_test, name)
        all_results.append(result)

        # Save an individual confusion matrix plot per model
        safe_filename = name.lower().replace(" ", "_")
        plot_confusion_matrix(
            np.array(result["confusion_matrix"]),
            name,
            save_name=f"confusion_matrix_{safe_filename}.png",
        )

    # Step 6: Save the comparison bar chart across all models
    plot_model_comparison(all_results)

    # Step 7: Pick the best model based on F1-score
    # (F1 is preferred over raw accuracy because it balances
    # precision and recall -- important since misclassifying real
    # news as fake, or vice versa, both carry real-world costs)
    best_result = max(all_results, key=lambda r: r["f1_score"])
    best_model_name = best_result["model_name"]
    best_model = trained_models[best_model_name]

    print(f"\n{'*' * 60}")
    print(f"BEST MODEL: {best_model_name} (F1-Score: {best_result['f1_score']})")
    print(f"{'*' * 60}")

    # Step 8: Save model, vectorizer, and metrics to disk
    save_artifacts(best_model_name, best_model, vectorizer, all_results)

    print("\nTraining pipeline complete. Next step: run app.py (Phase 4)")


if __name__ == "__main__":
    main()
