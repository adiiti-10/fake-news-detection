"""
utils/eda_utils.py
=================================================================
Exploratory Data Analysis (EDA) helper functions.

These functions generate visualizations that help us (and evaluators
during the viva) understand the dataset BEFORE training any model:
- Class balance (Fake vs Real counts)
- Article length distributions
- Most frequent words per class
- Subject/category breakdown (if available)

All plots are saved to disk as PNG files inside a `reports/` folder
so they can be embedded in the project report/README without needing
to re-run the notebook.
=================================================================
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -- lets this run headless (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

sns.set_style("whitegrid")

REPORTS_DIR = "reports"


def _ensure_reports_dir():
    """Creates the reports/ directory if it doesn't already exist."""
    os.makedirs(REPORTS_DIR, exist_ok=True)


def plot_class_distribution(df, label_col="label", save_name="class_distribution.png"):
    """
    Plots a bar chart showing how many FAKE (0) vs REAL (1) articles
    exist in the dataset. This tells us immediately whether the
    dataset is balanced -- an imbalanced dataset would need special
    handling (e.g. class_weight='balanced' in the models later).

    Parameters
    ----------
    df : pandas.DataFrame
        The combined dataset with a label column.
    label_col : str
        Name of the column containing 0/1 labels.
    save_name : str
        Filename to save the plot as, inside reports/.
    """
    _ensure_reports_dir()
    counts = df[label_col].value_counts().sort_index()
    labels = ["Fake (0)", "Real (1)"]

    plt.figure(figsize=(6, 4))
    ax = sns.barplot(x=labels, y=counts.values, hue=labels, palette=["#e74c3c", "#2ecc71"], legend=False)
    ax.set_title("Class Distribution: Fake vs Real News", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Articles")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, save_name), dpi=150)
    plt.close()
    print(f"Saved: {REPORTS_DIR}/{save_name}")


def plot_text_length_distribution(df, text_col="content", label_col="label",
                                    save_name="text_length_distribution.png"):
    """
    Plots overlapping histograms of article word-count for Fake vs
    Real news. Useful to spot whether fake articles tend to be
    noticeably shorter/longer than real ones (a common pattern in
    misinformation datasets).
    """
    _ensure_reports_dir()
    df = df.copy()
    df["word_count"] = df[text_col].astype(str).apply(lambda x: len(x.split()))

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="word_count", hue=label_col, bins=50,
                 palette={0: "#e74c3c", 1: "#2ecc71"}, alpha=0.6, element="step")
    plt.title("Article Word Count Distribution (Fake vs Real)", fontsize=14, fontweight="bold")
    plt.xlabel("Word Count")
    plt.ylabel("Number of Articles")
    plt.xlim(0, 1000)  # Clip extreme outliers for readability

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, save_name), dpi=150)
    plt.close()
    print(f"Saved: {REPORTS_DIR}/{save_name}")


def plot_top_words(df, text_col="cleaned_content", label_col="label",
                    top_n=20, save_name="top_words.png"):
    """
    Plots the most frequent words separately for Fake and Real
    articles (after cleaning/stopword removal). Helps visually
    confirm that the two classes use distinguishable vocabulary
    (e.g. fake news often uses more sensational/emotional language).

    NOTE: Run this AFTER preprocessing (clean_text), otherwise
    the top words will be dominated by stopwords like "the", "a".
    """
    _ensure_reports_dir()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, label_value, title, color in [
        (axes[0], 0, "Top Words in FAKE News", "#e74c3c"),
        (axes[1], 1, "Top Words in REAL News", "#2ecc71"),
    ]:
        subset_text = " ".join(df[df[label_col] == label_value][text_col].astype(str))
        word_counts = Counter(subset_text.split())
        common = word_counts.most_common(top_n)
        words, counts = zip(*common) if common else ([], [])

        sns.barplot(x=list(counts), y=list(words), ax=ax, color=color)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Frequency")

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, save_name), dpi=150)
    plt.close()
    print(f"Saved: {REPORTS_DIR}/{save_name}")


def plot_subject_breakdown(df, subject_col="subject", save_name="subject_breakdown.png"):
    """
    If the dataset includes a 'subject' column (common in the
    Kaggle Fake/True dataset -- e.g. 'politicsNews', 'worldnews'),
    this plots how articles are distributed across subjects.
    Skipped gracefully if the column doesn't exist.
    """
    if subject_col not in df.columns:
        print(f"Column '{subject_col}' not found -- skipping subject breakdown plot.")
        return

    _ensure_reports_dir()
    plt.figure(figsize=(8, 5))
    order = df[subject_col].value_counts().index
    sns.countplot(data=df, y=subject_col, order=order, hue=subject_col, palette="viridis", legend=False)
    plt.title("Article Count by Subject/Category", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Articles")
    plt.ylabel("Subject")

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, save_name), dpi=150)
    plt.close()
    print(f"Saved: {REPORTS_DIR}/{save_name}")


def generate_full_eda_report(df, text_col="content", cleaned_col="cleaned_content",
                               label_col="label", subject_col="subject"):
    """
    Convenience wrapper that runs ALL EDA plots in one call.
    Called from train_model.py right after loading + cleaning data,
    so every training run automatically produces a fresh set of
    visualizations in reports/.
    """
    print("\n--- Generating EDA Report ---")
    plot_class_distribution(df, label_col=label_col)
    plot_text_length_distribution(df, text_col=text_col, label_col=label_col)
    if cleaned_col in df.columns:
        plot_top_words(df, text_col=cleaned_col, label_col=label_col)
    plot_subject_breakdown(df, subject_col=subject_col)
    print("--- EDA Report Complete. See reports/ folder. ---\n")
