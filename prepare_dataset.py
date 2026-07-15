"""
prepare_dataset.py
=================================================================
STEP 1 of the ML pipeline: Dataset preparation.

Responsibilities:
1. Load raw Fake.csv and True.csv from the dataset/ folder
2. Label them (0 = FAKE, 1 = REAL)
3. Merge title + text into a single 'content' column
4. Combine both classes into one DataFrame and shuffle
5. Clean the text using preprocess.clean_text()
6. Generate EDA visualizations (saved to reports/)
7. Save the final processed DataFrame to dataset/processed_data.csv

Run this ONCE before train_model.py (Phase 3):
    python prepare_dataset.py
=================================================================
"""

import os
import pandas as pd

from preprocess import clean_text_series
from utils.eda_utils import generate_full_eda_report

# -----------------------------------------------------------------
# Configuration / file paths
# -----------------------------------------------------------------
DATASET_DIR = "dataset"
FAKE_CSV_PATH = os.path.join(DATASET_DIR, "Fake.csv")
TRUE_CSV_PATH = os.path.join(DATASET_DIR, "True.csv")
PROCESSED_CSV_PATH = os.path.join(DATASET_DIR, "processed_data.csv")


def load_raw_datasets():
    """
    Loads Fake.csv and True.csv from disk.

    Returns
    -------
    tuple(pandas.DataFrame, pandas.DataFrame)
        (fake_df, true_df) -- raw, unlabeled DataFrames

    Raises
    ------
    FileNotFoundError
        If either CSV is missing, with a clear message telling the
        user exactly where to place the files.
    """
    if not os.path.exists(FAKE_CSV_PATH):
        raise FileNotFoundError(
            f"Could not find '{FAKE_CSV_PATH}'. Please download the "
            f"Fake and Real News dataset and place Fake.csv inside the "
            f"'{DATASET_DIR}/' folder."
        )
    if not os.path.exists(TRUE_CSV_PATH):
        raise FileNotFoundError(
            f"Could not find '{TRUE_CSV_PATH}'. Please download the "
            f"Fake and Real News dataset and place True.csv inside the "
            f"'{DATASET_DIR}/' folder."
        )

    fake_df = pd.read_csv(FAKE_CSV_PATH)
    true_df = pd.read_csv(TRUE_CSV_PATH)

    print(f"Loaded Fake.csv: {fake_df.shape[0]} rows")
    print(f"Loaded True.csv: {true_df.shape[0]} rows")

    return fake_df, true_df


def label_and_merge(fake_df, true_df):
    """
    Assigns labels (0=FAKE, 1=REAL), combines the title and text
    columns into a single 'content' column, concatenates both
    DataFrames, and shuffles the result.

    Shuffling is CRITICAL here: without it, the combined DataFrame
    would have all FAKE rows first followed by all REAL rows, which
    could bias any subsequent train/test split if not using
    stratification, and makes manual inspection/debugging harder.

    Parameters
    ----------
    fake_df, true_df : pandas.DataFrame
        Raw DataFrames loaded from CSV.

    Returns
    -------
    pandas.DataFrame
        Combined, labeled, shuffled DataFrame with columns:
        ['content', 'label', 'subject' (if present)]
    """
    fake_df = fake_df.copy()
    true_df = true_df.copy()

    fake_df["label"] = 0  # FAKE
    true_df["label"] = 1  # REAL

    # Merge title + text into one 'content' field.
    # Some dataset versions may not have both columns -- handle gracefully.
    for df in (fake_df, true_df):
        if "title" in df.columns and "text" in df.columns:
            df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
        elif "text" in df.columns:
            df["content"] = df["text"].fillna("")
        else:
            raise ValueError(
                "Expected a 'text' column (optionally with 'title') in the dataset. "
                f"Found columns: {list(df.columns)}"
            )

    # Keep only the columns we need going forward
    keep_cols = ["content", "label"]
    if "subject" in fake_df.columns:
        keep_cols.append("subject")

    combined_df = pd.concat(
        [fake_df[keep_cols], true_df[keep_cols]],
        axis=0,
        ignore_index=True,
    )

    # Shuffle thoroughly (frac=1 means "sample 100% of rows", i.e. shuffle all)
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Combined dataset shape: {combined_df.shape}")
    print(f"Class balance:\n{combined_df['label'].value_counts()}")

    return combined_df


def remove_duplicates_and_nulls(df):
    """
    Cleans up structural data-quality issues before ML processing:
    - Drops rows where 'content' is null or empty/whitespace-only
    - Drops exact duplicate articles (common in scraped news datasets)

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame with a reset index.
    """
    before = len(df)

    df = df.dropna(subset=["content"])
    df = df[df["content"].str.strip() != ""]
    df = df.drop_duplicates(subset=["content"])

    after = len(df)
    print(f"Removed {before - after} null/duplicate rows ({before} -> {after})")

    return df.reset_index(drop=True)


def main():
    """
    Orchestrates the full dataset preparation pipeline end-to-end.
    """
    print("=" * 60)
    print("FAKE NEWS DETECTION -- DATASET PREPARATION")
    print("=" * 60)

    # Step 1: Load raw data
    fake_df, true_df = load_raw_datasets()

    # Step 2: Label, merge title+text, combine, shuffle
    combined_df = label_and_merge(fake_df, true_df)

    # Step 3: Remove nulls/duplicates
    combined_df = remove_duplicates_and_nulls(combined_df)

    # Step 4: Clean text (lowercase, remove punctuation/stopwords, lemmatize)
    print("\nCleaning text (this may take a few minutes on the full dataset)...")
    combined_df["cleaned_content"] = clean_text_series(combined_df["content"])

    # Drop any rows that became empty after cleaning (e.g. articles
    # that were ONLY stopwords/punctuation -- rare but possible)
    combined_df = combined_df[combined_df["cleaned_content"].str.strip() != ""]
    combined_df = combined_df.reset_index(drop=True)

    # Step 5: Generate EDA visualizations BEFORE saving,
    # so reports/ reflects the exact final dataset used for training
    generate_full_eda_report(
        combined_df,
        text_col="content",
        cleaned_col="cleaned_content",
        label_col="label",
        subject_col="subject",
    )

    # Step 6: Save processed data for train_model.py to consume
    combined_df.to_csv(PROCESSED_CSV_PATH, index=False)
    print(f"\nSaved processed dataset to: {PROCESSED_CSV_PATH}")
    print(f"Final shape: {combined_df.shape}")
    print("\nDataset preparation complete. Next step: run train_model.py")


if __name__ == "__main__":
    main()
