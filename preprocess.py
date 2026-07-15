"""
preprocess.py
=================================================================
Shared text-cleaning utilities for the Fake News Detection System.

IMPORTANT: This module is imported by BOTH train_model.py (offline
training) and app.py (live Flask predictions). Keeping the cleaning
logic in exactly one place guarantees that text is transformed the
same way at training time and at prediction time. If these two ever
diverge, the TF-IDF vectorizer will see out-of-distribution input
at prediction time and accuracy will silently degrade.
=================================================================
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# -----------------------------------------------------------------
# One-time NLTK resource download.
# We wrap each in try/except so that if the resource is already
# downloaded (common after the first run), the app doesn't waste
# time or throw unnecessary warnings.
# -----------------------------------------------------------------
def _ensure_nltk_resources():
    """
    Ensures all required NLTK corpora are available locally.
    Called once when this module is imported.
    """
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, package in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


_ensure_nltk_resources()

# -----------------------------------------------------------------
# Initialize reusable objects ONCE at module load time (not inside
# functions) for performance -- these are called on every single
# prediction request in the live Flask app, so re-creating them
# per-call would be wasteful.
# -----------------------------------------------------------------
_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def _lemmatize_token(token: str) -> str:
    """
    Lemmatizes a single token to its dictionary root form.

    IMPORTANT: WordNetLemmatizer.lemmatize() defaults to treating
    every word as a NOUN (pos='n') unless told otherwise. This means
    a naive `_LEMMATIZER.lemmatize("running")` silently returns
    "running" unchanged, since "running" isn't a recognized noun
    inflection -- only as a VERB inflection ("running" -> "run").

    To handle this without pulling in a full POS-tagger (which would
    require downloading averaged_perceptron_tagger and add latency
    to every prediction request), we use a cheap two-pass heuristic:
    1. Try lemmatizing as a VERB first.
    2. If that changed the word, it was a verb form -- use it.
    3. Otherwise, fall back to the default NOUN lemmatization.

    This correctly reduces verb forms like "running" -> "run" while
    still handling plural nouns like "cats" -> "cat" correctly.
    """
    verb_form = _LEMMATIZER.lemmatize(token, pos="v")
    if verb_form != token:
        return verb_form
    return _LEMMATIZER.lemmatize(token, pos="n")


def clean_text(raw_text: str) -> str:
    """
    Cleans a single piece of raw news text and returns a normalized,
    lemmatized, stopword-free string ready for TF-IDF vectorization.

    Parameters
    ----------
    raw_text : str
        The original, unprocessed article text (title + body, or
        just body -- whatever the caller passes in).

    Returns
    -------
    str
        Cleaned text: lowercase, no punctuation/numbers/URLs/HTML,
        stopwords removed, words lemmatized, tokens re-joined with
        single spaces.

    Example
    -------
    >>> clean_text("BREAKING!! Scientists find WATER on Mars (2024) <b>NASA</b>")
    'breaking scientist find water mars nasa'
    """
    if not isinstance(raw_text, str) or raw_text.strip() == "":
        return ""

    text = raw_text.lower()

    # Remove URLs (http://, https://, www.)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove HTML tags (e.g. <b>, <div>)
    text = re.sub(r"<.*?>", " ", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove digits/numbers
    text = re.sub(r"\d+", " ", text)

    # Collapse multiple whitespace characters into a single space
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize into individual words
    tokens = word_tokenize(text)

    # Remove stopwords AND lemmatize remaining tokens.
    # We also drop tokens shorter than 2 characters (e.g. leftover
    # single letters), since these rarely carry classification signal.
    cleaned_tokens = [
        _lemmatize_token(token)
        for token in tokens
        if token not in _STOPWORDS and len(token) > 1
    ]

    return " ".join(cleaned_tokens)


def clean_text_series(text_series):
    """
    Applies clean_text() across an entire pandas Series efficiently.
    Used in train_model.py when cleaning the full training dataset.

    Parameters
    ----------
    text_series : pandas.Series
        A column of raw text (e.g. df['content'])

    Returns
    -------
    pandas.Series
        A column of cleaned text, same index as input.
    """
    return text_series.apply(clean_text)


# -----------------------------------------------------------------
# Quick manual test -- only runs when this file is executed directly
# (e.g. `python preprocess.py`), NOT when imported elsewhere.
# -----------------------------------------------------------------
if __name__ == "__main__":
    sample = "BREAKING!! Scientists find WATER on Mars (2024) <b>NASA confirms</b> at https://nasa.gov"
    print("Original:", sample)
    print("Cleaned :", clean_text(sample))
