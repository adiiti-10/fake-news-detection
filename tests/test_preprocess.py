"""
tests/test_preprocess.py
=================================================================
Unit tests for preprocess.py -- the shared text-cleaning module.

These tests are pure and fast: no database, no Flask app, no
trained model required. Run with:

    pytest tests/test_preprocess.py -v

NOTE: These tests require NLTK's 'stopwords', 'wordnet', and
'punkt' corpora to already be downloaded (see README installation
steps / preprocess.py's _ensure_nltk_resources()).
=================================================================
"""

import sys
import os

# Allow running `pytest` from the project root without install issues
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from preprocess import clean_text, clean_text_series
import pandas as pd


class TestCleanText:
    """Tests for the clean_text() function."""

    def test_lowercases_text(self):
        result = clean_text("HELLO World")
        assert result == result.lower()

    def test_removes_urls(self):
        result = clean_text("Check this out https://example.com/fake-news right now")
        assert "http" not in result
        assert "example" not in result  # domain name gets stripped along with the URL

    def test_removes_html_tags(self):
        result = clean_text("<b>Breaking</b> news <div>today</div>")
        assert "<" not in result and ">" not in result

    def test_removes_punctuation(self):
        result = clean_text("Wow!!! Is this real??? Absolutely not.")
        for ch in "!?.,;:":
            assert ch not in result

    def test_removes_digits(self):
        result = clean_text("The year 2024 saw 500 incidents")
        assert not any(ch.isdigit() for ch in result)

    def test_removes_stopwords(self):
        result = clean_text("This is a test of the system")
        # Common stopwords should not survive cleaning
        for stopword in ["is", "a", "of", "the"]:
            assert stopword not in result.split()

    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_none_input_returns_empty(self):
        assert clean_text(None) == ""

    def test_whitespace_only_returns_empty(self):
        assert clean_text("     ") == ""

    def test_lemmatization_reduces_word_forms(self):
        result = clean_text("The cats are running quickly")
        # 'running' should be lemmatized toward its root form
        tokens = result.split()
        assert "running" not in tokens or "run" in tokens

    def test_short_tokens_removed(self):
        # Single-character leftover tokens should be dropped
        result = clean_text("a b cd efg")
        assert "a" not in result.split()
        assert "b" not in result.split()

    def test_returns_string_type(self):
        assert isinstance(clean_text("Sample text"), str)


class TestCleanTextSeries:
    """Tests for the clean_text_series() batch function."""

    def test_applies_to_full_series(self):
        series = pd.Series(["BREAKING News!!!", "Another Article Here 2024"])
        cleaned = clean_text_series(series)
        assert len(cleaned) == 2
        assert all(isinstance(x, str) for x in cleaned)

    def test_preserves_index(self):
        series = pd.Series(["Text one", "Text two"], index=[10, 20])
        cleaned = clean_text_series(series)
        assert list(cleaned.index) == [10, 20]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
