"""Tests for the multilingual quality scorer.

Validates that high-quality data scores well, low-quality data scores poorly,
and language mismatches are correctly detected.
"""

from pathlib import Path

import pytest

from quality_scorer import (
    load_texts,
    score_dataset,
    score_language_confidence,
    score_repetition,
    score_ngram_diversity,
)

SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


@pytest.fixture(scope="module")
def high_quality_report():
    """Score the high-quality Spanish dataset once for all tests."""
    texts = load_texts(SAMPLE_DIR / "high_quality_es.jsonl")
    return score_dataset(texts, "es")


@pytest.fixture(scope="module")
def low_quality_report():
    """Score the low-quality Spanish dataset once for all tests."""
    texts = load_texts(SAMPLE_DIR / "low_quality_es.jsonl")
    return score_dataset(texts, "es")


@pytest.fixture(scope="module")
def mixed_ar_report():
    """Score the mixed Arabic dataset once for all tests."""
    texts = load_texts(SAMPLE_DIR / "mixed_ar.jsonl")
    return score_dataset(texts, "ar")


class TestCompositeScores:
    """Validate that composite scores reflect data quality."""

    def test_high_quality_scores_above_70(self, high_quality_report):
        avg = high_quality_report.dataset_summary.avg_composite_score
        assert avg > 70, f"High quality avg {avg} should be > 70"

    def test_low_quality_scores_below_50(self, low_quality_report):
        avg = low_quality_report.dataset_summary.avg_composite_score
        assert avg < 50, f"Low quality avg {avg} should be < 50"

    def test_high_beats_low(self, high_quality_report, low_quality_report):
        high_avg = high_quality_report.dataset_summary.avg_composite_score
        low_avg = low_quality_report.dataset_summary.avg_composite_score
        assert high_avg > low_avg, (
            f"High quality ({high_avg}) should beat low quality ({low_avg})"
        )


class TestLanguageMismatch:
    """Validate language mismatch detection."""

    def test_high_quality_no_mismatches(self, high_quality_report):
        count = high_quality_report.dataset_summary.language_mismatch_count
        assert count == 0, f"Expected 0 mismatches in clean Spanish data, got {count}"

    def test_low_quality_has_mismatches(self, low_quality_report):
        """Low quality file has English/Latin samples that shouldn't match 'es'."""
        count = low_quality_report.dataset_summary.language_mismatch_count
        assert count > 0, "Expected mismatches in low quality data with non-Spanish samples"

    def test_mixed_ar_has_english_mismatch(self, mixed_ar_report):
        """The mixed Arabic file contains an English sentence."""
        count = mixed_ar_report.dataset_summary.language_mismatch_count
        assert count >= 1, "Expected at least 1 language mismatch in mixed Arabic data"


class TestIndividualSignals:
    """Unit tests for individual scoring functions."""

    def test_language_confidence_spanish(self):
        conf, match = score_language_confidence(
            "El gobierno anunció un plan integral para mejorar la infraestructura.", "es"
        )
        assert conf > 0.5
        assert match is True

    def test_language_confidence_mismatch(self):
        conf, match = score_language_confidence(
            "The cat sat on the mat.", "es"
        )
        assert match is False

    def test_repetition_no_repeats(self):
        score = score_repetition("cada palabra en esta oración es completamente diferente y única")
        assert score > 0.8

    def test_repetition_high_repeats(self):
        score = score_repetition("bueno bueno bueno bueno bueno bueno bueno bueno")
        assert score < 0.5

    def test_ngram_diversity_varied(self):
        texts = [
            "primera oración con vocabulario diverso",
            "segunda frase usando palabras diferentes completamente",
            "tercera expresión lingüística original sin repeticiones",
        ]
        score = score_ngram_diversity(texts)
        assert score > 0.5

    def test_ngram_diversity_monotone(self):
        texts = ["la misma frase repetida"] * 10
        score = score_ngram_diversity(texts)
        assert score < 0.5
