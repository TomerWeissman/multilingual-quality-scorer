#!/usr/bin/env python3
"""Multilingual data quality scorer.

Scores text datasets on 5 signals: language detection confidence, perplexity,
repetition ratio, n-gram diversity, and length distribution. Outputs per-sample
scores and a dataset-level summary as JSON.
"""

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import torch
from langdetect import detect_langs
from langdetect.lang_detect_exception import LangDetectException
from tabulate import tabulate
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SampleScore:
    """Per-sample quality breakdown."""
    text_preview: str
    language_confidence: float
    language_match: bool
    perplexity_raw: float
    perplexity_score: float
    repetition_score: float
    length_tokens: int
    length_outlier: bool
    composite_score: float


@dataclass
class DatasetSummary:
    """Dataset-level aggregated stats."""
    num_samples: int
    avg_composite_score: float
    avg_language_confidence: float
    language_mismatch_count: int
    avg_perplexity: float
    avg_repetition_score: float
    ngram_diversity_score: float
    length_mean: float
    length_std: float
    length_outlier_count: int


@dataclass
class QualityReport:
    """Full quality report containing per-sample and dataset-level results."""
    dataset_summary: DatasetSummary
    sample_scores: list[SampleScore]
    weights: dict[str, float]


DEFAULT_WEIGHTS = {
    "language_confidence": 0.15,
    "perplexity": 0.20,
    "repetition": 0.35,
    "diversity": 0.20,
    "length": 0.10,
}


# ---------------------------------------------------------------------------
# Signal 1: Language detection confidence
# ---------------------------------------------------------------------------

def score_language_confidence(text: str, expected_lang: str) -> tuple[float, bool]:
    """Detect language and return (confidence, matches_expected).

    Uses langdetect to identify the most likely language and its probability.
    Returns confidence 0-1 and whether the top detection matches expected_lang.
    """
    try:
        detections = detect_langs(text)
        top = detections[0]
        confidence = top.prob
        matches = top.lang == expected_lang
        return confidence, matches
    except LangDetectException:
        return 0.0, False


# ---------------------------------------------------------------------------
# Signal 2: Perplexity score
# ---------------------------------------------------------------------------

class PerplexityScorer:
    """Compute perplexity using facebook/xglm-564M."""

    def __init__(self, model_name: str = "facebook/xglm-564M", device: Optional[str] = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else
                                  "cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def compute_perplexity(self, text: str, max_length: int = 512) -> float:
        """Return perplexity for a single text sample.

        Lower perplexity means more natural/fluent text. Returns inf for
        samples that can't be tokenized.
        """
        encodings = self.tokenizer(text, return_tensors="pt", truncation=True,
                                   max_length=max_length)
        input_ids = encodings.input_ids.to(self.device)

        if input_ids.size(1) < 2:
            return float("inf")

        with torch.no_grad():
            outputs = self.model(input_ids, labels=input_ids)
            loss = outputs.loss.item()

        return math.exp(loss)


def normalize_perplexity(perplexity: float, cap: float = 1000.0,
                         floor: float = 30.0) -> float:
    """Convert raw perplexity to a 0-1 quality score.

    Natural text typically has perplexity in the 50-500 range. Suspiciously
    low perplexity (<floor) indicates degenerate/repetitive text, so both
    extremes are penalized. The sweet spot maps to scores near 1.
    """
    if perplexity < floor:
        # Penalize suspiciously low perplexity (repetitive/degenerate text)
        return max(0.0, perplexity / floor)
    clamped = min(perplexity, cap)
    return max(0.0, 1.0 - (clamped / cap))


# ---------------------------------------------------------------------------
# Signal 3: Repetition ratio
# ---------------------------------------------------------------------------

def score_repetition(text: str) -> float:
    """Return a 0-1 score where 1 = no repetition, 0 = fully repetitive.

    Measures ratio of repeated 3-grams and 4-grams in the tokenized text.
    High repetition is a signature of machine-translated or synthetic data.
    """
    words = text.lower().split()
    if len(words) < 4:
        return 1.0

    repeated_ratio = 0.0
    for n in (3, 4):
        if len(words) < n:
            continue
        ngrams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
        counts = Counter(ngrams)
        total = len(ngrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        repeated_ratio += repeated / total if total > 0 else 0.0

    # Average over the two n-gram sizes, square to amplify penalty, clamp to [0, 1]
    avg_repetition = repeated_ratio / 2.0
    score = max(0.0, min(1.0, 1.0 - avg_repetition))
    return score ** 2  # Amplify penalty for repetitive text


# ---------------------------------------------------------------------------
# Signal 4: N-gram diversity (dataset-level)
# ---------------------------------------------------------------------------

def score_ngram_diversity(texts: list[str]) -> float:
    """Return dataset-level diversity score 0-1.

    Combines type-token ratio (vocabulary richness) and distinct-2 score
    (fraction of unique bigrams) across all samples.
    """
    all_words: list[str] = []
    for text in texts:
        all_words.extend(text.lower().split())

    if len(all_words) < 2:
        return 0.0

    # Type-token ratio
    ttr = len(set(all_words)) / len(all_words)

    # Distinct-2: fraction of unique bigrams
    bigrams = [tuple(all_words[i:i + 2]) for i in range(len(all_words) - 1)]
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0

    # Weighted combination
    return 0.5 * ttr + 0.5 * distinct_2


# ---------------------------------------------------------------------------
# Signal 5: Length distribution z-score
# ---------------------------------------------------------------------------

@dataclass
class LengthStats:
    """Token-length statistics for a dataset."""
    mean: float
    std: float
    outlier_indices: list[int] = field(default_factory=list)


def compute_length_stats(texts: list[str], tokenizer) -> LengthStats:
    """Compute per-sample token lengths and flag outliers (>2 std devs).

    Returns mean, std, and indices of outlier samples.
    """
    lengths = [len(tokenizer.encode(t)) for t in texts]

    mean_len = sum(lengths) / len(lengths)
    variance = sum((l - mean_len) ** 2 for l in lengths) / len(lengths)
    std_len = math.sqrt(variance) if variance > 0 else 0.0

    outliers = []
    if std_len > 0:
        outliers = [i for i, l in enumerate(lengths)
                    if abs(l - mean_len) > 2 * std_len]

    return LengthStats(mean=mean_len, std=std_len, outlier_indices=outliers)


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------

def compute_composite_score(
    lang_conf: float,
    lang_match: bool,
    perplexity_score: float,
    repetition_score: float,
    diversity_score: float,
    is_length_outlier: bool,
    weights: dict[str, float],
) -> float:
    """Combine individual signals into a 0-100 composite quality score.

    Language mismatch and length outlier status apply penalties on top of
    the weighted combination of continuous signals.
    """
    weighted = (
        weights["language_confidence"] * lang_conf
        + weights["perplexity"] * perplexity_score
        + weights["repetition"] * repetition_score
        + weights["diversity"] * diversity_score
    )

    # Length component: penalize outliers
    length_score = 0.0 if is_length_outlier else 1.0
    weighted += weights["length"] * length_score

    # Penalty for language mismatch
    if not lang_match:
        weighted *= 0.5

    return round(weighted * 100, 2)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_texts(input_path: Path) -> list[str]:
    """Load texts from a JSONL file (one {"text": "..."} per line)."""
    texts = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: skipping invalid JSON on line {line_num}: {e}",
                      file=sys.stderr)
                continue
            if "text" not in obj:
                print(f"Warning: missing 'text' field on line {line_num}",
                      file=sys.stderr)
                continue
            texts.append(obj["text"])
    if not texts:
        print(f"Error: no valid samples found in {input_path}", file=sys.stderr)
        sys.exit(1)
    return texts


def score_dataset(
    texts: list[str],
    expected_lang: str,
    weights: dict[str, float] | None = None,
) -> QualityReport:
    """Run all 5 scoring signals on a dataset and return a full report."""
    weights = weights or DEFAULT_WEIGHTS.copy()

    print("Loading perplexity model (facebook/xglm-564M)...", file=sys.stderr)
    ppl_scorer = PerplexityScorer()
    tokenizer = ppl_scorer.tokenizer

    # Dataset-level signals
    diversity_score = score_ngram_diversity(texts)
    length_stats = compute_length_stats(texts, tokenizer)
    outlier_set = set(length_stats.outlier_indices)

    sample_scores: list[SampleScore] = []
    for i, text in enumerate(texts):
        lang_conf, lang_match = score_language_confidence(text, expected_lang)
        raw_ppl = ppl_scorer.compute_perplexity(text)
        ppl_score = normalize_perplexity(raw_ppl)
        rep_score = score_repetition(text)
        is_outlier = i in outlier_set
        token_len = len(tokenizer.encode(text))

        composite = compute_composite_score(
            lang_conf=lang_conf,
            lang_match=lang_match,
            perplexity_score=ppl_score,
            repetition_score=rep_score,
            diversity_score=diversity_score,
            is_length_outlier=is_outlier,
            weights=weights,
        )

        preview = text[:80] + "..." if len(text) > 80 else text
        sample_scores.append(SampleScore(
            text_preview=preview,
            language_confidence=round(lang_conf, 4),
            language_match=lang_match,
            perplexity_raw=round(raw_ppl, 2),
            perplexity_score=round(ppl_score, 4),
            repetition_score=round(rep_score, 4),
            length_tokens=token_len,
            length_outlier=is_outlier,
            composite_score=composite,
        ))

    avg_composite = sum(s.composite_score for s in sample_scores) / len(sample_scores)
    avg_lang_conf = sum(s.language_confidence for s in sample_scores) / len(sample_scores)
    mismatch_count = sum(1 for s in sample_scores if not s.language_match)
    avg_ppl = sum(s.perplexity_raw for s in sample_scores) / len(sample_scores)
    avg_rep = sum(s.repetition_score for s in sample_scores) / len(sample_scores)

    summary = DatasetSummary(
        num_samples=len(texts),
        avg_composite_score=round(avg_composite, 2),
        avg_language_confidence=round(avg_lang_conf, 4),
        language_mismatch_count=mismatch_count,
        avg_perplexity=round(avg_ppl, 2),
        avg_repetition_score=round(avg_rep, 4),
        ngram_diversity_score=round(diversity_score, 4),
        length_mean=round(length_stats.mean, 2),
        length_std=round(length_stats.std, 2),
        length_outlier_count=len(length_stats.outlier_indices),
    )

    return QualityReport(
        dataset_summary=summary,
        sample_scores=sample_scores,
        weights=weights,
    )


def print_summary(report: QualityReport) -> None:
    """Print a clean summary table to stdout."""
    s = report.dataset_summary
    print("\n" + "=" * 60)
    print("  MULTILINGUAL DATA QUALITY REPORT")
    print("=" * 60)

    summary_table = [
        ["Samples", s.num_samples],
        ["Avg Composite Score", f"{s.avg_composite_score:.2f} / 100"],
        ["Avg Language Confidence", f"{s.avg_language_confidence:.4f}"],
        ["Language Mismatches", s.language_mismatch_count],
        ["Avg Perplexity", f"{s.avg_perplexity:.2f}"],
        ["Avg Repetition Score", f"{s.avg_repetition_score:.4f}"],
        ["N-gram Diversity", f"{s.ngram_diversity_score:.4f}"],
        ["Length Mean (tokens)", f"{s.length_mean:.1f}"],
        ["Length Std Dev", f"{s.length_std:.1f}"],
        ["Length Outliers", s.length_outlier_count],
    ]
    print(tabulate(summary_table, headers=["Metric", "Value"], tablefmt="simple"))

    print(f"\n{'─' * 60}")
    print("  PER-SAMPLE SCORES")
    print(f"{'─' * 60}")

    sample_rows = []
    for i, ss in enumerate(report.sample_scores):
        flags = []
        if not ss.language_match:
            flags.append("LANG")
        if ss.length_outlier:
            flags.append("LEN")
        flag_str = ",".join(flags) if flags else "-"
        sample_rows.append([
            i + 1,
            ss.text_preview[:50] + "..." if len(ss.text_preview) > 50 else ss.text_preview,
            f"{ss.composite_score:.1f}",
            f"{ss.language_confidence:.2f}",
            f"{ss.repetition_score:.2f}",
            flag_str,
        ])

    print(tabulate(sample_rows,
                   headers=["#", "Text", "Score", "LangConf", "RepScore", "Flags"],
                   tablefmt="simple"))
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Score multilingual text data quality on 5 signals."
    )
    parser.add_argument("--input", "-i", type=Path, required=True,
                        help="Path to input JSONL file with {\"text\": \"...\"} per line")
    parser.add_argument("--lang", "-l", type=str, required=True,
                        help="Expected language code (e.g. es, ar, en)")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Path to write JSON report (optional)")
    parser.add_argument("--weights", "-w", type=str, default=None,
                        help="Custom weights as JSON string, e.g. "
                             "'{\"language_confidence\":0.2,\"perplexity\":0.3,"
                             "\"repetition\":0.25,\"diversity\":0.15,\"length\":0.1}'")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    weights = None
    if args.weights:
        try:
            weights = json.loads(args.weights)
        except json.JSONDecodeError as e:
            print(f"Error: invalid weights JSON: {e}", file=sys.stderr)
            sys.exit(1)

    texts = load_texts(args.input)
    report = score_dataset(texts, args.lang, weights)
    print_summary(report)

    if args.output:
        report_dict = asdict(report)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False)
        print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
