# Multilingual Data Quality Scorer

A CLI tool that scores multilingual text datasets on 5 quality signals, producing per-sample scores and a dataset-level summary. Designed for data pipeline QA — catch bad translations, synthetic artifacts, and language contamination before they reach your model.

## What It Measures

| Signal | What it catches | Score range |
|--------|----------------|-------------|
| **Language detection confidence** | Wrong-language contamination, code-switched text | 0–1 (langdetect confidence) |
| **Perplexity** | Unnatural/disfluent text, garbled output | 0–1 (inverse of xglm-564M perplexity) |
| **Repetition ratio** | Machine-translation artifacts, copy-paste spam | 0–1 (1 = no repeated n-grams) |
| **N-gram diversity** | Low vocabulary variation across the dataset | 0–1 (TTR + distinct-2) |
| **Length distribution** | Statistical outliers by token count | Binary flag (>2σ from mean) |

These combine into a **composite score (0–100)** with configurable weights.

## Installation

```bash
git clone https://github.com/TomerWeissman/multilingual-quality-scorer.git
cd multilingual-quality-scorer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python quality_scorer.py --input data.jsonl --lang es --output report.json
```

### Arguments

| Flag | Required | Description |
|------|----------|-------------|
| `--input`, `-i` | Yes | Path to JSONL file with `{"text": "..."}` per line |
| `--lang`, `-l` | Yes | Expected language code (e.g. `es`, `ar`, `en`, `fr`) |
| `--output`, `-o` | No | Path to write full JSON report |
| `--weights`, `-w` | No | Custom weights as JSON string (see below) |

### Input format

One JSON object per line with a `text` field:

```jsonl
{"text": "La economía creció un tres por ciento."}
{"text": "El gobierno anunció nuevas medidas."}
```

### Custom weights

Default weights: language_confidence=0.15, perplexity=0.20, repetition=0.35, diversity=0.20, length=0.10

Override with `--weights`:

```bash
python quality_scorer.py -i data.jsonl -l es \
  -w '{"language_confidence":0.1,"perplexity":0.4,"repetition":0.3,"diversity":0.1,"length":0.1}'
```

### Output format

The JSON report contains:

```json
{
  "dataset_summary": {
    "num_samples": 10,
    "avg_composite_score": 78.5,
    "avg_language_confidence": 0.9999,
    "language_mismatch_count": 0,
    "avg_perplexity": 245.3,
    "avg_repetition_score": 0.95,
    "ngram_diversity_score": 0.82,
    "length_mean": 28.5,
    "length_std": 5.2,
    "length_outlier_count": 0
  },
  "sample_scores": [
    {
      "text_preview": "La economía creció...",
      "language_confidence": 0.9999,
      "language_match": true,
      "perplexity_raw": 180.5,
      "perplexity_score": 0.82,
      "repetition_score": 1.0,
      "length_tokens": 15,
      "length_outlier": false,
      "composite_score": 82.3
    }
  ],
  "weights": { ... }
}
```

A summary table is also printed to stdout.

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Tests validate that:
- High-quality Spanish data scores > 70 average
- Low-quality/repetitive data scores < 50 average
- Language mismatches (e.g. English in a Spanish dataset) are flagged

## How This Maps to Real Pipelines

This tool addresses common failure modes in multilingual data pipelines:

- **Web-scraped corpora** often contain wrong-language pages, boilerplate, or garbled text — caught by language detection and perplexity signals
- **Machine-translated datasets** show high n-gram repetition and low lexical diversity — caught by repetition and diversity signals
- **Synthetic/LLM-generated data** tends toward unnaturally uniform length distributions and low perplexity variance — caught by length stats and perplexity spread
- **Data contamination** (e.g. English leaking into a Spanish corpus) is flagged by language mismatch detection

Use this as a pre-training QA gate: score your dataset, filter or review samples below a threshold, and track quality over time.

## Model

Uses [facebook/xglm-564M](https://huggingface.co/facebook/xglm-564M) for perplexity — a small multilingual model that supports 30+ languages. The model is downloaded on first run (~2.3GB).
