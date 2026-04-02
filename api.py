"""FastAPI wrapper for the multilingual quality scorer.

Provides a REST API to score text datasets without needing the CLI.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from quality_scorer import (
    DEFAULT_WEIGHTS,
    PerplexityScorer,
    compute_composite_score,
    compute_length_stats,
    score_language_confidence,
    score_ngram_diversity,
    score_repetition,
    normalize_perplexity,
)

ppl_scorer: PerplexityScorer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the perplexity model once at startup."""
    global ppl_scorer
    ppl_scorer = PerplexityScorer()
    yield


app = FastAPI(
    title="Multilingual Data Quality Scorer",
    description="Score multilingual text data on 5 quality signals.",
    version="1.0.0",
    lifespan=lifespan,
)


class ScoreRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="List of text samples to score")
    lang: str = Field(..., description="Expected language code (e.g. es, ar, en)")
    weights: dict[str, float] | None = Field(None, description="Custom signal weights")


class SampleResult(BaseModel):
    text_preview: str
    language_confidence: float
    language_match: bool
    perplexity_raw: float
    perplexity_score: float
    repetition_score: float
    length_tokens: int
    length_outlier: bool
    composite_score: float


class ScoreResponse(BaseModel):
    num_samples: int
    avg_composite_score: float
    language_mismatch_count: int
    ngram_diversity_score: float
    samples: list[SampleResult]


@app.get("/")
def root():
    return {
        "name": "Multilingual Data Quality Scorer",
        "version": "1.0.0",
        "endpoints": {
            "/score": "POST - Score text samples",
            "/health": "GET - Check model status",
            "/docs": "GET - Interactive API docs",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": ppl_scorer is not None}


@app.post("/score", response_model=ScoreResponse)
def score_texts(request: ScoreRequest):
    if ppl_scorer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    texts = request.texts
    lang = request.lang
    weights = request.weights or DEFAULT_WEIGHTS.copy()

    tokenizer = ppl_scorer.tokenizer
    diversity_score = score_ngram_diversity(texts)
    length_stats = compute_length_stats(texts, tokenizer)
    outlier_set = set(length_stats.outlier_indices)

    samples = []
    for i, text in enumerate(texts):
        lang_conf, lang_match = score_language_confidence(text, lang)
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
        samples.append(SampleResult(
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

    avg_score = sum(s.composite_score for s in samples) / len(samples)
    mismatch_count = sum(1 for s in samples if not s.language_match)

    return ScoreResponse(
        num_samples=len(texts),
        avg_composite_score=round(avg_score, 2),
        language_mismatch_count=mismatch_count,
        ngram_diversity_score=round(diversity_score, 4),
        samples=samples,
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port)
