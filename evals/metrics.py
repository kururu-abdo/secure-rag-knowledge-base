"""Pure metric functions for RAG evaluation. No I/O, unit-tested directly."""
from __future__ import annotations

import math
import re

from app.embeddings import tokenize

_STOPWORDS = set(
    "what is the a an how do does which why when where who are can i in of to "
    "for on and or it its with from that this be as at by ما هي كيف كم من في على أن هل".split()
)


def content_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 1}


def hit_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """1.0 if any expected doc appears in the top-k retrieved docs."""
    if not expected_doc_ids:
        return 0.0
    return 1.0 if set(retrieved_doc_ids[:k]) & set(expected_doc_ids) else 0.0


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    if not expected_doc_ids:
        return 0.0
    found = set(retrieved_doc_ids[:k]) & set(expected_doc_ids)
    return len(found) / len(set(expected_doc_ids))


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / rank
    return 0.0


def fact_coverage(answer: str, expected_facts: list[list[str]]) -> float:
    """Fraction of fact groups present in the answer.

    Each fact is a group of acceptable alternatives (synonyms / language
    variants); the fact counts as covered if any alternative appears,
    case-insensitively, in the answer.
    """
    if not expected_facts:
        return 1.0
    lowered = answer.lower()
    covered = sum(
        1 for alternatives in expected_facts
        if any(alt.lower() in lowered for alt in alternatives)
    )
    return covered / len(expected_facts)


def citation_precision(cited_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    if not cited_doc_ids:
        return 0.0
    return sum(1 for d in cited_doc_ids if d in expected_doc_ids) / len(cited_doc_ids)


def citation_recall(cited_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    if not expected_doc_ids:
        return 0.0
    return len(set(cited_doc_ids) & set(expected_doc_ids)) / len(set(expected_doc_ids))


def unsupported_sentence_rate(answer: str, retrieved_texts: list[str]) -> float:
    """Hallucination proxy: share of answer sentences not supported by sources.

    A sentence is supported when at least half of its content terms appear
    in the retrieved chunks. Extractive answers score ~0 by construction;
    a generative model that invents facts scores higher. This is a proxy,
    not a proof — see docs/EVALS.md for limits.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", answer.replace("\n", " ")) if s.strip()]
    sentences = [re.sub(r"\[\d+\]", "", s).strip() for s in sentences]
    sentences = [s for s in sentences if content_terms(s)]
    if not sentences:
        return 0.0
    source_terms: set[str] = set()
    for text in retrieved_texts:
        source_terms |= content_terms(text)
    unsupported = 0
    for sentence in sentences:
        terms = content_terms(sentence)
        if terms and len(terms & source_terms) / len(terms) < 0.5:
            unsupported += 1
    return unsupported / len(sentences)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token for English, conservative)."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def query_cost_usd(prompt_tokens: int, completion_tokens: int,
                   input_price_per_1m: float, output_price_per_1m: float) -> float:
    return (prompt_tokens * input_price_per_1m
            + completion_tokens * output_price_per_1m) / 1_000_000


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100) * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
