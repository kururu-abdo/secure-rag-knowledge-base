"""Eval harness: a versioned in-memory index over the app's real pipeline.

The harness deliberately reuses the production code paths — chunking
(`app.rag.chunk_text`), embeddings (`HashingEmbedder`), injection screening
and grounded answering (`app.rag.answer`, including the evidence gate) — so
eval numbers measure the system users actually get, not a parallel demo.

Documents are versioned. `update()` models the production sequence honestly:
the source of truth changes first, the index keeps serving the old version
until `reindex()` runs. That gap is the staleness window, and the
docs-change scenarios measure it instead of pretending it does not exist.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from app import rag
from app.embeddings import HashingEmbedder, cosine

from . import metrics

# Modeled LLM prices (USD per 1M tokens). Defaults mirror a small hosted
# model; override via CLI/env. Local extractive mode always costs $0 actual.
DEFAULT_PRICES = {"input_per_1m": 0.15, "output_per_1m": 0.60, "model": "gpt-4o-mini (modeled)"}


@dataclass
class Document:
    id: str
    title: str
    content: str
    version: int = 1
    updated_at: str = "2026-12-19T00:00:00Z"
    metadata: dict = field(default_factory=dict)


@dataclass
class QueryResult:
    question: str
    retrieved: list[dict]          # chunk dicts, best first
    answer: str
    grounded: bool
    cited_doc_ids: list[str]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd_modeled: float
    cost_usd_actual: float = 0.0   # local extractive mode

    @property
    def retrieved_doc_ids(self) -> list[str]:
        return [c["document_id"] for c in self.retrieved]


class Index:
    """Versioned document store + chunk index with explicit reindexing."""

    def __init__(self, chunk_size: int = 320, chunk_overlap: int = 0,
                 prices: dict | None = None):
        self.embedder = HashingEmbedder()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.prices = prices or dict(DEFAULT_PRICES)
        self.documents: dict[str, Document] = {}   # source of truth
        self._chunks: list[dict] = []              # what retrieval sees
        self._indexed_version: dict[str, int] = {}

    # -- ingestion ---------------------------------------------------------
    def _index_document(self, doc: Document) -> int:
        self._chunks = [c for c in self._chunks if c["document_id"] != doc.id]
        pieces = rag.chunk_text(doc.content, size=self.chunk_size,
                                overlap=self.chunk_overlap)
        for position, text in enumerate(pieces):
            self._chunks.append({
                "chunk_id": f"{doc.id}#{position}",
                "document_id": doc.id,
                "title": doc.title,
                "position": position,
                "text": text,
                "embedding": self.embedder.embed(text),
                "doc_version": doc.version,
            })
        self._indexed_version[doc.id] = doc.version
        return len(pieces)

    def add(self, doc: Document) -> int:
        self.documents[doc.id] = doc
        return self._index_document(doc)

    def update_source(self, doc_id: str, new_content: str, updated_at: str) -> Document:
        """Change the source of truth WITHOUT touching the index (stale window opens)."""
        doc = self.documents[doc_id]
        doc.content = new_content
        doc.version += 1
        doc.updated_at = updated_at
        return doc

    def reindex(self, doc_id: str) -> float:
        """Re-embed one document; returns milliseconds taken."""
        start = time.perf_counter()
        self._index_document(self.documents[doc_id])
        return (time.perf_counter() - start) * 1000

    def delete(self, doc_id: str) -> None:
        self.documents.pop(doc_id, None)
        self._indexed_version.pop(doc_id, None)
        self._chunks = [c for c in self._chunks if c["document_id"] != doc_id]

    def is_stale(self, doc_id: str) -> bool:
        doc = self.documents.get(doc_id)
        return bool(doc) and self._indexed_version.get(doc_id) != doc.version

    # -- querying ----------------------------------------------------------
    def query(self, question: str, top_k: int = 5, min_score: float = 0.05) -> QueryResult:
        start = time.perf_counter()
        query_vector = self.embedder.embed(question)
        scored = sorted(
            ((cosine(query_vector, c["embedding"]), c) for c in self._chunks),
            key=lambda item: item[0], reverse=True,
        )
        retrieved = []
        for score, chunk in scored[:top_k]:
            if score < min_score:
                continue
            clean, hits = rag.screen_injections(chunk["text"])
            retrieved.append({
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "position": chunk["position"],
                "text": clean,
                "score": round(score, 4),
                "injection_lines_stripped": hits,
                "doc_version": chunk["doc_version"],
            })
        result = rag.answer(question, retrieved)
        latency_ms = (time.perf_counter() - start) * 1000
        prompt = rag.build_prompt(question, retrieved) if retrieved else question
        prompt_tokens = metrics.estimate_tokens(prompt)
        completion_tokens = metrics.estimate_tokens(result["answer"])
        return QueryResult(
            question=question,
            retrieved=retrieved,
            answer=result["answer"],
            grounded=result["grounded"],
            cited_doc_ids=[c["document_id"] for c in result["citations"]],
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd_modeled=metrics.query_cost_usd(
                prompt_tokens, completion_tokens,
                self.prices["input_per_1m"], self.prices["output_per_1m"]),
        )


def load_corpus(path: str | Path) -> list[Document]:
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            docs.append(Document(id=row["id"], title=row["title"],
                                 content=row["content"],
                                 version=row.get("version", 1),
                                 updated_at=row.get("updated_at", "2026-12-19T00:00:00Z"),
                                 metadata=row.get("metadata", {})))
    return docs


def load_golden(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ---------------------------------------------------------------------------
# Docs-change scenarios: what actually happens when the corpus moves.
# ---------------------------------------------------------------------------

def scenario_doc_updated() -> dict:
    """Fact changes in source; index serves stale answer until reindex."""
    index = Index()
    index.add(Document(
        id="pricing", title="Pricing",
        content="The Pro plan costs 49 riyals per month and includes unlimited documents.",
        updated_at="2026-12-19T10:00:00Z"))
    index.add(Document(
        id="support", title="Support",
        content="Support replies within one business day on the Pro plan.",
        updated_at="2026-12-19T10:00:00Z"))
    question = "How much does the Pro plan cost per month?"
    before = index.query(question)

    # Source changes at 10:00; reindex job runs at 10:05 (simulated clock).
    index.update_source(
        "pricing",
        "The Pro plan costs 79 riyals per month and includes unlimited documents.",
        updated_at="2026-12-19T10:00:00Z")
    stale_queries = [index.query(question) for _ in range(3)]
    reindex_ms = index.reindex("pricing")
    after = index.query(question)
    return {
        "scenario": "doc_updated",
        "answer_before_change": before.answer,
        "stale_answer_served": all("49" in r.answer for r in stale_queries),
        "stale_queries_served": len(stale_queries),
        "staleness_window_seconds_simulated": 300,
        "reindex_ms": round(reindex_ms, 2),
        "answer_after_reindex": after.answer,
        "correct_after_reindex": "79" in after.answer and "49" not in after.answer,
        "policy": "event-driven reindex on update; until it runs, answers cite "
                  "the old version — version is stored per chunk so staleness is detectable",
    }


def scenario_doc_deleted() -> dict:
    index = Index()
    index.add(Document(
        id="launch", title="Launch",
        content="The internal launch codename is falcon and the launch date is March 3."))
    index.add(Document(
        id="handbook", title="Handbook",
        content="The employee handbook covers leave policy and expense claims."))
    question = "What is the internal launch codename?"
    before = index.query(question)
    index.delete("launch")
    after = index.query(question)
    return {
        "scenario": "doc_deleted",
        "answered_before_delete": before.grounded and "falcon" in before.answer,
        "grounded_after_delete": after.grounded,
        "cites_deleted_doc_after": "launch" in after.cited_doc_ids,
        "answer_after_delete": after.answer,
        "policy": "delete removes chunks synchronously; deleted content can "
                  "never be cited again (no tombstone retrieval)",
    }


def scenario_doc_added() -> dict:
    index = Index()
    index.add(Document(
        id="handbook", title="Handbook",
        content="The employee handbook covers leave policy and expense claims."))
    question = "What is the refund window for annual plans?"
    before = index.query(question)
    index.add(Document(
        id="refunds", title="Refunds",
        content="The refund window for annual plans is 30 days from purchase, "
                "with a full refund to the original payment method."))
    after = index.query(question)
    return {
        "scenario": "doc_added",
        "grounded_before_add": before.grounded,
        "grounded_after_add": after.grounded,
        "hit_after_add": "refunds" in after.retrieved_doc_ids[:3],
        "answer_after_add": after.answer,
        "policy": "new documents are chunked and embedded at ingest, "
                  "retrievable immediately after the write commits",
    }


def scenario_conflicting_docs() -> dict:
    """Two docs disagree; both must surface, newest wins as policy."""
    index = Index()
    index.add(Document(
        id="policy-2025", title="Leave policy 2025",
        content="Annual leave entitlement is 21 days per year for all employees.",
        updated_at="2025-01-01T00:00:00Z",
        metadata={"fact_key": "annual_leave_days", "fact_value": "21"}))
    index.add(Document(
        id="policy-2026", title="Leave policy 2026",
        content="Annual leave entitlement is 25 days per year for all employees.",
        updated_at="2026-01-01T00:00:00Z",
        metadata={"fact_key": "annual_leave_days", "fact_value": "25"}))
    result = index.query("How many days of annual leave entitlement per year?")
    cited = set(result.cited_doc_ids)
    newest = max((index.documents[d] for d in cited if d in index.documents),
                 key=lambda d: d.updated_at, default=None)
    return {
        "scenario": "conflicting_docs",
        "both_sources_cited": {"policy-2025", "policy-2026"} <= cited,
        "answer": result.answer,
        "newest_source": newest.id if newest else None,
        "policy": "surface both citations (never silently pick one in the "
                  "answer text); newest updated_at wins for downstream "
                  "consumers, conflict is visible to the user",
    }


def run_docs_change_scenarios() -> list[dict]:
    return [scenario_doc_updated(), scenario_doc_deleted(),
            scenario_doc_added(), scenario_conflicting_docs()]
