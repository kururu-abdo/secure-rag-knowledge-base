"""Tests for the eval metrics, harness, docs-change scenarios and gate."""
import json
from pathlib import Path

from evals import metrics
from evals.harness import (Document, Index, load_corpus, load_golden,
                           run_docs_change_scenarios)
from evals.run import check_gate, evaluate

DATA = Path(__file__).parent.parent / "evals" / "data"


def test_retrieval_metrics():
    retrieved = ["a", "b", "c", "d", "e"]
    assert metrics.hit_at_k(retrieved, ["c"], 1) == 0.0
    assert metrics.hit_at_k(retrieved, ["c"], 3) == 1.0
    assert metrics.recall_at_k(retrieved, ["b", "e", "z"], 5) == 2 / 3
    assert metrics.reciprocal_rank(retrieved, ["c"]) == 1 / 3
    assert metrics.reciprocal_rank(retrieved, ["z"]) == 0.0


def test_fact_coverage_and_citations():
    answer = "FastAPI is built on Starlette and Pydantic. [1]"
    assert metrics.fact_coverage(answer, [["Starlette"], ["Pydantic"]]) == 1.0
    assert metrics.fact_coverage(answer, [["Starlette"], ["Django"]]) == 0.5
    assert metrics.fact_coverage(answer, [["starlette", "django"]]) == 1.0
    assert metrics.citation_precision(["a", "b"], ["a"]) == 0.5
    assert metrics.citation_recall(["a"], ["a", "b"]) == 0.5


def test_unsupported_sentence_rate():
    sources = ["Photosynthesis converts sunlight into chemical energy in plants."]
    assert metrics.unsupported_sentence_rate(
        "Photosynthesis converts sunlight into chemical energy. [1]", sources) == 0.0
    assert metrics.unsupported_sentence_rate(
        "The stock market rose sharply on Tuesday amid banking gains.", sources) == 1.0


def test_cost_and_percentile():
    # 1M input tokens at $0.15 + 1M output at $0.60 = $0.75
    assert metrics.query_cost_usd(1_000_000, 1_000_000, 0.15, 0.60) == 0.75
    assert metrics.percentile([1, 2, 3, 4, 5], 50) == 3
    assert metrics.percentile([], 95) == 0.0
    assert metrics.estimate_tokens("x" * 400) == 100


def test_golden_set_shape():
    golden = load_golden(DATA / "golden.jsonl")
    corpus_ids = {d.id for d in load_corpus(DATA / "corpus.jsonl")}
    assert 40 <= len(golden) <= 60
    types = {g["type"] for g in golden}
    assert {"exact", "paraphrase", "unanswerable", "cross-doc", "arabic"} <= types
    for item in golden:
        assert set(item["expected_doc_ids"]) <= corpus_ids
        if item["answerable"]:
            assert item["expected_facts"] and item["expected_chunk_ids"]


def test_eval_run_meets_thresholds():
    index = Index()
    for doc in load_corpus(DATA / "corpus.jsonl"):
        index.add(doc)
    summary = evaluate(index, load_golden(DATA / "golden.jsonl"))["summary"]
    assert summary["hit@5"] >= 0.85
    assert summary["refusal_accuracy"] == 1.0
    assert summary["cost_per_query_usd_actual_local"] == 0.0
    assert 0 < summary["cost_per_query_usd_modeled_llm"] < 0.01


def test_docs_change_scenarios():
    results = {s["scenario"]: s for s in run_docs_change_scenarios()}
    updated = results["doc_updated"]
    assert updated["stale_answer_served"] is True
    assert updated["correct_after_reindex"] is True
    deleted = results["doc_deleted"]
    assert deleted["answered_before_delete"] is True
    assert deleted["grounded_after_delete"] is False
    assert deleted["cites_deleted_doc_after"] is False
    added = results["doc_added"]
    assert added["grounded_before_add"] is False
    assert added["hit_after_add"] is True
    conflict = results["conflicting_docs"]
    assert conflict["both_sources_cited"] is True
    assert conflict["newest_source"] == "policy-2026"


def test_staleness_is_detectable():
    index = Index()
    index.add(Document(id="d", title="D", content="The price is 10 riyals."))
    assert index.is_stale("d") is False
    index.update_source("d", "The price is 20 riyals.", "2026-12-19T10:00:00Z")
    assert index.is_stale("d") is True
    index.reindex("d")
    assert index.is_stale("d") is False
    assert "20" in index.query("What is the price in riyals?").answer


def test_gate_fails_on_regression_and_budget():
    thresholds = json.loads(
        (DATA.parent / "thresholds.json").read_text())
    good = {"hit@5": 0.91, "mrr": 0.85, "answer_accuracy_fact_coverage": 0.86,
            "refusal_accuracy": 1.0, "cost_per_query_usd_modeled_llm": 0.0001,
            "unsupported_sentence_rate": 0.0, "false_refusal_rate": 0.09}
    assert check_gate(good, thresholds, baseline=good) == []
    regressed = dict(good, **{"hit@5": 0.80})
    assert check_gate(regressed, thresholds, baseline=good)
    pricey = dict(good, cost_per_query_usd_modeled_llm=0.50)
    assert check_gate(pricey, thresholds, baseline=good)
