"""Run the golden-set evaluation and enforce the regression gate.

Usage:
    python -m evals.run                 # measure + gate, print report
    python -m evals.run --write-baseline
    python -m evals.run --out-json evals/results/latest.json \
                        --out-md evals/results/latest.md

Exit code is non-zero when any threshold is missed or a gated metric
regresses beyond tolerance versus evals/baseline.json — wire it into CI
exactly like a failing test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import metrics
from .harness import Index, load_corpus, load_golden, run_docs_change_scenarios

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parent


def evaluate(index: Index, golden: list[dict], top_k: int = 5) -> dict:
    rows = []
    for item in golden:
        result = index.query(item["question"], top_k=top_k)
        expected = item["expected_doc_ids"]
        row = {
            "id": item["id"], "type": item["type"], "question": item["question"],
            "answerable": item["answerable"],
            "retrieved_doc_ids": result.retrieved_doc_ids,
            "cited_doc_ids": result.cited_doc_ids,
            "grounded": result.grounded,
            "answer": result.answer,
            "latency_ms": round(result.latency_ms, 2),
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cost_usd_modeled": result.cost_usd_modeled,
        }
        if item["answerable"]:
            row.update({
                "hit@1": metrics.hit_at_k(result.retrieved_doc_ids, expected, 1),
                "hit@3": metrics.hit_at_k(result.retrieved_doc_ids, expected, 3),
                "hit@5": metrics.hit_at_k(result.retrieved_doc_ids, expected, 5),
                "recall@5": metrics.recall_at_k(result.retrieved_doc_ids, expected, 5),
                "mrr": metrics.reciprocal_rank(result.retrieved_doc_ids, expected),
                "fact_coverage": metrics.fact_coverage(result.answer, item["expected_facts"])
                if result.grounded else 0.0,
                "citation_precision": metrics.citation_precision(result.cited_doc_ids, expected),
                "citation_recall": metrics.citation_recall(result.cited_doc_ids, expected),
                "unsupported_rate": metrics.unsupported_sentence_rate(
                    result.answer, [c["text"] for c in result.retrieved])
                if result.grounded else 0.0,
                "false_refusal": 0.0 if result.grounded else 1.0,
            })
        else:
            row["refusal_correct"] = 0.0 if result.grounded else 1.0
        rows.append(row)
    return {"rows": rows, "summary": summarise(rows)}


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def avg(group, key):
        return round(metrics.mean([r[key] for r in group if key in r]), 4)

    summary = {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "hit@1": avg(answerable, "hit@1"),
        "hit@3": avg(answerable, "hit@3"),
        "hit@5": avg(answerable, "hit@5"),
        "recall@5": avg(answerable, "recall@5"),
        "mrr": avg(answerable, "mrr"),
        "answer_accuracy_fact_coverage": avg(answerable, "fact_coverage"),
        "citation_precision": avg(answerable, "citation_precision"),
        "citation_recall": avg(answerable, "citation_recall"),
        "unsupported_sentence_rate": avg(answerable, "unsupported_rate"),
        "false_refusal_rate": avg(answerable, "false_refusal"),
        "refusal_accuracy": avg(unanswerable, "refusal_correct"),
        "cost_per_query_usd_actual_local": 0.0,
        "cost_per_query_usd_modeled_llm": round(
            metrics.mean([r["cost_usd_modeled"] for r in rows]), 6),
        "prompt_tokens_per_query": round(metrics.mean([r["prompt_tokens"] for r in rows]), 1),
        "completion_tokens_per_query": round(
            metrics.mean([r["completion_tokens"] for r in rows]), 1),
        "latency_p50_ms": round(metrics.percentile([r["latency_ms"] for r in rows], 50), 2),
        "latency_p95_ms": round(metrics.percentile([r["latency_ms"] for r in rows], 95), 2),
    }
    by_type = {}
    for qtype in sorted({r["type"] for r in rows}):
        group = [r for r in rows if r["type"] == qtype]
        entry = {"n": len(group)}
        if qtype == "unanswerable":
            entry["refusal_accuracy"] = avg(group, "refusal_correct")
        else:
            entry["hit@5"] = avg(group, "hit@5")
            entry["fact_coverage"] = avg(group, "fact_coverage")
        by_type[qtype] = entry
    summary["by_type"] = by_type
    return summary


GATED_HIGHER_BETTER = ["hit@5", "mrr", "answer_accuracy_fact_coverage", "refusal_accuracy"]
GATED_LOWER_BETTER = ["cost_per_query_usd_modeled_llm", "unsupported_sentence_rate"]


def check_gate(summary: dict, thresholds: dict, baseline: dict | None) -> list[str]:
    failures = []
    for key, minimum in thresholds.get("minimums", {}).items():
        if summary.get(key, 0) < minimum:
            failures.append(f"{key}={summary.get(key)} below threshold {minimum}")
    for key, maximum in thresholds.get("maximums", {}).items():
        if summary.get(key, 0) > maximum:
            failures.append(f"{key}={summary.get(key)} above budget {maximum}")
    if baseline:
        tolerance = thresholds.get("regression_tolerance", 0.02)
        for key in GATED_HIGHER_BETTER:
            if key in baseline and summary[key] < baseline[key] - tolerance:
                failures.append(
                    f"{key} regressed {baseline[key]} -> {summary[key]} "
                    f"(tolerance {tolerance})")
        for key in GATED_LOWER_BETTER:
            if key in baseline and summary[key] > baseline[key] * (1 + tolerance) + 1e-9:
                failures.append(f"{key} regressed {baseline[key]} -> {summary[key]}")
    return failures


def render_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        "# RAG evaluation report",
        "",
        f"Golden set: {s['questions']} questions "
        f"({s['answerable']} answerable, {s['unanswerable']} unanswerable) "
        f"over {report['corpus_docs']} documents / {report['corpus_chunks']} chunks. "
        f"Mode: local extractive (actual cost $0); LLM cost modeled at "
        f"${report['prices']['input_per_1m']}/1M input, "
        f"${report['prices']['output_per_1m']}/1M output tokens "
        f"({report['prices']['model']}).",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Retrieval hit rate@1 | {s['hit@1']:.3f} |",
        f"| Retrieval hit rate@3 | {s['hit@3']:.3f} |",
        f"| Retrieval hit rate@5 | {s['hit@5']:.3f} |",
        f"| Recall@5 | {s['recall@5']:.3f} |",
        f"| MRR | {s['mrr']:.3f} |",
        f"| Answer accuracy (fact coverage) | {s['answer_accuracy_fact_coverage']:.3f} |",
        f"| Citation precision | {s['citation_precision']:.3f} |",
        f"| Citation recall | {s['citation_recall']:.3f} |",
        f"| Unsupported sentence rate (hallucination proxy) | {s['unsupported_sentence_rate']:.3f} |",
        f"| Refusal accuracy (unanswerable) | {s['refusal_accuracy']:.3f} |",
        f"| False refusal rate (answerable) | {s['false_refusal_rate']:.3f} |",
        f"| Cost / query (actual, local) | ${s['cost_per_query_usd_actual_local']:.6f} |",
        f"| Cost / query (modeled LLM) | ${s['cost_per_query_usd_modeled_llm']:.6f} |",
        f"| Tokens / query (prompt + completion) | "
        f"{s['prompt_tokens_per_query']:.0f} + {s['completion_tokens_per_query']:.0f} |",
        f"| Latency p50 / p95 (local) | {s['latency_p50_ms']:.1f} ms / {s['latency_p95_ms']:.1f} ms |",
        "",
        "## Breakdown by query type",
        "",
        "| Type | n | Hit@5 | Fact coverage | Refusal accuracy |",
        "|---|---|---|---|---|",
    ]
    for qtype, entry in s["by_type"].items():
        lines.append(
            f"| {qtype} | {entry['n']} | {entry.get('hit@5', '—')} | "
            f"{entry.get('fact_coverage', '—')} | {entry.get('refusal_accuracy', '—')} |")
    lines += ["", "## What happens when the docs change", "",
              "| Scenario | Result |", "|---|---|"]
    for scenario in report["docs_change"]:
        name = scenario["scenario"]
        if name == "doc_updated":
            result = (f"stale answer served for {scenario['stale_queries_served']} queries "
                      f"over a simulated {scenario['staleness_window_seconds_simulated']}s "
                      f"window; correct after reindex "
                      f"({scenario['reindex_ms']} ms): {scenario['correct_after_reindex']}")
        elif name == "doc_deleted":
            result = (f"grounded after delete: {scenario['grounded_after_delete']}; "
                      f"cites deleted doc: {scenario['cites_deleted_doc_after']}")
        elif name == "doc_added":
            result = (f"grounded before add: {scenario['grounded_before_add']}; "
                      f"hit in top-3 after add: {scenario['hit_after_add']}")
        else:
            result = (f"both sources cited: {scenario['both_sources_cited']}; "
                      f"newest source: {scenario['newest_source']}")
        lines.append(f"| {name} | {result} |")
    lines += ["", "## Gate", ""]
    if report["gate_failures"]:
        lines += [f"- FAIL: {f}" for f in report["gate_failures"]]
    else:
        lines.append("- PASS: all thresholds met, no regression vs baseline.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG golden-set evaluation + regression gate")
    parser.add_argument("--corpus", default=str(DATA / "corpus.jsonl"))
    parser.add_argument("--golden", default=str(DATA / "golden.jsonl"))
    parser.add_argument("--thresholds", default=str(ROOT / "thresholds.json"))
    parser.add_argument("--baseline", default=str(ROOT / "baseline.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-json")
    parser.add_argument("--out-md")
    parser.add_argument("--write-baseline", action="store_true",
                        help="store current summary as the new baseline")
    args = parser.parse_args(argv)

    prices = {
        "input_per_1m": float(os.getenv("EVAL_INPUT_PRICE_PER_1M", "0.15")),
        "output_per_1m": float(os.getenv("EVAL_OUTPUT_PRICE_PER_1M", "0.60")),
        "model": os.getenv("EVAL_PRICE_MODEL", "gpt-4o-mini (modeled)"),
    }
    index = Index(prices=prices)
    docs = load_corpus(args.corpus)
    for doc in docs:
        index.add(doc)
    golden = load_golden(args.golden)
    evaluated = evaluate(index, golden, top_k=args.top_k)
    thresholds = json.loads(Path(args.thresholds).read_text()) \
        if Path(args.thresholds).exists() else {}
    baseline = json.loads(Path(args.baseline).read_text()) \
        if Path(args.baseline).exists() and not args.write_baseline else None
    failures = check_gate(evaluated["summary"], thresholds, baseline)
    report = {
        "corpus_docs": len(docs),
        "corpus_chunks": len(index._chunks),
        "prices": prices,
        "summary": evaluated["summary"],
        "docs_change": run_docs_change_scenarios(),
        "gate_failures": failures,
        "rows": evaluated["rows"],
    }
    markdown = render_markdown(report)
    print(markdown)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(markdown)
    if args.write_baseline:
        Path(args.baseline).write_text(
            json.dumps(evaluated["summary"], ensure_ascii=False, indent=2))
        print(f"Baseline written to {args.baseline}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
