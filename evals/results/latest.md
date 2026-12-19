# RAG evaluation report

Golden set: 50 questions (44 answerable, 6 unanswerable) over 12 documents / 24 chunks. Mode: local extractive (actual cost $0); LLM cost modeled at $0.15/1M input, $0.6/1M output tokens (gpt-4o-mini (modeled)).

| Metric | Value |
|---|---|
| Retrieval hit rate@1 | 0.818 |
| Retrieval hit rate@3 | 0.886 |
| Retrieval hit rate@5 | 0.909 |
| Recall@5 | 0.909 |
| MRR | 0.854 |
| Answer accuracy (fact coverage) | 0.864 |
| Citation precision | 0.617 |
| Citation recall | 0.886 |
| Unsupported sentence rate (hallucination proxy) | 0.000 |
| Refusal accuracy (unanswerable) | 1.000 |
| False refusal rate (answerable) | 0.091 |
| Cost / query (actual, local) | $0.000000 |
| Cost / query (modeled LLM) | $0.000118 |
| Tokens / query (prompt + completion) | 477 + 78 |
| Latency p50 / p95 (local) | 1.0 ms / 1.2 ms |

## Breakdown by query type

| Type | n | Hit@5 | Fact coverage | Refusal accuracy |
|---|---|---|---|---|
| arabic | 4 | 0.5 | 0.5 | — |
| cross-doc | 4 | 0.75 | 0.75 | — |
| exact | 16 | 1.0 | 0.9375 | — |
| exact-term | 5 | 1.0 | 1.0 | — |
| paraphrase | 15 | 0.9333 | 0.8667 | — |
| unanswerable | 6 | — | — | 1.0 |

## What happens when the docs change

| Scenario | Result |
|---|---|
| doc_updated | stale answer served for 3 queries over a simulated 300s window; correct after reindex (0.07 ms): True |
| doc_deleted | grounded after delete: False; cites deleted doc: False |
| doc_added | grounded before add: False; hit in top-3 after add: True |
| conflicting_docs | both sources cited: True; newest source: policy-2026 |

## Gate

- PASS: all thresholds met, no regression vs baseline.
