# Evals: proving production thinking, not demo thinking

Most RAG demos show one good answer. Production systems have to answer, on
every change: *did retrieval get worse? are answers still grounded? what
does a query cost? what happens when the documents change underneath us?*
This document describes the evaluation system that answers those questions
for this repository, what it measures, and — honestly — what it cannot.

## Run it

```bash
python -m evals.run                     # measure + regression gate
python -m evals.run --out-json evals/results/latest.json \
                    --out-md   evals/results/latest.md
python -m evals.run --write-baseline    # accept current numbers as baseline
python -m pytest tests/test_evals.py -q # tests for the metrics themselves
```

No API key, no network: the harness runs the production pipeline (chunking,
hashing embeddings, injection screening, evidence gate, extractive
answering) offline in well under a second. Exit code is non-zero when the
gate fails, so CI treats a retrieval regression like a failing test.

## Golden dataset

`evals/data/corpus.jsonl` — 12 documents, 24 chunks after chunking
(FastAPI, pgvector, Flutter offline sync, JWT, rate limiting, Docker,
Redis, NOQTA logistics, Arabic RTL, prompt injection, embeddings, CI).

`evals/data/golden.jsonl` — 50 questions, each row:

```json
{"id": "q01", "question": "What is FastAPI built on?", "type": "exact",
 "expected_doc_ids": ["fastapi-basics"],
 "expected_chunk_ids": ["fastapi-basics#0"],
 "expected_facts": [["Starlette"], ["Pydantic"]],
 "answerable": true}
```

`expected_facts` is a list of fact groups; each group lists acceptable
alternatives (synonyms, Arabic/English variants), so scoring does not
punish wording. Query types are deliberate, because aggregate scores hide
weaknesses: **exact** (16), **paraphrase** (15), **exact-term** (5,
error-code-style terms), **cross-doc** (4), **arabic** (4, including
Arabic questions over English documents), **unanswerable** (6 — the
corpus must *not* answer these).

## Metrics

| Layer | Metrics | Why |
|---|---|---|
| Retrieval | hit rate@1/3/5, recall@5, MRR | If the right chunk is not retrieved, no prompt saves you |
| Answer | fact coverage, citation precision/recall | Grounded *and* correct, with citations that point at the right source |
| Safety | refusal accuracy, false-refusal rate, unsupported-sentence rate | Refusing the unanswerable without refusing everything; hallucination proxy |
| Cost | prompt/completion tokens, $/query actual + modeled, latency p50/p95 | A RAG system you cannot price is a demo |

Cost accounting: local extractive mode costs **$0 actual**. Modeled LLM
cost uses a configurable price table (`EVAL_INPUT_PRICE_PER_1M`,
`EVAL_OUTPUT_PRICE_PER_1M`; defaults $0.15/$0.60 per 1M tokens, a small
hosted model) applied to estimated tokens (~4 chars/token). When a real
provider is configured, replace estimates with the provider's usage field —
the harness structure already separates prompt/completion tokens.

## Measured results (2026-12-19, local mode)

50 questions over 12 docs / 24 chunks. Full report:
[evals/results/latest.md](../evals/results/latest.md).

| Metric | Value |
|---|---|
| Hit rate@1 / @3 / @5 | 0.818 / 0.886 / **0.909** |
| MRR | 0.854 |
| Answer accuracy (fact coverage) | 0.864 |
| Citation precision / recall | 0.617 / 0.886 |
| Refusal accuracy (unanswerable) | **1.000** |
| False refusal rate | 0.091 |
| Unsupported sentence rate | 0.000 |
| Cost/query actual (local) | $0.000000 |
| Cost/query modeled LLM | $0.000118 (≈477 prompt + 78 completion tokens) |
| Latency p50 / p95 | ~1.0 ms / ~1.2 ms |

Breakdown is where the honesty lives: exact and exact-term queries are
1.000 hit@5; paraphrase 0.933; cross-doc 0.750; **Arabic 0.500** — Arabic
questions over English documents fail because a lexical hashing embedder
has no cross-lingual semantics. That is the single clearest argument for
the neural-embedder roadmap item, and the eval proves it with a number
instead of an opinion.

## What the evals caught (and fixed)

First run, before any tuning: hit@5 was already 0.909, but **refusal
accuracy was 0/6**. Hash collisions retrieve *something* above the score
threshold for almost any question, so unanswerable questions got grounded-
looking answers. The fix is now in production code, not just the harness:

- **Evidence gate** (`app/rag.py`, `EVIDENCE_MIN_TERMS=2`): a retrieved
  chunk must share real content terms with the question before an answer
  counts as grounded. Refusal accuracy 0/6 → 6/6, at a measured cost of
  9.1% false refusals on answerable questions (mostly cross-lingual).
- **Cite only used sources**: extractive answers previously cited every
  retrieved chunk. Now a source is cited only when its sentences are
  actually quoted — citation precision is meaningful instead of inflated.

With a neural embedder, the evidence gate should be replaced by a
calibrated score threshold; the gate is one env var (`EVIDENCE_MIN_TERMS=0`)
and the eval suite is how you would prove the replacement is better.

## What happens when the docs change

Scenario tests in `evals/harness.py`, run on every eval:

| Scenario | Behavior measured |
|---|---|
| Doc updated | Source changes first, index keeps serving the **stale** answer until reindex — 3 stale queries over a simulated 300 s window in the scenario; correct immediately after reindex (~0.1 ms for one doc). Chunk rows carry `doc_version`, so staleness is detectable, not silent |
| Doc deleted | Chunks removed synchronously; afterwards the question is refused and the deleted doc is **never cited** |
| Doc added | Refusal before ingest; hit in top-3 and grounded answer immediately after |
| Conflicting docs | **Both** sources cited in the answer (never silently pick one); newest `updated_at` identified as the policy winner for downstream consumers |

Production policy this implies: reindex is event-driven on document update
(the staleness window is however long that job takes — measure it, alert on
it), deletes are synchronous, and conflicts are surfaced to the user with
both citations rather than resolved invisibly by ranking luck.

## Regression gate

`evals/thresholds.json` sets absolute floors/budgets (hit@5 ≥ 0.85,
MRR ≥ 0.75, fact coverage ≥ 0.65, refusal ≥ 0.80, modeled cost ≤ $0.01,
unsupported ≤ 0.10, false refusal ≤ 0.15). `evals/baseline.json` stores the
last accepted summary; gated metrics may not regress beyond a 0.02
tolerance (cost/unsupported: +2% relative). `--write-baseline` is the
explicit, reviewable act of accepting new numbers — it belongs in the same
pull request as the change that moved them.

## Limitations (read before quoting numbers)

- **Small corpus.** 12 documents is a regression suite, not a benchmark.
  Hit rates will drop on a real corpus; the value is catching *changes*.
- **Lexical embedder.** Numbers measure this embedder. Paraphrase and
  cross-lingual weakness is expected and quantified above.
- **Fact coverage is keyword-based.** It misses correct answers phrased
  with unlisted synonyms and can credit a lucky keyword. Alternatives in
  the golden set mitigate, not eliminate, this.
- **Unsupported-sentence rate is a proxy.** Extractive answers score 0 by
  construction; it becomes meaningful with a generative model, and even
  then it is a smoke alarm, not a proof of grounding.
- **Modeled cost is modeled.** Token estimates and list prices, not an
  invoice. Latency is local CPU on a tiny index, not production p95.
- **Golden set is authored, not sampled from real users.** Next step in a
  real deployment: mine production questions (with consent + redaction),
  label expected sources, and grow the set where failures actually occur.
