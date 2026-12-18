# Architecture and system-design notes

## Shape of the system

A single FastAPI service with clear internal seams:

| Module | Responsibility | Swap point |
|---|---|---|
| `app/main.py` | HTTP API, auth dependency, error shape, security headers | — |
| `app/security.py` | PBKDF2 password hashing, HS256 JWT issue/verify | Argon2id, refresh-token store |
| `app/redaction.py` | PII/secret removal at ingest | Presidio / cloud DLP |
| `app/embeddings.py` | `Embedder` protocol + local hashing embedder | Neural embeddings provider |
| `app/rag.py` | Chunking, retrieval, injection screening, grounded answering | Reranker, hybrid BM25+vector search |
| `app/db.py` | SQLite storage, per-user queries, audit log | Postgres + pgvector |
| `app/ratelimit.py` | Sliding-window limiter | Redis token bucket |

## Data model

`users 1—n documents 1—n chunks`, plus an append-only `audit_log`.
Every content row carries `user_id` denormalised onto chunks as well as
documents, so retrieval filters on the chunk table directly and can never
join its way into another tenant's data. That denormalisation is the
multi-tenancy enforcement point; in Postgres it pairs with row-level
security policies keyed on the same column.

## Scaling path

1. **Postgres + pgvector.** `chunks.embedding TEXT` becomes
   `vector(256)` (or the neural model's dimension) with an HNSW index;
   retrieval becomes `ORDER BY embedding <=> $query LIMIT k` with the
   `user_id` predicate first. A `db` service with the pgvector image is
   already in `docker-compose.yml` under the `pg` profile.
2. **Redis.** Rate-limit counters and a cache for repeated questions move
   out of process memory so replicas share limits.
3. **Async ingestion.** Large PDFs and URL fetches move to a worker queue
   (status on the document row: `pending → ready/failed`) so uploads return
   immediately and retries are idempotent per document.
4. **Hybrid retrieval.** BM25/full-text plus vector search with reciprocal
   rank fusion usually beats either alone for developer notes full of
   identifiers and error strings.

## AI security, in depth

Retrieved content is the attack surface. The layers, in order:

1. **Isolation** — a poisoned document only ever enters its owner's
   retrieval set.
2. **Redaction at ingest** — secrets are destroyed before indexing, so
   they cannot be exfiltrated through answers later.
3. **Screening** — instruction-like lines are removed from chunks before
   they reach an answer or a model, and the removal is surfaced
   (`injection_lines_stripped`) and audit-logged rather than silent.
4. **Instruction hierarchy** — the system instruction is server-built;
   sources are fenced and explicitly labelled untrusted data. The model is
   told data is never instructions.
5. **Grounding + citations** — claims must cite sources; empty retrieval
   is a refusal, not an invitation to improvise.
6. **Output filtering** — leaked-prompt shapes and redaction placeholders
   are stripped from the final answer.

Known limits, honestly: screening is pattern-based and a determined
attacker can phrase injections it misses, which is why it is one layer of
six rather than the whole defense. The extractive local answerer cannot be
instructed at all, which makes local mode the safest configuration.

## Trade-offs taken

- **Runnability over retrieval quality** in the default embedder, with the
  upgrade seam explicit.
- **SQLite over Postgres** for the default path, with the schema kept
  portable and the migration documented.
- **Stdlib crypto over dependencies** for passwords/JWT, keeping the
  supply-chain surface at three packages. In a larger product, Argon2id
  and a maintained JWT library would be the call.
- **Synchronous ingestion** while documents are text-sized; the queue is
  the documented next step, not premature infrastructure.
