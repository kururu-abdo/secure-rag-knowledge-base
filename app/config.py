import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_path: str = os.getenv("DATABASE_PATH", "data/knowledge_base.db")
    jwt_secret: str = os.getenv("JWT_SECRET", "dev-only-change-me-in-production")
    jwt_ttl_seconds: int = int(os.getenv("JWT_TTL_SECONDS", "3600"))
    rate_limit_requests: int = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
    rate_limit_window_seconds: int = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "256"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    max_document_chars: int = int(os.getenv("MAX_DOCUMENT_CHARS", "200000"))
    # Evidence gate: a retrieved chunk must share at least this many content
    # terms with the question before an answer counts as grounded. The local
    # hashing embedder is lexical, so hash collisions alone must never ground
    # an answer (measured in evals/: refusal accuracy was 0/6 without it).
    # Set to 0 when swapping in a neural embedder with a calibrated score
    # threshold instead.
    evidence_min_terms: int = int(os.getenv("EVIDENCE_MIN_TERMS", "2"))
    # Optional OpenAI-compatible provider. Empty key = fully local extractive mode.
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")


settings = Settings()
