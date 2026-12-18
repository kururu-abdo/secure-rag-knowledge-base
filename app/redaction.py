"""PII / secret redaction applied at ingest, before anything is stored or embedded.

Redacting at ingest (not at answer time) means secrets never reach the
database, the vector index, logs, or an LLM provider.
"""
import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("api_key", re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ \-]?){13,16}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+\d{1,3}[ \-]?)?(?:\(?\d{3}\)?[ \-]?)\d{3}[ \-]?\d{4}(?!\d)")),
    ("password_assignment", re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*\S+")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return (redacted_text, counts_by_kind)."""
    counts: dict[str, int] = {}
    for kind, pattern in _PATTERNS:
        def _sub(match: re.Match, kind: str = kind) -> str:
            if kind == "credit_card":
                digits = re.sub(r"\D", "", match.group(0))
                if not (13 <= len(digits) <= 16):
                    return match.group(0)
            counts[kind] = counts.get(kind, 0) + 1
            return f"[REDACTED:{kind}]"

        text = pattern.sub(_sub, text)
    return text, counts
