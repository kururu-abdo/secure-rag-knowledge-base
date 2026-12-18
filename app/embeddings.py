"""Local, dependency-free embeddings with a provider-ready interface.

The default embedder is a hashed bag-of-words (feature hashing with signed
hashes and sublinear term frequency). It needs no API key, no model download
and no network, so the whole system runs and tests offline. It is weaker
than a neural embedding model — that trade-off is deliberate for a runnable
reference implementation, and `Embedder` is the seam where a real provider
(OpenAI, Voyage, a local sentence-transformer, ...) drops in without
touching retrieval, storage or the API.
"""
import hashlib
import math
import re
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9\u0600-\u06FF]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        counts: dict[str, int] = {}
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            digest = hashlib.sha256(token.encode()).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both sides are L2-normalised
