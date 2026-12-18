"""In-memory sliding-window rate limiter.

Fine for a single instance; behind multiple replicas this moves to Redis
with the same interface (see docs/ARCHITECTURE.md).
"""
import threading
import time
from collections import defaultdict, deque

from .config import settings


class RateLimiter:
    def __init__(self, limit: int | None = None, window: int | None = None):
        self.limit = limit or settings.rate_limit_requests
        self.window = window or settings.rate_limit_window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= now - self.window:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False, max(1, int(self.window - (now - bucket[0])) + 1)
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
