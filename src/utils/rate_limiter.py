"""
rate_limiter.py — Token-bucket rate limiter for API calls.

Usage:
    limiter = RateLimiter(requests_per_second=5)
    for item in items:
        limiter.wait()
        response = requests.get(url)
"""

import time
import threading


class RateLimiter:
    """Thread-safe token-bucket rate limiter."""

    def __init__(self, requests_per_second: float = 5.0):
        self.rate = requests_per_second
        self.min_interval = 1.0 / requests_per_second
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self):
        """Block until it is safe to make the next request."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                sleep_time = self.min_interval - elapsed
                time.sleep(sleep_time)
            self._last_call = time.monotonic()

    def __repr__(self):
        return f"RateLimiter(rate={self.rate}/s)"
