"""
cache.py — Disk-based caching for API responses and computed results.

Uses joblib.Memory for transparent function-level caching and a simpler
JSON/pickle cache for arbitrary key-value storage.
"""

import json
import pickle
import hashlib
from pathlib import Path
from typing import Any, Optional

from joblib import Memory

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import CACHE_DIR


# ─────────────────────────────────────────────
# joblib Memory (for function-level memoization)
# ─────────────────────────────────────────────
memory = Memory(location=str(CACHE_DIR / "joblib"), verbose=0)


class DiskCache:
    """
    Simple disk-based key-value cache using pickle.

    Usage:
        cache = DiskCache("pubchem_smiles")
        smiles = cache.get("2244")
        if smiles is None:
            smiles = fetch_from_api(2244)
            cache.set("2244", smiles)
    """

    def __init__(self, namespace: str):
        self.cache_dir = CACHE_DIR / namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, key: str) -> Path:
        """Hash the key to a safe filename."""
        hashed = hashlib.sha256(str(key).encode()).hexdigest()[:16]
        return self.cache_dir / f"{hashed}.pkl"

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a cached value, or None if not found."""
        path = self._key_path(key)
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def set(self, key: str, value: Any):
        """Store a value in the cache."""
        path = self._key_path(key)
        with open(path, "wb") as f:
            pickle.dump(value, f)

    def has(self, key: str) -> bool:
        """Check if a key exists in the cache."""
        return self._key_path(key).exists()

    def clear(self):
        """Clear all cached values in this namespace."""
        for f in self.cache_dir.glob("*.pkl"):
            f.unlink()

    def __repr__(self):
        count = len(list(self.cache_dir.glob("*.pkl")))
        return f"DiskCache(namespace='{self.cache_dir.name}', entries={count})"
