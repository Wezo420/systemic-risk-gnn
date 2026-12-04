"""
systemic_risk/data/cache.py
============================
A tiny, dependency-free, namespaced JSON disk cache shared by every
network-backed data source (Tiingo, FDIC, FRED, BIS, and the optional
extras such as SEC EDGAR / Groq / Tavily).

Why a shared cache matters
--------------------------
Every source hits a live, rate-limited third-party endpoint (Tiingo's
free tier allows only a few hundred requests per hour; SEC and FDIC ask
callers to be considerate). Historical data for a closed date range is
immutable, so re-fetching it on every training run would be slow,
wasteful and impolite. Caching also makes experiments reproducible:
once the cache is populated, a run never silently changes because an
upstream vendor revised a value.

This is deliberately NOT a general-purpose caching library (no LRU
eviction, no TTL-based expiry by default): every dataset here is
either immutable once published (a specific day's news headlines, a
specific 10-K's text, a specific quarter's transcript) or safe to
treat as such for the lifetime of one research/training run. Callers
that DO want freshness (e.g. "today's" headlines while today is still
in progress) pass `ttl_seconds` explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional


class DiskCache:
    """
    Namespaced, JSON-backed disk cache. One physical file per key
    (rather than one big JSON blob) so concurrent callers touching
    different keys never race on the same file, and so a partially
    written cache entry can never corrupt every other entry.
    """

    def __init__(self, cache_dir: str = "./data_cache/http_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, namespace: str, key: str) -> Path:
        # Hash the key so arbitrary strings (URLs with query params,
        # ticker+date pairs, etc.) always become a safe filename.
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        ns_dir = self.cache_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{digest}.json"

    def get(self, namespace: str, key: str, ttl_seconds: Optional[float] = None) -> Optional[Any]:
        path = self._path_for(namespace, key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None  # corrupted/partial cache entry -- treat as a miss, caller will refetch
        if ttl_seconds is not None and (time.time() - payload.get("_cached_at", 0)) > ttl_seconds:
            return None
        return payload.get("value")

    def set(self, namespace: str, key: str, value: Any) -> None:
        path = self._path_for(namespace, key)
        tmp_path = path.with_suffix(".tmp")
        payload = {"_cached_at": time.time(), "_key": key, "value": value}
        # Write-then-rename so a process interrupted mid-write never
        # leaves a half-written, unparseable cache file behind for the
        # next run to trip over.
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, path)

    def get_or_fetch(
        self, namespace: str, key: str, fetch_fn: Callable[[], Any], ttl_seconds: Optional[float] = None
    ) -> Any:
        """
        The main entry point every caller should use: return the
        cached value if present (and fresh, per ttl_seconds), else
        call `fetch_fn()`, cache its result, and return it. `fetch_fn`
        is only ever invoked on a cache miss, so it's safe to wrap an
        expensive/rate-limited network call in it unconditionally.
        """
        cached = self.get(namespace, key, ttl_seconds=ttl_seconds)
        if cached is not None:
            return cached
        value = fetch_fn()
        self.set(namespace, key, value)
        return value
