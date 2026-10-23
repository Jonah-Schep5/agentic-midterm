"""Polite HTTP client: per-host rate limiting, descriptive User-Agent, retries, and an
on-disk response cache so every collector is resumable and idempotent.

A cached response is keyed by method + URL + params + JSON body. Re-running a collector
replays from disk and only fetches pages that were never retrieved.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import Settings, get_settings

log = logging.getLogger(__name__)

# Minimum seconds between requests, per host. Conservative relative to documented limits.
HOST_INTERVALS = {
    "api.openalex.org": 0.2,        # documented: 10 req/s; also has a daily USD budget
    "api.nsf.gov": 0.5,
    "api.reporter.nih.gov": 1.0,    # NIH asks for <= 1 req/s
    "api.usaspending.gov": 0.5,
    "pub.orcid.org": 0.25,          # public API: 24 req/s burst, be well under
    "api.grants.gov": 0.5,
    "www.research.vt.edu": 2.0,
    "api.elsevier.com": 0.25,       # Scopus APIs: documented 9 req/s search, weekly quotas; stay well under
    "www.ebi.ac.uk": 0.2,           # Europe PMC REST: no published hard limit; stay polite
}


class OfflineCacheMiss(RuntimeError):
    pass


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, (httpx.TransportError,))


class CachedClient:
    def __init__(self, settings: Settings | None = None, cache_dir: Path | None = None):
        self.s = settings or get_settings()
        self.cache_dir = cache_dir or self.s.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._client: httpx.Client | None = None
        self.hits = 0
        self.fetches = 0

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=60, headers={"User-Agent": self.s.user_agent, "Accept": "application/json"},
                follow_redirects=True,
            )
        return self._client

    def _key(self, method: str, url: str, params: dict | None, body: Any) -> Path:
        raw = json.dumps([method, url, params or {}, body], sort_keys=True, default=str)
        h = hashlib.sha256(raw.encode()).hexdigest()
        host = urlparse(url).netloc.replace(":", "_")
        return self.cache_dir / host / h[:2] / f"{h}.json"

    def _throttle(self, host: str) -> None:
        interval = HOST_INTERVALS.get(host, 1.0)
        with self._lock:
            wait = self._last.get(host, 0) + interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()

    @retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(5),
           wait=wait_exponential(multiplier=2, min=2, max=60), reraise=True)
    def _fetch(self, method: str, url: str, params: dict | None, body: Any, headers: dict | None) -> httpx.Response:
        self._throttle(urlparse(url).netloc)
        r = self.client.request(method, url, params=params, json=body, headers=headers)
        if r.status_code == 429:
            ra = r.headers.get("Retry-After")
            if ra and ra.isdigit():
                time.sleep(min(int(ra), 120))
        r.raise_for_status()
        return r

    def request_json(self, method: str, url: str, *, params: dict | None = None, body: Any = None,
                     headers: dict | None = None, use_cache: bool = True) -> Any:
        path = self._key(method, url, params, body)
        if use_cache and path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["data"]
        if self.s.offline:
            raise OfflineCacheMiss(f"offline and not cached: {method} {url} {params} {body}")
        r = self._fetch(method, url, params, body, headers)
        self.fetches += 1
        data = r.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"method": method, "url": url, "params": params, "body": body,
                                   "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "data": data}),
                       encoding="utf-8")
        tmp.replace(path)  # atomic: an interrupted run never leaves a half-written cache entry
        return data

    def get_json(self, url: str, params: dict | None = None, **kw) -> Any:
        return self.request_json("GET", url, params=params, **kw)

    def post_json(self, url: str, body: Any, **kw) -> Any:
        return self.request_json("POST", url, body=body, **kw)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
