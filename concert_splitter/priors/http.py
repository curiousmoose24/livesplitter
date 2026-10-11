"""Small HTTP client for the metadata APIs: JSON file cache plus per-host rate limiting.

Responses are cached under ``config_dir/cache/http/`` (SSD), keyed by URL and query
parameters only, so API keys never end up in cache keys or files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import requests

log = logging.getLogger(__name__)

CACHE_TTL_S = 30 * 24 * 3600
# "Not found" is often only "not yet" (setlists get added days after a show).
NEGATIVE_TTL_S = 24 * 3600
# Statuses worth caching: a hit, or a definite "nothing there".
_CACHEABLE = {200, 404}
# Throttled or overloaded (MusicBrainz answers 503 when over its rate limit): retry.
_RETRYABLE = {429, 503}
MAX_RETRIES = 2


class Session(Protocol):
    def get(
        self, url: str, *, params: Any = ..., headers: Any = ..., timeout: Any = ...
    ) -> Any: ...


@dataclass
class Response:
    status: int
    body: Any  # parsed JSON, or None


class RateLimiter:
    """At most one request per ``min_interval_s``, enforced by sleeping."""

    def __init__(
        self,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval_s - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


class JsonCache:
    def __init__(self, directory: Path, ttl_s: float = CACHE_TTL_S) -> None:
        self.directory = directory
        self.ttl_s = ttl_s

    @staticmethod
    def key(url: str, params: Mapping[str, Any] | None) -> str:
        canon = json.dumps([url, sorted((params or {}).items())], default=str)
        return hashlib.sha256(canon.encode()).hexdigest()

    def get(self, key: str, ttl_s: float | None = None) -> Response | None:
        path = self.directory / f"{key}.json"
        try:
            entry = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        ttl = self.ttl_s if ttl_s is None else ttl_s
        if entry.get("status") != 200:
            ttl = min(ttl, NEGATIVE_TTL_S)
        if time.time() - entry.get("fetched_at", 0) > ttl:
            return None
        return Response(status=entry["status"], body=entry["body"])

    def put(self, key: str, url: str, resp: Response) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{key}.json"
        tmp = path.with_suffix(".json.part")
        entry = {"fetched_at": time.time(), "url": url, "status": resp.status, "body": resp.body}
        tmp.write_text(json.dumps(entry))
        os.replace(tmp, path)


class HttpClient:
    """GET JSON with caching and per-host minimum intervals. Never raises on HTTP errors."""

    def __init__(
        self,
        cache: JsonCache | None,
        session: Session | None = None,
        min_interval_s: Mapping[str, float] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        timeout_s: float = 20.0,
        backoff_s: float = 2.0,
    ) -> None:
        self.cache = cache
        self.session: Session = session or requests.Session()
        self.timeout_s = timeout_s
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._limiters = {
            host: RateLimiter(interval, clock=clock, sleep=sleep)
            for host, interval in (min_interval_s or {}).items()
        }

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        ttl_s: float | None = None,
    ) -> Response | None:
        """Cached GET. Returns None on network failure or a non-JSON body.

        ``ttl_s`` shortens the cache lifetime for answers that may still change.
        """
        key = JsonCache.key(url, params)
        if self.cache is not None and (hit := self.cache.get(key, ttl_s)) is not None:
            log.debug("http cache hit", extra={"url": url, "status": hit.status})
            return hit

        limiter = self._limiters.get(urlsplit(url).hostname or "")
        for attempt in range(MAX_RETRIES + 1):
            if limiter is not None:
                limiter.wait()
            try:
                r = self.session.get(
                    url,
                    params=dict(params or {}),
                    headers=dict(headers or {}),
                    timeout=self.timeout_s,
                )
            except requests.RequestException as e:
                log.warning("http request failed", extra={"url": url, "error": str(e)})
                return None
            if r.status_code not in _RETRYABLE or attempt == MAX_RETRIES:
                break
            delay = self._retry_delay(r, attempt)
            log.info(
                "http throttled, retrying",
                extra={"url": url, "status": r.status_code, "delay_s": delay},
            )
            self._sleep(delay)
        try:
            body = r.json() if r.status_code == 200 else None
        except ValueError:
            log.warning("http response not JSON", extra={"url": url, "status": r.status_code})
            return None
        resp = Response(status=r.status_code, body=body)
        log.info("http fetched", extra={"url": url, "status": resp.status})
        if self.cache is not None and resp.status in _CACHEABLE:
            self.cache.put(key, url, resp)
        return resp

    def _retry_delay(self, r: Any, attempt: int) -> float:
        retry_after = (getattr(r, "headers", None) or {}).get("Retry-After")
        try:
            return min(max(float(retry_after), 0.0), 60.0)
        except (TypeError, ValueError):
            return self.backoff_s * 2**attempt
