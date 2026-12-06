"""Resilient HTTP client with retries, backoff, and polite rate limiting."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional
import requests

log = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
}


class PoliteSession:
    """Thin wrapper over requests.Session with per-host throttling and retries."""

    def __init__(self, timeout: int = 20):
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self.timeout = timeout
        self._last_request_by_host: dict[str, float] = {}
        self._cooldown_until_by_host: dict[str, float] = {}

    def _throttle(self, host: str, min_delay: float) -> None:
        now = time.monotonic()
        cooldown_until = self._cooldown_until_by_host.get(host, 0.0)
        if cooldown_until > now:
            time.sleep(cooldown_until - now)
            now = time.monotonic()
        if min_delay > 0:
            last = self._last_request_by_host.get(host, 0.0)
            elapsed = now - last
            if elapsed < min_delay:
                time.sleep(min_delay - elapsed)
        self._last_request_by_host[host] = time.monotonic()

    def _extract_backoff(self, resp: requests.Response, attempt: int, max_backoff: float = 12.0) -> float:
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max_backoff, max(1.0, float(retry_after)))
            except ValueError:
                pass
        rl_reset = resp.headers.get("x-ratelimit-reset") or resp.headers.get("X-RateLimit-Reset")
        if rl_reset and resp.status_code in (422, 429):
            try:
                val = float(rl_reset)
                # Handle both relative seconds and Unix epoch timestamps
                if val > 1_600_000_000:
                    delta = val - time.time()
                    if 0 < delta <= 60:
                        return min(max_backoff, max(1.5, delta))
                elif 0 < val <= 60:
                    return min(max_backoff, max(1.5, val))
            except ValueError:
                pass
        return min(max_backoff, (2.0 ** attempt) + 1.5)

    def request(
        self,
        method: str,
        url: str,
        *,
        host_key: Optional[str] = None,
        min_delay: float = 0.25,
        retries: int = 3,
        retry_statuses: tuple[int, ...] = (422, 429, 500, 502, 503, 504),
        timeout: Optional[int] = None,
        max_backoff: float = 12.0,
        **kwargs: Any,
    ) -> Optional[requests.Response]:
        parts = url.split("/")
        host = host_key or (parts[2] if len(parts) > 2 else url)
        for attempt in range(1, retries + 1):
            self._throttle(host, min_delay)
            try:
                resp = self.session.request(
                    method,
                    url,
                    timeout=timeout or self.timeout,
                    **kwargs,
                )
                if resp.status_code in retry_statuses:
                    wait = self._extract_backoff(resp, attempt, max_backoff=max_backoff)
                    if resp.status_code in (422, 429):
                        self._cooldown_until_by_host[host] = time.monotonic() + min(wait, 6.0)
                    if attempt < retries:
                        log.debug(
                            "HTTP %s from %s (attempt %d/%d); backing off %.1fs",
                            resp.status_code,
                            url[:80],
                            attempt,
                            retries,
                            wait,
                        )
                        time.sleep(wait)
                        continue
                return resp
            except requests.RequestException as exc:
                if attempt < retries:
                    wait = min(8.0, (1.6 ** attempt) + 0.5)
                    log.debug(
                        "Request error for %s (%s) attempt %d/%d; retrying in %.1fs",
                        url[:80],
                        exc,
                        attempt,
                        retries,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    log.warning("Failed %s %s after %d attempts: %s", method, url[:90], retries, exc)
                    return None
        return None

    def get_json(self, url: str, **kwargs: Any) -> Optional[dict[str, Any]]:
        resp = self.request("GET", url, **kwargs)
        if not resp or resp.status_code != 200:
            return None
        try:
            return resp.json()
        except ValueError:
            return None

    def post_json(self, url: str, payload: dict[str, Any], **kwargs: Any) -> Optional[dict[str, Any]]:
        resp = self.request("POST", url, json=payload, **kwargs)
        if not resp or resp.status_code != 200:
            return None
        try:
            return resp.json()
        except ValueError:
            return None

    def get_text(self, url: str, **kwargs: Any) -> Optional[str]:
        resp = self.request("GET", url, **kwargs)
        if not resp or resp.status_code != 200:
            return None
        return resp.text
