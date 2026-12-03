"""The one search tool the model can call, and the backend behind it.

The tool is presented to the model as `web_search`. Its name, description and
JSON schema are part of the benchmark, not packaging around it: a model told it
can filter by domain searches differently from one that can only pass a query.
Rewording any of it changes the scores, so treat it as data, not prose.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

WEB_SEARCH_TOOL_NAME = "web_search"

WEB_SEARCH_TOOL_DESCRIPTION = (
    "Search the live web. Use specific, keyword-rich queries with named "
    "entities, dates, and identifiers. Returns numbered results with title, "
    "URL, and extracted highlights or snippets. You may call this tool multiple "
    "times in parallel when independent sub-questions need separate queries."
)

_QUERY_RULES = (
    "Concise keyword query, 3–6 words. ALLOWED search operators: "
    '`"exact phrase"`, `intitle:term`, `inbody:term`, `-term`, `+term`, and '
    "`AND`/`OR` (MUST be uppercase; never mix `AND` with `OR`). DO NOT use "
    "`site:`, `lang:`, `loc:`, `filetype:`, `ext:`, `inpage:`, or `NOT`."
)

QUERY_ONLY_PROPERTY: dict[str, Any] = {"type": "string", "description": _QUERY_RULES}

QUERY_PROPERTY: dict[str, Any] = {
    "type": "string",
    "description": _QUERY_RULES
    + " For domain, language, country, or recency filtering you MUST use the "
    "tool's other input parameters.",
}

QUERY_ONLY_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"query": QUERY_ONLY_PROPERTY},
    "required": ["query"],
    "additionalProperties": False,
}

# Official POST /v1/search body fields.
# https://you.com/docs/api-reference/search/v1-search
SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": QUERY_PROPERTY,
        "count": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "default": 10,
            "description": "Maximum number of web results to return.",
        },
        "offset": {
            "type": "integer",
            "minimum": 0,
            "maximum": 9,
            "description": (
                "Pagination offset in multiples of count. If count=5 and "
                "offset=1, results 5–10 are returned. Range 0 <= offset <= 9."
            ),
        },
        "country": {
            "type": "string",
            "description": (
                "ISO 3166-1 alpha-2 country code for geographic focus of "
                "web results (e.g. US, GB, DE)."
            ),
        },
        "include_domains": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 500,
            "description": (
                "Strict allowlist of up to 500 domains. Only results from "
                "these domains are returned. Cannot be combined with "
                "exclude_domains or boost_domains (422)."
            ),
        },
        "exclude_domains": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 500,
            "description": (
                "Exclude up to 500 domains. Cannot be combined with include_domains (422)."
            ),
        },
        "boost_domains": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 500,
            "description": (
                "Boost ranking for up to 500 domains. Not a filter — other "
                "domains can still appear. Can combine with exclude_domains. "
                "Cannot combine with include_domains (422)."
            ),
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

OVERRIDE_KEYS = ("offset", "country", "include_domains", "exclude_domains", "boost_domains")

NO_RESULTS = "No results found."


class SearchError(Exception):
    """Raised when a search call fails in a way the loop should know about."""


@dataclass(frozen=True)
class SearchResult:
    text: str
    urls: list[str] = field(default_factory=list)
    n_results: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class SearchBackend(Protocol):
    """A search tool the agent can call.

    One implementation ships. The protocol exists so adding another is a class,
    not a rewrite of the loop.
    """

    def tool_parameters(self) -> dict[str, Any]: ...

    def search(self, query: str, **overrides: Any) -> SearchResult: ...


def _format_result(item: dict[str, Any]) -> str:
    title = item.get("title") or ""
    url = item.get("url") or ""
    description = item.get("description") or ""
    contents = item.get("contents") or {}

    highlights = contents.get("highlights")
    if highlights:
        joined = "\n".join(highlights)
        return f"[{title}]({url})\n description: {description}\n highlights:\n{joined}\n"

    markdown = contents.get("markdown")
    if markdown:
        return f"[{title}]({url})\n{markdown}"

    snippets = item.get("snippets") or ""
    snippet = " ".join(snippets) if isinstance(snippets, list) else snippets
    return f"[{title}]({url})\n snippet: {snippet}\n description: {description}"


class YouHighlights:
    """Highlights-mode web search.

    Only web results are used. The API also returns a news section; it is
    discarded here, because including it would change what the model reads and
    so what it scores.
    """

    # flat per-call rate, independent of how many results come back
    COST_PER_CALL_USD = 0.005

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://ydc-index.io",
        endpoint: str = "/v1/search",
        count: int = 10,
        timeout_s: float = 60.0,
        max_retries: int = 4,
        retry_on_status: tuple[int, ...] = (429,),
        backoff_cap_s: float = 30.0,
        expose_search_params: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key
        self.url = base_url.rstrip("/") + endpoint
        self.count = count
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_on_status = tuple(retry_on_status)
        self.backoff_cap_s = backoff_cap_s
        self.expose_search_params = expose_search_params
        self._session = session or requests.Session()

    def tool_parameters(self) -> dict[str, Any]:
        return SEARCH_PARAMETERS if self.expose_search_params else QUERY_ONLY_PARAMETERS

    def tool_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": WEB_SEARCH_TOOL_NAME,
                "description": WEB_SEARCH_TOOL_DESCRIPTION,
                "parameters": self.tool_parameters(),
            },
        }

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.backoff_cap_s)
            except ValueError:
                pass
        wait = min(2.0**attempt, self.backoff_cap_s)
        return wait * (1 + random.random() * 0.25)

    def search(self, query: str, **overrides: Any) -> SearchResult:
        payload: dict[str, Any] = {
            "query": query,
            "count": int(overrides.get("count", self.count)),
            "extraction": {"extraction_mode": "highlights"},
        }
        for key in OVERRIDE_KEYS:
            if overrides.get(key) is not None:
                payload[key] = overrides[key]

        headers = {"X-API-Key": self.api_key, "Content-Type": "application/json"}

        started = time.monotonic()
        for attempt in range(self.max_retries + 1):
            response = self._session.post(
                self.url, json=payload, headers=headers, timeout=self.timeout_s
            )
            if response.status_code in self.retry_on_status and attempt < self.max_retries:
                time.sleep(self._backoff(attempt, response.headers.get("Retry-After")))
                continue
            if not response.ok:
                raise SearchError(f"search failed: HTTP {response.status_code}")
            break
        else:  # pragma: no cover - loop always breaks or raises
            raise SearchError("search failed: retries exhausted")

        elapsed_ms = (time.monotonic() - started) * 1000
        body = response.json()
        web = (body.get("results") or {}).get("web") or []

        formatted = [_format_result(item) for item in web]
        urls = [item.get("url") for item in web if item.get("url")]
        seen: set[str] = set()
        unique_urls = [u for u in urls if not (u in seen or seen.add(u))]

        return SearchResult(
            text="\n\n".join(formatted) or NO_RESULTS,
            urls=unique_urls,
            n_results=len(web),
            latency_ms=elapsed_ms,
            cost_usd=self.COST_PER_CALL_USD,
        )


def _you_highlights(cfg: Any, api_key: str) -> YouHighlights:
    search_cfg = cfg.search
    return YouHighlights(
        api_key=api_key,
        base_url=search_cfg.get("base_url", "https://ydc-index.io"),
        endpoint=search_cfg.get("endpoint", "/v1/search"),
        count=search_cfg.get("count", 10),
        timeout_s=search_cfg.get("timeout_s", 60),
        max_retries=search_cfg.get("max_retries", 4),
        retry_on_status=tuple(search_cfg.get("retry_on_status", (429,))),
        backoff_cap_s=search_cfg.get("backoff_cap_s", 30),
        expose_search_params=search_cfg.get("expose_search_params", True),
    )


# Name in config `search.backend` -> the thing that builds it. A new provider
# implements SearchBackend and adds one line here; nothing else changes.
BACKENDS: dict[str, Callable[[Any, str], SearchBackend]] = {
    "you_highlights": _you_highlights,
}


def from_config(cfg: Any, api_key: str) -> SearchBackend:
    """Build the backend named by ``search.backend``.

    The name is also recorded in every results file, so dispatching on it keeps
    that record honest: a run cannot report one backend while using another.
    """
    name = cfg.search.get("backend", "you_highlights")
    build = BACKENDS.get(name)
    if build is None:
        known = ", ".join(sorted(BACKENDS))
        raise SearchError(f"unknown search backend {name!r}. Known backends: {known}")
    return build(cfg, api_key)
