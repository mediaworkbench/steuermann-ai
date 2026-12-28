"""Web search via the stack's own SearXNG instance (JSON API).

Returns a JSON object ``{"query", "results": [{"title", "url", "snippet"}]}`` holding strings
only, so ``normalize_tool_payload`` and the respond node's fallback can parse it with
``ast.literal_eval`` (which rejects JSON booleans and null).
"""

import json
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
import structlog
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = structlog.get_logger()

_DEFAULT_RESULTS = 10
_MAX_RESULTS = 25
_SNIPPET_MAX = 400
_TIME_RANGES = ("day", "week", "month", "year")


class WebSearchInput(BaseModel):
    """Input schema for a web search."""

    query: str = Field(description="Search query, in the language of the user's question.")
    max_results: Optional[int] = Field(
        default=_DEFAULT_RESULTS, description="Number of results to return (1-25)."
    )
    time_range: Optional[str] = Field(
        default=None,
        description="Only results from the last 'day', 'week', 'month' or 'year'. Omit for any time.",
    )


class WebSearchTool(BaseTool):
    """Search the web through SearXNG."""

    name: str = "web_search_mcp"
    description: str = "Search the web to find current information, news, articles, or answers to questions."
    args_schema: type[BaseModel] = WebSearchInput

    # Injected by the registry from the profile's tools.yaml `config:` block.
    server_url: str
    timeout: float = 15.0

    def _run(
        self, query: str, max_results: Optional[int] = None, time_range: Optional[str] = None
    ) -> str:
        if not query.strip():
            return "Error: No search query provided."
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(self._url(), params=self._params(query, time_range))
            return self._format(query, resp, max_results)
        except Exception as exc:  # noqa: BLE001 - reported to the model
            return self._failure(exc)

    async def _arun(
        self, query: str, max_results: Optional[int] = None, time_range: Optional[str] = None
    ) -> str:
        if not query.strip():
            return "Error: No search query provided."
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(self._url(), params=self._params(query, time_range))
            return self._format(query, resp, max_results)
        except Exception as exc:  # noqa: BLE001 - reported to the model
            return self._failure(exc)

    def _url(self) -> str:
        return f"{self.server_url.rstrip('/')}/search"

    @staticmethod
    def _params(query: str, time_range: Optional[str]) -> Dict[str, str]:
        # No `language`: SearXNG detects it from the query (search.default_lang "auto").
        params = {"q": query.strip(), "format": "json"}
        if time_range in _TIME_RANGES:
            params["time_range"] = time_range
        return params

    @staticmethod
    def _failure(exc: Exception) -> str:
        reason = str(exc) or type(exc).__name__
        logger.error("Web search failed", error=reason)
        return f"Error: The web search is not available ({reason})."

    @staticmethod
    def _format(query: str, resp: httpx.Response, max_results: Optional[int]) -> str:
        resp.raise_for_status()
        data = resp.json()
        limit = min(max(int(max_results or _DEFAULT_RESULTS), 1), _MAX_RESULTS)
        results: List[Dict[str, str]] = []
        for item in data.get("results") or []:
            url = str(item.get("url") or "")
            # Engines occasionally return relative or empty links, which can't be cited.
            if not urlparse(url).hostname:
                continue
            snippet = " ".join(str(item.get("content") or "").split())
            if len(snippet) > _SNIPPET_MAX:
                snippet = snippet[: _SNIPPET_MAX - 1] + "…"
            results.append({"title": str(item.get("title") or url), "url": url, "snippet": snippet})
            if len(results) == limit:
                break

        silent = _unresponsive(data.get("unresponsive_engines"))
        if silent:
            logger.warning("Search engines did not answer", engines=silent, results=len(results))
        if not results:
            if silent:
                return f"Error: The web search found nothing because search engines did not answer ({silent})."
            return "No web results found for this query."
        return json.dumps({"query": query.strip(), "results": results}, ensure_ascii=False)


def _unresponsive(entries: Any) -> str:
    """SearXNG's ``[[engine, reason], …]`` as "engine: reason, …"."""
    return ", ".join(": ".join(str(part) for part in entry) for entry in entries or [])
