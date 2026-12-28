"""Tests for the SearXNG-backed web search tool."""

import ast
import asyncio

import httpx
import pytest

import universal_agentic_framework.tools.web_search.tool as tool_module
from universal_agentic_framework.config import load_tools_config
from universal_agentic_framework.orchestration.helpers.tool_payload import normalize_tool_payload
from universal_agentic_framework.orchestration.respond.guardrails import format_tool_based_fallback
from universal_agentic_framework.tools.registry import ToolRegistry
from universal_agentic_framework.tools.web_search.tool import WebSearchTool


def _hit(n, **extra):
    return {"title": f"Hit {n}", "url": f"https://example.com/{n}", "content": f"Text {n}", **extra}


def _reply(results, unresponsive=()):
    return httpx.Response(200, json={"results": results, "unresponsive_engines": list(unresponsive)})


@pytest.fixture(params=["sync", "async"])
def search(request, monkeypatch):
    """Run the tool against a stubbed SearXNG; returns ``(output, requests)``."""

    def run(response, **kwargs):
        requests = []

        def handler(req):
            requests.append(req)
            if isinstance(response, Exception):
                raise response
            return response

        transport = httpx.MockTransport(handler)
        sync_client, async_client = httpx.Client, httpx.AsyncClient
        monkeypatch.setattr(tool_module.httpx, "Client", lambda **kw: sync_client(transport=transport, **kw))
        monkeypatch.setattr(tool_module.httpx, "AsyncClient", lambda **kw: async_client(transport=transport, **kw))
        tool = WebSearchTool(server_url="http://searxng:8080/")
        if request.param == "sync":
            output = tool.invoke(kwargs)
        else:
            output = asyncio.run(tool.ainvoke(kwargs))
        monkeypatch.undo()
        return output, requests

    return run


def test_queries_searxng_json_api(search):
    output, requests = search(_reply([_hit(1)]), query=" Bundesliga Tabelle ", time_range="week")
    assert requests[0].url.path == "/search"
    assert dict(requests[0].url.params) == {"q": "Bundesliga Tabelle", "format": "json", "time_range": "week"}
    assert ast.literal_eval(output) == {
        "query": "Bundesliga Tabelle",
        "results": [{"title": "Hit 1", "url": "https://example.com/1", "snippet": "Text 1"}],
    }


@pytest.mark.parametrize("asked, returned", [(None, 10), (3, 3), (0, 10), (-5, 1), (100, 25)])
def test_result_count_is_clamped(search, asked, returned):
    output, _ = search(_reply([_hit(n) for n in range(40)]), query="q", max_results=asked)
    assert len(ast.literal_eval(output)["results"]) == returned


def test_output_stays_parseable_and_skips_uncitable_links(search):
    hits = [
        _hit(1, url="http:///url?q=relative"),
        _hit(2, url=None),
        _hit(3, title=None, content=None),
        _hit(4, title='He said "hi"', content="a\n  b" + "x" * 1000),
    ]
    output, _ = search(_reply(hits), query="q", time_range="whenever")
    results = normalize_tool_payload(output)["data"]["results"]
    assert [r["url"] for r in results] == ["https://example.com/3", "https://example.com/4"]
    assert results[0]["title"] == "https://example.com/3"
    assert results[1]["title"] == 'He said "hi"'
    assert results[1]["snippet"].startswith("a b") and len(results[1]["snippet"]) == 400


def test_blank_reply_fallback_lists_the_results(search):
    output, _ = search(_reply([_hit(1)]), query="q")
    text = format_tool_based_fallback("", tool_results={"web_search_mcp": output}, lang="en")
    assert "1. Hit 1\n   https://example.com/1\n   Text 1" in text


def test_some_engines_down_still_returns_results(search):
    output, _ = search(_reply([_hit(1)], [["duckduckgo", "CAPTCHA"]]), query="q")
    assert len(ast.literal_eval(output)["results"]) == 1


def test_no_results_says_whether_engines_failed(search):
    assert search(_reply([]), query="q")[0] == "No web results found for this query."
    output, _ = search(_reply([], [["duckduckgo", "CAPTCHA"]]), query="q")
    assert output.startswith("Error:") and "duckduckgo: CAPTCHA" in output


@pytest.mark.parametrize("response", [httpx.Response(403), httpx.ConnectError("refused"), httpx.ReadTimeout("")])
def test_unavailable_server_is_reported_not_raised(search, response):
    output, _ = search(response, query="q")
    assert output.startswith("Error: The web search is not available")


def test_empty_query_makes_no_request(search):
    output, requests = search(_reply([_hit(1)]), query="  ")
    assert output.startswith("Error:") and requests == []


def test_registry_loads_search_with_configured_server():
    config = load_tools_config(env={"PROFILE_ID": "starter", "SEARXNG_URL": "http://searxng:8080"})
    registry = ToolRegistry(config=config)
    registry.discover_and_load()
    tool = registry.tools["web_search_mcp"]
    assert isinstance(tool, WebSearchTool)
    assert tool.name == "web_search_mcp"
    assert tool.server_url == "http://searxng:8080"
    assert tool.description.startswith("Search the web")
