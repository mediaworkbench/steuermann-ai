"""Tests for map_tool."""

import asyncio
import json

import pytest

from universal_agentic_framework.tools.map import tool as map_tool

PLACES = {
    "Berlin": {"display_name": "Berlin, Deutschland", "lat": "52.51", "lon": "13.38"},
    "Paris": {"display_name": "Paris, France", "lat": "48.85", "lon": "2.35"},
}


def _geocode(query):
    if query not in PLACES:
        raise ValueError(f"Location not found: {query!r}")
    return PLACES[query]


@pytest.fixture(params=["sync", "async"])
def run(request, monkeypatch):
    async def _geocode_async(query):
        return _geocode(query)

    monkeypatch.setattr(map_tool, "_geocode_sync", _geocode)
    monkeypatch.setattr(map_tool, "_geocode_async", _geocode_async)
    tool = map_tool.MapTool()
    if request.param == "sync":
        return tool._run
    return lambda **kwargs: asyncio.run(tool._arun(**kwargs))


def test_an_unknown_place_does_not_hide_the_others(run):
    payload = json.loads(run(operation="multi", locations=["Berlin", "Xqzzy", "Paris"]))
    assert [loc["label"] for loc in payload["locations"]] == ["Berlin, Deutschland", "Paris, France"]
    assert payload["summary"] == "Showing Berlin; Paris on the map. Not found: Xqzzy."


def test_only_unknown_places_is_an_error(run):
    assert run(operation="multi", locations=["Xqzzy", "Yqzzy"]) == "Error: Locations not found: 'Xqzzy', 'Yqzzy'"
