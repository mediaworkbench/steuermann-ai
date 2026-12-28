"""The workspace intent classifier's HTTP call against a fake auxiliary provider."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from backend.routers import chat

EDIT = '{"edit": true, "save": true, "new_file": false}'


def _classify(monkeypatch, handler, message="Füge in notes.md einen Punkt hinzu"):
    bodies = []

    def _handle(request):
        bodies.append(json.loads(request.content))
        return handler(bodies[-1])

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        chat.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(_handle), **kw)
    )
    monkeypatch.setattr(
        chat,
        "load_core_config",
        lambda: SimpleNamespace(
            llm=SimpleNamespace(
                get_role_provider=lambda role: SimpleNamespace(api_base="http://llm.test/v1", api_key=None),
                get_role_model_name=lambda role, lang: "aux-model",
            )
        ),
    )
    return asyncio.run(chat._classify_workspace_intent_llm(message)), bodies


def _reply(content, finish_reason="stop"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]})


def test_reasoning_is_switched_off(monkeypatch):
    intent, bodies = _classify(monkeypatch, lambda body: _reply(EDIT))

    assert intent == {"edit": True, "save": True, "new_file": False}
    assert len(bodies) == 1
    assert bodies[0]["reasoning_effort"] == "none"
    assert bodies[0]["max_tokens"] >= 512  # reasoning models return nothing under a tight cap


def test_retries_without_reasoning_effort_when_rejected(monkeypatch):
    def handler(body):
        return httpx.Response(400, json={"error": "unsupported"}) if "reasoning_effort" in body else _reply(EDIT)

    intent, bodies = _classify(monkeypatch, handler)

    assert intent["save"] is True
    assert ["reasoning_effort" in b for b in bodies] == [True, False]


def test_json_inside_reasoning_is_ignored(monkeypatch):
    thinking = '<think>maybe {"edit": false, "save": false, "new_file": true}</think>'
    intent, _ = _classify(monkeypatch, lambda body: _reply(thinking + EDIT))

    assert intent == {"edit": True, "save": True, "new_file": False}


@pytest.mark.parametrize("content", ["", None, "no json here"])
def test_unusable_reply_falls_back_to_regex_and_logs(monkeypatch, caplog, content):
    intent, _ = _classify(monkeypatch, lambda body: _reply(content, "length"), message="rewrite and save it")

    assert intent["edit"] is True and intent["save"] is True
    assert "falling back to regex" in caplog.text
