"""Requests for the provider's model list and memory extraction carry the provider's settings."""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import httpx
import pytest

from backend.llm_capability_probe import _fetch_model_metadata
from backend.routers import chat as chat_module
from backend.routers import settings as settings_module
from universal_agentic_framework.memory.mem0_backend import Mem0MemoryBackend

BASE = "http://provider.test/v1"
PROVIDER = SimpleNamespace(api_base=BASE, api_key="secret")


@pytest.fixture(autouse=True)
def server_that_requires_the_key(monkeypatch):
    def answer(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != "Bearer secret":
            return httpx.Response(401)
        return httpx.Response(200, json={"data": [{"id": "my-model", "context_length": 8192, "loaded_context_length": 8192}]})

    for name in ("Client", "AsyncClient"):
        real = getattr(httpx, name)
        monkeypatch.setattr(
            httpx, name, lambda real=real, **kw: real(transport=httpx.MockTransport(answer), **kw)
        )


def test_model_list_in_the_settings():
    assert asyncio.run(settings_module._fetch_provider_models(PROVIDER)) == (["my-model"], {"my-model": 8192})


def test_check_of_the_preferred_model(monkeypatch):
    config = SimpleNamespace(llm=SimpleNamespace(get_role_provider=lambda role: PROVIDER))
    monkeypatch.setattr(chat_module, "load_core_config", lambda: config)

    assert asyncio.run(chat_module._validate_preferred_model("my-model")) == ("my-model", None)
    # Without the key the check can't tell and lets every name pass.
    assert asyncio.run(chat_module._validate_preferred_model("unknown-model"))[0] is None


def test_context_window_detection():
    assert _fetch_model_metadata(BASE, "my-model", "secret")["context_window_tokens"] == 8192
    assert _fetch_model_metadata(BASE, "my-model") == {}


@pytest.mark.parametrize("llm_provider", ["lmstudio", "openai"])
def test_memory_extraction_gets_key_and_instructions(monkeypatch, llm_provider):
    captured = {}
    create = lambda **kwargs: kwargs  # noqa: E731
    llm = SimpleNamespace(
        generate_response=None,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    memory = SimpleNamespace(
        from_config=lambda config: captured.update(config) or SimpleNamespace(llm=llm, db=SimpleNamespace())
    )
    monkeypatch.setitem(sys.modules, "mem0", SimpleNamespace(Memory=memory))

    backend = Mem0MemoryBackend(
        host="localhost",
        port=6333,
        collection_prefix="test",
        embedding_model="e",
        dimension=8,
        embedding_remote_endpoint=None,
        llm_model="m",
        llm_api_base=BASE,
        llm_temperature=0.0,
        llm_max_tokens=None,
        llm_api_key="secret",
        llm_provider=llm_provider,
        custom_instructions="One fact per memory.",
        enable_co_occurrence_tracking=False,
    )

    assert captured["llm"]["config"]["api_key"] == "secret"
    assert backend._extraction_prompt("").startswith("One fact per memory.")
    # Extractions don't need the model to think first.
    assert llm.client.chat.completions.create(model="m") == {"model": "m", "extra_body": {"reasoning_effort": "none"}}


def test_without_reasoning_repeats_a_rejected_request():
    import httpx
    from openai import BadRequestError

    from universal_agentic_framework.llm.short_call import without_reasoning

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "extra_body" in kwargs:
            raise BadRequestError("unknown parameter", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
        return "ok"

    assert without_reasoning(create, extra_body={"reasoning_effort": "none"})(model="m") == "ok"
    assert calls == [{"model": "m", "extra_body": {"reasoning_effort": "none"}}, {"model": "m"}]
