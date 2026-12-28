

def test_filter_and_deduplicate_orders_by_score_and_keeps_best_duplicate():
    from universal_agentic_framework.orchestration.helpers.rag_retrieval import filter_and_deduplicate

    results = [
        {"id": "a", "score": 0.74, "payload": {"text": "variant hit", "file_path": "a.md"}},
        {"id": "b", "score": 0.80, "payload": {"text": "b", "file_path": "b.md"}},
        {"id": "a", "score": 0.95, "payload": {"text": "keyword hit", "file_path": "a.md"}},
    ]
    docs = filter_and_deduplicate(results, min_relevance_score=0.72, top_k=5)

    assert [(d["file_name"], d["score"]) for d in docs] == [("a.md", 0.95), ("b.md", 0.80)]


# --- query rewriting ---------------------------------------------------------


def _rewrite(monkeypatch, handler, num_variants=2, query="original question"):
    """Run _rewrite_query_for_rag against a fake provider; returns (queries, request bodies)."""
    import json
    from types import SimpleNamespace

    import httpx

    from universal_agentic_framework.orchestration import rag_node

    bodies = []

    def _handle(request):
        bodies.append(json.loads(request.content))
        return handler(bodies[-1])

    real_client = httpx.Client
    monkeypatch.setattr(
        rag_node.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(_handle), **kw),
    )
    config = SimpleNamespace(
        llm=SimpleNamespace(
            get_role_provider=lambda role: SimpleNamespace(api_base="http://llm.test/v1", api_key=None),
            get_role_model_name=lambda role, lang: "aux-model",
        )
    )
    return rag_node._rewrite_query_for_rag(query, config, "en", num_variants), bodies


def _reply(content, finish_reason="stop"):
    import httpx

    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]})


def test_rewrite_disables_reasoning_and_returns_variants(monkeypatch):
    queries, bodies = _rewrite(monkeypatch, lambda body: _reply("first query\n\nsecond query\nthird query"))

    assert queries == ["first query", "second query"]
    assert len(bodies) == 1
    assert bodies[0]["reasoning_effort"] == "none"
    assert bodies[0]["max_tokens"] >= 512  # reasoning models return nothing under a tight cap


def test_rewrite_retries_without_reasoning_effort_when_rejected(monkeypatch):
    import httpx

    def handler(body):
        return httpx.Response(400, json={"error": "unsupported"}) if "reasoning_effort" in body else _reply("rewritten")

    queries, bodies = _rewrite(monkeypatch, handler, num_variants=1)

    assert queries == ["rewritten"]
    assert ["reasoning_effort" in b for b in bodies] == [True, False]


def test_rewrite_strips_inline_reasoning(monkeypatch):
    queries, _ = _rewrite(monkeypatch, lambda body: _reply("<think>hmm\nlet me see</think>\nquery one\nquery two"))

    assert queries == ["query one", "query two"]


def test_rewrite_falls_back_to_original_query(monkeypatch):
    import httpx

    replies = [
        _reply("", "length"),
        _reply(None, "length"),
        _reply("<think>cut off mid-thought", "length"),
        httpx.Response(500, json={"error": "boom"}),
    ]
    for reply in replies:
        queries, _ = _rewrite(monkeypatch, lambda body, r=reply: r)
        assert queries == ["original question"]
