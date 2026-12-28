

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


def _rewrite(monkeypatch, handler, num_variants=2, query="original question", previous=()):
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
    config = SimpleNamespace(
        llm=SimpleNamespace(
            get_role_provider=lambda role: SimpleNamespace(api_base="http://llm.test/v1", api_key=None),
            get_role_model_name=lambda role, lang: "aux-model",
        )
    )
    # Scoped, so that a second call in the same test wraps the real client again.
    with monkeypatch.context() as patch:
        patch.setattr(
            rag_node.httpx,
            "Client",
            lambda **kw: real_client(transport=httpx.MockTransport(_handle), **kw),
        )
        return rag_node._rewrite_query_for_rag(query, config, "en", num_variants, previous), bodies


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
        queries, bodies = _rewrite(monkeypatch, lambda body, r=reply: r)
        assert queries == ["original question"]
        assert len(bodies) == 1  # the provider was really asked


def test_rewrite_shows_earlier_questions_only_for_follow_ups(monkeypatch):
    _, bodies = _rewrite(
        monkeypatch, lambda body: _reply("a\nb"), query="How is it dosed?", previous=["What is Ezetimib?"]
    )
    prompt = bodies[0]["messages"][0]["content"]
    assert "Earlier questions:\n- What is Ezetimib?" in prompt
    assert prompt.index("What is Ezetimib?") < prompt.index("Question: How is it dosed?")

    _, bodies = _rewrite(monkeypatch, lambda body: _reply("a\nb"))
    assert "arlier questions" not in bodies[0]["messages"][0]["content"]


def test_rewrite_drops_list_markers_but_keeps_leading_numbers(monkeypatch):
    queries, _ = _rewrite(monkeypatch, lambda body: _reply("1. first\n- second\n2024 budget"), num_variants=3)
    assert queries == ["first", "second", "2024 budget"]


def test_previous_questions_are_recent_user_turns_without_the_current_one():
    from universal_agentic_framework.orchestration.rag_node import _previous_questions

    messages = [{"role": "user", "content": f"q{i}"} for i in range(6)]
    messages.insert(3, {"role": "assistant", "content": "answer"})
    assert _previous_questions(messages) == ["q2", "q3", "q4"]
    assert _previous_questions(messages[:1]) == []
    assert _previous_questions(None) == []


def _retrieve(monkeypatch, rewritten, messages):
    """Run the node with a stubbed rewrite; returns (searched texts, earlier questions passed on)."""
    from types import SimpleNamespace

    from universal_agentic_framework.orchestration import rag_node

    passed = []

    def fake_rewrite(question, config, lang, num_variants, previous):
        passed.extend(previous)
        return rewritten

    class _Embedder:
        def encode(self, data):
            return [[t] for t in data] if isinstance(data, list) else [data]

    config = SimpleNamespace(
        profile=SimpleNamespace(name="t", language="en"),
        memory=SimpleNamespace(vector_store=SimpleNamespace(host="qdrant", port=6333)),
        rag=SimpleNamespace(
            enabled=True, collection_name="c", top_k=5, pill_score_threshold=0.72, with_payload=True,
            with_vectors=False, timeout_seconds=5, query_rewriting=SimpleNamespace(enabled=True, num_variants=2),
        ),
    )
    searched = []
    monkeypatch.setattr(rag_node, "load_core_config", lambda: config)
    monkeypatch.setattr(rag_node, "load_features_config", lambda: SimpleNamespace(rag_retrieval=True))
    monkeypatch.setattr(rag_node, "_rewrite_query_for_rag", fake_rewrite)
    monkeypatch.setattr(rag_node, "get_routing_embedding_provider", lambda config: (_Embedder(), "m"))
    monkeypatch.setattr(rag_node, "search_qdrant", lambda url, name, vector, *a: searched.append(vector[0]) or [])
    rag_node.node_retrieve_knowledge({"messages": messages, "user_id": "u"})
    return searched, passed


def test_original_question_is_always_searched_and_keyword_names_the_topic(monkeypatch):
    messages = [
        {"role": "user", "content": "Welche Nebenwirkungen hat Ezetimib?"},
        {"role": "assistant", "content": "…"},
        {"role": "user", "content": "Und wie wird es dosiert?"},
    ]
    searched, passed = _retrieve(monkeypatch, ["Ezetimib Dosis", "Dosis von Ezetimib"], messages)
    assert searched == ["Und wie wird es dosiert?", "Ezetimib Dosis", "Dosis von Ezetimib", "ezetimib"]
    assert passed == ["Welche Nebenwirkungen hat Ezetimib?"]


def test_failed_rewrite_searches_the_original_once(monkeypatch):
    searched, _ = _retrieve(monkeypatch, ["Was ist ein Reizdarm?"], [{"role": "user", "content": "Was ist ein Reizdarm?"}])
    assert searched == ["Was ist ein Reizdarm?", "reizdarm"]


def test_unreachable_qdrant_leaves_the_answer_without_documents(monkeypatch):
    import httpx

    from universal_agentic_framework.orchestration import rag_node

    def refused(*args):
        raise httpx.ConnectError("refused")

    question = [{"role": "user", "content": "Was ist ein Reizdarm?"}]
    _retrieve(monkeypatch, ["x"], question)  # installs the stubs
    monkeypatch.setattr(rag_node, "search_qdrant", refused)

    state = rag_node.node_retrieve_knowledge({"messages": question, "user_id": "u"})

    assert (state["knowledge_context"], state["rag_doc_count"]) == ([], 0)
