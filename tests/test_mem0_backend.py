"""Integration tests for Mem0MemoryBackend adapter.

Uses a _FakeMemory client to exercise all public contracts without requiring
a live Qdrant or LLM instance.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from universal_agentic_framework.memory.backend import MemoryRatingBackend
from universal_agentic_framework.memory.mem0_backend import Mem0MemoryBackend, _check_extractions, _is_about_the_user, _keep_no_messages


# ---------------------------------------------------------------------------
# Fake Mem0 Memory client
# ---------------------------------------------------------------------------

class _FakeMemory:
    """Minimal Mem0 Memory API surface — no network calls."""

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Any]] = {}
        self.last_search_filters: Optional[Dict[str, Any]] = None
        self.last_get_all_filters: Optional[Dict[str, Any]] = None
        self.last_delete_all_filters: Optional[Dict[str, Any]] = None
        self.last_search_user_id: Optional[str] = None
        self.last_search_top_k: Optional[int] = None
        self.last_search_limit: Optional[int] = None
        self.last_delete_all_user_id: Optional[str] = None
        self.last_get_memory_id: Optional[str] = None
        self.last_delete_memory_id: Optional[str] = None
        self.last_add_infer: Optional[bool] = None
        self.last_add_payload: Any = None

    def add(
        self,
        text: Any,
        *,
        user_id: str,
        metadata: Optional[dict] = None,
        infer: bool = True,
        prompt: Optional[str] = None,
    ) -> dict:
        self.last_add_infer = infer
        self.last_add_prompt = prompt
        self.last_add_payload = text
        if isinstance(text, list):
            # Mem0 canonical call path: list of chat-style messages.
            text_value = "\n".join(
                str(item.get("content") or "")
                for item in text
                if isinstance(item, dict)
            ).strip()
        else:
            text_value = str(text)
        memory_id = uuid.uuid4().hex[:12]
        self._store[memory_id] = {
            "id": memory_id,
            "memory": text_value,
            "user_id": user_id,
            "metadata": dict(metadata or {}),
            "score": 1.0,
        }
        return {"results": [{"id": memory_id}]}

    def search(
        self,
        query: str,
        *,
        filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        top_k: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> dict:
        self.last_search_filters = dict(filters or {})
        self.last_search_user_id = user_id
        self.last_search_top_k = top_k
        self.last_search_limit = limit
        effective_user_id = user_id or self.last_search_filters.get("user_id")
        effective_limit = top_k if top_k is not None else (limit if limit is not None else 10)
        results = [
            v for v in self._store.values() if v["user_id"] == effective_user_id
        ][:effective_limit]
        # Attach simple relevance score based on word overlap
        for r in results:
            words = set(query.lower().split())
            mem_words = set(r["memory"].lower().split())
            r["score"] = len(words & mem_words) / max(len(words), 1)
        return {"results": results}

    def get_all(
        self,
        *,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
        **ignored: Any,
    ) -> dict:
        """Like Mem0: unknown parameters are swallowed, and the default is 20 entries."""
        self.last_get_all_filters = dict(filters or {})
        user_id = self.last_get_all_filters.get("user_id")
        return {"results": [v for v in self._store.values() if v["user_id"] == user_id][:top_k]}

    def get(self, memory_id: str) -> Optional[dict]:
        self.last_get_memory_id = memory_id
        return self._store.get(memory_id)

    def update(self, *, memory_id: str, data: str = "", **kwargs: Any) -> None:
        if memory_id in self._store:
            self._store[memory_id]["memory"] = data
            metadata = kwargs.get("metadata")
            if isinstance(metadata, dict):
                existing = dict(self._store[memory_id].get("metadata") or {})
                self._store[memory_id]["metadata"] = {**existing, **metadata}

    def delete_all(
        self,
        *,
        filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> None:
        self.last_delete_all_filters = dict(filters or {})
        self.last_delete_all_user_id = user_id
        effective_user_id = user_id or self.last_delete_all_filters.get("user_id")
        to_delete = [k for k, v in self._store.items() if v["user_id"] == effective_user_id]
        for k in to_delete:
            del self._store[k]

    def delete(self, memory_id: str) -> None:
        self.last_delete_memory_id = memory_id
        self._store.pop(memory_id, None)


class _NoHitSearchFakeMemory(_FakeMemory):
    """Fake Memory backend where semantic search returns no hits."""

    def search(
        self,
        query: str,
        *,
        filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        top_k: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> dict:
        self.last_search_filters = dict(filters or {})
        return {"results": []}


class _FakeCoOccurrenceTracker:
    def __init__(self, related_by_memory_id: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> None:
        self.related_by_memory_id = related_by_memory_id or {}
        self.record_calls: List[Dict[str, Any]] = []
        self.prune_calls: List[datetime] = []

    def record_co_occurrence(self, memory_ids, session_id, user_id=None, timestamp=None):
        self.record_calls.append(
            {
                "memory_ids": list(memory_ids),
                "session_id": session_id,
                "user_id": user_id,
            }
        )

    def get_related_memories(self, memory_id, user_id=None, top_k=5, current_time=None):
        items = list(self.related_by_memory_id.get(memory_id, []))
        return items[:top_k]

    def prune_old_co_occurrences(self, current_time=None):
        self.prune_calls.append(current_time)
        return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COMMON_KWARGS = dict(
    host="localhost",
    port=6333,
    collection_prefix="test",
    embedding_model="text-embedding-ada-002",
    dimension=768,
    embedding_remote_endpoint=None,
    llm_model="gpt-4o-mini",
    llm_api_base=None,
    llm_temperature=0.0,
    llm_max_tokens=None,
    llm_api_key="test-key",
)


def _make_backend(**overrides: Any) -> Mem0MemoryBackend:
    kwargs = {**_COMMON_KWARGS, **overrides, "client": _FakeMemory()}
    return Mem0MemoryBackend(**kwargs)


def _make_backend_nohit_search(**overrides: Any) -> Mem0MemoryBackend:
    kwargs = {**_COMMON_KWARGS, **overrides, "client": _NoHitSearchFakeMemory()}
    return Mem0MemoryBackend(**kwargs)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_mem0_embedder_model_is_passed_verbatim(monkeypatch):
    captured: Dict[str, Any] = {}

    class _CaptureMemory:
        @staticmethod
        def from_config(config):
            captured["config"] = config
            completions = SimpleNamespace(create=None)
            client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            return SimpleNamespace(llm=SimpleNamespace(generate_response=None, client=client), db=SimpleNamespace())

    import sys
    import types

    monkeypatch.setitem(sys.modules, "mem0", types.SimpleNamespace(Memory=_CaptureMemory))

    Mem0MemoryBackend(
        **{
            **_COMMON_KWARGS,
            "embedding_model": "text-embedding-granite-embedding-278m-multilingual",
            "embedding_remote_endpoint": "http://host.docker.internal:1234/v1",
            "embedding_api_key": "embedding-key",
            "client": None,
        }
    )

    assert captured["config"]["embedder"]["config"]["api_key"] == "embedding-key"

    assert captured["config"]["embedder"]["config"]["model"] == (
        "text-embedding-granite-embedding-278m-multilingual"
    )


def test_upsert_returns_memory_record():
    backend = _make_backend()
    rec = backend.upsert("u1", "alpha beta gamma", metadata={"tag": "x"})
    assert rec.user_id == "u1"
    assert rec.text == "alpha beta gamma"
    assert rec.metadata.get("memory_id") is not None
    assert rec.metadata["tag"] == "x"
    assert backend._memory.last_add_infer is True


def test_upsert_normalizes_message_payload_content_shapes():
    backend = _make_backend()

    backend.upsert(
        "u1",
        "fallback text",
        messages=[
            {"role": "user", "content": [{"text": "alpha"}, "beta"]},
            {"role": "assistant", "content": {"text": "gamma"}},
            {"role": "user", "content": None},
            "ignored-non-dict",
        ],
    )

    payload = backend._memory.last_add_payload
    assert isinstance(payload, list)
    assert payload == [{"role": "user", "content": "alpha\nbeta"}]


def test_upsert_compacts_infer_payload_for_long_messages():
    backend = _make_backend()

    very_long_user = "u" * 4000
    very_long_assistant = "a" * 4000

    backend.upsert(
        "u1",
        "short summary",
        messages=[
            {"role": "user", "content": very_long_user},
            {"role": "assistant", "content": very_long_assistant},
        ],
    )

    payload = backend._memory.last_add_payload
    assert isinstance(payload, list)
    assert payload

    total_chars = sum(len(str(item.get("content") or "")) for item in payload if isinstance(item, dict))
    assert total_chars <= backend._INFER_MAX_CHARS

    # At least one payload entry should indicate truncation for oversized content.
    assert any(
        str(item.get("content") or "").endswith("[truncated]")
        for item in payload
        if isinstance(item, dict)
    )


def test_upsert_with_infer_disabled_writes_verbatim_payload():
    backend = _make_backend(infer_enabled=False)

    backend.upsert(
        "u1",
        "important summary text",
        messages=[
            {"role": "user", "content": "very detailed message that would otherwise go through infer"},
        ],
    )

    assert backend._memory.last_add_infer is False
    assert backend._memory.last_add_payload == [{"role": "user", "content": "important summary text"}]


def test_load_with_query_applies_importance_scoring():
    backend = _make_backend()
    backend.upsert("u1", "machine learning basics")
    backend.upsert("u1", "completely unrelated topic")
    backend.upsert("u1", "machine learning advanced techniques")

    records = backend.load("u1", query="machine learning", top_k=5)
    assert len(records) >= 1
    assert backend._memory.last_search_filters == {"user_id": "u1"}
    # Records with higher relevance should appear first
    texts = [r.text for r in records]
    assert any("machine learning" in t for t in texts)


def test_search_uses_filters_based_api_only():
    backend = _make_backend()
    backend.upsert("u1", "search scope")

    _ = backend.load("u1", query="search", top_k=3)

    assert backend._memory.last_search_filters == {"user_id": "u1"}
    assert backend._memory.last_search_user_id is None
    assert backend._memory.last_search_top_k == 10
    assert backend._memory.last_search_limit is None


def test_load_with_query_falls_back_to_recent_when_search_has_no_hits():
    backend = _make_backend_nohit_search()
    backend.upsert("u1", "most recent memory one")
    backend.upsert("u1", "most recent memory two")

    records = backend.load("u1", query="unrelated query", top_k=5)

    assert len(records) == 2
    assert backend._memory.last_search_filters == {"user_id": "u1"}
    assert backend._memory.last_get_all_filters == {"user_id": "u1"}


def test_load_without_query_returns_all_sorted_by_created_at():
    backend = _make_backend()
    backend.upsert("u1", "first entry")
    backend.upsert("u1", "second entry")

    records = backend.load("u1", top_k=10)
    assert len(records) == 2


def test_load_top_k_limits_results():
    backend = _make_backend()
    for i in range(10):
        backend.upsert("u1", f"memory entry {i}")

    records = backend.load("u1", top_k=3)
    assert len(records) <= 3


def test_load_include_related_respects_fanout_cap():
    backend = _make_backend(co_occurrence_fanout_cap=2, co_occurrence_related_top_k_per_memory=5)

    # Seed records and keep deterministic insertion order for fake get_all/search.
    for i in range(1, 8):
        backend.upsert("u1", f"memory entry {i}")

    records_all = backend.load("u1", top_k=10)
    ids = [r.metadata.get("memory_id") for r in records_all]
    primary_1, primary_2 = ids[0], ids[1]
    related_candidates = ids[2:6]

    fake_tracker = _FakeCoOccurrenceTracker(
        related_by_memory_id={
            primary_1: [
                {"memory_id": related_candidates[0], "strength": 0.5, "co_occurrence_count": 3},
                {"memory_id": related_candidates[1], "strength": 0.4, "co_occurrence_count": 2},
                {"memory_id": related_candidates[2], "strength": 0.3, "co_occurrence_count": 1},
            ],
            primary_2: [
                {"memory_id": related_candidates[3], "strength": 0.6, "co_occurrence_count": 4},
            ],
        }
    )
    backend._co_occurrence_tracker = fake_tracker

    out = backend.load("u1", top_k=2, include_related=True, session_id="s-1")
    # 2 primary + capped 2 related max
    assert len(out) <= 4
    related_out = [r for r in out if r.metadata.get("memory_id") not in {primary_1, primary_2}]
    assert len(related_out) <= 2


def test_load_include_related_prune_maintenance_is_interval_bound():
    backend = _make_backend(co_occurrence_prune_interval_seconds=3600)
    backend.upsert("u1", "memory one")
    backend.upsert("u1", "memory two")

    records_all = backend.load("u1", top_k=10)
    ids = [r.metadata.get("memory_id") for r in records_all]
    p1, p2 = ids[0], ids[1]

    fake_tracker = _FakeCoOccurrenceTracker(
        related_by_memory_id={
            p1: [{"memory_id": p2, "strength": 0.5, "co_occurrence_count": 1}],
            p2: [{"memory_id": p1, "strength": 0.5, "co_occurrence_count": 1}],
        }
    )
    backend._co_occurrence_tracker = fake_tracker

    backend.load("u1", top_k=2, include_related=True, session_id="s-1")
    backend.load("u1", top_k=2, include_related=True, session_id="s-2")
    assert len(fake_tracker.prune_calls) == 1

    # Force the maintenance window to be elapsed and verify a new prune call occurs.
    backend._last_co_occurrence_prune_at = datetime.now(timezone.utc) - timedelta(hours=2)
    backend.load("u1", top_k=2, include_related=True, session_id="s-3")
    assert len(fake_tracker.prune_calls) == 2


def test_load_returns_empty_for_unknown_user():
    backend = _make_backend()
    records = backend.load("nobody", query="anything", top_k=5)
    assert records == []


def test_upsert_metadata_preserved():
    backend = _make_backend()
    rec = backend.upsert("u1", "test text", metadata={"source": "doc1", "page": 3})
    assert rec.metadata["source"] == "doc1"
    assert rec.metadata["page"] == 3


def test_clear_removes_all_user_memories():
    backend = _make_backend()
    backend.upsert("u1", "to be cleared")
    backend.upsert("u1", "also cleared")
    backend.upsert("u2", "other user kept")

    backend.clear("u1")
    # Mem0 v2.x delete_all uses user_id= directly, not filters=
    assert backend._memory.last_delete_all_user_id == "u1"

    assert backend.load("u1", top_k=10) == []
    assert len(backend.load("u2", top_k=10)) == 1


def test_get_all_uses_filters_delete_all_uses_user_id():
    """get_all uses filters= (v2+ API); delete_all uses user_id= (Mem0 v2.x installed)."""
    backend = _make_backend()
    backend.upsert("u1", "to clear")

    backend.load("u1", top_k=5)
    backend.clear("u1")

    assert backend._memory.last_get_all_filters == {"user_id": "u1"}
    assert backend._memory.last_delete_all_user_id == "u1"
    assert backend._memory.last_delete_all_filters == {}


def test_listing_is_not_cut_off_at_mem0s_default_and_starts_with_the_newest():
    backend = _make_backend()
    for i in range(60):
        backend.upsert("u1", f"fact {i}", metadata={"created_at": f"2026-12-01T00:{i:02d}:00+00:00"})

    assert len(backend.load("u1", top_k=200)) == 60
    assert len(backend.get_all_for_dreaming("u1", limit=1000)) == 60
    newest = {r["text"] for r in backend._recent_memories("u1", 10)}
    assert newest == {f"fact {i}" for i in range(50, 60)}


def test_installed_mem0_still_takes_top_k():
    """get_all() ignores parameters it doesn't know, so a rename would go unnoticed."""
    import inspect

    from mem0 import Memory

    assert "top_k" in inspect.signature(Memory.get_all).parameters
    assert "top_k" in inspect.signature(Memory.search).parameters


def test_clear_removes_rated_memories_without_cache_state():
    backend = _make_backend()
    rec = backend.upsert("u1", "cached text")
    mid = rec.metadata["memory_id"]

    backend.set_memory_user_rating(
        point_id=mid,
        metadata={"memory_id": mid},
        rating=5,
    )
    assert backend.find_memory_point(mid)["payload"]["metadata"]["user_rating"] == 5

    backend.clear("u1")

    assert backend.find_memory_point(mid) is None


def test_find_memory_point_returns_correct_shape():
    backend = _make_backend()
    rec = backend.upsert("u1", "findable text")
    mid = rec.metadata["memory_id"]

    point = backend.find_memory_point(mid)
    assert point is not None
    assert point["point_id"] == mid
    assert "payload" in point
    assert point["payload"]["text"] == "findable text"
    assert point["payload"]["user_id"] == "u1"
    assert backend._memory.last_get_memory_id == mid


def test_find_memory_point_returns_none_for_unknown():
    backend = _make_backend()
    assert backend.find_memory_point("nonexistent-id") is None


def test_find_memory_point_handles_null_score():
    backend = _make_backend()
    rec = backend.upsert("u1", "null-score memory")
    mid = rec.metadata["memory_id"]

    # Mem0 get() may return score=None for item lookups.
    backend._memory._store[mid]["score"] = None

    point = backend.find_memory_point(mid)
    assert point is not None
    assert point["point_id"] == mid
    assert point["payload"]["text"] == "null-score memory"


def test_delete_memory_uses_canonical_delete_signature():
    backend = _make_backend()
    rec = backend.upsert("u1", "delete me")
    mid = rec.metadata["memory_id"]

    backend.delete_memory(memory_id=mid, user_id="u1")

    assert backend._memory.last_delete_memory_id == mid
    assert backend.find_memory_point(mid) is None


def test_set_memory_user_rating_persists_to_mem0():
    backend = _make_backend()
    rec = backend.upsert("u1", "rateable memory")
    mid = rec.metadata["memory_id"]

    backend.set_memory_user_rating(
        point_id=mid,
        metadata={"memory_id": mid},
        rating=5,
    )

    point = backend.find_memory_point(mid)
    assert point is not None
    assert point["payload"]["metadata"]["user_rating"] == 5


def test_set_memory_user_rating_appears_in_subsequent_load():
    backend = _make_backend()
    rec = backend.upsert("u1", "rate this")
    mid = rec.metadata["memory_id"]

    backend.set_memory_user_rating(
        point_id=mid,
        metadata={"memory_id": mid},
        rating=4,
    )

    records = backend.load("u1", top_k=10)
    rated = [r for r in records if r.metadata.get("memory_id") == mid]
    assert len(rated) == 1
    assert rated[0].metadata["user_rating"] == 4


def test_set_memory_user_rating_persists_across_subsequent_load():
    backend = _make_backend()
    rec = backend.upsert("u1", "persist rating")
    mid = rec.metadata["memory_id"]

    backend.set_memory_user_rating(
        point_id=mid,
        metadata={"memory_id": mid},
        rating=5,
    )

    records = backend.load("u1", top_k=10)
    rated = [r for r in records if r.metadata.get("memory_id") == mid]
    assert len(rated) == 1
    assert rated[0].metadata.get("user_rating") == 5


def test_co_occurrence_tracking_disabled():
    """With co-occurrence disabled, related memories are never appended."""
    backend = _make_backend(enable_co_occurrence_tracking=False)
    assert backend._co_occurrence_tracker is None

    for i in range(5):
        backend.upsert("u1", f"some memory {i}")

    records = backend.load("u1", query="memory", top_k=3, include_related=True)
    # No extra related memories appended — should stay within top_k
    assert len(records) <= 3


def test_importance_scoring_disabled():
    """With importance scoring disabled, records are still returned."""
    backend = _make_backend(enable_importance_scoring=False)
    assert backend._importance_scorer is None

    backend.upsert("u1", "without importance scoring")
    records = backend.load("u1", top_k=5)
    assert len(records) == 1


def test_multiple_users_isolated():
    backend = _make_backend()
    backend.upsert("alice", "alice memory")
    backend.upsert("bob", "bob memory")

    alice_records = backend.load("alice", top_k=10)
    bob_records = backend.load("bob", top_k=10)

    alice_texts = {r.text for r in alice_records}
    bob_texts = {r.text for r in bob_records}

    assert "alice memory" in alice_texts
    assert "bob memory" not in alice_texts
    assert "bob memory" in bob_texts
    assert "alice memory" not in bob_texts


class _NothingNewFakeMemory(_FakeMemory):
    """Mem0 with infer=True returns an empty result when every fact is already stored."""

    def add(self, text: Any, *, user_id: str, metadata: Optional[dict] = None, infer: bool = True, prompt: Optional[str] = None) -> dict:
        if infer:
            self.last_add_infer = infer
            return {"results": []}
        return super().add(text, user_id=user_id, metadata=metadata, infer=infer)


def test_upsert_empty_infer_result_for_known_fact_writes_nothing():
    backend = Mem0MemoryBackend(**{**_COMMON_KWARGS, "client": _NothingNewFakeMemory()})
    backend._memory.add("user is vegetarian", user_id="u1", infer=False)
    before = len(backend._memory._store)

    backend.upsert("u1", "user is vegetarian")

    assert len(backend._memory._store) == before  # no verbatim duplicate


def test_upsert_message_without_a_fact_writes_nothing():
    backend = Mem0MemoryBackend(**{**_COMMON_KWARGS, "client": _NothingNewFakeMemory()})

    record = backend.upsert("u1", "What is 12*12?")

    assert backend._memory._store == {}
    assert record.metadata["memory_id"] == ""


class _FailingFakeMemory(_FakeMemory):
    """Mem0 raises when the extraction model can't be reached or its answer can't be read."""

    def add(self, text: Any, *, user_id: str, metadata: Optional[dict] = None, infer: bool = True, prompt: Optional[str] = None) -> dict:
        if infer:
            raise RuntimeError("LLM extraction failed: unreachable")
        return super().add(text, user_id=user_id, metadata=metadata, infer=infer)


def test_upsert_keeps_the_message_when_extraction_failed():
    backend = Mem0MemoryBackend(**{**_COMMON_KWARGS, "client": _FailingFakeMemory()})

    backend.upsert("u1", "user lives in Hamburg")
    backend.upsert("u1", "user lives in Hamburg")  # already kept: not stored twice

    assert [v["memory"] for v in backend._memory._store.values()] == ["user lives in Hamburg"]


@pytest.mark.parametrize(
    ("answer", "readable"),
    [
        ('{"memory": []}', True),
        ("{}", True),
        ('```json\n{"memory": [{"id": "0", "text": "User likes tea."}]}\n```', True),
        ("", False),
        (None, False),
        ('{"memory": [{"id": "0", "text": "User lik', False),
        ("I found nothing to remember.", False),
        ('{"facts": ["User likes tea."]}', False),
        ('{"memory": ["User likes tea."]}', False),
        ("[]", False),
    ],
)
def test_unreadable_extraction_answers_count_as_failure(answer, readable):
    memory = SimpleNamespace(llm=SimpleNamespace(generate_response=lambda **kwargs: answer))
    _check_extractions(memory)

    if readable:
        assert memory.llm.generate_response(messages=[], response_format={"type": "json_object"}) == answer
    else:
        with pytest.raises(ValueError):
            memory.llm.generate_response(messages=[], response_format={"type": "json_object"})
    assert memory.llm.generate_response(messages=[]) == answer  # other calls are left alone


def test_what_the_assistant_said_is_not_a_memory():
    facts = [
        {"text": "User is vegetarian.", "attributed_to": "user"},
        {"text": "Assistant suggested a curry.", "attributed_to": "assistant"},
        {"text": "User lives in München."},
    ]
    answer = json.dumps({"memory": facts})
    memory = SimpleNamespace(llm=SimpleNamespace(generate_response=lambda **kwargs: answer))
    _check_extractions(memory)
    checked = json.loads(memory.llm.generate_response(messages=[], response_format={"type": "json_object"}))
    assert [fact["text"] for fact in checked["memory"]] == ["User is vegetarian.", "User lives in München."]


@pytest.mark.parametrize("text,kept", [
    ("User asked for the capital of Peru.", False),
    ("The user requested three more examples.", False),
    ("User has a birthday tomorrow and asked for the capital of Peru.", True),
    ("User requested that all future answers be in bullet points.", True),
    ("The user asked the assistant to remember that the wifi password is on the fridge.", True),
    ("User requests to be addressed using 'Du'.", True),
    ("User asked to be called Paul.", True),
    ("User was asked to lead the project.", True),
    ("User asks for the capital of Peru.", False),
    ("150 Pfund is equal to 75 kg.", False),
    ("3 children live with the user.", True),
    ("User has 3 children.", True),
    ("User wants to know which customer bought the most based on the `sales.csv` file.", False),
    ("User wants to know who bought all the chairs.", False),
    ("The user would like to see how many orders came from Ost.", False),
    ("User wants to know the total of all orders.", False),
    ("User wishes for a table to be sorted by date.", False),
    ("User is interested in knowing whether it rains tomorrow.", False),
    ("User wants to always know which source an answer comes from.", True),
    ("User wants to know where the numbers come from in future answers.", True),
    ("User wants to learn Spanish.", True),
    ("User wants to know more about astronomy.", True),
    ("User wants to see the northern lights.", True),
    ("User needs to be at the airport at 6 on Friday.", True),
    ("User is looking for a new job.", True),
    ("User is interested in what happens in Peru because his wife is from Lima.", True),
])
def test_one_time_requests_are_not_facts(text, kept):
    assert _is_about_the_user({"text": text, "attributed_to": "user"}) is kept


def test_mem0_keeps_no_messages_that_could_bring_back_deleted_memories():
    storage = pytest.importorskip("mem0.memory.storage")
    memory = SimpleNamespace(db=storage.SQLiteManager(":memory:"))
    _keep_no_messages(memory)
    memory.db.save_messages([{"role": "user", "content": "I live in Bonn."}], "user_id=u1")
    memory.db.add_history("m1", None, "User lives in Bonn.", "ADD")
    memory.db.batch_add_history([{"memory_id": "m2", "new_memory": "User lives in Bonn."}])
    assert memory.db.get_last_messages("user_id=u1", limit=10) == []
    for table in ("messages", "history"):
        assert memory.db.connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)


def test_extraction_gets_rules_finding_and_only_the_newest_message():
    backend = Mem0MemoryBackend(
        **{**_COMMON_KWARGS, "client": _FakeMemory(), "custom_instructions": "Write in German."}
    )
    backend.upsert(
        "u1",
        "The user cannot stand mushrooms.",
        messages=[
            {"role": "user", "content": "Summarize the report"},
            {"role": "assistant", "content": "North leads."},
            {"role": "user", "content": "I can't stand mushrooms. Dinner ideas?"},
            {"role": "assistant", "content": "Risotto"},
        ],
    )
    sent = [m["content"] for m in backend._memory.last_add_payload]
    assert sent == ["I can't stand mushrooms. Dinner ideas?"]
    prompt = backend._memory.last_add_prompt
    assert prompt.startswith("Write in German.")
    assert prompt.index("Never store:") < prompt.index("The user cannot stand mushrooms.")


def test_normalize_item_keeps_real_last_accessed():
    backend = _make_backend()
    item = {
        "id": "m1", "memory": "fact", "updated_at": "2026-10-01T00:00:00+00:00",
        "metadata": {"last_accessed": "2026-06-01T00:00:00+00:00"},
    }
    assert backend._normalize_item(item)["metadata"]["last_accessed"] == "2026-06-01T00:00:00+00:00"
    bare = {"id": "m2", "memory": "fact", "updated_at": "2026-10-01T00:00:00+00:00", "metadata": {}}
    assert backend._normalize_item(bare)["metadata"]["last_accessed"] == "2026-10-01T00:00:00+00:00"


def test_already_known_ignores_hits_without_a_score():
    class _UnscoredMemory(_FailingFakeMemory):
        def search(self, query, **kwargs):
            return {"results": [{"id": "x", "memory": "something else", "user_id": "u1"}]}

    backend = Mem0MemoryBackend(**{**_COMMON_KWARGS, "client": _UnscoredMemory()})
    backend.upsert("u1", "user lives in Hamburg")
    assert [v["memory"] for v in backend._memory._store.values()] == ["user lives in Hamburg"]
