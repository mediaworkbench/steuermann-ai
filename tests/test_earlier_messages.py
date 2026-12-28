"""Chats longer than one page: the newest messages first, earlier ones on request."""
from __future__ import annotations

import uuid

import pytest

from backend import db
from backend.routers import conversations


@pytest.fixture
def store(isolated_db_dsn):
    pool = db.DatabasePool(db.DatabaseConfig(dsn=isolated_db_dsn, minconn=1, maxconn=2))
    yield db.ConversationStore(pool)
    pool.close()


def _chat(store, count: int) -> tuple[str, list[int]]:
    conv = store.create_conversation(str(uuid.uuid4()), user_id="u-long")
    rows = [store.add_message(conv["id"], "user", f"m{i}") for i in range(count)]
    return conv["id"], [r["id"] for r in rows]


def test_pages_cover_the_chat_without_gaps(store, monkeypatch):
    monkeypatch.setattr(conversations, "MESSAGE_PAGE_SIZE", 3)
    chat, ids = _chat(store, 7)
    other, _ = _chat(store, 1)

    page = conversations._newest_messages(store, chat)
    seen = [m["id"] for m in page["messages"]]
    assert seen == ids[4:] and page["has_earlier"]
    while page["has_earlier"]:
        page = conversations._newest_messages(store, chat, before_id=seen[0])
        seen = [m["id"] for m in page["messages"]] + seen
    assert seen == ids

    # Exactly one page has nothing before it; an id of another chat finds nothing.
    assert conversations._newest_messages(store, chat, before_id=ids[3])["has_earlier"] is False
    assert store.get_messages(other, before_id=ids[3]) == []
