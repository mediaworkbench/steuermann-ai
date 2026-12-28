from __future__ import annotations

import os
import time
from datetime import datetime, UTC

import httpx
import pytest

from tests.live_stack import live_connection


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_STACK_TESTS", "").strip().lower() not in {"1", "true", "yes"},
    reason="Set RUN_LIVE_STACK_TESTS=1 to run live stack memory E2E tests.",
)
def test_live_memory_short_and_long_term_inference() -> None:
    """Recall within a conversation, and across conversations through stored memories.

    Afterwards every memory the user gained during the run is deleted, so don't chat as
    LIVE_USER_ID meanwhile.
    """
    base_url, user_id, headers = live_connection()

    stamp = datetime.now(UTC).strftime("%H%M%S")
    short_code = f"SC-{stamp}"
    long_code = f"LK-{stamp}"

    with httpx.Client(base_url=base_url, headers=headers, timeout=120.0) as client:

        def chat(message: str, conversation_id: str, *, memory: bool) -> str:
            response = client.post(
                "/api/chat",
                json={
                    "message": message,
                    "user_id": user_id,
                    "language": "en",
                    "conversation_id": conversation_id,
                    "memory_enabled": memory,
                },
            )
            assert response.status_code == 200, response.text
            return str(response.json().get("response") or "")

        def memories() -> dict[str, str]:
            response = client.get("/api/memories", params={"limit": 100, "include_related": "false"})
            assert response.status_code == 200, response.text
            return {item["memory_id"]: str(item.get("text") or "") for item in response.json()["items"]}

        def new_conversation() -> str:
            response = client.post("/api/conversations", json={"title": "Live memory test"})
            assert response.status_code == 201, response.text
            return response.json()["id"]

        existing = set(memories())
        conversations = [new_conversation(), new_conversation()]
        try:
            # Short-term: the conversation itself, without stored memories.
            chat(f"The door code is {short_code}. Reply only with OK.", conversations[0], memory=False)
            recalled = chat("What is the door code? Reply with the code only.", conversations[0], memory=False)
            assert short_code in recalled

            # Long-term: stored from one conversation, recalled in another.
            chat(f"Please remember: my locker code is {long_code}.", conversations[0], memory=True)
            stored = {k: v for k, v in memories().items() if k not in existing}
            assert any(long_code in text for text in stored.values()), stored

            recalled = chat("What is my locker code? Reply with the code only.", conversations[1], memory=True)
            assert long_code in recalled
        finally:
            for conversation_id in conversations:
                client.delete(f"/api/conversations/{conversation_id}")
            time.sleep(2.0)
            for memory_id in set(memories()) - existing:
                client.delete(f"/api/memories/{memory_id}")
