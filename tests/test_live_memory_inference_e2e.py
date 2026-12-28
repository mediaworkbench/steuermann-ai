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
    base_url, user_id, headers = live_connection()

    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    short_token = f"SHORT_TOKEN_{stamp}"
    long_token = f"LONG_TOKEN_{stamp}"

    def chat(client: httpx.Client, message: str, conversation_id: str) -> dict:
        response = client.post(
            f"{base_url}/api/chat",
            headers=headers,
            json={
                "message": message,
                "user_id": user_id,
                "language": "en",
                "conversation_id": conversation_id,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert isinstance(payload, dict), payload
        return payload

    def delete_test_memories(client: httpx.Client) -> None:
        # SHORT_TOKEN and LONG_TOKEN memories embed almost identically across runs, so a
        # leftover one would be recalled instead of this run's token.
        for prefix in ("SHORT_TOKEN_", "LONG_TOKEN_"):
            found = client.get(
                f"{base_url}/api/memories",
                headers=headers,
                params={"query": prefix, "limit": 50, "include_related": "false"},
            )
            if found.status_code != 200:
                continue
            for item in found.json().get("items") or []:
                if prefix in str(item.get("text") or ""):
                    client.delete(f"{base_url}/api/memories/{item['memory_id']}", headers=headers)

    def new_conversation(client: httpx.Client) -> str:
        response = client.post(
            f"{base_url}/api/conversations", headers=headers, json={"title": "Live memory test"}
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    with httpx.Client(timeout=120.0) as client:
        delete_test_memories(client)
        # Two conversations: one for the storage turns, one for the cross-session recall.
        # This isolates short-term (conversation context) from long-term (Mem0) memory.
        conv_store = new_conversation(client)
        conv_recall = new_conversation(client)
        try:
            # --- Short-term recall (same conversation, in-context) ---
            _ = chat(
                client,
                f"Remember this token for recall verification: {short_token}. Reply only with ACK_SHORT.",
                conv_store,
            )

            time.sleep(2.0)
            short_recall = chat(
                client,
                "What token did I ask you to remember? Reply with the exact token only.",
                conv_store,
            )
            short_recall_text = str(short_recall.get("response") or "")
            assert short_token in short_recall_text, short_recall

            # --- Long-term storage (same conversation as short-term, for Mem0 persistence) ---
            _ = chat(
                client,
                f"Store this as a persistent long-term memory fact for future turns: {long_token}. Reply only with ACK_LONG.",
                conv_store,
            )

            # Allow async memory update flow to complete before querying memories.
            time.sleep(2.0)

            memories_response = client.get(
                f"{base_url}/api/memories",
                headers=headers,
                params={"query": long_token, "limit": 10, "include_related": "false"},
            )
            assert memories_response.status_code == 200, memories_response.text
            memories_payload = memories_response.json()
            items = memories_payload.get("items") if isinstance(memories_payload, dict) else None
            assert isinstance(items, list), memories_payload
            assert any(long_token in str(item.get("text") or "") for item in items), memories_payload

            # --- Long-term recall (fresh conversation — must rely on Mem0, not conversation context) ---
            time.sleep(1.0)
            long_recall = chat(
                client,
                "What persistent long-term token did I ask you to store? Reply with the exact token only.",
                conv_recall,
            )
            long_recall_text = str(long_recall.get("response") or "")
            assert long_token in long_recall_text, long_recall

            metadata = long_recall.get("metadata") or {}
            memories_used = metadata.get("memories_used") or []
            assert isinstance(memories_used, list), long_recall
        finally:
            for conversation_id in (conv_store, conv_recall):
                client.delete(f"{base_url}/api/conversations/{conversation_id}", headers=headers)
            delete_test_memories(client)
