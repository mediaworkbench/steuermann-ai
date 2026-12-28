"""Connection settings for tests that call the running stack (RUN_LIVE_STACK_TESTS=1).

    LIVE_CHAT_ACCESS_TOKEN   the stack's CHAT_ACCESS_TOKEN
    LIVE_USER_ID             an existing, active user (default: AUTH_USERNAME)
    LIVE_USER_TOKEN_VERSION  that user's ``users.token_version`` (default: 0); it goes up
                             with every logout and password change
"""

from __future__ import annotations

import os

import pytest


def live_connection() -> tuple[str, str, dict[str, str]]:
    """(base URL, user id, request headers); skips the test when no token is set."""
    token = os.getenv("LIVE_CHAT_ACCESS_TOKEN", "").strip()
    if not token:
        pytest.skip("LIVE_CHAT_ACCESS_TOKEN is required for live stack tests")
    user_id = (os.getenv("LIVE_USER_ID") or os.getenv("AUTH_USERNAME") or "anonymous").strip()
    headers = {
        "x-chat-token": token,
        "x-authenticated-user-id": user_id,
        "x-authenticated-username": user_id,
        # The stack replaces this with the user's current role from its database.
        "x-authenticated-role": "user",
        "x-authenticated-token-version": os.getenv("LIVE_USER_TOKEN_VERSION", "0").strip(),
    }
    return os.getenv("LIVE_API_BASE_URL", "http://localhost:8001").rstrip("/"), user_id, headers
