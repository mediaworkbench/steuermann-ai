"""Direct HTTP call for short auxiliary-model tasks (titles, intent checks, dreaming)."""

from __future__ import annotations

from typing import Any, Dict

import httpx


async def post_without_reasoning(
    client: httpx.AsyncClient, url: str, *, payload: Dict[str, Any], headers: Dict[str, str]
) -> httpx.Response:
    """POST a chat completion asking reasoning models to skip thinking.

    Thinking makes these small calls slow and can use up ``max_tokens`` before the answer
    starts. Providers that reject ``reasoning_effort`` get the same request without it.
    """
    resp = await client.post(url, json={**payload, "reasoning_effort": "none"}, headers=headers)
    if resp.status_code in (400, 422):
        resp = await client.post(url, json=payload, headers=headers)
    return resp
