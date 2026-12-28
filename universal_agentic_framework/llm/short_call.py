"""Calls for short auxiliary-model tasks (titles, intent checks, dreaming, memories)."""

from __future__ import annotations

from typing import Any, Callable, Dict

import httpx
from openai import BadRequestError, UnprocessableEntityError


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


def without_reasoning(call: Callable[..., Any], **extra: Any) -> Callable[..., Any]:
    """``call`` (an OpenAI-SDK based request) with ``extra`` added, which asks reasoning
    models to skip thinking. Repeated without it when the provider rejects the request."""

    def request(*args: Any, **kwargs: Any) -> Any:
        try:
            return call(*args, **kwargs, **extra)
        except (BadRequestError, UnprocessableEntityError):
            return call(*args, **kwargs)

    return request
