"""Errors with a code, so the UI can explain them in the user's language."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException


def error_detail(code: str, message: str, **params: Any) -> dict[str, Any]:
    """``detail`` of an error response. The UI looks ``code`` up under ``requestErrors`` in
    ``frontend/src/i18n/messages.ts`` and fills in ``params``; ``message`` is for API
    clients and logs."""
    return {"code": code, "message": message, **params}


def coded_error(status_code: int, code: str, message: str, **params: Any) -> HTTPException:
    return HTTPException(status_code=status_code, detail=error_detail(code, message, **params))
