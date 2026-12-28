"""Authentication endpoints: DB-backed login and forced password change.

Login verification happens here (argon2id) against the ``users`` table. The Next.js
login route calls ``POST /api/auth/login`` and, on success, mints the session JWT — the
JWT/session lifecycle stays in the frontend. ``POST /api/auth/change-password`` lets a
user (typically on first login) replace an auto-generated temporary password.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.auth import CurrentUser, hash_password, resolve_current_user, verify_password
from backend.db import UserStore
from backend.errors import coded_error
from backend.rate_limit import limiter, login_ip_key, login_username_key
from backend.single_user import require_api_access

logger = logging.getLogger(__name__)

# Minimum length for a user-chosen password.
_MIN_PASSWORD_LENGTH = 8

router = APIRouter(
    prefix="/api/auth",
    tags=["auth"],
    dependencies=[Depends(require_api_access)],
)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=1, max_length=1024)


class LoginResponse(BaseModel):
    user_id: str
    username: str
    email: str
    role: str
    must_change_password: bool
    token_version: int = 0


class MeResponse(BaseModel):
    user_id: str
    username: str
    email: str
    role: str
    must_change_password: bool


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=1024)
    new_password: str = Field(..., min_length=1, max_length=1024)


def _get_user_store(request: Request) -> UserStore:
    store = getattr(request.app.state, "user_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="User store unavailable")
    return store


@router.post("/login", response_model=LoginResponse)
@limiter.limit("5/minute", key_func=login_ip_key)
@limiter.limit("10/minute", key_func=login_username_key)
def login(body: LoginRequest, request: Request) -> LoginResponse:
    """Verify credentials against the DB and return the resolved identity + role.

    Rate-limited per client IP (forwarded by the proxy) and per username to blunt
    password brute-forcing, since FastAPI is reachable directly as well as through the proxy.
    """
    store = _get_user_store(request)
    record = store.get_user_by_username_with_hash(body.username.strip())

    # Uniform 401 for unknown user / bad password to avoid user enumeration.
    if not record or not verify_password(body.password, record.get("password_hash") or ""):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    if (record.get("status") or "active") != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is not active",
        )

    role = record.get("role_name")
    if not role:
        # A user with no role assigned cannot be authorized.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No role assigned to this account",
        )

    return LoginResponse(
        user_id=record["user_id"],
        username=record["username"],
        email=record.get("email") or "",
        role=role,
        must_change_password=bool(record.get("must_change_password", False)),
        token_version=int(record.get("token_version") or 0),
    )


@router.get("/me", response_model=MeResponse)
def me(request: Request, current_user: CurrentUser = Depends(resolve_current_user)) -> MeResponse:
    """Return the caller's authoritative identity (DB-fresh role/status via re-validation).

    ``resolve_current_user`` already rejects deleted (401) / suspended (403) accounts and
    resolves the current DB role, so the frontend can trust this over the JWT's stale
    claims. (The `/api/auth/*` exemption means a forced-change user can still call this.)
    """
    store = getattr(request.app.state, "user_store", None)
    record = store.get_user_by_id(current_user.user_id) if store is not None else None
    return MeResponse(
        user_id=current_user.user_id,
        username=current_user.username,
        email=(record or {}).get("email") or "",
        role=current_user.role,
        must_change_password=bool((record or {}).get("must_change_password", False)),
    )


@router.post("/change-password")
@limiter.limit("10/minute")
def change_password(
    body: ChangePasswordRequest,
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
) -> dict:
    """Replace the authenticated user's password and clear the must-change flag."""
    store = _get_user_store(request)
    record = store.get_user_by_id_with_hash(current_user.user_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if not verify_password(body.current_password, record.get("password_hash") or ""):
        raise coded_error(
            status.HTTP_401_UNAUTHORIZED, "wrong_current_password", "Current password is incorrect"
        )

    new_password = body.new_password
    if len(new_password) < _MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"New password must be at least {_MIN_PASSWORD_LENGTH} characters",
        )
    if new_password == body.current_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must differ from the current password",
        )

    store.set_password_hash(
        user_id=current_user.user_id,
        password_hash=hash_password(new_password),
        must_change_password=False,
    )
    # Invalidate every other session for this user (e.g. an attacker's). The caller's own
    # cookie is re-minted by the frontend route with this returned version, so they stay in.
    new_version = store.bump_token_version(current_user.user_id)
    return {"ok": True, "token_version": new_version if new_version is not None else 0}


@router.post("/logout")
def logout(
    request: Request,
    current_user: CurrentUser = Depends(resolve_current_user),
) -> dict:
    """Make logout real: bump token_version so the just-cleared cookie can't be replayed.

    Best-effort from the frontend, which clears the cookie regardless of this result.
    """
    store = _get_user_store(request)
    new_version = store.bump_token_version(current_user.user_id)
    return {"ok": True, "token_version": new_version if new_version is not None else 0}
