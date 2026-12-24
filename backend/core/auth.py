from __future__ import annotations

import hmac
import secrets
from typing import Callable

from fastapi import Header, HTTPException, Request, status
from pydantic import BaseModel

from backend.core.config import get_settings

SESSION_COOKIE_NAME = "pac_session_token"
SESSION_HEADER_NAME = "X-Session-Token"

_active_session_token: str | None = None
_bearer_verifier: Callable[[str], "RequestContext"] | None = None


class RequestContext(BaseModel):
    """Server-ready request context passed to all analysis, feedback, and ML endpoints."""

    user_id: str = "local_default"
    tenant_id: str = "local"
    role: str = "owner"
    auth_mode: str = "local"


def generate_session_token() -> str:
    """Generate a cryptographically secure random session token for local desktop mode."""
    return secrets.token_urlsafe(32)


def set_active_session_token(token: str | None) -> None:
    """Set the active runtime session token (used by launcher.py or tests)."""
    global _active_session_token
    _active_session_token = token


def get_active_session_token() -> str | None:
    """Return runtime session token if configured, falling back to Settings."""
    if _active_session_token is not None:
        return _active_session_token
    return get_settings().session_token


def verify_session_token(provided: str | None, expected: str | None) -> bool:
    """Constant-time verification of session tokens."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def register_bearer_verifier(verifier: Callable[[str], RequestContext] | None) -> None:
    """Register a custom JWT/License verifier when running in server ('bearer') mode."""
    global _bearer_verifier
    _bearer_verifier = verifier


async def get_current_context(
    request: Request,
    x_session_token: str | None = Header(default=None, alias=SESSION_HEADER_NAME),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> RequestContext:
    """FastAPI dependency enforcing local session-token or server-ready bearer auth."""
    settings = get_settings()

    if settings.local_auth_mode == "disabled":
        return RequestContext(
            user_id="local_default",
            tenant_id="local",
            role="owner",
            auth_mode="disabled",
        )

    if settings.local_auth_mode == "bearer":
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or malformed Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[7:].strip()
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Empty Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if _bearer_verifier is None:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Bearer token verifier is not configured.",
            )
        return _bearer_verifier(token)

    # Default: local desktop session_token mode
    expected_token = get_active_session_token()
    if expected_token is None:
        return RequestContext(
            user_id="local_default",
            tenant_id="local",
            role="owner",
            auth_mode="local_default",
        )

    candidate_token = x_session_token or request.cookies.get(SESSION_COOKIE_NAME)
    if not verify_session_token(candidate_token, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session token.",
        )

    return RequestContext(
        user_id="local_default",
        tenant_id="local",
        role="owner",
        auth_mode="session_token",
    )
