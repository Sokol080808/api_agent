from __future__ import annotations

import os

from fastapi import Header, HTTPException, status

AUTH_HEADER = "X-Auth-Token"
USER_HEADER = "X-User-Id"


def require_user(
    x_auth_token: str | None = Header(default=None, alias=AUTH_HEADER),
    x_user_id: str | None = Header(default=None, alias=USER_HEADER),
) -> str:
    expected = os.environ.get("API_AGENT_AUTH_TOKEN", "")
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server is not configured: API_AGENT_AUTH_TOKEN env var is missing",
        )
    if not x_auth_token or x_auth_token != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or missing {AUTH_HEADER} header",
        )
    if not x_user_id or not x_user_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing {USER_HEADER} header",
        )
    return x_user_id.strip()
