"""JWT access/refresh token creation and verification (HS256)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt as pyjwt

from app.core.exceptions import AuthenticationError, TokenExpiredError
from app.core.ids import new_token

TokenType = Literal["access", "refresh"]


@dataclass(frozen=True)
class IssuedToken:
    token: str
    expires_at: datetime
    jti: str


@dataclass(frozen=True)
class TokenPayload:
    sub: str
    org_id: str
    role: str
    sid: str
    type: TokenType
    jti: str
    exp: datetime


def create_access_token(
    *,
    user_id: str,
    org_id: str,
    role: str,
    session_id: str,
    now: datetime,
    secret: str,
    algorithm: str = "HS256",
    expire_minutes: int = 30,
) -> IssuedToken:
    expires_at = now + timedelta(minutes=expire_minutes)
    jti = new_token(16)
    payload: dict[str, Any] = {
        "sub": user_id,
        "org_id": org_id,
        "role": role,
        "sid": session_id,
        "type": "access",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = pyjwt.encode(payload, secret, algorithm=algorithm)
    return IssuedToken(token=token, expires_at=expires_at, jti=jti)


def create_refresh_token(
    *,
    user_id: str,
    org_id: str,
    role: str,
    session_id: str,
    now: datetime,
    secret: str,
    algorithm: str = "HS256",
    expire_days: int = 7,
) -> IssuedToken:
    expires_at = now + timedelta(days=expire_days)
    jti = new_token(24)
    payload: dict[str, Any] = {
        "sub": user_id,
        "org_id": org_id,
        "role": role,
        "sid": session_id,
        "type": "refresh",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = pyjwt.encode(payload, secret, algorithm=algorithm)
    return IssuedToken(token=token, expires_at=expires_at, jti=jti)


def decode_token(token: str, *, secret: str, algorithm: str = "HS256", expected_type: TokenType) -> TokenPayload:
    if not secret:
        raise AuthenticationError("Authentication is not configured.")
    try:
        raw = pyjwt.decode(
            token,
            secret,
            algorithms=[algorithm],
            options={"require": ["exp", "iat", "sub", "type", "jti", "sid"]},
        )
    except pyjwt.ExpiredSignatureError as exc:
        raise TokenExpiredError("Token has expired.") from exc
    except pyjwt.PyJWTError as exc:
        raise AuthenticationError("Invalid token.") from exc
    if raw.get("type") != expected_type:
        raise AuthenticationError("Invalid token type.")
    return TokenPayload(
        sub=str(raw["sub"]),
        org_id=str(raw.get("org_id", "")),
        role=str(raw.get("role", "")),
        sid=str(raw["sid"]),
        type=raw["type"],
        jti=str(raw["jti"]),
        exp=datetime.fromtimestamp(int(raw["exp"]), tz=UTC),
    )
