"""Authentication and user schemas."""

from __future__ import annotations

from pydantic import Field, field_validator

from app.schemas.common import APIModel, ORMModel, UTCDateTime


class LoginRequest(APIModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("email")
    @classmethod
    def _email_basic(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or " " in v:
            raise ValueError("Invalid email address.")
        return v


class RefreshRequest(APIModel):
    refresh_token: str = Field(min_length=10)


class LogoutRequest(APIModel):
    refresh_token: str | None = None


class UserOut(ORMModel):
    id: str
    org_id: str
    email: str
    name: str
    role: str
    active: bool = True


class TokenResponse(APIModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


class MeResponse(ORMModel):
    id: str
    org_id: str
    email: str
    name: str
    role: str
    class_ids: list[str] = Field(default_factory=list)
    subject_ids: list[str] = Field(default_factory=list)


class SessionOut(ORMModel):
    id: str
    created_at: UTCDateTime
    last_used_at: UTCDateTime | None = None
    expires_at: UTCDateTime
    revoked_at: UTCDateTime | None = None
