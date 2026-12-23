"""Shared schema helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _to_utc(v: Any) -> Any:
    if isinstance(v, datetime):
        if v.tzinfo is None:
            return v.replace(tzinfo=UTC)
        return v.astimezone(UTC)
    if isinstance(v, str):
        try:
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return v
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    return v


UTCDateTime = Annotated[datetime, BeforeValidator(_to_utc)]


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")


class MessageResponse(BaseModel):
    message: str
    detail: dict[str, Any] | None = None


class PageMeta(BaseModel):
    total: int
    returned: int


class IdResponse(BaseModel):
    id: str = Field(description="Identifier of the created resource")
