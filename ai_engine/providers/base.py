"""Provider adapter contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_engine.providers.registry import ModelSpec


@dataclass
class MediaBlock:
    mime_type: str
    data_b64: str | None = None
    uri: str | None = None
    resolution: str | None = None

    def to_content_block(self) -> dict[str, Any]:
        block: dict[str, Any] = {"mime_type": self.mime_type}
        if self.data_b64:
            block["data"] = self.data_b64
        if self.uri:
            block["uri"] = self.uri
        if self.resolution:
            block["resolution"] = self.resolution
        return block

    def kind(self) -> str:
        if self.mime_type == "application/pdf":
            return "document"
        if self.mime_type.startswith("image/"):
            return "image"
        if self.mime_type.startswith("audio/"):
            return "audio"
        if self.mime_type.startswith("video/"):
            return "video"
        return "text"


@dataclass
class AdapterRequest:
    model: ModelSpec
    task: str
    payload: dict[str, Any]
    media: list[MediaBlock] = field(default_factory=list)
    timeout_seconds: float = 60.0
    system_prompt: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None


@dataclass
class AdapterResponse:
    output: dict[str, Any]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None


class ProviderAdapter:
    async def execute(self, request: AdapterRequest) -> AdapterResponse:  # pragma: no cover - interface
        raise NotImplementedError

    async def aclose(self) -> None:
        return None
