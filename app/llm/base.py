"""Provider-independent LLM interface.

Agents depend only on `LLMClient`. Provider adapters translate to and from their wire formats and
normalise errors to the types in `app.llm.errors`, so retry and fallback logic never sees provider-
specific exceptions.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    system: str = ""
    messages: list[ChatMessage] = Field(min_length=1)
    response_schema: type[BaseModel] | None = None  # when set, the provider is asked for JSON output
    temperature: float = Field(0.2, ge=0, le=2)
    max_tokens: int = Field(1500, ge=1, le=65536)
    timeout_s: float | None = None                    # None = the client's configured default
    purpose: str = "unspecified"                      # for logs and metrics, e.g. "research.answer"


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None              # includes any reasoning tokens that are billed


class LLMResponse(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    text: str
    parsed: BaseModel | None = None
    usage: TokenUsage | None = None
    provider: str
    model: str
    latency_ms: int = Field(ge=0)
    finish_reason: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    provider: str
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one completion. Must raise only `app.llm.errors.LLMError` subclasses on failure.

        Adapters do not retry: retries belong to the orchestrator, which knows the context.
        """
        ...