"""Deterministic LLM for tests and offline development.

Scripted replies are consumed in order. A reply may be a string, a Pydantic object (serialised to
JSON), an exception instance (raised), or a callable that receives the request and returns any of
those. Every request is recorded so tests can assert on prompts.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel

from app.llm.base import LLMRequest, LLMResponse, TokenUsage

Reply = str | BaseModel | Exception | Callable[[LLMRequest], Any]


class FakeLLM:
    provider = "fake"

    def __init__(self, replies: Iterable[Reply] = (), *, model: str = "fake-model",
                 default: Reply | None = None) -> None:
        self.model = model
        self._replies: deque[Reply] = deque(replies)
        self._default = default
        self.requests: list[LLMRequest] = []

    def queue(self, *replies: Reply) -> None:
        self._replies.extend(replies)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self._replies:
            reply: Any = self._replies.popleft()
        elif self._default is not None:
            reply = self._default
        else:
            raise AssertionError(f"FakeLLM has no scripted reply for purpose={request.purpose!r}")
        if callable(reply) and not isinstance(reply, BaseModel):
            reply = reply(request)
        if isinstance(reply, Exception):
            raise reply
        text = reply.model_dump_json() if isinstance(reply, BaseModel) else str(reply)
        prompt_chars = len(request.system) + sum(len(m.content) for m in request.messages)
        return LLMResponse(
            text=text, provider=self.provider, model=self.model, latency_ms=0, finish_reason="STOP",
            usage=TokenUsage(prompt_tokens=max(1, prompt_chars // 4), completion_tokens=max(1, len(text) // 4)),
        )

    @property
    def remaining(self) -> int:
        return len(self._replies)