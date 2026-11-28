"""Per-run execution tracing: one record per node attempt, with LLM usage, persisted at the end of the run.

LLM calls are recorded by `RecordingLLM`, a thin wrapper the agents receive instead of the raw client.
It reports each completed call to the trace that is active in the current context (a contextvar set by
the `traced` decorator), so agents don't need to know tracing exists.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import AppError
from app.core.logging import redact_text
from app.llm.base import LLMClient, LLMRequest, LLMResponse
from app.llm.factory import estimate_cost_usd
from app.models.execution_log import AgentExecutionLog, ErrorRecord, LLMCallInfo

_current_calls: contextvars.ContextVar[list[LLMResponse] | None] = contextvars.ContextVar("llm_calls", default=None)
_current_tracer: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar("tracer", default=None)


class RecordingLLM:
    """LLMClient wrapper that records every successful call into the active node trace."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.provider = inner.provider
        self.model = inner.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        response = self._inner.complete(request)
        calls = _current_calls.get()
        if calls is not None:
            calls.append(response)
        return response


@dataclass
class NodeTrace:
    node: str
    agent: str | None
    attempt: int
    status: str
    started_at: datetime
    duration_ms: int
    llm_calls: list[LLMResponse] = field(default_factory=list)
    error_type: str | None = None
    error_message: str | None = None


class Tracer:
    def __init__(self, run_id: str, workflow: str, user_id: str | None, clock: Clock) -> None:
        self.run_id = run_id
        self.workflow = workflow
        self.user_id = user_id
        self.clock = clock
        self.traces: list[NodeTrace] = []

    def attempts(self, node: str) -> int:
        return sum(t.node == node for t in self.traces)

    def mark_last(self, node: str, status: str) -> None:
        for trace in reversed(self.traces):
            if trace.node == node:
                trace.status = status
                return

    def to_logs(self, settings: Settings) -> list[AgentExecutionLog]:
        logs = []
        for t in self.traces:
            llm = None
            if t.llm_calls:
                prompt = [c.usage.prompt_tokens for c in t.llm_calls if c.usage]
                completion = [c.usage.completion_tokens for c in t.llm_calls if c.usage]
                prompt_total = sum(p for p in prompt if p is not None) if prompt and None not in prompt else None
                completion_total = sum(c for c in completion if c is not None) \
                    if completion and None not in completion else None
                costs = [estimate_cost_usd(c.usage, settings) for c in t.llm_calls]
                llm = LLMCallInfo(provider=t.llm_calls[0].provider, model=t.llm_calls[0].model,
                                  prompt_tokens=prompt_total, completion_tokens=completion_total,
                                  est_cost_usd=sum(costs) if costs and None not in costs else None,
                                  latency_ms=sum(c.latency_ms for c in t.llm_calls))
            error = ErrorRecord(type=t.error_type, message=t.error_message or "") if t.error_type else None
            logs.append(AgentExecutionLog(run_id=self.run_id, user_id=self.user_id, workflow=self.workflow,
                                          node=t.node, agent=t.agent, attempt=t.attempt, status=t.status,
                                          started_at=t.started_at, duration_ms=t.duration_ms, llm=llm, error=error))
        return logs


@contextlib.contextmanager
def use_tracer(tracer: Tracer) -> Iterator[Tracer]:
    """Make `tracer` the active tracer for the graph run executed inside this block."""
    token = _current_tracer.set(tracer)
    try:
        yield tracer
    finally:
        _current_tracer.reset(token)


def current_tracer() -> Tracer:
    tracer = _current_tracer.get()
    if tracer is None:
        raise RuntimeError("no active tracer: run the graph through Orchestrator.run()")
    return tracer


def traced(node: str, agent: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorate a graph-node method so each attempt (including failed ones LangGraph retries) is recorded.

    The active tracer comes from a context variable set by `use_tracer`. LangGraph runs nodes and error
    handlers in a copy of the caller's context, so the variable is visible there.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(self: Any, state: dict[str, Any]) -> Any:
            tracer = current_tracer()
            calls: list[LLMResponse] = []
            token = _current_calls.set(calls)
            started_at, t0 = tracer.clock.now(), time.perf_counter()
            trace = NodeTrace(node=node, agent=agent, attempt=tracer.attempts(node) + 1, status="success",
                              started_at=started_at, duration_ms=0, llm_calls=calls)
            try:
                return fn(self, state)
            except Exception as exc:
                retryable = bool(getattr(exc, "retryable", False))
                trace.status = "retry" if retryable else "error"
                trace.error_type = type(exc).__name__
                trace.error_message = redact_text(str(exc))[:1000]
                raise
            finally:
                trace.duration_ms = int((time.perf_counter() - t0) * 1000)
                tracer.traces.append(trace)
                _current_calls.reset(token)

        return wrapper

    return decorator


def user_message_for(exc: BaseException) -> str:
    return exc.user_message if isinstance(exc, AppError) else "Something went wrong. Please try again."