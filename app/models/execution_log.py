from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from app.core.ids import PyObjectId
from app.models.base import MongoModel


class LLMCallInfo(BaseModel):
    provider: str
    model: str
    prompt_tokens: int | None = Field(None, ge=0)
    completion_tokens: int | None = Field(None, ge=0)
    est_cost_usd: float | None = Field(None, ge=0)
    latency_ms: int = Field(ge=0)


class ErrorRecord(BaseModel):
    type: str
    message: str = Field(max_length=1000)  # already redacted by the writer


class AgentExecutionLog(MongoModel):
    """One node execution inside a workflow run. user_id is optional for system jobs."""

    run_id: str = Field(min_length=1, max_length=64)
    user_id: PyObjectId | None = None
    workflow: str
    node: str
    agent: str | None = None
    attempt: int = Field(1, ge=1)
    status: Literal["success", "retry", "fallback", "error"]
    started_at: AwareDatetime
    duration_ms: int = Field(ge=0)
    llm: LLMCallInfo | None = None
    error: ErrorRecord | None = None