from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from app.core.ids import PyObjectId
from app.models.base import OwnedModel, TopicId

Trend = Literal["improving", "declining", "stable", "insufficient_data"]
TopicStatus = Literal["weak", "developing", "strong", "insufficient_data"]
InsightKind = Literal["weakness", "strength", "improvement", "decline", "coverage_gap", "practice_more"]
InsightSource = Literal["ai", "rules"]


class SummarySource(BaseModel):
    attempt_count: int = Field(ge=0)
    last_attempt_id: PyObjectId | None = None
    last_submitted_at: AwareDatetime | None = None


class OverallStats(BaseModel):
    attempts: int = Field(ge=0)
    questions: int = Field(ge=0)
    accuracy: float | None = Field(None, ge=0, le=1)
    recent_accuracy: float | None = Field(None, ge=0, le=1)


class TopicStats(BaseModel):
    topic_id: TopicId
    questions: int = Field(ge=0)
    correct: int = Field(ge=0)
    accuracy: float | None = Field(None, ge=0, le=1)
    lower_bound: float | None = Field(None, ge=0, le=1)
    recent_accuracy: float | None = Field(None, ge=0, le=1)
    trend: Trend
    status: TopicStatus
    last_practised_at: AwareDatetime | None = None


class InsightRecord(BaseModel):
    kind: InsightKind
    topic_id: TopicId | None = None
    text: str = Field(min_length=1, max_length=600)
    evidence: dict[str, float | int] = Field(default_factory=dict)


class PerformanceSummary(OwnedModel):
    """Snapshot computed from quiz attempts. Insert-only; reproducible from the attempts it names."""

    course_id: PyObjectId
    algorithm_version: str
    computed_at: AwareDatetime
    source: SummarySource
    overall: OverallStats
    topics: list[TopicStats] = Field(default_factory=list)
    insights: list[InsightRecord] = Field(default_factory=list)
    insights_source: InsightSource = "rules"   # "ai": written by the LLM and checked; "rules": templates in code