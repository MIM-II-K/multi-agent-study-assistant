"""Performance Analysis contracts (docs/architecture.md, section 7)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.models.performance import InsightKind, InsightSource, TopicStatus, Trend


class AnalysePerformancePayload(BaseModel):
    generate_insights: bool = True     # False: statistics and rule-based insights only, no LLM call


class PerformanceRequest(BaseModel):
    user_id: str
    course_id: str
    generate_insights: bool = False


class TopicPerformance(BaseModel):
    topic_id: str
    topic_name: str
    questions: int
    correct: int
    accuracy: float | None
    lower_bound: float | None          # Wilson 95% lower bound: small samples are judged cautiously
    recent_accuracy: float | None      # last 3 counted attempts that included this topic
    trend: Trend
    status: TopicStatus
    last_practised_at: datetime | None


class OverallPerformance(BaseModel):
    attempts: int                      # quizzes taken (first attempts; retakes are practice)
    retakes: int
    questions: int
    accuracy: float | None
    recent_accuracy: float | None      # last 3 counted attempts


class Insight(BaseModel):
    kind: InsightKind
    topic_id: str | None = None
    text: str
    evidence: dict[str, float | int] = Field(default_factory=dict)


class PerformanceReport(BaseModel):
    summary_id: str
    course_id: str
    computed_at: datetime
    algorithm_version: str
    overall: OverallPerformance
    topics: list[TopicPerformance]
    insights: list[Insight]
    insights_source: InsightSource
    last_attempt_id: str | None

    def topic(self, topic_id: str) -> TopicPerformance | None:
        return next((t for t in self.topics if t.topic_id == topic_id), None)


class ScorePoint(BaseModel):
    submitted_at: datetime
    percent: float
    attempt_no: int


# -- what the LLM must return --------------------------------------------------------------------
class InsightDraft(BaseModel):
    kind: Literal["weakness", "strength", "improvement", "decline", "coverage_gap", "practice_more"]
    topic_id: str | None = Field(None, description="The topic id the insight is about, or null for the whole course")
    text: str = Field(description="One or two short sentences addressed to the student")
    evidence: dict[str, float] = Field(default_factory=dict,
                                       description="Metric names and values copied exactly from the statistics")


class InsightsDraft(BaseModel):
    insights: list[InsightDraft]