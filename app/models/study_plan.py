from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.core.ids import PyObjectId
from app.models.base import CalendarDate, OwnedModel, TopicId

ActivityType = Literal["read", "quiz", "review_mistakes", "summarise", "spaced_review"]
Priority = Literal["high", "medium", "low"]
ItemStatus = Literal["not_started", "in_progress", "done", "skipped"]


class ResourceRef(BaseModel):
    document_id: PyObjectId
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)


class PlanItem(BaseModel):
    item_id: str = Field(default_factory=lambda: uuid4().hex)
    date: CalendarDate
    topic_id: TopicId
    learning_objective: str = Field(min_length=1, max_length=400)
    activity_type: ActivityType
    activity: str = Field(min_length=1, max_length=600)
    estimated_minutes: int = Field(ge=5, le=480)
    priority: Priority
    resources: list[ResourceRef] = Field(default_factory=list)
    status: ItemStatus = "not_started"
    completed_at: AwareDatetime | None = None


class PlanBasis(BaseModel):
    performance_summary_id: PyObjectId | None = None
    goal_ids: list[str] = Field(default_factory=list)
    minutes_per_day: int = Field(ge=15, le=480)
    study_days: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])  # 0 = Monday
    start_date: CalendarDate
    end_date: CalendarDate

    @model_validator(mode="after")
    def _date_order(self) -> PlanBasis:
        if self.end_date < self.start_date:
            raise ValueError("end_date must not be before start_date")
        return self


class ChangeLogEntry(BaseModel):
    at: AwareDatetime
    change: str = Field(max_length=300)
    reason: str = Field("", max_length=600)


class StudyPlan(OwnedModel):
    """One version of a course's plan. Regeneration inserts a new version and supersedes this one."""

    course_id: PyObjectId
    version: int = Field(ge=1)
    status: Literal["active", "superseded"] = "active"
    supersedes_id: PyObjectId | None = None
    based_on: PlanBasis
    items: list[PlanItem] = Field(default_factory=list, max_length=500)
    rationale: list[str] = Field(default_factory=list)       # why the time is split this way, written in code
    change_summary: str | None = None                        # what this version changed, set on updates
    wording_source: Literal["ai", "rules"] = "rules"         # who wrote the objectives and activities
    change_log: list[ChangeLogEntry] = Field(default_factory=list)
    created_at: AwareDatetime
    superseded_at: AwareDatetime | None = None