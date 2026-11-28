"""Study Planner contracts (docs/architecture.md, section 7)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.models.study_plan import ActivityType, ItemStatus, Priority

MAX_PLAN_DAYS = 28


class GeneratePlanPayload(BaseModel):
    start_date: date | None = None            # default: today in the student's time zone
    days: int = Field(14, ge=1, le=MAX_PLAN_DAYS)
    minutes_per_day: int | None = Field(None, ge=15, le=480)   # default: the student's daily maximum
    study_days: list[int] | None = None       # 0 = Monday; default: the student's study days
    ai_wording: bool = False                  # True: one LLM request writes the objectives and activities

    @field_validator("study_days")
    @classmethod
    def _days(cls, days: list[int] | None) -> list[int] | None:
        if days is None:
            return None
        if not days or any(d < 0 or d > 6 for d in days):
            raise ValueError("choose at least one study day")
        return sorted(set(days))


class UpdatePlanPayload(BaseModel):
    ai_wording: bool = False


class ResourceView(BaseModel):
    document_id: str
    document_name: str
    page_start: int
    page_end: int

    @property
    def label(self) -> str:
        pages = f"p. {self.page_start}" if self.page_start == self.page_end else \
            f"pp. {self.page_start}-{self.page_end}"
        return f"{self.document_name}, {pages}"


class PlanItemView(BaseModel):
    item_id: str
    date: date
    topic_id: str
    topic_name: str
    learning_objective: str
    activity_type: ActivityType
    activity: str
    estimated_minutes: int
    priority: Priority
    resources: list[ResourceView] = Field(default_factory=list)
    status: ItemStatus
    completed_at: datetime | None = None


class PlanView(BaseModel):
    plan_id: str
    course_id: str
    version: int
    start_date: date
    end_date: date
    minutes_per_day: int
    study_days: list[int]
    items: list[PlanItemView]
    rationale: list[str]
    change_summary: str | None
    wording_source: Literal["ai", "rules"]
    created_at: datetime
    today: date

    @property
    def done_minutes(self) -> int:
        return sum(i.estimated_minutes for i in self.items if i.status == "done")

    @property
    def total_minutes(self) -> int:
        return sum(i.estimated_minutes for i in self.items if i.status != "skipped")

    @property
    def ended(self) -> bool:
        return self.today > self.end_date


# -- what the LLM must return --------------------------------------------------------------------
class SlotWordingDraft(BaseModel):
    slot_id: str
    learning_objective: str = Field(description="What the student will be able to do afterwards, at most 20 words")
    activity: str = Field(description="Exactly what to do in this session, at most 40 words")


class PlanWordingDraft(BaseModel):
    slots: list[SlotWordingDraft]