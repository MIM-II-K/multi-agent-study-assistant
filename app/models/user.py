from __future__ import annotations

from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, EmailStr, Field, field_validator

from app.core.ids import PyObjectId
from app.models.base import CalendarDate, MongoModel


class LearningGoal(BaseModel):
    goal_id: str = Field(default_factory=lambda: uuid4().hex)
    text: str = Field(min_length=1, max_length=300)
    course_id: PyObjectId | None = None
    target_date: CalendarDate | None = None


class StudyPreferences(BaseModel):
    weekly_minutes: int = Field(300, ge=0, le=7 * 24 * 60)
    max_daily_minutes: int = Field(60, ge=15, le=480)
    study_days: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])  # 0 = Monday
    timezone: str = "UTC"

    @field_validator("study_days")
    @classmethod
    def _valid_days(cls, days: list[int]) -> list[int]:
        if not days or any(d < 0 or d > 6 for d in days):
            raise ValueError("study_days must contain at least one weekday number between 0 and 6")
        return sorted(set(days))

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, tz: str) -> str:
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone: {tz}") from exc
        return tz


class User(MongoModel):
    email: EmailStr
    password_hash: str
    display_name: str = Field(min_length=1, max_length=80)
    learning_goals: list[LearningGoal] = Field(default_factory=list, max_length=20)
    preferences: StudyPreferences = Field(default_factory=StudyPreferences)
    failed_logins: int = Field(0, ge=0)
    locked_until: AwareDatetime | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    last_login_at: AwareDatetime | None = None

    @field_validator("email")
    @classmethod
    def _lowercase(cls, email: str) -> str:
        return email.strip().lower()