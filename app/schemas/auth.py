from __future__ import annotations

from pydantic import AwareDatetime, BaseModel, EmailStr, Field, field_validator

from app.models.user import LearningGoal, StudyPreferences, User


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(repr=False)
    display_name: str = Field(min_length=1, max_length=80)

    @field_validator("display_name")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("display name cannot be blank")
        return value


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(repr=False, max_length=1024)


class UserPublic(BaseModel):
    """Everything about a user that may be shown in the UI. No hash, no lockout counters."""

    user_id: str
    email: str
    display_name: str
    preferences: StudyPreferences
    learning_goals: list[LearningGoal]
    created_at: AwareDatetime
    last_login_at: AwareDatetime | None

    @classmethod
    def from_user(cls, user: User) -> UserPublic:
        return cls(user_id=str(user.id), email=user.email, display_name=user.display_name,
                   preferences=user.preferences, learning_goals=user.learning_goals,
                   created_at=user.created_at, last_login_at=user.last_login_at)