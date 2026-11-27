"""Registration, sign-in, lockout and profile updates."""

from __future__ import annotations

from datetime import timedelta

import pytest
from pydantic import ValidationError

from app.container import AppContainer
from app.core.clock import FixedClock
from app.core.errors import AccountLockedError, AuthenticationError, ConflictError, InvalidInputError
from app.models.user import LearningGoal, StudyPreferences
from app.schemas.auth import LoginRequest, RegisterRequest, UserPublic

PW = "correct-horse-42"


def register(c: AppContainer, email: str = "ann@example.com") -> UserPublic:
    return c.users.register(RegisterRequest(email=email, password=PW, display_name=" Ann "))


def test_register_stores_hash_not_password(container: AppContainer) -> None:
    user = register(container)
    raw = container.db["users"].find_one({"email": "ann@example.com"})
    assert raw["password_hash"].startswith("$2b$") and PW not in str(raw)
    assert user.display_name == "Ann"
    assert "password" not in UserPublic.model_fields and "hash" not in user.model_dump_json()


def test_register_rejects_weak_password_and_duplicates(container: AppContainer) -> None:
    with pytest.raises(InvalidInputError, match="weak"):
        container.users.register(RegisterRequest(email="b@example.com", password="short", display_name="B"))
    register(container)
    with pytest.raises(ConflictError):
        register(container, "ANN@example.com")
    with pytest.raises(ValidationError):
        RegisterRequest(email="not-an-email", password=PW, display_name="x")


def test_login_success_updates_last_login(container: AppContainer, clock: FixedClock) -> None:
    register(container)
    clock.advance(timedelta(hours=1))
    user = container.users.authenticate(LoginRequest(email="Ann@Example.com", password=PW))
    assert user.last_login_at == clock.now()


def test_unknown_email_and_wrong_password_look_identical(container: AppContainer) -> None:
    register(container)
    with pytest.raises(AuthenticationError) as unknown:
        container.users.authenticate(LoginRequest(email="nobody@example.com", password=PW))
    with pytest.raises(AuthenticationError) as wrong:
        container.users.authenticate(LoginRequest(email="ann@example.com", password="wrong-pass-1"))
    assert unknown.value.user_message == wrong.value.user_message
    assert type(unknown.value) is type(wrong.value) is AuthenticationError


def test_lockout_after_max_failures_then_expiry(container: AppContainer, clock: FixedClock) -> None:
    register(container)
    limit = container.settings.auth_max_failed_logins
    bad = LoginRequest(email="ann@example.com", password="wrong-pass-1")
    for _ in range(limit - 1):
        with pytest.raises(AuthenticationError) as info:
            container.users.authenticate(bad)
        assert not isinstance(info.value, AccountLockedError)
    with pytest.raises(AccountLockedError):
        container.users.authenticate(bad)
    # Even the correct password is refused while locked.
    with pytest.raises(AccountLockedError):
        container.users.authenticate(LoginRequest(email="ann@example.com", password=PW))
    clock.advance(timedelta(minutes=container.settings.auth_lockout_minutes, seconds=1))
    assert container.users.authenticate(LoginRequest(email="ann@example.com", password=PW)).email


def test_success_resets_failure_count(container: AppContainer) -> None:
    register(container)
    bad = LoginRequest(email="ann@example.com", password="wrong-pass-1")
    for _ in range(container.settings.auth_max_failed_logins - 1):
        with pytest.raises(AuthenticationError):
            container.users.authenticate(bad)
    container.users.authenticate(LoginRequest(email="ann@example.com", password=PW))
    with pytest.raises(AuthenticationError) as info:
        container.users.authenticate(bad)
    assert not isinstance(info.value, AccountLockedError)


def test_profile_and_goals(container: AppContainer) -> None:
    user = register(container)
    prefs = StudyPreferences(weekly_minutes=600, max_daily_minutes=90, study_days=[0, 2, 4], timezone="Asia/Kathmandu")
    updated = container.users.update_profile(user.user_id, display_name="Ann K", preferences=prefs)
    assert updated.display_name == "Ann K" and updated.preferences.timezone == "Asia/Kathmandu"
    with pytest.raises(InvalidInputError):
        container.users.update_profile(user.user_id, display_name="   ", preferences=prefs)
    goals = container.users.set_learning_goals(user.user_id, [LearningGoal(text="Pass the mid-term")])
    assert [g.text for g in goals.learning_goals] == ["Pass the mid-term"]
    assert container.users.get_profile(user.user_id).learning_goals[0].goal_id == goals.learning_goals[0].goal_id