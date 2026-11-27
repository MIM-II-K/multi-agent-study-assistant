"""Registration, sign-in with lockout, and profile management."""

from __future__ import annotations

import logging
from datetime import timedelta

from pydantic import ValidationError

from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import AccountLockedError, AuthenticationError, InvalidInputError
from app.models.user import LearningGoal, StudyPreferences, User
from app.repositories.users import UserRepository
from app.schemas.auth import LoginRequest, RegisterRequest, UserPublic
from app.security.passwords import DummyHash, check_password_policy, hash_password, verify_password

logger = logging.getLogger(__name__)


class UserService:
    def __init__(self, users: UserRepository, settings: Settings, clock: Clock) -> None:
        self._users = users
        self._settings = settings
        self._clock = clock
        self._dummy = DummyHash(settings.auth_bcrypt_rounds)

    def register(self, request: RegisterRequest) -> UserPublic:
        problems = check_password_policy(request.password)
        if problems:
            raise InvalidInputError("weak password", user_message=" ".join(problems))
        now = self._clock.now()
        user = User(email=request.email, display_name=request.display_name,
                    password_hash=hash_password(request.password, rounds=self._settings.auth_bcrypt_rounds),
                    created_at=now, updated_at=now)
        self._users.create(user)
        logger.info("user registered", extra={"user_id": str(user.id)})
        return UserPublic.from_user(user)

    def authenticate(self, request: LoginRequest) -> UserPublic:
        """Verify credentials. Unknown email and wrong password produce the same error and similar timing."""
        now = self._clock.now()
        user = self._users.find_by_email(request.email)
        if user is None:
            self._dummy.verify(request.password)
            raise AuthenticationError("unknown email")
        if user.locked_until is not None and user.locked_until > now:
            raise AccountLockedError(f"locked until {user.locked_until.isoformat()}")
        if not verify_password(request.password, user.password_hash):
            updated = self._users.record_login_failure(
                user.id, now, lock_threshold=self._settings.auth_max_failed_logins,
                locked_until=now + timedelta(minutes=self._settings.auth_lockout_minutes))
            logger.warning("login failed", extra={"user_id": str(user.id)})
            if updated.locked_until is not None and updated.locked_until > now:
                raise AccountLockedError("locked after repeated failures")
            raise AuthenticationError("wrong password")
        self._users.record_login_success(user.id, now)
        logger.info("login succeeded", extra={"user_id": str(user.id)})
        return UserPublic.from_user(self._users.get(user.id))

    def get_profile(self, user_id: str) -> UserPublic:
        return UserPublic.from_user(self._users.get(user_id))

    def update_profile(self, user_id: str, *, display_name: str, preferences: StudyPreferences) -> UserPublic:
        try:
            user = self._users.update_profile(user_id, display_name=display_name.strip(),
                                              preferences=preferences, at=self._clock.now())
        except ValidationError as exc:
            raise InvalidInputError(str(exc), user_message="Please check the profile fields.") from exc
        return UserPublic.from_user(user)

    def set_learning_goals(self, user_id: str, goals: list[LearningGoal]) -> UserPublic:
        try:
            user = self._users.set_learning_goals(user_id, goals, self._clock.now())
        except ValidationError as exc:
            raise InvalidInputError(str(exc), user_message="Please check your learning goals.") from exc
        return UserPublic.from_user(user)