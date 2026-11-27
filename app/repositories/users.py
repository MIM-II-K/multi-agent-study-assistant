from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument

from app.core.errors import ConflictError, NotFoundError
from app.models.user import LearningGoal, StudyPreferences, User
from app.repositories.base import Repository


class UserRepository(Repository[User]):
    """The users collection is keyed by the user's own id, so `user_id` is the document id here."""

    model = User

    def create(self, user: User) -> User:
        return self._insert(user, on_duplicate=lambda: ConflictError(
            "email already registered", user_message="An account with this email already exists."))

    def get(self, user_id: Any) -> User:
        user = self._load(self._col.find_one({"_id": self._oid(user_id, "user")}))
        if user is None:
            raise NotFoundError("user not found")
        return user

    def find_by_email(self, email: str) -> User | None:
        return self._load(self._col.find_one({"email": email.strip().lower()}))

    def record_login_success(self, user_id: Any, at: datetime) -> None:
        self._col.update_one(
            {"_id": self._oid(user_id, "user")},
            {"$set": {"failed_logins": 0, "locked_until": None, "last_login_at": at, "updated_at": at}},
        )

    def record_login_failure(self, user_id: Any, at: datetime, *, lock_threshold: int,
                             locked_until: datetime) -> User:
        """Atomically count a failure and lock the account when the threshold is reached."""
        oid = self._oid(user_id, "user")
        doc = self._col.find_one_and_update(
            {"_id": oid}, {"$inc": {"failed_logins": 1}, "$set": {"updated_at": at}},
            return_document=ReturnDocument.AFTER,
        )
        if doc is None:
            raise NotFoundError("user not found")
        if doc["failed_logins"] >= lock_threshold:
            doc = self._col.find_one_and_update(
                {"_id": oid}, {"$set": {"locked_until": locked_until, "failed_logins": 0}},
                return_document=ReturnDocument.AFTER,
            )
        return User.from_document(doc)

    def update_profile(self, user_id: Any, *, display_name: str, preferences: StudyPreferences,
                       at: datetime) -> User:
        # Round-trip through the model so field validation runs before anything is written.
        current = self.get(user_id)
        current.display_name = display_name
        current.preferences = preferences
        doc = self._col.find_one_and_update(
            {"_id": current.id},
            {"$set": {"display_name": current.display_name,
                      "preferences": current.preferences.model_dump(mode="python"), "updated_at": at}},
            return_document=ReturnDocument.AFTER,
        )
        return User.from_document(doc)

    def set_learning_goals(self, user_id: Any, goals: list[LearningGoal], at: datetime) -> User:
        current = self.get(user_id)
        current.learning_goals = goals
        doc = self._col.find_one_and_update(
            {"_id": current.id},
            {"$set": {"learning_goals": [g.model_dump(mode="python") for g in current.learning_goals],
                      "updated_at": at}},
            return_document=ReturnDocument.AFTER,
        )
        return User.from_document(doc)