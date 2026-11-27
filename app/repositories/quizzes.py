from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pymongo import DESCENDING

from app.core.errors import NotFoundError
from app.models.attempt import QuizAttempt
from app.models.quiz import Quiz
from app.repositories.base import Repository
from app.schemas.quiz import QuizView

# Fields that reveal answers. They are excluded at the database level, not filtered in Python.
_ANSWER_FIELDS = ("questions.correct_key", "questions.explanation", "questions.option_rationales",
                  "questions.source_chunk_ids", "questions.fingerprint")


class QuizRepository(Repository[Quiz]):
    model = Quiz

    def create(self, quiz: Quiz) -> Quiz:
        return self._insert(quiz)

    def get_view(self, user_id: Any, quiz_id: Any) -> QuizView:
        """The student-facing quiz: no answer key, explanations or sources."""
        projection = {field: 0 for field in _ANSWER_FIELDS}
        doc = self._col.find_one(self._scoped(user_id, {"_id": self._oid(quiz_id, "quiz")}), projection)
        if doc is None:
            raise NotFoundError("quiz not found")
        return QuizView.from_document(doc)

    def get_with_answers(self, user_id: Any, quiz_id: Any) -> Quiz:
        """Full quiz including the key. Only grading code may call this."""
        quiz = self._load(self._col.find_one(self._scoped(user_id, {"_id": self._oid(quiz_id, "quiz")})))
        if quiz is None:
            raise NotFoundError("quiz not found")
        return quiz

    def set_status(self, user_id: Any, quiz_id: Any, status: Literal["ready", "submitted", "abandoned"]) -> None:
        result = self._col.update_one(self._scoped(user_id, {"_id": self._oid(quiz_id, "quiz")}),
                                      {"$set": {"status": status}})
        if result.matched_count == 0:
            raise NotFoundError("quiz not found")

    def recent_fingerprints(self, user_id: Any, course_id: Any, *, limit_quizzes: int = 50) -> set[str]:
        cursor = (self._col.find(self._scoped(user_id, {"course_id": self._oid(course_id, "course")}),
                                 {"questions.fingerprint": 1})
                  .sort("created_at", DESCENDING).limit(limit_quizzes))
        return {q["fingerprint"] for doc in cursor for q in doc.get("questions", [])}

    def list_for_course(self, user_id: Any, course_id: Any, *, limit: int = 50) -> list[QuizView]:
        projection = {field: 0 for field in _ANSWER_FIELDS}
        cursor = (self._col.find(self._scoped(user_id, {"course_id": self._oid(course_id, "course")}), projection)
                  .sort("created_at", DESCENDING).limit(limit))
        return [QuizView.from_document(d) for d in cursor]


class QuizAttemptRepository(Repository[QuizAttempt]):
    """Insert-only. There is deliberately no update or delete method."""

    model = QuizAttempt

    def insert(self, attempt: QuizAttempt) -> QuizAttempt:
        return self._insert(attempt)

    def next_attempt_no(self, user_id: Any, quiz_id: Any) -> int:
        return self._col.count_documents(self._scoped(user_id, {"quiz_id": self._oid(quiz_id, "quiz")})) + 1

    def get(self, user_id: Any, attempt_id: Any) -> QuizAttempt:
        attempt = self._load(self._col.find_one(self._scoped(user_id, {"_id": self._oid(attempt_id, "attempt")})))
        if attempt is None:
            raise NotFoundError("attempt not found")
        return attempt

    def list_for_course(self, user_id: Any, course_id: Any, *, since: datetime | None = None,
                        newest_first: bool = False) -> list[QuizAttempt]:
        extra: dict[str, Any] = {"course_id": self._oid(course_id, "course")}
        if since is not None:
            extra["submitted_at"] = {"$gte": since}
        # _id breaks ties so ordering is deterministic (needed for reproducible summaries).
        direction = -1 if newest_first else 1
        return list(self._iter(self._scoped(user_id, extra), sort=[("submitted_at", direction), ("_id", direction)]))

    def count_for_user(self, user_id: Any) -> int:
        return self._col.count_documents(self._scoped(user_id))