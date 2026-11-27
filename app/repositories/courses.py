from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.core.errors import ConflictError, NotFoundError
from app.models.course import Course, Topic
from app.repositories.base import Repository

_DUPLICATE = "You already have a course with this name."


class CourseRepository(Repository[Course]):
    model = Course

    def create(self, course: Course) -> Course:
        return self._insert(course, on_duplicate=lambda: ConflictError("duplicate course",
                                                                      user_message=_DUPLICATE))

    def get(self, user_id: Any, course_id: Any) -> Course:
        course = self._load(self._col.find_one(
            self._scoped(user_id, {"_id": self._oid(course_id, "course"), "is_deleted": False})))
        if course is None:
            raise NotFoundError("course not found")
        return course

    def list(self, user_id: Any) -> list[Course]:
        return list(self._iter(self._scoped(user_id, {"is_deleted": False}), sort=[("name", 1)]))

    def update_details(self, user_id: Any, course_id: Any, *, name: str, code: str | None,
                       description: str, exam_date: Any, at: datetime) -> Course:
        course = self.get(user_id, course_id)
        # Assigning through the model validates every field before the write.
        course.name, course.code, course.description, course.exam_date = name, code, description, exam_date
        return self._apply(user_id, course.id, {
            "name": course.name, "code": course.code, "description": course.description,
            "exam_date": course.model_dump(mode="python")["exam_date"], "updated_at": at})

    def set_topics(self, user_id: Any, course_id: Any, topics: list[Topic], at: datetime) -> Course:
        course = self.get(user_id, course_id)
        course.topics = topics
        return self._apply(user_id, course.id, {
            "topics": [t.model_dump(mode="python") for t in course.topics], "updated_at": at})

    def soft_delete(self, user_id: Any, course_id: Any, at: datetime) -> None:
        result = self._col.update_one(
            self._scoped(user_id, {"_id": self._oid(course_id, "course"), "is_deleted": False}),
            {"$set": {"is_deleted": True, "deleted_at": at, "updated_at": at}},
        )
        if result.matched_count == 0:
            raise NotFoundError("course not found")

    def allocate_vector_ids(self, user_id: Any, course_id: Any, count: int) -> range:
        """Atomically reserve `count` consecutive FAISS ids for this course's index."""
        if count < 1:
            raise ValueError("count must be >= 1")
        doc = self._col.find_one_and_update(
            self._scoped(user_id, {"_id": self._oid(course_id, "course"), "is_deleted": False}),
            {"$inc": {"vector_index.next_vector_id": count}},
            return_document=ReturnDocument.AFTER,
        )
        if doc is None:
            raise NotFoundError("course not found")
        end = doc["vector_index"]["next_vector_id"]
        return range(end - count, end)

    def update_vector_index_info(self, user_id: Any, course_id: Any, *, chunk_count: int,
                                 embedding_model: str, built_at: datetime) -> None:
        result = self._col.update_one(
            self._scoped(user_id, {"_id": self._oid(course_id, "course")}),
            {"$set": {"vector_index.chunk_count": chunk_count,
                      "vector_index.embedding_model": embedding_model,
                      "vector_index.built_at": built_at}},
        )
        if result.matched_count == 0:
            raise NotFoundError("course not found")

    def _apply(self, user_id: Any, course_id: Any, fields: dict[str, Any]) -> Course:
        try:
            doc = self._col.find_one_and_update(
                self._scoped(user_id, {"_id": course_id, "is_deleted": False}), {"$set": fields},
                return_document=ReturnDocument.AFTER)
        except DuplicateKeyError as exc:
            raise ConflictError("duplicate course", user_message=_DUPLICATE) from exc
        if doc is None:
            raise NotFoundError("course not found")
        return Course.from_document(doc)