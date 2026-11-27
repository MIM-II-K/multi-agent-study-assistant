"""Course management. Topic edits keep ids stable and re-tag existing passages."""

from __future__ import annotations

import logging

import numpy as np
from pydantic import ValidationError

from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import InvalidInputError
from app.models.course import Course
from app.processing.embeddings import Embedder
from app.processing.topic_tagger import TopicTagger
from app.processing.vector_store import FaissVectorStore
from app.repositories.courses import CourseRepository
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.schemas.course import CourseInput, build_topics
from app.services.document_service import DocumentService
from app.services.index_service import IndexService

logger = logging.getLogger(__name__)


class CourseService:
    def __init__(self, *, courses: CourseRepository, documents: DocumentRepository, chunks: ChunkRepository,
                 document_service: DocumentService, index: IndexService, store: FaissVectorStore,
                 embedder: Embedder, settings: Settings, clock: Clock) -> None:
        self._courses = courses
        self._documents = documents
        self._chunks = chunks
        self._docs = document_service
        self._index = index
        self._store = store
        self._embedder = embedder
        self._settings = settings
        self._clock = clock

    def list(self, user_id: str) -> list[Course]:
        return self._courses.list(user_id)

    def get(self, user_id: str, course_id: str) -> Course:
        return self._courses.get(user_id, course_id)

    def create(self, user_id: str, data: CourseInput) -> Course:
        now = self._clock.now()
        try:
            course = Course(user_id=user_id, name=data.name, code=data.code, description=data.description,
                            exam_date=data.exam_date, topics=build_topics(data.topics, []),
                            created_at=now, updated_at=now)
        except ValidationError as exc:
            raise InvalidInputError(str(exc), user_message="Please check the course details.") from exc
        created = self._courses.create(course)
        logger.info("course created", extra={"user_id": user_id, "course_id": str(created.id)})
        return created

    def update(self, user_id: str, course_id: str, data: CourseInput) -> Course:
        current = self._courses.get(user_id, course_id)
        now = self._clock.now()
        self._courses.update_details(user_id, course_id, name=data.name, code=data.code,
                                     description=data.description, exam_date=data.exam_date, at=now)
        topics = build_topics(data.topics, current.topics)
        changed = [(t.topic_id, t.name, t.description) for t in topics] != \
                  [(t.topic_id, t.name, t.description) for t in current.topics]
        course = self._courses.set_topics(user_id, course_id, topics, now)
        if changed:
            self.retag(user_id, course_id)
        return course

    def delete(self, user_id: str, course_id: str) -> None:
        self._courses.get(user_id, course_id)  # ownership check before anything is removed
        self._docs.delete_course_content(user_id, course_id)
        self._courses.soft_delete(user_id, course_id, self._clock.now())
        logger.info("course deleted", extra={"user_id": user_id, "course_id": course_id})

    def retag(self, user_id: str, course_id: str) -> int:
        """Re-apply topic tags to every passage, using vectors read back from the index (no re-embedding)."""
        course = self._courses.get(user_id, course_id)
        self._index.ensure_consistent(user_id, course_id)
        chunks = list(self._chunks.iter_for_course(user_id, course_id))
        if not chunks:
            return 0
        vectors = np.vstack([self._store.reconstruct(user_id, course_id, c.vector_id) for c in chunks])
        tags = TopicTagger(self._embedder, course.topics, min_score=self._settings.topic_tag_min_score).tag(
            [c.text for c in chunks], vectors)
        self._chunks.set_topic_ids(user_id, {c.id: t for c, t in zip(chunks, tags, strict=True)})
        per_doc: dict[str, set[str]] = {}
        for chunk, topic_ids in zip(chunks, tags, strict=True):
            per_doc.setdefault(str(chunk.document_id), set()).update(topic_ids)
        now = self._clock.now()
        for document_id, topic_ids in per_doc.items():
            self._documents.set_topic_ids(user_id, document_id, sorted(topic_ids), now)
        return len(chunks)