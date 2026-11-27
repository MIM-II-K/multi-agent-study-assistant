from __future__ import annotations

from pydantic import AwareDatetime, BaseModel, Field, field_validator

from app.models.base import CalendarDate, OwnedModel, TopicId


class Topic(BaseModel):
    topic_id: TopicId
    name: str = Field(min_length=1, max_length=120)
    description: str = Field("", max_length=500)


class VectorIndexInfo(BaseModel):
    """Bookkeeping for the course's FAISS index (one index per student and course)."""

    next_vector_id: int = Field(1, ge=1)
    chunk_count: int = Field(0, ge=0)
    embedding_model: str | None = None
    built_at: AwareDatetime | None = None


class Course(OwnedModel):
    name: str = Field(min_length=1, max_length=120)
    code: str | None = Field(None, max_length=30)
    description: str = Field("", max_length=2000)
    exam_date: CalendarDate | None = None
    topics: list[Topic] = Field(default_factory=list, max_length=200)
    vector_index: VectorIndexInfo = Field(default_factory=VectorIndexInfo)
    is_deleted: bool = False
    deleted_at: AwareDatetime | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @field_validator("name")
    @classmethod
    def _strip_name(cls, name: str) -> str:
        name = name.strip()
        if not name:
            raise ValueError("course name cannot be blank")
        return name

    @field_validator("topics")
    @classmethod
    def _unique_topics(cls, topics: list[Topic]) -> list[Topic]:
        ids = [t.topic_id for t in topics]
        if len(ids) != len(set(ids)):
            raise ValueError("topic ids must be unique within a course")
        return topics