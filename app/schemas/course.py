from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field, field_validator

from app.models.course import Topic


class TopicInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field("", max_length=500)

    @field_validator("name", "description")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()


class CourseInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    code: str | None = Field(None, max_length=30)
    description: str = Field("", max_length=2000)
    exam_date: date | None = None
    topics: list[TopicInput] = Field(default_factory=list, max_length=200)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("course name cannot be blank")
        return value

    @field_validator("code")
    @classmethod
    def _blank_code(cls, value: str | None) -> str | None:
        return (value or "").strip() or None

    @field_validator("topics")
    @classmethod
    def _unique_topic_names(cls, topics: list[TopicInput]) -> list[TopicInput]:
        names = [t.name.casefold() for t in topics]
        if len(names) != len(set(names)):
            raise ValueError("topic names must be unique within a course")
        return topics


def parse_topics_text(text: str) -> list[TopicInput]:
    """Parse the topics text area: one topic per line, optionally 'Name: description'. Blank lines are ignored."""
    topics: list[TopicInput] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-•*").strip()
        if not line:
            continue
        name, _, description = line.partition(":")
        topics.append(TopicInput(name=name.strip()[:120], description=description.strip()[:500]))
    return topics


def topics_to_text(topics: list[Topic]) -> str:
    return "\n".join(f"{t.name}: {t.description}" if t.description else t.name for t in topics)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60].strip("-")
    return slug or "topic"


def build_topics(inputs: list[TopicInput], existing: list[Topic]) -> list[Topic]:
    """Turn topic inputs into Topics. A topic whose name is unchanged keeps its id, so quiz history and
    analytics keep pointing at it after an edit."""
    by_name = {t.name.casefold(): t.topic_id for t in existing}
    # New topics never take an id the course has used before, so old quiz history is never
    # attributed to a different topic.
    reserved = {t.topic_id for t in existing}
    used: set[str] = set()
    topics: list[Topic] = []
    for item in inputs:
        topic_id = by_name.get(item.name.casefold())
        if topic_id is None:
            base = slugify(item.name)
            topic_id, n = base, 2
            while topic_id in used or topic_id in reserved:
                topic_id = f"{base}-{n}"
                n += 1
        used.add(topic_id)
        topics.append(Topic(topic_id=topic_id, name=item.name, description=item.description))
    return topics