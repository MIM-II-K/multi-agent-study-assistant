from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from app.core.ids import PyObjectId
from app.models.base import OwnedModel


class CitationRef(BaseModel):
    chunk_id: PyObjectId
    document_id: PyObjectId
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    # Snapshots taken when the answer was given, so history still reads correctly after a document is
    # renamed, re-indexed or deleted.
    source_id: str | None = None
    document_name: str | None = Field(None, max_length=255)
    excerpt: str | None = Field(None, max_length=600)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)
    citations: list[CitationRef] = Field(default_factory=list)
    run_id: str | None = None
    answer_status: str | None = None   # grounded | partially_grounded | not_found | general_knowledge | error
    at: AwareDatetime


class Conversation(OwnedModel):
    course_id: PyObjectId
    title: str = Field(min_length=1, max_length=200)
    messages: list[Message] = Field(default_factory=list)
    created_at: AwareDatetime
    updated_at: AwareDatetime