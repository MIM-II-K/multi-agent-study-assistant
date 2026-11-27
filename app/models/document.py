from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.core.ids import PyObjectId
from app.models.base import OwnedModel, TopicId

DocumentStatus = Literal["uploaded", "processing", "indexed", "ocr_required", "failed", "deleted"]


class ChunkingInfo(BaseModel):
    size_tokens: int = Field(ge=32, le=2048)
    overlap_tokens: int = Field(ge=0, le=512)
    version: str

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> ChunkingInfo:
        if self.overlap_tokens >= self.size_tokens:
            raise ValueError("overlap must be smaller than chunk size")
        return self


class Document(OwnedModel):
    course_id: PyObjectId
    original_filename: str = Field(min_length=1, max_length=255)
    storage_key: str = Field(min_length=1, max_length=512)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    page_count: int = Field(0, ge=0)
    status: DocumentStatus = "uploaded"
    error: str | None = Field(None, max_length=1000)
    chunk_count: int = Field(0, ge=0)
    topic_ids: list[TopicId] = Field(default_factory=list)
    embedding_model: str | None = None
    chunking: ChunkingInfo | None = None
    is_deleted: bool = False
    created_at: AwareDatetime
    indexed_at: AwareDatetime | None = None
    updated_at: AwareDatetime


class DocumentChunk(OwnedModel):
    course_id: PyObjectId
    document_id: PyObjectId
    vector_id: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    topic_ids: list[TopicId] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _page_range(self) -> DocumentChunk:
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        return self