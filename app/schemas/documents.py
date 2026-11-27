from __future__ import annotations

from pydantic import BaseModel, Field

from app.models.document import Document


class UploadResult(BaseModel):
    document: Document
    created: bool                       # False when the same file was already in this course
    message: str


class RetrievedPassage(BaseModel):
    """One retrieved chunk with everything needed to cite it."""

    source_id: str                      # "S1", "S2", ... in rank order
    chunk_id: str
    document_id: str
    document_name: str
    page_start: int
    page_end: int
    score: float
    text: str
    topic_ids: list[str] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)

    @property
    def pages_label(self) -> str:
        return f"p. {self.page_start}" if self.page_start == self.page_end else \
            f"pp. {self.page_start}-{self.page_end}"


class RetrievalResult(BaseModel):
    query: str
    passages: list[RetrievedPassage]
    candidates_considered: int
    index_rebuilt: bool = False

    @property
    def found(self) -> bool:
        return bool(self.passages)