"""Research Agent contracts (docs/architecture.md, section 7)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.documents import RetrievedPassage

AnswerStatus = Literal["grounded", "partially_grounded", "not_found", "general_knowledge"]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ResearchQuery(BaseModel):
    user_id: str
    course_id: str
    question: str = Field(min_length=3, max_length=2000)
    document_ids: list[str] | None = None
    history: list[ChatTurn] = Field(default_factory=list)
    allow_general_knowledge: bool = False

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question is too short")
        return value


class Citation(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str
    document_name: str
    page_start: int
    page_end: int


class ResearchAnswer(BaseModel):
    status: AnswerStatus
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    unsupported_points: list[str] = Field(default_factory=list)
    passages: list[RetrievedPassage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResearchDraft(BaseModel):
    """What the LLM must return. Validated and then turned into a ResearchAnswer."""

    status: Literal["grounded", "partially_grounded", "not_found"] = Field(
        description="grounded: the sources fully answer the question; partially_grounded: only partly; "
                    "not_found: the sources do not answer it")
    answer: str = Field(min_length=1, max_length=8000,
                        description="The answer for the student, with [S1]-style citation markers after each claim")
    cited_source_ids: list[str] = Field(default_factory=list, description="Ids of every source used, e.g. ['S1']")
    unsupported_points: list[str] = Field(default_factory=list,
                                          description="Parts of the question the sources do not cover")


class GeneralKnowledgeDraft(BaseModel):
    answer: str = Field(min_length=1, max_length=8000)