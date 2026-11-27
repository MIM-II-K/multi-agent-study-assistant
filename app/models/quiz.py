from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.core.ids import PyObjectId
from app.models.base import OwnedModel, TopicId

OptionKey = Literal["A", "B", "C", "D"]
QuestionDifficulty = Literal["easy", "medium", "hard"]
QuizDifficulty = Literal["easy", "medium", "hard", "mixed"]
OPTION_KEYS: tuple[OptionKey, ...] = ("A", "B", "C", "D")


class Option(BaseModel):
    key: OptionKey
    text: str = Field(min_length=1, max_length=500)


class Question(BaseModel):
    question_id: str = Field(min_length=1, max_length=64)
    topic_id: TopicId
    difficulty: QuestionDifficulty
    stem: str = Field(min_length=5, max_length=1500)
    options: list[Option] = Field(min_length=4, max_length=4)
    correct_key: OptionKey
    explanation: str = Field(min_length=1, max_length=2000)
    option_rationales: dict[OptionKey, str] = Field(default_factory=dict)
    source_chunk_ids: list[PyObjectId] = Field(default_factory=list)
    fingerprint: str = Field(pattern=r"^[0-9a-f]{16,64}$")

    @model_validator(mode="after")
    def _options_well_formed(self) -> Question:
        keys = [o.key for o in self.options]
        if sorted(keys) != list(OPTION_KEYS):
            raise ValueError("options must have exactly the keys A, B, C and D")
        texts = [o.text.strip().lower() for o in self.options]
        if len(set(texts)) != len(texts):
            raise ValueError("option texts must be distinct")
        return self


class GenerationInfo(BaseModel):
    provider: str
    model: str
    prompt_version: str


class Quiz(OwnedModel):
    """Stored quiz INCLUDING the answer key. Never return this type to the UI; use QuizView."""

    course_id: PyObjectId
    topic_ids: list[TopicId] = Field(min_length=1)
    difficulty: QuizDifficulty
    questions: list[Question] = Field(min_length=1, max_length=50)
    generation: GenerationInfo
    status: Literal["ready", "submitted", "abandoned"] = "ready"
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _unique_question_ids(self) -> Quiz:
        ids = [q.question_id for q in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question ids must be unique within a quiz")
        return self