"""Student-facing quiz shapes. These never carry the answer key."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models.quiz import Option, QuestionDifficulty, QuizDifficulty


class QuestionView(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question_id: str
    topic_id: str
    difficulty: QuestionDifficulty
    stem: str
    options: list[Option] = Field(min_length=4, max_length=4)


class QuizView(BaseModel):
    model_config = ConfigDict(extra="ignore")

    quiz_id: str
    course_id: str
    topic_ids: list[str]
    difficulty: QuizDifficulty
    status: str
    questions: list[QuestionView]
    warnings: list[str] = Field(default_factory=list)

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> QuizView:
        return cls(
            quiz_id=str(doc["_id"]), course_id=str(doc["course_id"]), topic_ids=doc["topic_ids"],
            difficulty=doc["difficulty"], status=doc["status"],
            questions=[QuestionView.model_validate(q) for q in doc["questions"]],
        )