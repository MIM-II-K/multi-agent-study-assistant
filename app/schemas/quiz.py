"""Quiz contracts (docs/architecture.md, section 7).

Student-facing shapes (QuestionView, QuizView) never carry the answer key: the repository builds them
from a database projection that excludes it. Feedback with correct answers exists only after an attempt
has been submitted (GradingResult).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from app.models.attempt import TopicScore
from app.models.course import Topic
from app.models.quiz import Option, OptionKey, QuestionDifficulty, QuizDifficulty

MAX_QUESTIONS = 20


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
    created_at: datetime | None = None
    warnings: list[str] = Field(default_factory=list)

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> QuizView:
        return cls(
            quiz_id=str(doc["_id"]), course_id=str(doc["course_id"]), topic_ids=doc["topic_ids"],
            difficulty=doc["difficulty"], status=doc["status"], created_at=doc.get("created_at"),
            questions=[QuestionView.model_validate(q) for q in doc["questions"]],
        )


# -- workflow payloads ---------------------------------------------------------------------------
class GenerateQuizPayload(BaseModel):
    topic_ids: list[str] = Field(min_length=1, max_length=MAX_QUESTIONS)
    difficulty: QuizDifficulty = "medium"
    question_count: int = Field(5, ge=1, le=MAX_QUESTIONS)

    @field_validator("topic_ids")
    @classmethod
    def _unique(cls, ids: list[str]) -> list[str]:
        return list(dict.fromkeys(ids))


class SubmitQuizPayload(BaseModel):
    quiz_id: str
    answers: dict[str, OptionKey | None] = Field(default_factory=dict)  # question_id -> key; None = skipped
    started_at: AwareDatetime
    attempt_no: int = Field(ge=1)       # the attempt the student is submitting; guards against double submits


class QuizRequest(BaseModel):
    """What the Quiz Agent generates from, built by validate_request from the payload and the course."""

    user_id: str
    course_id: str
    topics: list[Topic] = Field(min_length=1)
    difficulty: QuizDifficulty
    question_count: int = Field(ge=1, le=MAX_QUESTIONS)


# -- grading -------------------------------------------------------------------------------------
class QuizSource(BaseModel):
    document_id: str
    document_name: str
    page_start: int
    page_end: int
    excerpt: str

    @property
    def pages_label(self) -> str:
        return f"p. {self.page_start}" if self.page_start == self.page_end else \
            f"pp. {self.page_start}-{self.page_end}"


class QuestionFeedback(BaseModel):
    question_id: str
    topic_id: str
    difficulty: QuestionDifficulty
    stem: str
    options: list[Option]
    selected_key: OptionKey | None
    correct_key: OptionKey
    is_correct: bool
    explanation: str
    selected_rationale: str | None = None
    sources: list[QuizSource] = Field(default_factory=list)


class GradingResult(BaseModel):
    attempt_id: str
    quiz_id: str
    attempt_no: int
    correct: int
    total: int
    percent: float
    skipped: int
    by_topic: list[TopicScore]
    feedback: list[QuestionFeedback]
    submitted_at: datetime


class AttemptSummary(BaseModel):
    attempt_id: str
    attempt_no: int
    correct: int
    total: int
    percent: float
    submitted_at: datetime


class QuizHistoryItem(BaseModel):
    quiz: QuizView
    attempts: list[AttemptSummary] = Field(default_factory=list)   # oldest first

    @property
    def latest(self) -> AttemptSummary | None:
        return self.attempts[-1] if self.attempts else None


# -- what the LLM must return --------------------------------------------------------------------
class QuestionDraft(BaseModel):
    """Deliberately lenient: each question is checked by the agent, so one bad question is dropped
    instead of failing the whole reply."""

    topic_id: str = Field(description="One of the topic ids listed in the message")
    difficulty: str = Field("medium", description="easy, medium or hard")
    stem: str = Field(description="The question")
    options: list[str] = Field(description="Exactly four answer options, in the order A, B, C, D, "
                                           "without letter prefixes")
    correct_option: str = Field(description="The letter of the single correct option: A, B, C or D")
    explanation: str = Field(description="Why the correct option is right, based on the sources")
    option_rationales: list[str] = Field(default_factory=list,
                                         description="One short sentence per option, in the same order, "
                                                     "on why it is right or wrong")
    source_ids: list[str] = Field(default_factory=list, description="Ids of the sources used, e.g. ['S2']")


class QuizDraft(BaseModel):
    questions: list[QuestionDraft]