from __future__ import annotations

from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.core.ids import PyObjectId
from app.models.base import OwnedModel, TopicId
from app.models.quiz import OptionKey, QuestionDifficulty


class QuestionResponse(BaseModel):
    question_id: str
    topic_id: TopicId
    difficulty: QuestionDifficulty
    selected_key: OptionKey | None  # None = skipped
    correct_key: OptionKey
    is_correct: bool

    @model_validator(mode="after")
    def _consistent(self) -> QuestionResponse:
        if self.is_correct != (self.selected_key == self.correct_key):
            raise ValueError("is_correct does not match selected_key and correct_key")
        return self


class Score(BaseModel):
    correct: int = Field(ge=0)
    total: int = Field(ge=1)
    percent: float = Field(ge=0, le=100)


class TopicScore(BaseModel):
    topic_id: TopicId
    correct: int = Field(ge=0)
    total: int = Field(ge=1)


class QuizAttempt(OwnedModel):
    """One graded submission. Insert-only: attempts are never edited, so history is preserved."""

    course_id: PyObjectId
    quiz_id: PyObjectId
    attempt_no: int = Field(ge=1)
    started_at: AwareDatetime
    submitted_at: AwareDatetime
    responses: list[QuestionResponse] = Field(min_length=1)
    score: Score
    by_topic: list[TopicScore]

    @model_validator(mode="after")
    def _totals_match_responses(self) -> QuizAttempt:
        correct = sum(r.is_correct for r in self.responses)
        if self.score.correct != correct or self.score.total != len(self.responses):
            raise ValueError("score does not match responses")
        if sum(t.total for t in self.by_topic) != len(self.responses):
            raise ValueError("by_topic totals do not match responses")
        if self.submitted_at < self.started_at:
            raise ValueError("submitted_at is before started_at")
        return self