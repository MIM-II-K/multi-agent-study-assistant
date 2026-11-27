"""Model-level validation rules that protect data integrity."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from bson import ObjectId
from pydantic import ValidationError

from app.models.attempt import QuestionResponse, QuizAttempt, Score, TopicScore
from app.models.course import Course, Topic
from app.models.document import ChunkingInfo, DocumentChunk
from app.models.quiz import Option, Question
from app.models.study_plan import PlanBasis
from app.models.user import StudyPreferences
from tests.conftest import T0
from tests.factories import make_question


def test_question_requires_four_distinct_keyed_options() -> None:
    make_question()  # valid baseline
    with pytest.raises(ValidationError, match="A, B, C and D"):
        make_question(options=[Option(key=k, text=f"opt {k}") for k in ("A", "B", "C", "C")])
    with pytest.raises(ValidationError, match="distinct"):
        make_question(options=[Option(key=k, text="same") for k in ("A", "B", "C", "D")])
    with pytest.raises(ValidationError):
        make_question(options=[Option(key=k, text=k) for k in ("A", "B", "C")])


def test_question_fingerprint_format() -> None:
    with pytest.raises(ValidationError):
        make_question(fingerprint="NOT-HEX")


def _attempt(**overrides: object) -> QuizAttempt:
    responses = [
        QuestionResponse(question_id="q1", topic_id="t1", difficulty="easy", selected_key="A",
                         correct_key="A", is_correct=True),
        QuestionResponse(question_id="q2", topic_id="t1", difficulty="easy", selected_key=None,
                         correct_key="B", is_correct=False),
    ]
    fields: dict[str, object] = dict(
        user_id=ObjectId(), course_id=ObjectId(), quiz_id=ObjectId(), attempt_no=1, started_at=T0,
        submitted_at=T0 + timedelta(minutes=5), responses=responses,
        score=Score(correct=1, total=2, percent=50.0), by_topic=[TopicScore(topic_id="t1", correct=1, total=2)])
    fields.update(overrides)
    return QuizAttempt(**fields)  # type: ignore[arg-type]


def test_attempt_score_must_match_responses() -> None:
    _attempt()
    with pytest.raises(ValidationError, match="score does not match"):
        _attempt(score=Score(correct=2, total=2, percent=100.0))
    with pytest.raises(ValidationError, match="by_topic"):
        _attempt(by_topic=[TopicScore(topic_id="t1", correct=1, total=1)])
    with pytest.raises(ValidationError, match="before started_at"):
        _attempt(submitted_at=T0 - timedelta(seconds=1))


def test_response_correctness_is_consistent() -> None:
    with pytest.raises(ValidationError, match="is_correct"):
        QuestionResponse(question_id="q", topic_id="t", difficulty="easy", selected_key="A",
                         correct_key="B", is_correct=True)


def test_course_topics_unique_and_slugged() -> None:
    kwargs = dict(user_id=ObjectId(), name="Algorithms", created_at=T0, updated_at=T0)
    with pytest.raises(ValidationError, match="unique"):
        Course(**kwargs, topics=[Topic(topic_id="graphs", name="Graphs"), Topic(topic_id="graphs", name="G")])
    with pytest.raises(ValidationError):
        Topic(topic_id="Graphs Theory", name="x")
    with pytest.raises(ValidationError, match="blank"):
        Course(**{**kwargs, "name": "   "})


def test_calendar_dates_stored_as_iso_strings() -> None:
    course = Course(user_id=ObjectId(), name="C", created_at=T0, updated_at=T0, exam_date=date(2027, 1, 15))
    doc = course.to_document()
    assert doc["exam_date"] == "2027-01-15"
    assert Course.from_document(doc).exam_date == date(2027, 1, 15)


def test_chunk_page_range_and_chunking_overlap() -> None:
    with pytest.raises(ValidationError, match="page_end"):
        DocumentChunk(user_id=ObjectId(), course_id=ObjectId(), document_id=ObjectId(), vector_id=1,
                      chunk_index=0, page_start=3, page_end=2, text="x", token_count=1, created_at=T0)
    with pytest.raises(ValidationError, match="overlap"):
        ChunkingInfo(size_tokens=100, overlap_tokens=100, version="v1")


def test_plan_basis_and_preferences() -> None:
    with pytest.raises(ValidationError, match="end_date"):
        PlanBasis(minutes_per_day=30, start_date=date(2026, 12, 2), end_date=date(2026, 12, 1))
    assert StudyPreferences(study_days=[4, 0, 0]).study_days == [0, 4]
    with pytest.raises(ValidationError, match="timezone"):
        StudyPreferences(timezone="Mars/Olympus")


def test_question_baseline_is_valid() -> None:
    assert isinstance(make_question(), Question)