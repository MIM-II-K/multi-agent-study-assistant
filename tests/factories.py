"""Small builders for valid model instances, so tests state only what they care about."""

from __future__ import annotations

import hashlib
from datetime import date
from typing import Any

from bson import ObjectId

from app.models.attempt import QuestionResponse, QuizAttempt, Score, TopicScore
from app.models.course import Course, Topic
from app.models.document import Document, DocumentChunk
from app.models.quiz import GenerationInfo, Option, Question, Quiz
from app.models.study_plan import PlanBasis, PlanItem, StudyPlan
from tests.conftest import T0


def make_question(**overrides: Any) -> Question:
    qid = overrides.pop("question_id", "q1")
    fields: dict[str, Any] = dict(
        question_id=qid, topic_id="graphs", difficulty="medium",
        stem="Which traversal uses a queue?",
        options=[Option(key="A", text="BFS"), Option(key="B", text="DFS"),
                 Option(key="C", text="Dijkstra"), Option(key="D", text="Prim")],
        correct_key="A", explanation="BFS visits neighbours level by level using a queue.",
        fingerprint=hashlib.sha256(qid.encode()).hexdigest()[:32])
    fields.update(overrides)
    return Question(**fields)


def make_course(user_id: ObjectId, name: str = "Algorithms", **overrides: Any) -> Course:
    fields: dict[str, Any] = dict(user_id=user_id, name=name, created_at=T0, updated_at=T0,
                                  topics=[Topic(topic_id="graphs", name="Graphs")])
    fields.update(overrides)
    return Course(**fields)


def make_document(user_id: ObjectId, course_id: ObjectId, content: bytes = b"pdf", **overrides: Any) -> Document:
    fields: dict[str, Any] = dict(user_id=user_id, course_id=course_id, original_filename="lecture.pdf",
                                  storage_key=f"{user_id}/{course_id}/x.pdf",
                                  content_sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content),
                                  created_at=T0, updated_at=T0)
    fields.update(overrides)
    return Document(**fields)


def make_chunk(user_id: ObjectId, course_id: ObjectId, document_id: ObjectId, vector_id: int,
               chunk_index: int | None = None) -> DocumentChunk:
    return DocumentChunk(user_id=user_id, course_id=course_id, document_id=document_id, vector_id=vector_id,
                         chunk_index=vector_id - 1 if chunk_index is None else chunk_index, page_start=1,
                         page_end=1, text=f"chunk {vector_id}", token_count=2, created_at=T0)


def make_quiz(user_id: ObjectId, course_id: ObjectId, n: int = 2) -> Quiz:
    return Quiz(user_id=user_id, course_id=course_id, topic_ids=["graphs"], difficulty="medium",
                questions=[make_question(question_id=f"q{i}") for i in range(1, n + 1)],
                generation=GenerationInfo(provider="fake", model="fake", prompt_version="v1"), created_at=T0)


def make_attempt(user_id: ObjectId, quiz: Quiz, selected: list[str | None], attempt_no: int = 1,
                 submitted_at: Any = T0) -> QuizAttempt:
    responses = [QuestionResponse(question_id=q.question_id, topic_id=q.topic_id, difficulty=q.difficulty,
                                  selected_key=s, correct_key=q.correct_key, is_correct=s == q.correct_key)
                 for q, s in zip(quiz.questions, selected, strict=True)]
    correct = sum(r.is_correct for r in responses)
    return QuizAttempt(user_id=user_id, course_id=quiz.course_id, quiz_id=quiz.id, attempt_no=attempt_no,
                       started_at=submitted_at, submitted_at=submitted_at, responses=responses,
                       score=Score(correct=correct, total=len(responses), percent=100 * correct / len(responses)),
                       by_topic=[TopicScore(topic_id="graphs", correct=correct, total=len(responses))])


def make_plan(user_id: ObjectId, course_id: ObjectId, version: int = 1) -> StudyPlan:
    return StudyPlan(user_id=user_id, course_id=course_id, version=version,
                     based_on=PlanBasis(minutes_per_day=60, start_date=date(2026, 12, 1), end_date=date(2026, 12, 7)),
                     items=[PlanItem(item_id=f"i{version}", date=date(2026, 12, 1), topic_id="graphs",
                                     learning_objective="Explain BFS", activity_type="read",
                                     activity="Read pages 3-5", estimated_minutes=30, priority="high")],
                     created_at=T0)