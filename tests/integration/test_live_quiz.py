"""Live Quiz Agent check against Gemini (opt-in: RUN_LLM_TESTS=1 and LLM_API_KEY, `pytest -m llm`).

One or two requests: a 3-question quiz from the fixture lecture. Checks that the real model's questions
pass the agent's checks, cite provided passages and stay on the requested topics, and that grading works.
"""

from __future__ import annotations

import os
from pathlib import Path

import mongomock
import pytest
from bson import ObjectId

from app.config.settings import Settings
from app.container import build_container
from app.models.quiz import OPTION_KEYS
from app.schemas.course import CourseInput, TopicInput
from app.schemas.workflow import WorkflowResponse
from tests.pdfs import text_pdf


def _ok_or_skip(response: WorkflowResponse) -> WorkflowResponse:
    error = response.error
    if response.status == "error" and error is not None:
        if error.code == "llm_quota_exhausted":
            pytest.skip(f"Gemini quota used up: {error.message}")
        if error.retryable:
            pytest.skip(f"Gemini temporarily unavailable: {error.message}")
    assert response.status == "ok", response.error
    return response


@pytest.mark.llm
def test_gemini_quiz_passes_the_checks_and_grades(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, app_env="test", mongodb_uri="mongomock://x", data_dir=tmp_path,  # type: ignore[call-arg]
                        llm_provider="gemini", llm_api_key=os.environ["LLM_API_KEY"],
                        llm_model=os.environ.get("LLM_MODEL", "gemini-3.8-flash"), embedding_provider="hashing",
                        chunk_size_tokens=64, chunk_overlap_tokens=16, retrieval_min_score=0.1, auth_bcrypt_rounds=4)
    c = build_container(settings, db=mongomock.MongoClient(tz_aware=True)["live_quiz"])
    uid = str(ObjectId())
    course = c.courses.create(uid, CourseInput(name="Algorithms", topics=[
        TopicInput(name="BFS", description="breadth-first search with a queue"),
        TopicInput(name="Dynamic programming", description="memoisation of overlapping subproblems")]))
    c.documents.upload(uid, str(course.id), "lecture4.pdf", text_pdf())

    view = _ok_or_skip(c.quiz.generate(uid, str(course.id), topic_ids=["bfs", "dynamic-programming"],
                                       question_count=3)).result
    assert 1 <= len(view.questions) <= 3
    quiz = c.repos.quizzes.get_with_answers(uid, view.quiz_id)
    for q in quiz.questions:
        assert q.topic_id in {"bfs", "dynamic-programming"} and q.correct_key in OPTION_KEYS
        assert q.source_chunk_ids and q.explanation
    answers = {q.question_id: q.correct_key for q in quiz.questions}
    result = c.quiz.submit(uid, view.quiz_id, answers, started_at=c.clock.now(), attempt_no=1).result
    assert result.correct == result.total == len(quiz.questions) and result.percent == 100.0