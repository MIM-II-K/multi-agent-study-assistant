"""Live Performance Analysis check against Gemini (opt-in: RUN_LLM_TESTS=1 and LLM_API_KEY, `pytest -m llm`).

One request: insights for a small, known history. The agent's own checks decide what is kept; this test
confirms the real model's insights mostly survive them (or that the fallback is clean).
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import mongomock
import pytest
from bson import ObjectId

from app.config.settings import Settings
from app.container import build_container
from app.models.attempt import QuestionResponse, QuizAttempt, Score, TopicScore
from app.schemas.course import CourseInput, TopicInput


@pytest.mark.llm
def test_gemini_insights_match_the_statistics(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, app_env="test", mongodb_uri="mongomock://x", data_dir=tmp_path,  # type: ignore[call-arg]
                        llm_provider="gemini", llm_api_key=os.environ["LLM_API_KEY"],
                        llm_model=os.environ.get("LLM_MODEL", "gemini-3.8-flash"), embedding_provider="hashing",
                        auth_bcrypt_rounds=4)
    c = build_container(settings, db=mongomock.MongoClient(tz_aware=True)["live_perf"])
    uid = str(ObjectId())
    course = c.courses.create(uid, CourseInput(name="Algorithms", topics=[
        TopicInput(name="BFS"), TopicInput(name="Dynamic programming"), TopicInput(name="Heaps")]))
    for minute, (bfs, dp) in enumerate([(1, 4), (2, 5), (1, 5)], start=1):   # BFS weak, DP strong-ish, Heaps unseen
        responses = [QuestionResponse(question_id=f"q{i}", topic_id=t, difficulty="medium", correct_key="A",
                                      selected_key="A" if ok else "B", is_correct=ok)
                     for i, (t, ok) in enumerate([("bfs", j < bfs) for j in range(5)] +
                                                 [("dynamic-programming", j < dp) for j in range(5)])]
        n = sum(r.is_correct for r in responses)
        at = c.clock.now() + timedelta(minutes=minute)
        c.repos.attempts.insert(QuizAttempt(
            user_id=uid, course_id=course.id, quiz_id=ObjectId(), attempt_no=1, started_at=at, submitted_at=at,
            responses=responses, score=Score(correct=n, total=10, percent=10.0 * n),
            by_topic=[TopicScore(topic_id="bfs", correct=bfs, total=5),
                      TopicScore(topic_id="dynamic-programming", correct=dp, total=5)]))

    response = c.performance.analyse(uid, str(course.id), generate_insights=True)
    if response.error is not None and response.error.code == "llm_quota_exhausted":
        pytest.skip(f"Gemini quota used up: {response.error.message}")
    if response.error is not None and response.error.retryable:
        pytest.skip(f"Gemini temporarily unavailable: {response.error.message}")
    report = response.result
    assert response.status == "ok" and report.insights
    assert report.topic("bfs").status == "weak"
    if report.insights_source == "ai":
        assert all(i.evidence for i in report.insights)
        assert any(i.topic_id == "bfs" for i in report.insights)