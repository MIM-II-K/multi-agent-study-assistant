"""Drive the Progress page headlessly: empty state, figures after quizzes, and AI insights."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    env = {"APP_ENV": "test", "MONGODB_URI": "mongomock://localhost", "MONGODB_DB": "e2e_progress",
           "LLM_PROVIDER": "fake", "AUTH_BCRYPT_ROUNDS": "4", "DATA_DIR": str(tmp_path),
           "EMBEDDING_PROVIDER": "hashing", "CHUNK_SIZE_TOKENS": "64", "CHUNK_OVERLAP_TOKENS": "16",
           "RETRIEVAL_MIN_SCORE": "0.1", "LLM_RETRY_INITIAL_S": "0"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    st.cache_resource.clear()


def _progress_app(quizzes: int) -> None:
    import itertools
    import re

    from app.llm.fake import FakeLLM
    from app.schemas.auth import LoginRequest, RegisterRequest
    from app.schemas.course import CourseInput, TopicInput
    from app.schemas.performance import InsightDraft, InsightsDraft
    from app.schemas.quiz import QuestionDraft, QuizDraft
    from app.ui.pages import progress
    from app.ui.state import current_session, get_container, sign_in
    from tests.pdfs import text_pdf

    counter = itertools.count(1)

    def scripted(request):  # noqa: ANN001, ANN202
        prompt = request.messages[0].content
        if request.purpose == "performance.insights":
            attempts = int(re.search(r"attempts=(\d+)", prompt).group(1))
            return InsightsDraft(insights=[InsightDraft(kind="practice_more", topic_id=None, evidence={
                "attempts": attempts}, text=f"Keep going: {attempts} quizzes so far, try a hard one next.")])
        n = next(counter)
        return QuizDraft(questions=[QuestionDraft(
            topic_id="bfs", stem=f"Generated BFS question {n} about the lecture?",
            options=[f"Right {n}", f"Wrong {n}x", f"Wrong {n}y", f"Wrong {n}z"], correct_option="A",
            explanation="Because of the notes.", source_ids=["S1"])])

    container = get_container()
    if container._llm is None:
        container._llm = FakeLLM(default=scripted)
    if current_session(container) is None:
        creds = {"email": "ann@example.com", "password": "correct-horse-42"}
        try:
            user = container.users.register(RegisterRequest(display_name="Ann", **creds))
            course = container.courses.create(user.user_id, CourseInput(name="Algorithms", topics=[
                TopicInput(name="BFS", description="breadth-first search with a queue"),
                TopicInput(name="Dynamic programming", description="memoisation of overlapping subproblems")]))
            container.documents.upload(user.user_id, str(course.id), "lecture4.pdf", text_pdf())
            for i in range(quizzes):
                quiz = container.quiz.generate(user.user_id, str(course.id), topic_ids=["bfs"],
                                               question_count=1).result
                key = container.repos.quizzes.get_with_answers(user.user_id, quiz.quiz_id).questions[0].correct_key
                answer = key if i % 2 else next(k for k in "ABCD" if k != key)   # wrong, right, wrong, ...
                container.quiz.submit(user.user_id, quiz.quiz_id, {"q1": answer}, started_at=container.clock.now(),
                                      attempt_no=1)
        except Exception:
            user = container.users.authenticate(LoginRequest(**creds))
        sign_in(container, user)
    progress.render(container, current_session(container))


def run(quizzes: int) -> AppTest:
    at = AppTest.from_function(_progress_app, args=(quizzes,), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_empty_state_points_to_the_quiz_centre() -> None:
    at = run(0)
    assert "Take a quiz on **Quiz Centre**" in at.info[0].value


def test_figures_table_and_ai_insights() -> None:
    at = run(4)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Quizzes taken"] == "4" and metrics["Questions"] == "4" and metrics["Accuracy"] == "50%"
    table = at.dataframe[0].value
    assert list(table["Topic"]) == ["BFS", "Dynamic programming"]
    assert list(table["Questions"]) == [4, 0] and list(table["Last practised"])[1] == "never"
    captions = [c.value for c in at.caption]
    assert "Generated from your results." in captions
    assert any("haven't been quizzed on Dynamic programming" in m.value for m in at.markdown)

    next(b for b in at.button if b.label == "Write insights with AI").click()
    at.run()
    assert not at.exception, at.exception
    assert any("Keep going: 4 quizzes so far" in m.value for m in at.markdown)
    assert "Written by AI from the numbers above and checked against them." in [c.value for c in at.caption]