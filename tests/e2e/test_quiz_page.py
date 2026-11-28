"""Drive the Quiz Centre headlessly: generate, take, review, retake, and the history list."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    env = {"APP_ENV": "test", "MONGODB_URI": "mongomock://localhost", "MONGODB_DB": "e2e_quiz",
           "LLM_PROVIDER": "fake", "AUTH_BCRYPT_ROUNDS": "4", "DATA_DIR": str(tmp_path),
           "EMBEDDING_PROVIDER": "hashing", "CHUNK_SIZE_TOKENS": "64", "CHUNK_OVERLAP_TOKENS": "16",
           "RETRIEVAL_MIN_SCORE": "0.1", "LLM_RETRY_INITIAL_S": "0"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    st.cache_resource.clear()


def _quiz_app(with_topics: bool) -> None:
    import itertools
    import re

    from app.llm.fake import FakeLLM
    from app.schemas.auth import LoginRequest, RegisterRequest
    from app.schemas.course import CourseInput, TopicInput
    from app.schemas.quiz import QuestionDraft, QuizDraft
    from app.ui.pages import quiz
    from app.ui.state import current_session, get_container, sign_in
    from tests.pdfs import text_pdf

    counter = itertools.count(1)

    def scripted(request):  # noqa: ANN001, ANN202
        prompt = request.messages[0].content
        count = int(re.search(r"Write (\d+) multiple-choice", prompt).group(1))
        topics = re.findall(r"^- ([a-z0-9-]+): ", prompt, re.M)
        questions = []
        for i in range(count):
            n = next(counter)
            questions.append(QuestionDraft(
                topic_id=topics[i % len(topics)], stem=f"Generated question {n} about the lecture?",
                options=[f"Right {n}", f"Wrong {n}x", f"Wrong {n}y", f"Wrong {n}z"], correct_option="A",
                explanation=f"Because of the notes ({n}).", option_rationales=["yes", "no x", "no y", "no z"],
                source_ids=["S1"]))
        return QuizDraft(questions=questions)

    container = get_container()
    if container._llm is None:
        container._llm = FakeLLM(default=scripted)
    if current_session(container) is None:
        creds = {"email": "ann@example.com", "password": "correct-horse-42"}
        try:
            user = container.users.register(RegisterRequest(display_name="Ann", **creds))
            topics = [TopicInput(name="BFS", description="breadth-first search with a queue"),
                      TopicInput(name="Dynamic programming", description="memoisation of overlapping subproblems")]
            course = container.courses.create(user.user_id, CourseInput(name="Algorithms",
                                                                        topics=topics if with_topics else []))
            container.documents.upload(user.user_id, str(course.id), "lecture4.pdf", text_pdf())
        except Exception:
            user = container.users.authenticate(LoginRequest(**creds))
        sign_in(container, user)
    quiz.render(container, current_session(container))


def run(with_topics: bool = True) -> AppTest:
    at = AppTest.from_function(_quiz_app, args=(with_topics,), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def click(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception, at.exception
    return at


def answer_right(at: AppTest, radio, right: bool) -> None:  # noqa: ANN001
    wanted = "Right" if right else "Wrong"
    option = next(o for o in radio.options if wanted in o)
    radio.set_value(option.split(".")[0])


def test_course_without_topics_explains_what_to_do() -> None:
    at = run(with_topics=False)
    assert "Add topics to this course" in at.info[0].value
    assert "No quizzes in this course yet." in [c.value for c in at.caption]


def test_generate_take_review_and_retake() -> None:
    at = run()
    at.slider[0].set_value(3)
    click(at, "Generate quiz")
    assert at.subheader[0].value == "Quiz · 3 questions · medium"
    radios = at.radio
    assert len(radios) == 3 and all(r.value is None for r in radios)
    answer_right(at, radios[0], True)
    answer_right(at, radios[1], False)  # the third is left unanswered
    click(at, "Submit answers")

    assert at.subheader[0].value == "Results · attempt 1"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"Score": "1 / 3", "Percent": "33%", "Skipped": "1"}
    text = " ".join(m.value for m in at.markdown)
    assert "**Why:** Because of the notes" in text and "**About your answer:** no " in text
    assert re.search(r"BFS \d/\d", text) and "your answer" in text

    click(at, "Retake this quiz")
    assert "retake (attempt 2)" in at.subheader[0].value
    for radio in at.radio:
        answer_right(at, radio, True)
    click(at, "Submit answers")
    assert {m.label: m.value for m in at.metric}["Score"] == "3 / 3"

    click(at, "Back to Quiz Centre")
    history = [m for m in at.metric if m.label == "Latest"]
    assert [m.value for m in history] == ["100%"]
    click(at, "Review")
    assert at.subheader[0].value == "Results · attempt 2"


def test_leaving_a_quiz_keeps_it_in_the_history() -> None:
    at = run()
    click(at, "Generate quiz")
    click(at, "Leave this quiz")
    assert "Not taken yet" in [c.value for c in at.caption]
    click(at, "Take")
    assert at.subheader[0].value.startswith("Quiz · 5 questions")