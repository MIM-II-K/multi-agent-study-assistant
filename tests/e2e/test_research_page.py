"""Drive the Research Assistant chat page headlessly with a scripted LLM."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    env = {"APP_ENV": "test", "MONGODB_URI": "mongomock://localhost", "MONGODB_DB": "e2e_research",
           "LLM_PROVIDER": "fake", "AUTH_BCRYPT_ROUNDS": "4", "DATA_DIR": str(tmp_path),
           "EMBEDDING_PROVIDER": "hashing", "CHUNK_SIZE_TOKENS": "64", "CHUNK_OVERLAP_TOKENS": "16",
           "RETRIEVAL_MIN_SCORE": "0.1", "LLM_RETRY_INITIAL_S": "0"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    st.cache_resource.clear()


def _research_app(with_document: bool) -> None:
    from app.llm.fake import FakeLLM
    from app.schemas.auth import LoginRequest, RegisterRequest
    from app.schemas.course import CourseInput
    from app.schemas.research import ResearchDraft
    from app.ui.pages import research
    from app.ui.state import current_session, get_container, sign_in
    from tests.pdfs import text_pdf

    def scripted(request):  # noqa: ANN001, ANN202
        question = request.messages[0].content.rsplit("Question: ", 1)[-1]
        return ResearchDraft(status="grounded", answer=f"Answer to: {question.splitlines()[0]} [S1]",
                             cited_source_ids=["S1"])

    container = get_container()
    if container._llm is None:
        container._llm = FakeLLM(default=scripted)
    if current_session(container) is None:
        creds = {"email": "ann@example.com", "password": "correct-horse-42"}
        try:
            user = container.users.register(RegisterRequest(display_name="Ann", **creds))
            course = container.courses.create(user.user_id, CourseInput(name="Algorithms"))
            if with_document:
                container.documents.upload(user.user_id, str(course.id), "lecture4.pdf", text_pdf())
        except Exception:
            user = container.users.authenticate(LoginRequest(**creds))
        sign_in(container, user)
    research.render(container, current_session(container))


def run(with_document: bool = True) -> AppTest:
    at = AppTest.from_function(_research_app, args=(with_document,), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_empty_state_without_documents() -> None:
    at = run(with_document=False)
    assert "Upload and index at least one PDF" in at.info[0].value
    assert not at.chat_input


def test_ask_follow_up_and_switch_conversations() -> None:
    at = run()
    at.chat_input[0].set_value("Which traversal uses a queue?").run()
    assert not at.exception, at.exception
    messages = at.chat_message
    assert [m.name for m in messages] == ["user", "assistant"]
    assistant_text = [md.value for md in messages[1].markdown]
    assert "Answer to: Which traversal uses a queue? [S1]" in assistant_text
    assert any("Answered from your notes" in c.value for c in messages[1].caption)
    assert any("[S1] lecture4.pdf, p. 1" in md.value for md in messages[1].expander[0].markdown)

    at.chat_input[0].set_value("Which traversal uses a stack, explicitly or through recursion?").run()
    assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]

    next(b for b in at.button if b.label == "➕ New conversation").click().run()
    assert not at.chat_message
    conv_buttons = [b for b in at.button if b.key and b.key.startswith("conv_")]
    assert len(conv_buttons) == 1 and conv_buttons[0].label == "Which traversal uses a queue?"
    conv_buttons[0].click().run()
    assert len(at.chat_message) == 4


def test_question_outside_the_notes() -> None:
    at = run()
    at.chat_input[0].set_value("What were the causes of the French Revolution?").run()
    assistant = at.chat_message[1]
    assert any("Not found in your notes" in c.value for c in assistant.caption)
    assert any("couldn't find this in your materials" in md.value for md in assistant.markdown)