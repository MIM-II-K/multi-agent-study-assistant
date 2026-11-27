"""Drive the Courses and Documents pages headlessly: create a course, upload a PDF, search, delete."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.pdfs import scanned_pdf, text_pdf


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    env = {"APP_ENV": "test", "MONGODB_URI": "mongomock://localhost", "MONGODB_DB": "e2e_docs",
           "LLM_PROVIDER": "fake", "AUTH_BCRYPT_ROUNDS": "4", "DATA_DIR": str(tmp_path),
           "EMBEDDING_PROVIDER": "hashing", "CHUNK_SIZE_TOKENS": "64", "CHUNK_OVERLAP_TOKENS": "16",
           "RETRIEVAL_MIN_SCORE": "0.1", "TOPIC_TAG_MIN_SCORE": "0.3"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    st.cache_resource.clear()


def _page_app(page: str) -> None:
    from app.schemas.auth import LoginRequest, RegisterRequest
    from app.ui.pages import courses, documents
    from app.ui.state import current_session, get_container, sign_in

    container = get_container()
    if current_session(container) is None:
        creds = {"email": "ann@example.com", "password": "correct-horse-42"}
        try:
            user = container.users.register(RegisterRequest(display_name="Ann", **creds))
        except Exception:
            user = container.users.authenticate(LoginRequest(**creds))
        sign_in(container, user)
    {"courses": courses.render, "documents": documents.render}[page](container, current_session(container))


def page(name: str) -> AppTest:
    at = AppTest.from_function(_page_app, args=(name,), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def click(at: AppTest, label: str, nth: int = 0) -> AppTest:
    [b for b in at.button if b.label == label][nth].click()
    at.run()
    assert not at.exception, at.exception
    return at


def create_course(at: AppTest) -> None:
    at.text_input(key="new_name").input("Algorithms")
    at.text_area(key="new_topics").input("BFS: breadth-first search with a queue\nDFS\nDynamic programming")
    click(at, "Create course")


def test_course_lifecycle() -> None:
    at = page("courses")
    assert at.info and "no courses yet" in at.info[0].value
    create_course(at)
    assert [s.value for s in at.success] == ["Created “Algorithms” with 3 topics."]
    assert "Algorithms" in at.expander[1].label and "3 topics" in at.expander[1].label

    edit_topics = next(t for t in at.text_area if t.key and t.key.startswith("edit_") and t.key.endswith("_topics"))
    edit_topics.input("BFS\nGreedy algorithms")
    click(at, "Save changes")
    assert "2 topics" in at.expander[1].label

    confirm_key = next(c.key for c in at.checkbox if c.key and c.key.startswith("confirm_del_"))
    at.checkbox(key=confirm_key).check()
    at.run()
    click(at, "Delete course")
    assert [s.value for s in at.success] == ["Deleted “Algorithms”."]


def test_invalid_course_input_is_explained() -> None:
    at = page("courses")
    at.text_area(key="new_topics").input("BFS\nbfs")
    at.text_input(key="new_name").input("Algorithms")
    click(at, "Create course")
    assert at.error and "unique" in at.error[0].value


def test_documents_upload_search_and_delete() -> None:
    create_course(page("courses"))
    at = page("documents")
    assert at.selectbox[0].value is not None
    assert "No documents in this course yet" in at.info[0].value

    data = text_pdf()
    at.file_uploader[0].set_value([("lecture4.pdf", data, "application/pdf"),
                                   ("scan.pdf", scanned_pdf(), "application/pdf")])
    at.run()  # as in a browser, the button enables once the files are registered
    click(at, "Upload and index")
    assert [s.value for s in at.success] == ["Indexed “lecture4.pdf”: 3 pages, 3 passages."]
    assert at.warning and "scanned images" in at.warning[0].value
    statuses = [m.value for m in at.markdown]
    assert "✅ Indexed" in statuses and "🖼️ Needs OCR" in statuses

    at.file_uploader[0].set_value(("again.pdf", data, "application/pdf"))
    at.run()
    click(at, "Upload and index")
    assert at.info and "already in this course" in at.info[0].value

    at.text_input[0].input("Which traversal uses a queue?")
    click(at, "Search")
    hits = [m.value for m in at.markdown if m.value.startswith("**[S")]
    assert hits and hits[0].startswith("**[S1] lecture4.pdf, p. 1**")

    def statuses() -> list[str]:
        return [m.value for m in at.markdown if m.value in ("✅ Indexed", "🖼️ Needs OCR")]

    assert sorted(statuses()) == ["✅ Indexed", "🖼️ Needs OCR"]
    click(at, "Delete")  # the newest document (scan.pdf) is listed first
    click(at, "Yes, delete")
    assert [s.value for s in at.success] == ["Deleted “scan.pdf”."]
    assert statuses() == ["✅ Indexed"]