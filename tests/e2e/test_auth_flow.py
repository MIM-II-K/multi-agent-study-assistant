"""Drive the real Streamlit app headlessly (streamlit.testing.AppTest) on an in-memory database."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no stray .env is picked up
    for key, value in {"APP_ENV": "test", "MONGODB_URI": "mongomock://localhost", "MONGODB_DB": "e2e",
                       "LLM_PROVIDER": "fake", "AUTH_BCRYPT_ROUNDS": "4", "DATA_DIR": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    st.cache_resource.clear()  # fresh container (and in-memory database) per test


def run_app() -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def button(at: AppTest, label: str):  # noqa: ANN201
    return next(b for b in at.button if b.label == label)


def signed_in(at: AppTest) -> bool:
    """True when the sidebar shows the signed-in user. Independent of which page is the default."""
    return any(m.value == "Signed in as **Ann**" for m in at.sidebar.markdown)


def register(at: AppTest, email: str = "ann@example.com", password: str = "correct-horse-42") -> None:
    at.text_input(key="reg_name").input("Ann")
    at.text_input(key="reg_email").input(email)
    at.text_input(key="reg_password").input(password)
    at.text_input(key="reg_confirm").input(password)
    button(at, "Create account").click()
    at.run()


def test_register_sign_out_and_sign_in_again() -> None:
    at = run_app()
    assert [t.value for t in at.title] == ["📚 Study Assistant"]

    register(at)
    assert not at.exception, at.exception
    assert signed_in(at)

    button(at, "Sign out").click()
    at.run()
    assert [i.value for i in at.info] == ["You have been signed out."] and not signed_in(at)

    at.text_input(key="login_email").input("ann@example.com")
    at.text_input(key="login_password").input("wrong-password-1")
    button(at, "Sign in").click()
    at.run()
    assert [e.value for e in at.error] == ["Invalid email or password."]

    at.text_input(key="login_password").input("correct-horse-42")
    button(at, "Sign in").click()
    at.run()
    assert signed_in(at)


def test_registration_errors_are_shown() -> None:
    at = run_app()
    register(at, password="short")
    assert at.error and "at least 10 characters" in at.error[0].value

    at = run_app()
    at.text_input(key="reg_name").input("Ann")
    at.text_input(key="reg_email").input("ann@example.com")
    at.text_input(key="reg_password").input("correct-horse-42")
    at.text_input(key="reg_confirm").input("different-horse-42")
    button(at, "Create account").click()
    at.run()
    assert [e.value for e in at.error] == ["The passwords do not match."]


def _account_app() -> None:
    from app.schemas.auth import LoginRequest, RegisterRequest
    from app.ui.pages import account
    from app.ui.state import current_session, get_container, sign_in

    container = get_container()
    if current_session(container) is None:
        try:
            user = container.users.register(RegisterRequest(email="ann@example.com", password="correct-horse-42",
                                                            display_name="Ann"))
        except Exception:
            user = container.users.authenticate(LoginRequest(email="ann@example.com", password="correct-horse-42"))
        sign_in(container, user)
    account.render(container, current_session(container))


def test_profile_update_persists() -> None:
    at = AppTest.from_function(_account_app, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    at.number_input[1].set_value(90)  # maximum minutes per day
    button(at, "Save profile").click()
    at.run()
    assert not at.exception, at.exception
    assert [s.value for s in at.success] == ["Profile saved."]
    at = AppTest.from_function(_account_app, default_timeout=30)  # a new browser session, same server
    at.run()
    assert at.number_input[1].value == 90