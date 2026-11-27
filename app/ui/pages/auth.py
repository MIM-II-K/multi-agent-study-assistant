"""Sign-in and registration screen."""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from app.container import AppContainer
from app.core.errors import AppError
from app.schemas.auth import LoginRequest, RegisterRequest
from app.security.passwords import MIN_LENGTH
from app.ui.state import sign_in


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    field = ".".join(str(p) for p in err["loc"]) or "input"
    return f"{field.replace('_', ' ').capitalize()}: {err['msg']}"


def render(container: AppContainer) -> None:
    st.title("📚 Study Assistant")
    st.caption("Ask questions about your own course materials, practise with quizzes and get a study plan.")
    if flash := st.session_state.pop("flash", None):
        st.info(flash)

    sign_in_tab, register_tab = st.tabs(["Sign in", "Create account"])

    with sign_in_tab, st.form("sign_in_form"):
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        if st.form_submit_button("Sign in", type="primary"):
            try:
                user = container.users.authenticate(LoginRequest(email=email, password=password))
            except AppError as exc:
                st.error(exc.user_message)
            except ValidationError:
                st.error("Invalid email or password.")
            else:
                sign_in(container, user)
                st.rerun()

    with register_tab, st.form("register_form"):
        name = st.text_input("Display name", key="reg_name", max_chars=80)
        reg_email = st.text_input("Email", key="reg_email")
        reg_password = st.text_input("Password", type="password", key="reg_password",
                                     help=f"At least {MIN_LENGTH} characters, with a letter and a number.")
        confirm = st.text_input("Confirm password", type="password", key="reg_confirm")
        if st.form_submit_button("Create account", type="primary"):
            if reg_password != confirm:
                st.error("The passwords do not match.")
                return
            try:
                user = container.users.register(
                    RegisterRequest(email=reg_email, password=reg_password, display_name=name))
            except ValidationError as exc:
                st.error(_first_error(exc))
            except AppError as exc:
                st.error(exc.user_message)
            else:
                sign_in(container, user)
                st.rerun()