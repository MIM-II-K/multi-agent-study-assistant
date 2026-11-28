"""Streamlit entry point: `streamlit run app/main.py`.

Phase 6 version: adds the Study plan page. Later phases replace this file to add pages.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts the script's folder (app/) on sys.path, not the project root.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from app.ui.pages import (  # noqa: E402
    account,
    auth,
    courses,
    documents,
    plan,
    progress,
    quiz,
    research,
    system_status,
)
from app.ui.state import container_or_stop, current_session, sign_out  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Study Assistant", page_icon="📚", layout="wide")
    container = container_or_stop()
    session = current_session(container)

    if session is None:
        auth.render(container)
        return

    with st.sidebar:
        st.write(f"Signed in as **{session.display_name}**")
        st.caption(session.email)
        if st.button("Sign out", use_container_width=True):
            sign_out()
            st.session_state["flash"] = "You have been signed out."
            st.rerun()

    pages = [
        st.Page(lambda: courses.render(container, session), title="Courses", icon="🎓",
                url_path="courses", default=True),
        st.Page(lambda: documents.render(container, session), title="Documents", icon="📄",
                url_path="documents"),
        st.Page(lambda: research.render(container, session), title="Research Assistant", icon="💬",
                url_path="research"),
        st.Page(lambda: quiz.render(container, session), title="Quiz Centre", icon="📝",
                url_path="quiz"),
        st.Page(lambda: progress.render(container, session), title="Progress", icon="📈",
                url_path="progress"),
        st.Page(lambda: plan.render(container, session), title="Study plan", icon="🗓️",
                url_path="plan"),
        st.Page(lambda: account.render(container, session), title="Account", icon="👤",
                url_path="account"),
        st.Page(lambda: system_status.render(container), title="System status", icon="🩺",
                url_path="status"),
    ]
    st.navigation(pages).run()


main()