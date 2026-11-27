"""Streamlit entry point: `streamlit run app/main.py`.

Phase 2 version: adds the Courses and Documents pages. Later phases replace this file to add pages.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts the script's folder (app/) on sys.path, not the project root.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from app.ui.pages import account, auth, courses, documents, system_status  # noqa: E402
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
        st.Page(lambda: account.render(container, session), title="Account", icon="👤",
                url_path="account"),
        st.Page(lambda: system_status.render(container), title="System status", icon="🩺",
                url_path="status"),
    ]
    st.navigation(pages).run()


main()