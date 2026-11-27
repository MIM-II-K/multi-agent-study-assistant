"""Streamlit glue: the cached container and the signed-in session."""

from __future__ import annotations

import logging
from datetime import timedelta

import streamlit as st

from app.config.settings import Settings
from app.container import AppContainer, build_container
from app.core.errors import AppError
from app.core.logging import configure_logging
from app.schemas.auth import UserPublic
from app.security.session import AuthSession

logger = logging.getLogger(__name__)
SESSION_KEY = "auth_session"


@st.cache_resource(show_spinner="Connecting to the database…")
def get_container() -> AppContainer:
    settings = Settings()
    configure_logging(settings.log_level)
    return build_container(settings)


def container_or_stop() -> AppContainer:
    try:
        return get_container()
    except AppError as exc:
        st.error(exc.user_message)
        st.caption("Check MONGODB_URI in your .env file and that your IP address is allowed in Atlas "
                   "(Network Access).")
        st.stop()
    except Exception as exc:  # configuration errors (e.g. invalid .env values)
        logger.exception("startup failed")
        st.error("The app could not start because of a configuration problem.")
        st.caption(f"{type(exc).__name__}: see the server log for details.")
        st.stop()
    raise AssertionError("unreachable")


def current_session(container: AppContainer) -> AuthSession | None:
    """Return the live session, expiring it after the configured idle timeout."""
    session: AuthSession | None = st.session_state.get(SESSION_KEY)
    if session is None:
        return None
    now = container.clock.now()
    timeout = timedelta(minutes=container.settings.auth_session_timeout_minutes)
    if session.is_expired(now, timeout):
        sign_out()
        st.session_state["flash"] = "Your session expired. Please sign in again."
        return None
    st.session_state[SESSION_KEY] = session.touched(now)
    return st.session_state[SESSION_KEY]


def sign_in(container: AppContainer, user: UserPublic) -> None:
    now = container.clock.now()
    st.session_state[SESSION_KEY] = AuthSession(user_id=user.user_id, email=user.email,
                                                display_name=user.display_name,
                                                issued_at=now, last_seen_at=now)


def sign_out() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]