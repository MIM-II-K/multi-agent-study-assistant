"""Authenticated session state, independent of Streamlit.

The UI stores one `AuthSession` in `st.session_state` (server-side; it never reaches the browser).
It holds identity only — no password, hash or API key.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from pydantic import AwareDatetime, BaseModel


class AuthSession(BaseModel):
    user_id: str
    email: str
    display_name: str
    issued_at: AwareDatetime
    last_seen_at: AwareDatetime

    def is_expired(self, now: datetime, idle_timeout: timedelta) -> bool:
        return now - self.last_seen_at > idle_timeout

    def touched(self, now: datetime) -> AuthSession:
        return self.model_copy(update={"last_seen_at": now})