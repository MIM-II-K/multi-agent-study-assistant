"""Time source. All timestamps in the application are timezone-aware UTC.

Services receive a Clock so tests can control time (lockouts, plan dates) deterministically.
MongoDB stores milliseconds, so `now()` truncates to milliseconds to keep round-trips exact.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol


def _to_millis(value: datetime) -> datetime:
    return value.replace(microsecond=(value.microsecond // 1000) * 1000)


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("naive datetimes are not allowed; use timezone-aware UTC")
    return _to_millis(value.astimezone(UTC))


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return _to_millis(datetime.now(UTC))


class FixedClock:
    """Test clock that only moves when told to."""

    def __init__(self, start: datetime) -> None:
        self._now = ensure_utc(start)

    def now(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> None:
        self._now = _to_millis(self._now + delta)