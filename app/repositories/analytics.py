"""Repositories for performance summaries and agent execution logs."""

from __future__ import annotations

from typing import Any

from pymongo import DESCENDING

from app.models.execution_log import AgentExecutionLog
from app.models.performance import PerformanceSummary
from app.repositories.base import Repository


class PerformanceSummaryRepository(Repository[PerformanceSummary]):
    """Insert-only snapshots; the latest one is the current view."""

    model = PerformanceSummary

    def insert(self, summary: PerformanceSummary) -> PerformanceSummary:
        return self._insert(summary)

    def latest(self, user_id: Any, course_id: Any) -> PerformanceSummary | None:
        return self._load(self._col.find_one(
            self._scoped(user_id, {"course_id": self._oid(course_id, "course")}),
            sort=[("computed_at", DESCENDING), ("_id", DESCENDING)]))


class AgentExecutionLogRepository(Repository[AgentExecutionLog]):
    model = AgentExecutionLog

    def insert_many(self, logs: list[AgentExecutionLog]) -> None:
        if logs:
            self._col.insert_many([log.to_document() for log in logs], ordered=False)

    def list_for_run(self, user_id: Any, run_id: str) -> list[AgentExecutionLog]:
        return list(self._iter(self._scoped(user_id, {"run_id": run_id}), sort=[("started_at", 1)]))

    def recent(self, user_id: Any, *, limit: int = 100) -> list[AgentExecutionLog]:
        cursor = self._col.find(self._scoped(user_id)).sort("started_at", DESCENDING).limit(limit)
        return self._load_many(cursor)