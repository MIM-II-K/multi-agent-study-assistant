"""Progress page application service.

Analyses run through the Orchestrator (agent work, traced). Opening the page reuses the latest saved
summary while it is still current, so browsing never creates snapshots or costs a request.
"""

from __future__ import annotations

from app.agents.performance_agent import PerformanceAgent
from app.agents.performance_stats import counted
from app.orchestrator.graph import Orchestrator
from app.repositories.quizzes import QuizAttemptRepository
from app.schemas.performance import PerformanceReport, ScorePoint
from app.schemas.workflow import WorkflowRequest, WorkflowResponse


class PerformanceService:
    def __init__(self, *, orchestrator: Orchestrator, agent: PerformanceAgent,
                 attempts: QuizAttemptRepository) -> None:
        self._orchestrator = orchestrator
        self._agent = agent
        self._attempts = attempts

    def analyse(self, user_id: str, course_id: str, *, generate_insights: bool) -> WorkflowResponse:
        return self._orchestrator.run(WorkflowRequest(
            request_type="analyse_performance", user_id=user_id, course_id=course_id,
            payload={"generate_insights": generate_insights}))

    def current(self, user_id: str, course_id: str) -> WorkflowResponse | PerformanceReport:
        """The latest report if it still covers every attempt and topic; otherwise a fresh, LLM-free analysis."""
        report = self._agent.latest(user_id, course_id)
        if report is not None and self._agent.is_current(user_id, course_id, report):
            return report
        return self.analyse(user_id, course_id, generate_insights=False)

    def score_history(self, user_id: str, course_id: str) -> list[ScorePoint]:
        """Scores of counted (first) attempts, oldest first, for the progress chart."""
        return [ScorePoint(submitted_at=a.submitted_at, percent=a.score.percent, attempt_no=a.attempt_no)
                for a in counted(self._attempts.list_for_course(user_id, course_id))]

    def verify(self, user_id: str, course_id: str) -> bool:
        return self._agent.verify(user_id, course_id)